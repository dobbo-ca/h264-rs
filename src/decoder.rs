//! From NAL units to output pictures: parameter sets, the first slice of each picture
//! (7.4.1.2.4), picture order count (poc.rs), slice decoding (mb.rs), and at the end of each
//! picture deblocking (8.7), cropping and output.
//!
//! Per picture (C.4.1): frame_num gap (8.2.5.2), POC, [`Dpb::take_frame`]; per P slice
//! `reflist::p_list`, per B slice `reflist::b_lists`, and slice decoding; at the end of the
//! picture deblocking, then [`Dpb::finish_picture`] (marking, storage and bumping into `out`,
//! so pictures leave in output order).
//!
//! An MBAFF frame is decoded in place, in macroblock pairs.
//!
//! A field picture is decoded and deblocked in a scratch frame of half the height and then
//! woven into a pool frame. A first field stays open ([`FirstField`]) until the next picture:
//! its second field (3.36, 3.37) is woven into the same frame; any other picture, or the end of
//! the stream, leaves it unpaired (docs/decisions/0004).

use crate::bits::BitReader;
use crate::dpb::{Decoded, Dpb, OutQueue};
use crate::error::{Error, Result};
use crate::frame::{Frame, MbKind};
use crate::ledger::{Held, Ledger};
use crate::nal::{self, Nal};
use crate::poc::PocState;
use crate::ps::{self, ParamSets, Sps};
use crate::sei::{self, Sei};
use crate::slice::{self, Mmco, RefMarking, SliceHeader, SliceType};
use crate::transform::{self, LevelScale, LevelScale8};
use crate::{Info, Limits, Options, Picture, deblock, mb, reflist};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The slice header fields that 7.4.1.2.4 compares to find the first slice of a new picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PicId {
    frame_num: u32,
    pps_id: u8,
    field_pic: bool,
    bottom_field: bool,
    /// nal_ref_idc is 0.
    non_ref: bool,
    idr: bool,
    idr_pic_id: u32,
    poc_lsb: u32,
    delta_bottom: i32,
    delta: [i32; 2],
}

impl PicId {
    fn new(h: &SliceHeader, nal_ref_idc: u8) -> Self {
        Self {
            frame_num: h.frame_num,
            pps_id: h.pps_id,
            field_pic: h.field_pic,
            bottom_field: h.bottom_field,
            non_ref: nal_ref_idc == 0,
            idr: h.idr,
            idr_pic_id: h.idr_pic_id,
            poc_lsb: h.pic_order_cnt_lsb,
            delta_bottom: h.delta_pic_order_cnt_bottom,
            delta: h.delta_pic_order_cnt,
        }
    }
}

/// Whether dec_ref_pic_marking() has memory_management_control_operation 5.
fn mmco5(marking: &Option<RefMarking>) -> bool {
    matches!(marking, Some(RefMarking::Adaptive(ops)) if ops.contains(&Mmco::ClearAll))
}

/// The frame_num of the second field after a first field with these: 0 after an mmco5 (7.4.3).
fn second_frame_num(frame_num: u32, marking: &Option<RefMarking>) -> u32 {
    if mmco5(marking) { 0 } else { frame_num }
}

/// A decoded first field, woven into its frame, that its second field may follow.
struct FirstField {
    /// The pool slot of the frame.
    slot: u8,
    /// [`SliceHeader::parity`] of the field.
    parity: u8,
    /// Its frame_num, 0 after an mmco5 (7.4.3).
    frame_num: u32,
    /// Width and height of the frame in macroblocks.
    size: (usize, usize),
    /// A non-reference field with its frame, kept out of the DPB until the order counts of the
    /// pair are known (C.4.5.2). None for a reference field, which the DPB holds.
    waiting: Option<Decoded>,
}

impl FirstField {
    /// Whether the picture of header `h` is the second field (3.36, 3.37): the opposite parity,
    /// the same frame_num, both reference or both not, not IDR and without mmco5.
    fn pairs(&self, h: &SliceHeader, nal_ref_idc: u8, sps: &Sps) -> bool {
        h.parity() == 3 - self.parity
            && h.frame_num == self.frame_num
            && (nal_ref_idc == 0) == self.waiting.is_some()
            && !h.idr
            && !mmco5(&h.marking)
            && self.size == (sps.width_mbs as usize, sps.height_mbs as usize)
    }
}

/// The picture under construction.
struct Current {
    /// The pool slot of the frame ([`Dpb::take_frame`]).
    slot: u8,
    /// The frame being decoded; for a field, the scratch frame of half the height.
    frame: Frame,
    /// The frame a first field is woven into.
    woven: Option<Frame>,
    /// The second field of [`Decoder::first`].
    second: bool,
    id: PicId,
    info: Info,
    /// Sps::crop.
    crop: [u32; 4],
    scale: LevelScale,
    /// LevelScale8x8 of the same matrix (Intra_8x8 and inter 8x8 luma lists).
    scale8: LevelScale8,
    /// TopFieldOrderCnt and BottomFieldOrderCnt as decoded (before an mmco5 reset, which the DPB
    /// applies when storing).
    poc: [i32; 2],
    /// [`SliceHeader::parity`].
    parity: u8,
    /// Slices decoded so far; the number of the next one.
    slices: u32,
    /// dec_ref_pic_marking() of the first slice (every slice carries the same).
    marking: Option<RefMarking>,
    max_num_ref_frames: u32,
    dpb_frames: usize,
    log2_max_frame_num: u32,
}

/// Decodes NAL units in decoding order into pictures in output order. Owns its ledger, so it
/// can live across calls (the public [`crate::Decoder`]).
pub(crate) struct Decoder {
    ledger: Arc<Ledger>,
    limits: Limits,
    options: Options,
    sets: ParamSets,
    poc: PocState,
    /// Reference frames and frames waiting for output.
    dpb: Dpb,
    cur: Option<Current>,
    /// The first field of a frame, until its second field or another picture.
    first: Option<FirstField>,
    /// After a push lost a field: the parity, frame_num and non-reference class of a field of
    /// that frame that must not be decoded without it, until another picture starts.
    lost: Option<(u8, u32, bool)>,
    /// The half-height frame that fields are decoded and deblocked in, reused.
    scratch: Option<Frame>,
    /// With `Options::metadata`, the SEI messages waiting for the next picture.
    sei: Option<Sei>,
    /// Frames and field pairs started (`Limits::max_pictures`, over the decoder's life).
    count: usize,
    /// Pictures in output order, until [`Decoder::pop_output`] takes them.
    out: OutQueue,
    /// The tag of the [`Decoder::push_data`] in progress; None between calls.
    tag: Option<u64>,
}

impl Decoder {
    /// A decoder with its own ledger of `limits.max_alloc` bytes. Allocates nothing else.
    ///
    /// Errors: [`Error::AllocLimit`] when `max_alloc` is below the fixed reserve
    /// [`crate::ledger::SMALL`].
    pub(crate) fn new(options: &Options, limits: &Limits) -> Result<Self> {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(limits.max_alloc)?;
        Ok(Self {
            dpb: Dpb::new(Arc::clone(&ledger)),
            ledger,
            limits: *limits,
            options: *options,
            sets: ParamSets::default(),
            poc: PocState::default(),
            cur: None,
            first: None,
            lost: None,
            scratch: None,
            sei: None,
            count: 0,
            out: OutQueue::new(),
            tag: None,
        })
    }

    /// Decodes the NAL units of whole access units ([`crate::Decoder::push`]) and finishes the
    /// last picture. Unlike [`Decoder::push_nal`] it refuses the NAL units of pictures this
    /// decoder would ignore, and it stops at the first error, which drops the picture under
    /// construction.
    pub(crate) fn push_data<'a>(
        &mut self,
        mut nals: impl Iterator<Item = Result<Nal<'a>>>,
        tag: u64,
        cancel: &AtomicBool,
    ) -> Result<()> {
        // A picture push_nal left open is finished under its own rules: no tag. When that
        // fails, nothing of `nals` is read, so the caller can send it again.
        self.finish_picture()?;
        self.tag = Some(tag);
        let mut sliced = false;
        let r = nals
            .try_for_each(|nal| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                let nal = nal?;
                // 14, 15 and 20: SVC and MVC; 19: auxiliary picture; 21: 3D-AVC.
                if matches!(nal.kind, 14 | 15 | 19..=21) {
                    return Err(Error::Unsupported("SVC, MVC or auxiliary picture"));
                }
                sliced |= matches!(nal.kind, 1 | 5);
                self.push_nal(&nal, cancel)
            })
            .and_then(|()| self.finish_picture());
        if let Err(e) = &r {
            self.drop_picture();
            // What failed may have been the second field of the open first one. A push
            // cancelled before its first slice can be sent again.
            if sliced || *e != Error::Cancelled {
                self.discard_field();
            }
        }
        self.tag = None;
        r
    }

    /// Decodes one NAL unit. After an error in this NAL's own work the picture under
    /// construction is dropped (the pictures finished before it are kept) and the decoder stays
    /// usable. An error finishing the previous picture does not discard this NAL.
    pub(crate) fn push_nal(&mut self, nal: &Nal<'_>, cancel: &AtomicBool) -> Result<()> {
        self.push(nal, cancel)
    }

    /// Drops the picture under construction, if any, and the SEI messages waiting for one. A
    /// frame whose second field is dropped is not output.
    pub(crate) fn drop_picture(&mut self) {
        if let Some(cur) = self.cur.take() {
            self.abandon(&cur);
        }
        self.sei = None;
    }

    /// What goes with a dropped picture: of a field, the frame it shares with the other one.
    fn abandon(&mut self, cur: &Current) {
        if cur.second {
            self.discard_field();
        } else if cur.parity != 0 {
            let frame_num = second_frame_num(cur.id.frame_num, &cur.marking);
            self.lose_field(3 - cur.parity, frame_num, cur.id.non_ref);
        }
    }

    /// In a push: the field of `parity` with this frame_num and reference class is what is left
    /// of a frame that lost a field.
    fn lose_field(&mut self, parity: u8, frame_num: u32, non_ref: bool) {
        if self.tag.is_some() {
            self.lost = Some((parity, frame_num, non_ref));
        }
    }

    /// The most bytes booked in the ledger at once ([`Ledger::peak`]).
    pub(crate) fn peak_alloc(&self) -> usize {
        usize::try_from(self.ledger.peak()).unwrap_or(usize::MAX)
    }

    /// The next picture in output order, with its ledger charge.
    pub(crate) fn pop_output(&mut self) -> Option<(Picture, Held, u64)> {
        self.out.pop_front()
    }

    /// End of stream: finishes the picture under construction, then outputs every picture
    /// still waiting, in output order. Decoding may continue afterwards with an IDR picture.
    pub(crate) fn flush(&mut self) -> Result<()> {
        let r = self.finish_picture();
        let closed = self.close_field();
        // No picture of this stream is left for them.
        self.sei = None;
        let flushed = self.dpb.flush(&mut self.out);
        r.and(closed).and(flushed)
    }

    fn push(&mut self, nal: &Nal<'_>, cancel: &AtomicBool) -> Result<()> {
        // 7.4.1.2.3: SEI, SPS, PPS, access unit delimiter, end of sequence and end of stream
        // follow the last slice of a picture.
        let finished = if (6..=11).contains(&nal.kind) {
            self.finish_picture()
        } else {
            Ok(())
        };
        let r = match nal.kind {
            1 | 5 => return self.slice(nal, cancel),
            2..=4 => Err(Error::Unsupported("data partitioning")),
            6 if self.options.metadata => {
                let r = nal::unescape(nal.payload, &self.ledger)
                    .and_then(|(_held, rbsp)| sei::parse(&rbsp, &mut self.sei, &self.ledger));
                // The messages before the failure go too, with their charge.
                if r.is_err() {
                    self.sei = None;
                }
                r
            }
            7 => {
                let (_held, rbsp) = nal::unescape(nal.payload, &self.ledger)?;
                let sps = ps::parse_sps(&rbsp, &self.limits)?;
                self.sets.set_sps(sps, &self.ledger)
            }
            8 => {
                let (_held, rbsp) = nal::unescape(nal.payload, &self.ledger)?;
                let pps = ps::parse_pps(&rbsp)?;
                self.sets.set_pps(pps, &self.ledger)
            }
            _ => Ok(()),
        };
        finished.and(r)
    }

    /// Decodes a slice. A failure of its own work drops the picture under construction; a
    /// failure finishing the previous picture is reported after the slice was decoded.
    fn slice(&mut self, nal: &Nal<'_>, cancel: &AtomicBool) -> Result<()> {
        let mut finished = Ok(());
        let r = self.slice_work(nal, cancel, &mut finished);
        if r.is_err() {
            self.drop_picture();
        }
        r.and(finished)
    }

    fn slice_work(
        &mut self,
        nal: &Nal<'_>,
        cancel: &AtomicBool,
        finished: &mut Result<()>,
    ) -> Result<()> {
        let (_held, rbsp) = nal::unescape(nal.payload, &self.ledger)?;
        let h = slice::parse(&rbsp, nal.ref_idc, nal.kind, &self.sets)?;
        if h.redundant_pic_cnt > 0 {
            // A redundant coded picture may be ignored; the primary one is decoded.
            return Ok(());
        }
        // Finish the previous picture first, so an unsupported-feature error cannot drop it.
        let id = PicId::new(&h, nal.ref_idc);
        let same = self.cur.as_ref().is_some_and(|c| c.id == id);
        let new_pic = h.first_mb_in_slice == 0 || !same;
        if new_pic {
            *finished = self.finish_picture();
            let second = self.is_second_field(&h, nal.ref_idc);
            if !second {
                let closed = self.close_field();
                *finished = finished.clone().and(closed);
            }
            let lost = Some((h.parity(), h.frame_num, nal.ref_idc == 0));
            if self.tag.is_some() && !h.idr && self.lost == lost {
                // The picture before may be the one that lost it: its error comes first.
                let e = Error::InvalidData("other field of the frame lost");
                return finished.clone().and(Err(e));
            }
            self.lost = None;
            let started = self.start_picture(&h, id, nal.ref_idc, second);
            if started.is_err() {
                if second {
                    self.discard_field();
                } else if h.field_pic {
                    let frame_num = second_frame_num(h.frame_num, &h.marking);
                    self.lose_field(3 - h.parity(), frame_num, nal.ref_idc == 0);
                }
            }
            started?;
        }
        let pps = self.sets.pps(h.pps_id).ok_or(MISSING_PPS)?;
        let sps = self.sets.sps(pps.sps_id).ok_or(MISSING_SPS)?;
        // A frame that lost its second field is no reference frame, so frame lists would skip it,
        // and field lists would miss the lost field.
        if self.tag.is_some() && h.slice_type != SliceType::I && self.dpb.is_damaged() {
            return Err(Error::InvalidData("reference field lost"));
        }
        // PicOrderCnt of the current picture (8-1).
        let poc = self.cur.as_ref().map_or(0, |c| c.poc[0].min(c.poc[1]));
        let mbaff = self.cur.as_ref().is_some_and(|c| c.frame.mbaff);
        let (refs, refs_l1) = match h.slice_type {
            SliceType::P => (reflist::p_list(&self.dpb, &h, sps)?, Vec::new()),
            SliceType::B => {
                let [l0, l1] = reflist::b_lists(&self.dpb, &h, sps, poc)?;
                (l0, l1)
            }
            SliceType::I => (Vec::new(), Vec::new()),
        };
        let Some(cur) = self.cur.as_mut() else {
            return Err(Error::InvalidData("slice without a picture"));
        };
        let mut r = BitReader::new(&rbsp);
        r.skip(h.header_bits)?;
        let ctx = mb::SliceCtx {
            header: &h,
            pps,
            slice_num: cur.slices,
            scale: &cur.scale,
            scale8: &cur.scale8,
            refs: &refs,
            refs_l1: &refs_l1,
            poc,
            direct_8x8_inference: sps.direct_8x8_inference,
        };
        if mbaff {
            mb::decode_slice_mbaff(&mut r, &ctx, cur.poc, &mut cur.frame, cancel)?;
        } else {
            mb::decode_slice::<false>(&mut r, &ctx, &mut cur.frame, cancel)?;
        }
        // A CAVLC slice ends at its stop bit; past it, the last macroblock read missing data.
        if self.tag.is_some() && !pps.cabac && r.stop_bit() != Some(r.pos()) {
            return Err(Error::InvalidData("slice data past its end"));
        }
        cur.slices = cur.slices.saturating_add(1);
        Ok(())
    }

    fn is_second_field(&self, h: &SliceHeader, nal_ref_idc: u8) -> bool {
        let sps = self.sets.pps(h.pps_id);
        let sps = sps.and_then(|p| self.sets.sps(p.sps_id));
        let both = self.first.as_ref().zip(sps);
        both.is_some_and(|(first, sps)| first.pairs(h, nal_ref_idc, sps))
    }

    /// Starts the picture of header `h`, with `second` the second field of [`Decoder::first`].
    fn start_picture(
        &mut self,
        h: &SliceHeader,
        id: PicId,
        nal_ref_idc: u8,
        second: bool,
    ) -> Result<()> {
        let pps = self.sets.pps(h.pps_id).ok_or(MISSING_PPS)?;
        let sps = self.sets.sps(pps.sps_id).ok_or(MISSING_SPS)?;
        let mbaff = sps.mb_adaptive_frame_field && !h.field_pic;
        // A field pair counts once.
        if !second {
            self.count = self.count.saturating_add(1);
            if self.count > self.limits.max_pictures {
                return Err(Error::PictureLimit);
            }
        }
        // A picture timing SEI (payloadType 1) is read with the SPS of its picture.
        if let (Some(sei), Some(delays)) = (&self.sei, sps.pic_struct_after) {
            for m in sei.msgs.iter().filter(|m| m.payload_type == 1) {
                sei::check_pic_timing(&m.payload, delays)?;
            }
        }
        // A push takes a stream from an IDR picture: before one, the references of a picture may
        // be missing without an error (the leading B pictures of an open GOP).
        if self.tag.is_some() && !h.idr && !self.dpb.has_idr() {
            return Err(Error::Unsupported("first picture is not IDR"));
        }
        // A reference frame that lost its second field, sent again (docs/decisions/0004).
        if self.tag.is_some() && !second && !h.idr && nal_ref_idc != 0 {
            let lg = sps.log2_max_frame_num;
            self.dpb.forget_damaged(h.frame_num, h.parity(), lg);
        }
        if !h.idr {
            let (lg, n) = (sps.log2_max_frame_num, sps.max_num_ref_frames);
            // 8.2.5.2 NOTE 2: a gap that the SPS does not allow is a lost picture, which a B
            // slice would not notice.
            let lost = !sps.gaps_in_frame_num_allowed && self.dpb.is_gap(h.frame_num, lg);
            if self.tag.is_some() && lost {
                return Err(Error::InvalidData("frame_num gap"));
            }
            self.dpb.frame_num_gap(h.frame_num, lg, n, &mut self.out)?;
        }
        let poc = self.poc.next(h, sps, nal_ref_idc)?;
        let (slot, mut frame, woven) = if h.field_pic {
            let (old, rows) = (self.scratch.take(), sps.height_mbs / 2);
            let field = Frame::recycle(old, sps.width_mbs, rows, &self.ledger)?;
            match self.first.as_ref().filter(|_| second) {
                Some(first) => (first.slot, field, None),
                None => {
                    let (slot, woven) = self.dpb.take_frame(sps.width_mbs, sps.height_mbs)?;
                    (slot, field, Some(woven))
                }
            }
        } else {
            // A field frame of another size would stay charged for nothing.
            let (w, height) = (sps.width_mbs as usize, sps.height_mbs as usize);
            let stale = |f: &Frame| f.width_mbs != w || 2 * f.height_mbs != height;
            if self.scratch.as_ref().is_some_and(stale) {
                self.scratch = None;
            }
            let (slot, frame) = self.dpb.take_frame(sps.width_mbs, sps.height_mbs)?;
            (slot, frame, None)
        };
        // Also over the messages of an earlier picture that was never output.
        frame.sei = self.sei.take();
        frame.mbaff = mbaff;
        let mut info = sps.info();
        info.vui = info.vui.filter(|_| self.options.metadata);
        let matrix = pps.scaling_matrix(sps);
        self.cur = Some(Current {
            slot,
            frame,
            woven,
            second,
            id,
            info,
            crop: sps.crop,
            scale: transform::level_scale(&matrix),
            scale8: transform::level_scale_8x8(&matrix),
            poc,
            parity: h.parity(),
            slices: 0,
            marking: h.marking.clone(),
            max_num_ref_frames: sps.max_num_ref_frames,
            dpb_frames: sps.dpb_frames(),
            log2_max_frame_num: sps.log2_max_frame_num,
        });
        Ok(())
    }

    /// Deblocks the picture under construction, if any, and hands it to the DPB (marking,
    /// storage, output), a field through [`Decoder::finish_first_field`] or
    /// [`Decoder::finish_second_field`].
    fn finish_picture(&mut self) -> Result<()> {
        let Some(mut cur) = self.cur.take() else {
            return Ok(());
        };
        // A lost slice, or slices out of order (ASO): a first slice sent late starts "another"
        // picture, so neither part is covered.
        if cur.frame.mbs.iter().any(|m| m.kind == MbKind::NotDecoded) {
            self.abandon(&cur);
            return Err(Error::InvalidData("picture not covered by its slices"));
        }
        if self.options.deblocking {
            if cur.frame.mbaff {
                deblock::deblock_mbaff(&mut cur.frame);
            } else {
                deblock::deblock_frame(&mut cur.frame, cur.parity != 0);
            }
        }
        // The DPB applies mmco5 only when it stores the picture; the order counts follow, so
        // that a picture dropped before that can be sent again.
        let reset = mmco5(&cur.marking).then_some(cur.poc);
        let mut pic = Decoded {
            slot: cur.slot,
            frame: cur.frame,
            poc: cur.poc,
            reference: !cur.id.non_ref,
            idr: cur.id.idr,
            frame_num: cur.id.frame_num,
            parity: cur.parity,
            marking: cur.marking,
            info: cur.info,
            crop: cur.crop,
            max_num_ref_frames: cur.max_num_ref_frames,
            dpb_frames: cur.dpb_frames,
            log2_max_frame_num: cur.log2_max_frame_num,
        };
        let stored = if cur.second {
            self.finish_second_field(pic)
        } else if let Some(woven) = cur.woven {
            self.finish_first_field(pic, woven)
        } else {
            pic.frame.tag = self.tag.unwrap_or(0);
            self.dpb.finish_picture(pic, &mut self.out)
        };
        if let (Ok(()), Some(poc)) = (&stored, reset) {
            self.poc.reset(poc);
        }
        stored
    }

    /// Weaves the first field `pic` into `woven` and keeps the frame open for the second field.
    /// The DPB takes a reference field now.
    fn finish_first_field(&mut self, mut pic: Decoded, mut woven: Frame) -> Result<()> {
        woven.weave(&mut pic.frame, pic.parity, true)?;
        // The pair comes out with the tag of its first field.
        woven.tag = self.tag.unwrap_or(0);
        let mut first = FirstField {
            slot: pic.slot,
            parity: pic.parity,
            frame_num: second_frame_num(pic.frame_num, &pic.marking),
            size: (woven.width_mbs, woven.height_mbs),
            waiting: None,
        };
        self.scratch = Some(std::mem::replace(&mut pic.frame, woven));
        let stored = if pic.reference {
            self.dpb.finish_picture(pic, &mut self.out)
        } else {
            first.waiting = Some(pic);
            Ok(())
        };
        self.first = Some(first);
        if stored.is_err() {
            self.discard_field();
        }
        stored
    }

    /// Weaves the second field `pic` into the frame of the first and hands the pair to the DPB.
    fn finish_second_field(&mut self, mut pic: Decoded) -> Result<()> {
        let Some(first) = self.first.take() else {
            return Err(Error::InvalidData("second field without a first"));
        };
        let parity = pic.parity;
        let (frame_num, non_ref) = (first.frame_num, first.waiting.is_some());
        let (mut pair, mut field) = match first.waiting {
            // A non-reference pair: C.4.5.2 once, with the order counts of both fields.
            Some(mut pair) => {
                match parity {
                    2 => pair.poc[1] = pic.poc[1],
                    _ => pair.poc[0] = pic.poc[0],
                }
                (pair, pic.frame)
            }
            // C.4.5.1: the second field joins the first in the DPB.
            None => {
                let frame = self.dpb.lend_frame(pic.slot)?;
                let field = std::mem::replace(&mut pic.frame, frame);
                (pic, field)
            }
        };
        // The DPB gets the frame back even when the weave fails.
        let woven = pair.frame.weave(&mut field, parity, false);
        self.scratch = Some(field);
        let stored = self.dpb.finish_picture(pair, &mut self.out);
        let r = woven.and(stored);
        if r.is_err() {
            self.lose_field(parity, frame_num, non_ref);
        }
        r
    }

    /// Ends the wait for a second field: the frame keeps its one field.
    fn close_field(&mut self) -> Result<()> {
        match self.first.take().and_then(|first| first.waiting) {
            Some(pic) => self.dpb.finish_picture(pic, &mut self.out),
            None => Ok(()),
        }
    }

    /// The second field failed: the frame is not output. A reference first field stays one.
    fn discard_field(&mut self) {
        if let Some(first) = self.first.take() {
            let non_ref = first.waiting.is_some();
            self.lose_field(3 - first.parity, first.frame_num, non_ref);
            if !non_ref {
                self.dpb.cancel_output(first.slot);
            }
        }
    }
}

const MISSING_PPS: Error = Error::InvalidData("slice of a missing PPS");
const MISSING_SPS: Error = Error::InvalidData("PPS of a missing SPS");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::ledger::SMALL;
    use crate::poc::tests::header;
    use crate::ps::tests::{pps_rbsp, sps_bits, sps_coding_bits, sps_rbsp};
    use std::sync::atomic::AtomicBool;

    type Api = crate::Decoder;

    fn nal_unit(header: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut v = vec![header];
        v.extend(nal::escape(rbsp));
        v
    }

    /// SPS and PPS of a one-macroblock stream: POC type 0 with a 6-bit lsb, 4-bit frame_num,
    /// 2 reference frames, 3 default list 0 entries.
    fn param_sets(weighted: bool) -> [Vec<u8>; 2] {
        param_sets_for(66, (1, 1), weighted)
    }

    fn param_sets_for(profile: u32, size_mbs: (u32, u32), weighted: bool) -> [Vec<u8>; 2] {
        [
            nal_unit(0x67, &sps_rbsp(profile, 0, size_mbs, true, None, |_| {})),
            nal_unit(0x68, &pps_rbsp((0, 3), false, 0, weighted, |_| {})),
        ]
    }

    /// An IDR picture of one I_16x16 DC macroblock without coefficients.
    fn idr(idr_pic_id: u32) -> Vec<u8> {
        idr_mbs(idr_pic_id, 1)
    }

    /// An IDR slice of `n` such macroblocks.
    fn idr_mbs(idr_pic_id: u32, n: u32) -> Vec<u8> {
        idr_slice(idr_pic_id, |w| {
            (0..n).for_each(|_| i16_mb(w));
        })
    }

    /// An IDR I slice without deblocking whose slice_data() is written by `data`.
    fn idr_slice(idr_pic_id: u32, data: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0); // first_mb_in_slice
        w.ue(7); // slice_type: I
        w.ue(0); // pic_parameter_set_id
        w.u(4, 0); // frame_num
        w.ue(idr_pic_id);
        w.u(6, 0); // pic_order_cnt_lsb
        w.flag(false); // no_output_of_prior_pics_flag
        w.flag(false); // long_term_reference_flag
        w.se(0); // slice_qp_delta
        w.ue(1); // disable_deblocking_filter_idc
        data(&mut w);
        nal_unit(0x65, &w.finish())
    }

    /// One I_16x16 DC macroblock without coefficients.
    fn i16_mb(w: &mut BitWriter) {
        w.ue(3); // mb_type I_16x16_2_0_0
        w.ue(0); // intra_chroma_pred_mode
        w.se(0); // mb_qp_delta
        w.flag(true); // coeff_token of the DC levels: no coefficients
    }

    /// A P picture of one macroblock: `skip_run` P_Skip macroblocks (1 is the picture, more is
    /// an error), sliding window marking.
    fn p_pic(frame_num: u32, lsb: u32, ref_idc: u8, skip_run: u32, weighted: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(5); // slice_type: P
        w.ue(0);
        w.u(4, frame_num);
        w.u(6, lsb);
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        if weighted {
            w.ue(0);
            w.ue(0);
            for _ in 0..3 {
                w.flag(false); // luma_weight_l0_flag
                w.flag(false); // chroma_weight_l0_flag
            }
        }
        if ref_idc != 0 {
            w.flag(false); // adaptive_ref_pic_marking_mode_flag
        }
        w.se(0);
        w.ue(1);
        w.ue(skip_run);
        nal_unit((ref_idc << 5) | 1, &w.finish())
    }

    fn push_all(dec: &mut Api, nals: &[Vec<u8>]) -> Vec<Result<()>> {
        let cancel = AtomicBool::new(false);
        nals.iter().map(|n| dec.push_nal(n, &cancel)).collect()
    }

    fn drain(dec: &mut Api) -> Vec<i32> {
        std::iter::from_fn(|| dec.next_picture())
            .map(|p| p.poc)
            .collect()
    }

    fn api() -> Api {
        Api::new(Options::default(), Limits::default()).unwrap()
    }

    #[test]
    fn pictures_leave_in_poc_order_within_each_idr_period() {
        let [sps, pps] = param_sets(false);
        let nals = [
            sps,
            pps,
            idr(1),
            p_pic(1, 8, 2, 1, false),
            p_pic(2, 4, 2, 1, false),
            idr(2),
            p_pic(1, 2, 2, 1, false),
        ];
        let mut dec = api();
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec), [0, 4, 8, 0, 2]);
    }

    #[test]
    fn an_error_drops_one_picture_and_decoding_goes_on_at_the_next_idr() {
        let [sps, pps] = param_sets(false);
        let nals = [sps, pps, idr(1), p_pic(1, 2, 2, 5, false), idr(2)];
        let mut dec = api();
        let r = push_all(&mut dec, &nals);
        assert!(matches!(r.get(3), Some(Err(Error::InvalidData(_)))));
        assert!(r.iter().enumerate().all(|(i, r)| i == 3 || r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec), [0, 0]);
    }

    #[test]
    fn a_weighted_p_slice_decodes() {
        let [sps, pps] = param_sets(true);
        let nals = [sps, pps, idr(1), p_pic(1, 2, 2, 1, true)];
        let mut dec = api();
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec), [0, 2]);
    }

    /// A B picture of one macroblock, a single B_Skip (`mmco5`: adaptive marking with
    /// memory_management_control_operation 5; needs `ref_idc` > 0).
    fn b_pic(frame_num: u32, lsb: u32, ref_idc: u8, spatial: bool, mmco5: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(6); // slice_type: B
        w.ue(0);
        w.u(4, frame_num);
        w.u(6, lsb);
        w.flag(spatial); // direct_spatial_mv_pred_flag
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // ref_pic_list_modification_flag_l1
        if ref_idc != 0 {
            w.flag(mmco5); // adaptive_ref_pic_marking_mode_flag
            if mmco5 {
                w.ue(5);
                w.ue(0);
            }
        }
        w.se(0);
        w.ue(1);
        w.ue(1); // mb_skip_run
        nal_unit((ref_idc << 5) | 1, &w.finish())
    }

    #[test]
    fn b_skip_pictures_leave_in_poc_order() {
        for spatial in [false, true] {
            let [sps, pps] = param_sets_for(77, (1, 1), false);
            let nals = [
                sps,
                pps,
                idr(1),
                p_pic(1, 8, 2, 1, false),
                b_pic(2, 4, 0, spatial, false),
                b_pic(2, 2, 0, spatial, false),
            ];
            let mut dec = api();
            assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
            dec.flush().unwrap();
            assert_eq!(drain(&mut dec), [0, 2, 4, 8]);
        }
    }

    /// A slice of the 3-macroblock non-IDR picture (frame_num 1, POC 4): I (type 7), P (5) or
    /// B (6, spatial direct) at `first_mb`, one macroblock each.
    fn mixed_slice(slice_type: u32, first_mb: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(first_mb);
        w.ue(slice_type);
        w.ue(0);
        w.u(4, 1);
        w.u(6, 4);
        if slice_type == 6 {
            w.flag(true); // direct_spatial_mv_pred_flag
        }
        if slice_type != 7 {
            w.flag(false); // num_ref_idx_active_override_flag
            w.flag(false); // ref_pic_list_modification_flag_l0
        }
        if slice_type == 6 {
            w.flag(false); // ref_pic_list_modification_flag_l1
        }
        w.flag(false); // adaptive_ref_pic_marking_mode_flag
        w.se(0);
        w.ue(1);
        if slice_type == 7 {
            i16_mb(&mut w);
        } else {
            w.ue(1); // mb_skip_run
        }
        nal_unit(0x41, &w.finish())
    }

    #[test]
    fn a_picture_may_hold_i_p_and_b_slices() {
        let [sps, pps] = param_sets_for(77, (3, 1), false);
        let nals = [
            sps,
            pps,
            idr_mbs(1, 3),
            mixed_slice(7, 0),
            mixed_slice(5, 1),
            mixed_slice(6, 2),
        ];
        let mut dec = api();
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec), [0, 4]);
    }

    #[test]
    fn extended_profile_decodes_main_syntax_and_rejects_the_rest() {
        let [sps, pps] = param_sets_for(88, (1, 1), false);
        let mut sp = BitWriter::default();
        sp.ue(0);
        sp.ue(8); // slice_type: SP
        let nals = [
            sps,
            pps,
            idr(1),
            p_pic(1, 8, 2, 1, false),
            b_pic(2, 4, 0, false, false),
            nal_unit(0x42, &[0x80]), // slice data partition A
            nal_unit(0x09, &[0xF0]), // access unit delimiter: ends the B picture
            nal_unit(0x41, &sp.finish()),
            idr(2),
        ];
        let mut dec = api();
        let r = push_all(&mut dec, &nals);
        assert_eq!(
            r.get(5),
            Some(&Err(Error::Unsupported("data partitioning")))
        );
        assert_eq!(r.get(7), Some(&Err(Error::Unsupported("SP/SI slice"))));
        assert_eq!(r.iter().filter(|r| r.is_err()).count(), 2);
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec), [0, 4, 8, 0]);
    }

    #[test]
    fn an_mmco5_b_reference_picture_is_decoded_and_decoding_goes_on() {
        let [sps, pps] = param_sets_for(77, (1, 1), false);
        let nals = [
            sps,
            pps,
            idr(1),
            p_pic(1, 8, 2, 1, false),
            b_pic(2, 4, 2, false, true),
            p_pic(1, 2, 2, 1, false),
        ];
        let mut dec = api();
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(drain(&mut dec).len(), 4);
    }

    /// An mmco5 picture whose output copies fail for `max_alloc` is dropped. Sent again after
    /// the caller has pulled, it must decode as in a run without the failure: its order count,
    /// and so its reference lists, must not start from the reset of 8.2.1.
    #[test]
    fn an_mmco5_picture_sent_again_after_a_failed_output_decodes_the_same() {
        // A reference I picture of one I_PCM macroblock.
        let i_pcm = |frame_num: u32, lsb: u32, luma: u32| {
            let mut w = BitWriter::default();
            w.ue(0);
            w.ue(7); // slice_type: I
            w.ue(0);
            w.u(4, frame_num);
            w.u(6, lsb);
            w.flag(false); // adaptive_ref_pic_marking_mode_flag
            w.se(0);
            w.ue(1);
            w.ue(25); // mb_type I_PCM
            w.align();
            (0..384).for_each(|_| w.u(8, luma));
            nal_unit(0x41, &w.finish())
        };
        // A reference B picture with mmco5, POC 92 (lsb 28 after POC 60): one B_L0_16x16
        // macroblock of ref_idx 0, the picture before it in output order.
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(6); // slice_type: B
        b.ue(0);
        b.u(4, 3);
        b.u(6, 28);
        b.flag(true); // direct_spatial_mv_pred_flag
        b.flag(false); // num_ref_idx_active_override_flag
        b.flag(false); // ref_pic_list_modification_flag_l0
        b.flag(false); // ref_pic_list_modification_flag_l1
        b.flag(true); // adaptive_ref_pic_marking_mode_flag
        b.ue(5);
        b.ue(0);
        b.se(0);
        b.ue(1);
        b.ue(0); // mb_skip_run
        b.ue(1); // mb_type B_L0_16x16
        b.ue(0); // ref_idx_l0
        b.se(0); // mvd_l0
        b.se(0);
        b.ue(0); // coded_block_pattern 0
        let [sps, pps] = param_sets_for(77, (1, 1), false);
        let samples = [
            vec![sps, pps, idr(1)],
            vec![i_pcm(1, 30, 60)],
            vec![i_pcm(2, 60, 200)],
            vec![nal_unit(0x41, &b.finish())],
        ]
        .map(|nals| sample(4, &nals));
        // The (tag, first luma sample) of every picture, the failed pushes and the peak bytes.
        let run = |max_alloc: usize| {
            let cancel = AtomicBool::new(false);
            let limits = Limits {
                max_alloc,
                ..Limits::default()
            };
            let record = avcc(4, &param_sets_for(77, (1, 1), false));
            let mut dec = Api::with_avcc(&record, &Options::default(), &limits).unwrap();
            let (mut got, mut failed) = (Vec::new(), Vec::new());
            for (tag, data) in (0..).zip(&samples) {
                let mut r = dec.push(data, tag, &cancel);
                if let Err(e) = r {
                    failed.push((tag, e));
                    got.extend(std::iter::from_fn(|| dec.pull()));
                    r = dec.push(data, tag, &cancel);
                }
                assert_eq!(r, Ok(()));
                got.extend(std::iter::from_fn(|| dec.pull()));
            }
            dec.flush().unwrap();
            got.extend(std::iter::from_fn(|| dec.pull()));
            let luma = |(tag, p): (u64, Picture)| (tag, p.planes[0].data[0]);
            let got: Vec<_> = got.into_iter().map(luma).collect();
            (got, failed, dec.peak_alloc())
        };
        let (want, failed, peak) = run(Limits::default().max_alloc);
        assert_eq!(want, [(0, 128), (1, 60), (2, 200), (3, 200)]);
        assert_eq!(failed, []);
        // One byte less: the last of the three output copies of the mmco5 picture fails.
        let (got, failed, _) = run(peak - 1);
        assert_eq!(failed, [(3, Error::AllocLimit)]);
        assert_eq!(got, want);
    }

    #[test]
    fn max_pictures_counts_over_the_decoders_life() {
        let limits = Limits {
            max_pictures: 2,
            ..Limits::default()
        };
        let mut dec = Api::new(Options::default(), limits).unwrap();
        let [sps, pps] = param_sets(false);
        let nals = [sps, pps, idr(1), p_pic(1, 2, 2, 1, false)];
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        let r = push_all(&mut dec, &[p_pic(2, 4, 2, 1, false)]);
        assert_eq!(r, [Err(Error::PictureLimit)]);
    }

    #[test]
    fn cancel_is_read_before_a_nal_unit() {
        let [sps, _] = param_sets(false);
        let r = api().push_nal(&sps, &AtomicBool::new(true));
        assert_eq!(r, Err(Error::Cancelled));
    }

    /// An `avcC` record with lengths of `len_size` bytes around one SPS and one PPS.
    fn avcc(len_size: usize, [sps, pps]: &[Vec<u8>; 2]) -> Vec<u8> {
        let mut v = vec![1, 0, 0, 0, 0xFC | (len_size as u8 - 1), 0xE1];
        v.extend((sps.len() as u16).to_be_bytes());
        v.extend_from_slice(sps);
        v.push(1);
        v.extend((pps.len() as u16).to_be_bytes());
        v.extend_from_slice(pps);
        v
    }

    /// An MP4 sample: each NAL unit behind its length of `len_size` bytes.
    fn sample(len_size: usize, nals: &[Vec<u8>]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&(n.len() as u32).to_be_bytes()[4 - len_size..]);
            v.extend_from_slice(n);
        }
        v
    }

    fn mp4(len_size: usize, sets: &[Vec<u8>; 2]) -> Api {
        let record = avcc(len_size, sets);
        Api::with_avcc(&record, &Options::default(), &Limits::default()).unwrap()
    }

    fn pull_all(dec: &mut Api) -> Vec<(u64, i32)> {
        std::iter::from_fn(|| dec.pull())
            .map(|(tag, p)| (tag, p.poc))
            .collect()
    }

    #[test]
    fn tags_follow_mp4_samples_through_reordering() {
        let sets = param_sets_for(77, (1, 1), false);
        let pictures = [
            idr(1),
            p_pic(1, 8, 2, 1, false),
            b_pic(2, 4, 0, false, false),
            b_pic(2, 2, 0, false, false),
        ];
        let cancel = AtomicBool::new(false);
        for len_size in [1, 2, 4] {
            let mut dec = mp4(len_size, &sets);
            let mut got = Vec::new();
            for (tag, nal) in (10..).zip(&pictures) {
                let data = sample(len_size, std::slice::from_ref(nal));
                dec.push(&data, tag, &cancel).unwrap();
                got.extend(pull_all(&mut dec));
            }
            dec.flush().unwrap();
            got.extend(pull_all(&mut dec));
            assert_eq!(
                got,
                [(10, 0), (13, 2), (12, 4), (11, 8)],
                "length size {len_size}"
            );
        }
    }

    #[test]
    fn a_push_refuses_a_picture_that_its_slices_do_not_cover() {
        let sets = param_sets_for(77, (3, 1), false);
        let slices = |first_mbs: &[u32]| -> Vec<u8> {
            let nals: Vec<_> = first_mbs.iter().map(|&m| mixed_slice(7, m)).collect();
            sample(4, &nals)
        };
        let cancel = AtomicBool::new(false);
        let short = Err(Error::InvalidData("picture not covered by its slices"));
        let mut dec = mp4(4, &sets);
        dec.push(&sample(4, &[idr_mbs(1, 3)]), 0, &cancel).unwrap();
        // The first, a middle and the last slice lost.
        for kept in [[1, 2], [0, 2], [0, 1]] {
            assert_eq!(dec.push(&slices(&kept), 1, &cancel), short);
        }
        dec.push(&slices(&[0, 1, 2]), 2, &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(0, 0), (2, 4)]);

        // push_nal refuses a missing macroblock too.
        let mut dec = api();
        let mut nals = sets.to_vec();
        nals.extend([idr_mbs(1, 3), mixed_slice(7, 0), mixed_slice(7, 2)]);
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        assert_eq!(dec.flush(), short);
        assert_eq!(drain(&mut dec), [0]);
    }

    #[test]
    fn a_push_refuses_a_lost_reference_picture_and_a_start_that_is_not_idr() {
        let sets = param_sets_for(77, (1, 1), false);
        let cancel = AtomicBool::new(false);
        let push = |dec: &mut Api, nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        // The frame_num 1 reference picture is lost: the B picture after it has frame_num 2.
        let b = || b_pic(2, 4, 0, false, false);
        let mut dec = mp4(4, &sets);
        let not_idr = Err(Error::Unsupported("first picture is not IDR"));
        assert_eq!(push(&mut dec, p_pic(1, 2, 2, 1, false)), not_idr);
        assert_eq!(push(&mut dec, idr(1)), Ok(()));
        let gap = Err(Error::InvalidData("frame_num gap"));
        assert_eq!(push(&mut dec, b()), gap);
        // An SPS with gaps_in_frame_num_value_allowed_flag allows the gap.
        let rbsp = sps_rbsp(77, 0, (1, 1), true, None, |_| {});
        let mut sps = ps::parse_sps(&rbsp, &Limits::default()).unwrap();
        sps.gaps_in_frame_num_allowed = true;
        dec.inner.sets.set_sps(sps, &dec.inner.ledger).unwrap();
        assert_eq!(push(&mut dec, b()), Ok(()));
        // push_nal keeps filling the gap.
        let mut dec = api();
        let mut nals = sets.to_vec();
        nals.extend([idr(1), b()]);
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
    }

    #[test]
    fn a_push_refuses_a_cavlc_slice_read_past_its_stop_bit() {
        let sets = param_sets(false);
        // One I_PCM macroblock: one non-zero sample, then a zero-filled tail.
        let whole = idr_slice(1, |w| {
            w.ue(25); // mb_type I_PCM
            w.u(3, 0); // pcm_alignment_zero_bit
            w.u(8, 1);
            (1..384).for_each(|_| w.u(8, 0));
        });
        // The same without the stop bit: the last 1 bit is now inside the first sample.
        let cut = whole[..whole.len() - 1].to_vec();
        let cancel = AtomicBool::new(false);
        let mut dec = mp4(4, &sets);
        let past = Err(Error::InvalidData("slice data past its end"));
        assert_eq!(
            dec.push(&sample(4, std::slice::from_ref(&cut)), 0, &cancel),
            past
        );
        dec.push(&sample(4, &[whole]), 1, &cancel).unwrap();
        // push_nal keeps accepting it.
        assert_eq!(dec.push_nal(&cut, &cancel), Ok(()));
    }

    #[test]
    fn a_push_finishes_the_picture_push_nal_left_open_without_its_tag() {
        let [sps, pps] = param_sets_for(66, (3, 1), false);
        let mut dec = api();
        let nals = [sps, pps, idr_mbs(1, 3)];
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        let unit = [&[0, 0, 1][..], &idr_mbs(2, 3)].concat();
        dec.push(&unit, 7, &AtomicBool::new(false)).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(0, 0), (7, 0)]);
    }

    #[test]
    fn a_push_that_fails_on_the_picture_push_nal_left_open_reads_nothing() {
        let [sps, pps] = param_sets_for(66, (3, 1), false);
        let mut dec = api();
        let nals = [sps, pps, idr_mbs(1, 1)];
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        let unit = [&[0, 0, 1][..], &idr_mbs(2, 3)].concat();
        let cancel = AtomicBool::new(false);
        let uncovered = Err(Error::InvalidData("picture not covered by its slices"));
        assert_eq!(dec.push(&unit, 7, &cancel), uncovered);
        // Sent again, the access unit is decoded once.
        dec.push(&unit, 7, &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(7, 0)]);
    }

    #[test]
    fn truncated_records_and_samples_are_errors() {
        let sets = param_sets(false);
        let record = avcc(2, &sets);
        let info = crate::probe_avcc(&record, &Limits::default()).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        for n in 0..record.len() {
            let r = Api::with_avcc(&record[..n], &Options::default(), &Limits::default());
            assert!(r.is_err(), "{n} bytes");
        }
        let cancel = AtomicBool::new(false);
        let mut dec = mp4(2, &sets);
        let whole = sample(2, &[idr(1)]);
        for n in 1..whole.len() {
            assert!(dec.push(&whole[..n], 0, &cancel).is_err(), "{n} bytes");
        }
        // Decoding goes on.
        dec.push(&whole, 1, &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(1, 0)]);
    }

    /// An SEI NAL unit of `messages` (payloadType below 255, payload).
    fn sei_nal(messages: &[(u8, &[u8])]) -> Vec<u8> {
        let mut v = Vec::new();
        for &(payload_type, payload) in messages {
            v.push(payload_type);
            v.extend(std::iter::repeat_n(0xFF, payload.len() / 255));
            v.push((payload.len() % 255) as u8);
            v.extend_from_slice(payload);
        }
        v.push(0x80);
        nal_unit(0x06, &v)
    }

    const METADATA: Options = Options {
        deblocking: true,
        metadata: true,
    };

    /// SEI messages as (payloadType, payload).
    type Messages = Vec<(u32, Vec<u8>)>;

    /// (tag, SEI messages) of every picture that is ready.
    fn pull_sei(dec: &mut Api) -> Vec<(u64, Messages)> {
        std::iter::from_fn(|| dec.pull())
            .map(|(tag, p)| {
                let sei = p.sei.into_iter().map(|m| (m.payload_type, m.payload));
                (tag, sei.collect())
            })
            .collect()
    }

    #[test]
    fn sei_messages_go_to_the_picture_after_them() {
        let [sps, pps] = param_sets(false);
        let record = avcc(4, &[sps, pps]);
        let cancel = AtomicBool::new(false);
        // One SEI before the first picture, one after it in the same sample.
        let first = sample(
            4,
            &[
                sei_nal(&[(5, &[1, 0, 0]), (6, &[2])]),
                idr(1),
                sei_nal(&[(137, &[3; 300])]),
            ],
        );
        let second = sample(4, &[p_pic(1, 2, 2, 1, false)]);
        let after_the_last = sample(4, &[sei_nal(&[(5, &[4])])]);
        for options in [METADATA, Options::default()] {
            let mut dec = Api::with_avcc(&record, &options, &Limits::default()).unwrap();
            for (tag, data) in (0..).zip([&first, &second, &after_the_last]) {
                dec.push(data, tag, &cancel).unwrap();
            }
            dec.flush().unwrap();
            let want = if options.metadata {
                [
                    (0, vec![(5, vec![1, 0, 0]), (6, vec![2])]),
                    (1, vec![(137, vec![3; 300])]),
                ]
            } else {
                [(0, Vec::new()), (1, Vec::new())]
            };
            assert_eq!(pull_sei(&mut dec), want);
            // The message after the last picture does not wait for another stream.
            dec.push(&sample(4, &[idr(2)]), 3, &cancel).unwrap();
            dec.flush().unwrap();
            assert_eq!(pull_sei(&mut dec), [(3, Vec::new())]);
        }
    }

    #[test]
    fn a_malformed_sei_is_an_error_with_metadata() {
        let [sps, pps] = param_sets(false);
        let record = avcc(4, &[sps, pps]);
        let cancel = AtomicBool::new(false);
        // No trailing bits.
        let bad = sample(4, &[sei_nal(&[(5, &[1])]), vec![6, 5, 1, 7], idr(1)]);
        let mut dec = Api::with_avcc(&record, &METADATA, &Limits::default()).unwrap();
        assert_eq!(dec.push(&bad, 0, &cancel), Err(Error::MalformedSei));
        // The failed push took the message before it too.
        dec.push(&sample(4, &[idr(2)]), 1, &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_sei(&mut dec), [(1, Vec::new())]);
        let mut dec = mp4(4, &param_sets(false));
        assert_eq!(dec.push(&bad, 0, &cancel), Ok(()));
        // push_nal too: a whole message, then one cut short.
        let mut dec = Api::new(METADATA, Limits::default()).unwrap();
        for n in param_sets(false) {
            dec.push_nal(&n, &cancel).unwrap();
        }
        let cut = nal_unit(0x06, &[5, 1, 0xAA, 5, 0xC8, 0x80]);
        assert_eq!(dec.push_nal(&cut, &cancel), Err(Error::MalformedSei));
        dec.push_nal(&idr(1), &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_sei(&mut dec), [(0, Vec::new())]);
    }

    #[test]
    fn sei_messages_are_charged_until_the_picture_is_taken() {
        let [sps, pps] = param_sets(false);
        let limits = Limits {
            max_alloc: SMALL + (64 << 10),
            ..Limits::default()
        };
        let mut dec = Api::new(METADATA, limits).unwrap();
        let cancel = AtomicBool::new(false);
        for n in [sps, pps, idr(1)] {
            dec.push_nal(&n, &cancel).unwrap();
        }
        let message = sei_nal(&[(5, &[9; 1000])]);
        let mut taken = 0;
        for i in 1..300u32 {
            dec.push_nal(&message, &cancel).unwrap();
            let n = p_pic(i % 16, (2 * i) % 64, 2, 1, false);
            dec.push_nal(&n, &cancel).unwrap();
            while dec.next_picture().is_some() {
                taken += 1;
            }
        }
        assert!(taken > 200);
        // Without a picture to take them, they add up.
        let r = (0..64).try_for_each(|_| dec.push_nal(&message, &cancel));
        assert_eq!(r, Err(Error::AllocLimit));
        // The failure drops the waiting messages, so the decoder goes on without them.
        let [sps, pps] = param_sets(false);
        for n in [sps, pps, idr(2)] {
            dec.push_nal(&n, &cancel).unwrap();
        }
        dec.flush().unwrap();
        let last = std::iter::from_fn(|| dec.next_picture()).last().unwrap();
        assert!(last.sei.is_empty());
    }

    #[test]
    fn a_clock_timestamp_is_unsupported_with_metadata() {
        // pic_struct_present_flag, and HRD delays of 8 + 4 bits.
        let mut w = sps_bits(66, 0, (1, 1), true, None, |_| {});
        w.flag(true); // vui_parameters_present_flag
        (0..5).for_each(|_| w.flag(false));
        w.flag(true); // nal_hrd_parameters_present_flag
        w.ue(0); // cpb_cnt_minus1
        w.u(8, 0);
        w.ue(0);
        w.ue(0);
        w.flag(false);
        for length_minus1 in [23, 7, 3, 0] {
            w.u(5, length_minus1);
        }
        w.flag(false); // vcl_hrd_parameters_present_flag
        w.flag(false); // low_delay_hrd_flag
        w.flag(true); // pic_struct_present_flag
        w.flag(false); // bitstream_restriction_flag
        let [_, pps] = param_sets(false);
        let record = avcc(4, &[nal_unit(0x67, &w.finish()), pps]);
        let cancel = AtomicBool::new(false);
        // pic_struct 3 (two clock_timestamp_flags).
        let timing = |second: bool| {
            let mut w = BitWriter::default();
            w.u(12, 0xFFF);
            w.u(4, 3);
            w.flag(false);
            w.flag(second);
            let data = sei_nal(&[(1, &w.finish())]);
            sample(4, &[data, idr(1)])
        };
        let mut dec = Api::with_avcc(&record, &METADATA, &Limits::default()).unwrap();
        dec.push(&timing(false), 0, &cancel).unwrap();
        assert_eq!(
            dec.push(&timing(true), 1, &cancel),
            Err(Error::Unsupported("pic_timing clock timestamp"))
        );
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(0, 0)]);
        let mut dec = Api::with_avcc(&record, &Options::default(), &Limits::default()).unwrap();
        assert_eq!(dec.push(&timing(true), 0, &cancel), Ok(()));
    }

    #[test]
    fn a_push_refuses_svc_and_mvc_nal_units_and_reads_the_cancel_flag() {
        let sets = param_sets(false);
        let cancel = AtomicBool::new(false);
        let unsupported = Err(Error::Unsupported("SVC, MVC or auxiliary picture"));
        for kind in [14, 15, 19, 20, 21] {
            let mut dec = mp4(4, &sets);
            let data = sample(4, &[idr(1), vec![kind, 0x80]]);
            assert_eq!(dec.push(&data, 0, &cancel), unsupported);
            // push_nal keeps ignoring them.
            assert_eq!(dec.push_nal(&[kind, 0x80], &cancel), Ok(()));
        }
        let data = sample(4, &[idr(1)]);
        let r = mp4(4, &sets).push(&data, 0, &AtomicBool::new(true));
        assert_eq!(r, Err(Error::Cancelled));
    }

    #[test]
    fn a_decoder_of_new_pushes_annex_b_access_units() {
        let [sps, pps] = param_sets(false);
        let unit: Vec<u8> = [sps, pps, idr(1)]
            .iter()
            .flat_map(|n| [&[0, 0, 1][..], n].concat())
            .collect();
        let mut dec = api();
        dec.push(&unit, 5, &AtomicBool::new(false)).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_all(&mut dec), [(5, 0)]);
    }

    #[test]
    fn taken_pictures_release_their_ledger_bytes() {
        let limits = Limits {
            max_alloc: SMALL + (256 << 10),
            ..Limits::default()
        };
        let mut dec = Api::new(Options::default(), limits).unwrap();
        let cancel = AtomicBool::new(false);
        let [sps, pps] = param_sets(false);
        for n in [sps, pps, idr(1)] {
            dec.push_nal(&n, &cancel).unwrap();
        }
        let mut taken = 0;
        for i in 1..3000u32 {
            let n = p_pic(i % 16, (2 * i) % 64, 2, 1, false);
            dec.push_nal(&n, &cancel).unwrap();
            while dec.next_picture().is_some() {
                taken += 1;
            }
        }
        dec.flush().unwrap();
        while dec.next_picture().is_some() {
            taken += 1;
        }
        assert_eq!(taken, 3000);
    }

    #[test]
    fn a_high_profile_stream_with_the_8x8_transform_decodes() {
        let sps = nal_unit(
            0x67,
            &sps_rbsp(100, 0, (1, 1), true, None, |w| {
                w.flag(false); // seq_scaling_matrix_present_flag
            }),
        );
        let pps = nal_unit(
            0x68,
            &pps_rbsp((0, 3), false, 0, false, |w| {
                w.flag(true); // transform_8x8_mode_flag
                w.flag(false); // pic_scaling_matrix_present_flag
                w.se(2); // second_chroma_qp_index_offset
            }),
        );
        // I_NxN with four Intra_8x8 DC blocks and no coefficients.
        let i8x8 = idr_slice(2, |w| {
            w.ue(0); // mb_type I_NxN
            w.flag(true); // transform_size_8x8_flag
            (0..4).for_each(|_| w.flag(true)); // prev_intra8x8_pred_mode_flag
            w.ue(0); // intra_chroma_pred_mode
            w.ue(3); // coded_block_pattern 0 (Intra)
        });
        let mut dec = api();
        let r = push_all(&mut dec, &[sps, pps, idr(1), i8x8]);
        assert_eq!(r, [Ok(()), Ok(()), Ok(()), Ok(())]);
        dec.flush().unwrap();
        let pictures: Vec<_> = std::iter::from_fn(|| dec.next_picture()).collect();
        assert_eq!(pictures.len(), 2);
        for p in pictures.iter().flat_map(|p| &p.planes) {
            assert!(p.data.iter().all(|&s| s == 128));
        }
    }

    #[test]
    fn a_new_picture_is_detected_by_the_7_4_1_2_4_fields() {
        let a = PicId::new(&header(false, 3, 8), 1);
        assert_eq!(a, PicId::new(&header(false, 3, 8), 2));
        assert_ne!(a, PicId::new(&header(false, 4, 8), 1));
        assert_ne!(a, PicId::new(&header(false, 3, 9), 1));
        assert_ne!(a, PicId::new(&header(false, 3, 8), 0));
        assert_ne!(a, PicId::new(&header(true, 3, 8), 1));
        let field = |bottom| {
            let mut h = header(false, 3, 8);
            (h.field_pic, h.bottom_field) = (true, bottom);
            PicId::new(&h, 1)
        };
        assert_ne!(a, field(false));
        assert_ne!(field(false), field(true));
    }

    /// The IDR picture under an SPS with frame_mbs_only_flag 0 and a height of one field
    /// macroblock: the frame of two I_16x16 macroblocks.
    fn idr_frame() -> Vec<u8> {
        idr_frame_marked(false)
    }

    /// [`idr_frame`] with long_term_reference_flag.
    fn idr_frame_marked(long_term: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(7); // slice_type: I
        w.ue(0);
        w.u(4, 0); // frame_num
        w.flag(false); // field_pic_flag
        w.ue(1); // idr_pic_id
        w.u(6, 0);
        w.flag(false); // no_output_of_prior_pics_flag
        w.flag(long_term);
        w.se(0);
        w.ue(1);
        i16_mb(&mut w);
        i16_mb(&mut w);
        nal_unit(0x65, &w.finish())
    }

    /// SPS and PPS of a field coded stream (or with `mbaff` MBAFF) whose fields are
    /// `width_mbs` x 1 macroblocks.
    fn field_sets(width_mbs: u32, mbaff: bool) -> [Vec<u8>; 2] {
        let size = (width_mbs, 1);
        let mut w = sps_coding_bits(77, 0, size, Some(mbaff), true, None, |_| {});
        w.flag(false); // vui_parameters_present_flag
        let [_, pps] = param_sets(false);
        [nal_unit(0x67, &w.finish()), pps]
    }

    /// The header of a field slice from first_mb_in_slice 0 up to the dec_ref_pic_marking().
    fn field_header(
        slice_type: u32,
        bottom: bool,
        idr: bool,
        frame_num: u32,
        lsb: u32,
    ) -> BitWriter {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(slice_type);
        w.ue(0);
        w.u(4, frame_num);
        w.flag(true); // field_pic_flag
        w.flag(bottom);
        if idr {
            w.ue(1); // idr_pic_id
        }
        w.u(6, lsb);
        w
    }

    /// An I field of I_PCM macroblocks, one of each value of `mbs`; an IDR field with `idr`.
    fn field(
        bottom: bool,
        idr: bool,
        frame_num: u32,
        lsb: u32,
        ref_idc: u8,
        mbs: &[u32],
    ) -> Vec<u8> {
        let mut w = field_header(7, bottom, idr, frame_num, lsb);
        if ref_idc != 0 {
            // no_output_of_prior_pics_flag and long_term_reference_flag, or
            // adaptive_ref_pic_marking_mode_flag.
            w.flag(false);
            if idr {
                w.flag(false);
            }
        }
        w.se(0);
        w.ue(1);
        for &value in mbs {
            w.ue(25); // mb_type I_PCM
            w.align();
            (0..384).for_each(|_| w.u(8, value));
        }
        let kind = if idr { 5 } else { 1 };
        nal_unit((ref_idc << 5) | kind, &w.finish())
    }

    /// A P field of one skipped macroblock.
    fn p_field(bottom: bool, frame_num: u32, lsb: u32) -> Vec<u8> {
        let mut w = field_header(5, bottom, false, frame_num, lsb);
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // adaptive_ref_pic_marking_mode_flag
        w.se(0);
        w.ue(1);
        w.ue(1); // mb_skip_run
        nal_unit(0x41, &w.finish())
    }

    /// Two reference pairs, the first of them IDR: values 10 and 20, then 30 and 40.
    fn two_pairs() -> [Vec<u8>; 4] {
        [
            field(false, true, 0, 0, 2, &[10]),
            field(true, false, 0, 1, 2, &[20]),
            field(false, false, 1, 4, 2, &[30]),
            field(true, false, 1, 5, 2, &[40]),
        ]
    }

    /// The first luma sample of every row.
    fn rows(p: &Picture) -> Vec<u8> {
        let luma = &p.planes[0];
        let rows = luma.data.chunks(luma.width as usize);
        rows.map(|r| r[0]).collect()
    }

    /// (tag, POC, [top, bottom] sample) of every picture that is ready, each of them 32 rows.
    fn pull_pairs(dec: &mut Api) -> Vec<(u64, i32, [u8; 2])> {
        std::iter::from_fn(|| dec.pull())
            .map(|(tag, p)| {
                let rows = rows(&p);
                let pair = [rows[0], rows[1]];
                assert_eq!(rows, pair.repeat(16));
                // The chroma rows are woven the same way.
                assert_eq!(p.planes[2].data[..8], [pair[0]; 8]);
                assert_eq!(p.planes[2].data[8..16], [pair[1]; 8]);
                (tag, p.poc, pair)
            })
            .collect()
    }

    #[test]
    fn a_field_pair_is_one_frame_with_the_tag_of_its_first_field() {
        let sets = field_sets(1, false);
        let fields = two_pairs();
        let cancel = AtomicBool::new(false);
        // The fields of each sample, and the tags of the two frames: one field per sample, both
        // fields in one, and samples that hold the halves of two frames.
        for (samples, tags) in [
            (&[0..1, 1..2, 2..3, 3..4][..], [0, 2]),
            (&[0..2, 2..4][..], [0, 1]),
            (&[0..1, 1..3, 3..4][..], [0, 1]),
        ] {
            let mut dec = mp4(4, &sets);
            for (tag, range) in (0..).zip(samples) {
                let data = sample(4, &fields[range.clone()]);
                dec.push(&data, tag, &cancel).unwrap();
            }
            dec.flush().unwrap();
            let want = [(tags[0], 0, [10, 20]), (tags[1], 4, [30, 40])];
            assert_eq!(pull_pairs(&mut dec), want, "{samples:?}");
        }
        // NAL units one by one, and the bottom field first.
        let mut dec = api();
        let mut nals = sets.to_vec();
        nals.extend([
            field(true, true, 0, 0, 2, &[20]),
            field(false, false, 0, 1, 2, &[10]),
        ]);
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        dec.flush().unwrap();
        assert_eq!(pull_pairs(&mut dec), [(0, 0, [10, 20])]);
    }

    #[test]
    fn an_unpaired_field_fills_both_rows() {
        let sets = field_sets(1, false);
        let cancel = AtomicBool::new(false);
        let fields = [
            // Alone: the next field has another frame_num.
            field(false, true, 0, 0, 2, &[10]),
            // Alone: the next field has the same parity.
            field(true, false, 1, 2, 2, &[20]),
            field(true, false, 2, 4, 2, &[30]),
            // Alone: a non-reference field does not pair with a reference one.
            field(false, false, 2, 6, 0, &[40]),
            // A non-reference pair, with the lower order count.
            field(true, false, 3, 9, 0, &[60]),
            field(false, false, 3, 8, 0, &[50]),
            // Alone at the end of the stream, waiting outside the DPB.
            field(false, false, 3, 10, 0, &[70]),
        ];
        let mut dec = mp4(4, &sets);
        for (tag, f) in (0..).zip(&fields) {
            let data = sample(4, std::slice::from_ref(f));
            dec.push(&data, tag, &cancel).unwrap();
        }
        dec.flush().unwrap();
        let want = [
            (0, 0, [10, 10]),
            (1, 2, [20, 20]),
            (2, 4, [30, 30]),
            (3, 6, [40, 40]),
            (4, 8, [50, 60]),
            (6, 10, [70, 70]),
        ];
        assert_eq!(pull_pairs(&mut dec), want);
    }

    #[test]
    fn a_second_field_that_fails_leaves_the_frame_out() {
        let sets = field_sets(2, false);
        let cancel = AtomicBool::new(false);
        let short = Err(Error::InvalidData("picture not covered by its slices"));
        let lost = Err(Error::InvalidData("other field of the frame lost"));
        // The first field is a reference (it stays one) or not; the second does not cover the
        // frame, or its slice header cannot be read.
        for (ref_idc, cut) in [(2, false), (0, false), (2, true), (0, true)] {
            let mut dec = mp4(4, &sets);
            let mut push = |nal: Vec<u8>, tag| dec.push(&sample(4, &[nal]), tag, &cancel);
            push(field(false, true, 0, 0, 2, &[10, 10]), 0).unwrap();
            push(field(true, false, 0, 1, 2, &[20, 20]), 1).unwrap();
            push(field(false, false, 1, 4, ref_idc, &[30, 30]), 2).unwrap();
            if cut {
                assert!(push(vec![0x41], 3).is_err());
            } else {
                // Coverage is checked per field.
                assert_eq!(push(field(true, false, 1, 5, ref_idc, &[40]), 3), short);
            }
            // Sent again, the second field does not become a frame of its own.
            assert_eq!(push(field(true, false, 1, 5, ref_idc, &[40, 40]), 3), lost);
            let next = if ref_idc == 0 { 1 } else { 2 };
            push(field(false, false, next, 8, 2, &[50, 50]), 4).unwrap();
            push(field(true, false, next, 9, 2, &[60, 60]), 5).unwrap();
            dec.flush().unwrap();
            let got: Vec<_> = pull_all(&mut dec);
            assert_eq!(got, [(0, 0), (4, 8)], "nal_ref_idc {ref_idc}, cut {cut}");
        }
    }

    #[test]
    fn a_push_cancelled_before_its_first_slice_can_be_sent_again() {
        let mut dec = mp4(4, &field_sets(1, false));
        let [top, bottom, ..] = two_pairs();
        let cancel = AtomicBool::new(false);
        dec.push(&sample(4, &[top]), 0, &cancel).unwrap();
        let bottom = sample(4, &[bottom]);
        let cancelled = dec.push(&bottom, 1, &AtomicBool::new(true));
        assert_eq!(cancelled, Err(Error::Cancelled));
        dec.push(&bottom, 1, &cancel).unwrap();
        dec.flush().unwrap();
        assert_eq!(pull_pairs(&mut dec), [(0, 0, [10, 20])]);
    }

    #[test]
    fn the_other_field_of_a_lost_first_field_is_refused() {
        let sets = field_sets(2, false);
        let cancel = AtomicBool::new(false);
        let short = Err(Error::InvalidData("picture not covered by its slices"));
        let lost = Err(Error::InvalidData("other field of the frame lost"));
        let gap = Err(Error::InvalidData("frame_num gap"));
        for ref_idc in [2, 0] {
            let mut dec = mp4(4, &sets);
            let mut push = |nal: Vec<u8>, tag| dec.push(&sample(4, &[nal]), tag, &cancel);
            push(field(false, true, 0, 0, 2, &[10, 10]), 0).unwrap();
            push(field(true, false, 0, 1, 2, &[20, 20]), 1).unwrap();
            assert_eq!(push(field(false, false, 1, 4, ref_idc, &[30]), 2), short);
            assert_eq!(push(field(true, false, 1, 5, ref_idc, &[40, 40]), 3), lost);
            // A lost reference frame is a gap for the next one.
            if ref_idc != 0 {
                assert_eq!(push(field(false, false, 2, 8, 2, &[1, 1]), 4), gap);
            }
            // Sent again from its first field, the frame decodes.
            push(field(false, false, 1, 4, ref_idc, &[50, 50]), 5).unwrap();
            push(field(true, false, 1, 5, ref_idc, &[60, 60]), 6).unwrap();
            dec.flush().unwrap();
            let got: Vec<_> = pull_all(&mut dec);
            assert_eq!(got, [(0, 0), (5, 4)], "nal_ref_idc {ref_idc}");
        }
    }

    /// A P frame of two skipped macroblocks in a field coded stream.
    fn p_frame(frame_num: u32, lsb: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(5); // slice_type: P
        w.ue(0);
        w.u(4, frame_num);
        w.flag(false); // field_pic_flag
        w.u(6, lsb);
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // adaptive_ref_pic_marking_mode_flag
        w.se(0);
        w.ue(1);
        w.ue(2); // mb_skip_run
        nal_unit(0x41, &w.finish())
    }

    #[test]
    fn a_p_picture_after_a_lost_reference_field_is_refused() {
        let mut dec = mp4(4, &field_sets(1, false));
        let cancel = AtomicBool::new(false);
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame()).unwrap();
        push(field(false, false, 1, 4, 2, &[10])).unwrap();
        // The second field cannot be read.
        assert!(push(vec![0x41]).is_err());
        let lost = Err(Error::InvalidData("reference field lost"));
        assert_eq!(push(p_frame(2, 8)), lost);
        assert_eq!(push(p_field(false, 2, 8)), lost);
        assert_eq!(push(b_skip_field(false, 2, 8, true)), lost);
    }

    #[test]
    fn a_pair_sent_again_replaces_what_is_left_of_it() {
        let sets = field_sets(1, false);
        let cancel = AtomicBool::new(false);
        let top = || field(false, false, 1, 4, 2, &[50]);
        let mut dec = mp4(4, &sets);
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame()).unwrap();
        push(top()).unwrap();
        assert!(push(vec![0x41]).is_err());
        push(top()).unwrap();
        push(p_field(true, 1, 5)).unwrap();
        dec.flush().unwrap();
        // The P field takes the bottom field of the IDR frame.
        let want = [(0, 0, [128, 128]), (0, 4, [50, 128])];
        assert_eq!(pull_pairs(&mut dec), want);
        // The second field alone, after a picture that is no reference, does not replace it.
        let mut dec = mp4(4, &sets);
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame()).unwrap();
        push(top()).unwrap();
        assert!(push(vec![0x41]).is_err());
        push(field(false, false, 2, 8, 0, &[1])).unwrap();
        let lost = Err(Error::InvalidData("reference field lost"));
        assert_eq!(push(p_field(true, 1, 5)), lost);
        // Sent again, the frame fails at its first field: it is a lost picture.
        let mut dec = mp4(4, &sets);
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame()).unwrap();
        push(top()).unwrap();
        assert!(push(vec![0x41]).is_err());
        assert!(push(field(false, false, 1, 4, 2, &[])).is_err());
        let gap = Err(Error::InvalidData("frame_num gap"));
        assert_eq!(push(p_frame(2, 8)), gap);
    }

    /// The SPS of [`field_sets`]`(1, false)` with max_num_ref_frames 1.
    fn one_ref_field_sps() -> Vec<u8> {
        let mut w = BitWriter::default();
        w.u(8, 77); // profile_idc
        w.u(8, 0);
        w.u(8, 40); // level_idc
        w.ue(3); // seq_parameter_set_id
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(0); // pic_order_cnt_type
        w.ue(2); // log2_max_pic_order_cnt_lsb_minus4
        w.ue(1); // max_num_ref_frames
        w.flag(false); // gaps_in_frame_num_value_allowed_flag
        w.ue(0); // pic_width_in_mbs_minus1
        w.ue(0); // pic_height_in_map_units_minus1
        w.flag(false); // frame_mbs_only_flag
        w.flag(false); // mb_adaptive_frame_field_flag
        w.flag(true); // direct_8x8_inference_flag
        w.flag(false); // frame_cropping_flag
        w.flag(false); // vui_parameters_present_flag
        nal_unit(0x67, &w.finish())
    }

    #[test]
    fn a_p_field_sent_again_needs_the_references_its_first_attempt_took() {
        let cancel = AtomicBool::new(false);
        let lost = Err(Error::InvalidData("reference field lost"));
        // max_num_ref_frames 1: storing the P field slid the IDR frame out.
        let [_, pps] = param_sets(false);
        let mut dec = mp4(4, &[one_ref_field_sps(), pps]);
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame()).unwrap();
        push(p_field(false, 1, 4)).unwrap();
        assert!(push(vec![0x41]).is_err());
        assert_eq!(push(p_field(false, 1, 4)), lost);
        assert_eq!(push(p_frame(2, 8)), lost);
        // A long-term IDR frame and a short-term pair: the P field slid the pair out, and sent
        // again it would be predicted from the long-term frame alone.
        let mut dec = mp4(4, &field_sets(1, false));
        let mut push = |nal: Vec<u8>| dec.push(&sample(4, &[nal]), 0, &cancel);
        push(idr_frame_marked(true)).unwrap();
        push(field(false, false, 1, 4, 2, &[30])).unwrap();
        push(field(true, false, 1, 5, 2, &[40])).unwrap();
        push(p_field(false, 2, 8)).unwrap();
        assert!(push(vec![0x41]).is_err());
        assert_eq!(push(p_field(false, 2, 8)), lost);
    }

    /// A non-reference B frame of two B_Skip macroblocks in a field coded stream.
    fn b_skip_frame(frame_num: u32, lsb: u32, spatial: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(6); // slice_type: B
        w.ue(0);
        w.u(4, frame_num);
        w.flag(false); // field_pic_flag
        w.u(6, lsb);
        w.flag(spatial); // direct_spatial_mv_pred_flag
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // ref_pic_list_modification_flag_l1
        w.se(0);
        w.ue(1);
        w.ue(2); // mb_skip_run
        nal_unit(0x01, &w.finish())
    }

    #[test]
    fn direct_prediction_crosses_frame_and_field_coding() {
        for spatial in [false, true] {
            // A frame whose colPic is a field of an inter pair.
            let mut dec = api();
            let mut nals = field_sets(1, false).to_vec();
            nals.extend([
                idr_frame(),
                p_field(false, 1, 4),
                p_field(true, 1, 5),
                b_skip_frame(2, 2, spatial),
            ]);
            let r = push_all(&mut dec, &nals);
            assert!(r.iter().all(Result::is_ok), "{spatial}: {r:?}");

            // The other way round: a field whose colPic is a frame.
            let mut dec = api();
            let mut nals = field_sets(1, false).to_vec();
            nals.extend([idr_frame(), b_skip_field(false, 1, 4, spatial)]);
            let r = push_all(&mut dec, &nals);
            assert!(r.iter().all(Result::is_ok), "{spatial}: {r:?}");
        }
    }

    #[test]
    fn a_p_field_predicts_from_the_fields_of_its_list() {
        let mut dec = mp4(4, &field_sets(1, false));
        let cancel = AtomicBool::new(false);
        let fields = [
            field(false, true, 0, 0, 2, &[10]),
            // The only reference is the first field of the frame.
            p_field(true, 0, 1),
            field(false, false, 1, 4, 2, &[30]),
            field(true, false, 1, 5, 2, &[40]),
            // The field of the same parity comes first.
            p_field(false, 2, 8),
            p_field(true, 2, 9),
        ];
        for (tag, f) in (0..).zip(&fields) {
            let data = sample(4, std::slice::from_ref(f));
            dec.push(&data, tag, &cancel).unwrap();
        }
        dec.flush().unwrap();
        let want = [(0, 0, [10, 10]), (2, 4, [30, 40]), (4, 8, [30, 40])];
        assert_eq!(pull_pairs(&mut dec), want);
    }

    /// A P field of frame_num 1 with explicit weights and one P_L0_16x16 macroblock of
    /// ref_idx_l0 1 (of 2), without a vector difference or residual. The weights of index 1
    /// over 32: luma 16 + 5, Cb 8 - 2, Cr 24 + 3.
    fn weighted_p_field(bottom: bool, lsb: u32) -> Vec<u8> {
        let mut w = field_header(5, bottom, false, 1, lsb);
        w.flag(true); // num_ref_idx_active_override_flag
        w.ue(1);
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.ue(5); // luma_log2_weight_denom
        w.ue(5); // chroma_log2_weight_denom
        w.flag(true); // index 0: luma 64, default chroma
        w.se(64);
        w.se(0);
        w.flag(false);
        w.flag(true); // index 1
        w.se(16);
        w.se(5);
        w.flag(true);
        w.se(8);
        w.se(-2);
        w.se(24);
        w.se(3);
        w.flag(false); // adaptive_ref_pic_marking_mode_flag
        w.se(0);
        w.ue(1);
        w.ue(0); // mb_skip_run
        w.ue(0); // mb_type P_L0_16x16
        w.flag(false); // ref_idx_l0 1
        w.se(0);
        w.se(0);
        w.ue(0); // coded_block_pattern 0 (Inter)
        nal_unit(0x41, &w.finish())
    }

    #[test]
    fn explicit_weights_in_fields_go_by_the_index_in_the_field_list() {
        let [sps, _] = field_sets(1, false);
        let [_, pps] = param_sets(true);
        let mut dec = mp4(4, &[sps, pps]);
        let cancel = AtomicBool::new(false);
        for nal in [
            field(false, true, 0, 0, 2, &[100]),
            field(true, false, 0, 1, 2, &[200]),
            // Index 1 is the bottom field of the IDR frame: ((200 * 16 + 16) >> 5) + 5.
            weighted_p_field(false, 4),
            // Index 1 is the first field of this frame: ((105 * 16 + 16) >> 5) + 5, and from
            // its chroma 48 and 153.
            weighted_p_field(true, 5),
        ] {
            dec.push(&sample(4, &[nal]), 0, &cancel).unwrap();
        }
        dec.flush().unwrap();
        // [top, bottom] of Y, Cb and Cr.
        let want = [
            [[100, 200], [100, 200], [100, 200]],
            [[105, 58], [48, 10], [153, 118]],
        ];
        for planes in want {
            let (_, p) = dec.pull().unwrap();
            for (plane, pair) in p.planes.iter().zip(planes) {
                for (y, row) in plane.data.chunks(plane.width as usize).enumerate() {
                    assert!(row.iter().all(|&s| s == pair[y % 2]), "row {y}: {row:?}");
                }
            }
        }
        assert!(dec.pull().is_none());
    }

    #[test]
    fn a_size_change_to_frames_frees_the_field_scratch() {
        // The bytes booked after an IDR frame of 3x1 macroblocks has been taken.
        let frames = |dec: &mut Api| {
            let mut nals = param_sets_for(66, (3, 1), false).to_vec();
            nals.push(idr_mbs(2, 3));
            assert!(push_all(dec, &nals).iter().all(|r| r.is_ok()));
            dec.flush().unwrap();
            drain(dec);
            dec.inner.ledger.used()
        };
        let want = frames(&mut api());
        let mut dec = api();
        let [top, bottom, ..] = two_pairs();
        let mut nals = field_sets(1, false).to_vec();
        nals.extend([top, bottom]);
        assert!(push_all(&mut dec, &nals).iter().all(|r| r.is_ok()));
        assert_eq!(frames(&mut dec), want);
    }

    #[test]
    fn a_field_pair_counts_as_one_picture() {
        let limits = Limits {
            max_pictures: 1,
            ..Limits::default()
        };
        let mut dec = Api::new(Options::default(), limits).unwrap();
        let [first, second, third, _] = two_pairs();
        let mut nals = field_sets(1, false).to_vec();
        nals.extend([first, second, third]);
        let r = push_all(&mut dec, &nals);
        assert_eq!(r[..4], [Ok(()), Ok(()), Ok(()), Ok(())]);
        assert_eq!(r[4], Err(Error::PictureLimit));
    }

    #[test]
    fn the_sei_messages_of_both_fields_go_with_the_frame() {
        let record = avcc(4, &field_sets(1, false));
        let cancel = AtomicBool::new(false);
        let mut dec = Api::with_avcc(&record, &METADATA, &Limits::default()).unwrap();
        let [first, second, ..] = two_pairs();
        for (tag, nal, value) in [(0, first, 1), (1, second, 2)] {
            let data = sample(4, &[sei_nal(&[(5, &[value])]), nal]);
            dec.push(&data, tag, &cancel).unwrap();
        }
        dec.flush().unwrap();
        let want = [(0, vec![(5, vec![1]), (5, vec![2])])];
        assert_eq!(pull_sei(&mut dec), want);
    }

    #[test]
    fn the_p_field_fuzz_seed_decodes() {
        // Two field pairs: an I field and three P fields with fractional vectors, references of
        // both parities. The tiers target has the same file.
        let seed = include_bytes!("../tests/fuzz/corpus/annexb/p-fields.264");
        let cancel = AtomicBool::new(false);
        let pictures = crate::decode(seed, &Options::default(), &Limits::default(), &cancel);
        assert_eq!(pictures.map(|p| p.len()), Ok(2));
    }

    #[test]
    fn the_mbaff_fuzz_seed_decodes() {
        // An I frame of PCM and intra pairs, a weighted P frame, and B frames with spatial and
        // temporal direct, with field and frame pairs and skipped top and bottom macroblocks.
        // The tiers target has the same file.
        let seed = include_bytes!("../tests/fuzz/corpus/annexb/mbaff.264");
        let cancel = AtomicBool::new(false);
        let pictures = crate::decode(seed, &Options::default(), &Limits::default(), &cancel);
        assert_eq!(pictures.map(|p| p.len()), Ok(4));
    }

    /// A non-reference B field of one B_Skip macroblock.
    fn b_skip_field(bottom: bool, frame_num: u32, lsb: u32, spatial: bool) -> Vec<u8> {
        let mut w = field_header(6, bottom, false, frame_num, lsb);
        w.flag(spatial); // direct_spatial_mv_pred_flag
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // ref_pic_list_modification_flag_l1
        w.se(0);
        w.ue(1);
        w.ue(1); // mb_skip_run
        nal_unit(0x01, &w.finish())
    }

    #[test]
    fn b_fields_predict_from_the_fields_of_both_lists() {
        for spatial in [false, true] {
            let mut dec = mp4(4, &field_sets(1, false));
            let cancel = AtomicBool::new(false);
            let fields = [
                field(false, true, 0, 0, 2, &[10]),
                field(true, false, 0, 1, 2, &[20]),
                field(false, false, 1, 8, 2, &[30]),
                field(true, false, 1, 9, 2, &[40]),
                // Both lists start with the field of the same parity: 10 and 30, 20 and 40.
                b_skip_field(false, 2, 4, spatial),
                b_skip_field(true, 2, 5, spatial),
            ];
            for (tag, f) in (0..).zip(&fields) {
                let data = sample(4, std::slice::from_ref(f));
                dec.push(&data, tag, &cancel).unwrap();
            }
            dec.flush().unwrap();
            let want = [(0, 0, [10, 20]), (4, 4, [20, 30]), (2, 8, [30, 40])];
            assert_eq!(pull_pairs(&mut dec), want, "{spatial}");
        }
    }

    /// The header of an MBAFF frame slice from first_mb_in_slice 0 up to the
    /// dec_ref_pic_marking().
    fn mbaff_header(slice_type: u32, idr: bool, frame_num: u32, lsb: u32) -> BitWriter {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(slice_type);
        w.ue(0);
        w.u(4, frame_num);
        w.flag(false); // field_pic_flag
        if idr {
            w.ue(1); // idr_pic_id
        }
        w.u(6, lsb);
        w
    }

    /// An IDR MBAFF frame of two pairs of I_PCM macroblocks: a field pair of 10 (the top field)
    /// and 20, then a frame pair of 30 (the upper macroblock) and 40.
    fn idr_mbaff(deblocking_idc: u32) -> Vec<u8> {
        let mut w = mbaff_header(7, true, 0, 0);
        w.flag(false); // no_output_of_prior_pics_flag
        w.flag(false); // long_term_reference_flag
        w.se(0);
        w.ue(deblocking_idc);
        if deblocking_idc != 1 {
            w.se(0);
            w.se(0);
        }
        for (field, values) in [(true, [10, 20]), (false, [30, 40])] {
            w.flag(field); // mb_field_decoding_flag
            for value in values {
                w.ue(25); // mb_type I_PCM
                w.align();
                (0..384).for_each(|_| w.u(8, value));
            }
        }
        nal_unit(0x65, &w.finish())
    }

    /// Column `x` of plane `c` of `p`.
    fn column(p: &Picture, c: usize, x: usize) -> Vec<u8> {
        let plane = &p.planes[c];
        plane
            .data
            .chunks(plane.width as usize)
            .map(|row| row[x])
            .collect()
    }

    #[test]
    fn mbaff_field_macroblocks_are_every_other_row_of_their_pair() {
        // A P frame: the top macroblock of pair 0 is skipped, and takes the field flag that
        // comes before the bottom one. That one predicts from the field of the opposite parity
        // (refIdxL0 1). The second pair is skipped.
        let mut w = mbaff_header(5, false, 1, 4);
        w.flag(false); // num_ref_idx_active_override_flag
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.flag(false); // adaptive_ref_pic_marking_mode_flag
        w.se(0);
        w.ue(1);
        w.ue(1); // mb_skip_run
        w.flag(true); // mb_field_decoding_flag
        w.ue(0); // P_L0_16x16
        w.ue(1); // ref_idx_l0, te(v) with the range 0..=5
        w.se(0);
        w.se(0);
        w.ue(0); // coded_block_pattern 0
        w.ue(2); // mb_skip_run
        let p = nal_unit(0x41, &w.finish());
        let mut nals = field_sets(2, true).to_vec();
        nals.extend([idr_mbaff(1), p]);
        let mut dec = api();
        let r = push_all(&mut dec, &nals);
        assert_eq!(r, [Ok(()), Ok(()), Ok(()), Ok(())]);
        dec.flush().unwrap();
        let pictures: Vec<_> = std::iter::from_fn(|| dec.next_picture()).collect();
        assert_eq!(pictures.len(), 2);
        for (c, n) in [(0, 16), (1, 8), (2, 8)] {
            let frame_pair = [vec![30; n], vec![40; n]].concat();
            assert_eq!(column(&pictures[0], c, 0), [10, 20].repeat(n), "{c}");
            assert_eq!(column(&pictures[0], c, n), frame_pair, "{c}");
            // Both fields of pair 0 show the top field of the IDR frame.
            assert_eq!(column(&pictures[1], c, 0), vec![10; 2 * n], "{c}");
            assert_eq!(column(&pictures[1], c, n), frame_pair, "{c}");
        }
    }

    #[test]
    fn an_mbaff_slice_that_ends_inside_a_pair_is_an_error() {
        // The top macroblock of pair 0 and no bottom one: coded, in a field pair of an I slice,
        // and skipped in a P slice.
        let mut i = mbaff_header(7, true, 0, 0);
        i.flag(false); // no_output_of_prior_pics_flag
        i.flag(false); // long_term_reference_flag
        i.se(0);
        i.ue(1);
        i.flag(true); // mb_field_decoding_flag
        i.ue(25); // mb_type I_PCM
        i.align();
        (0..384).for_each(|_| i.u(8, 5));
        let mut p = mbaff_header(5, false, 1, 4);
        p.flag(false); // num_ref_idx_active_override_flag
        p.flag(false); // ref_pic_list_modification_flag_l0
        p.flag(false); // adaptive_ref_pic_marking_mode_flag
        p.se(0);
        p.ue(1);
        p.ue(1); // mb_skip_run
        for slice in [nal_unit(0x65, &i.finish()), nal_unit(0x41, &p.finish())] {
            let [sps, pps] = field_sets(2, true);
            let mut dec = api();
            let r = push_all(&mut dec, &[sps, pps, idr_mbaff(1), slice]);
            let odd = Err(Error::InvalidData("slice ends inside a macroblock pair"));
            assert_eq!(r, [Ok(()), Ok(()), Ok(()), odd]);
            dec.flush().unwrap();
            assert_eq!(drain(&mut dec).len(), 1);
        }
    }
}
