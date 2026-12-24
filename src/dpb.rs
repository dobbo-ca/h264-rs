//! The decoded picture buffer of an output-order conforming decoder (C.4) and decoded reference
//! picture marking (8.2.5) for frames: the gaps in frame_num process (8.2.5.2, C.4.2), the
//! sliding window (8.2.5.3), memory_management_control_operation 1 to 6 (8.2.5.4), removal
//! before storage (C.4.4: IDR, no_output_of_prior_pics_flag, mmco5), storage (C.4.5.1,
//! C.4.5.2) and "bumping" (C.4.5.3).
//!
//! Frame storage: a pool of at most `dpb_frames + 1` (so at most 17) [`Frame`]s, each charged
//! to the ledger by [`Frame::new`]. A DPB [`Entry`] names its frame by pool slot, and that slot
//! number is the reference picture identity [`RefPic::id`](crate::frame::RefPic::id). The
//! picture being decoded borrows a free frame from the pool ([`Dpb::take_frame`]; C.4.3: it is
//! not in the DPB yet) and gives it back with [`Dpb::finish_picture`]. A slot index instead of
//! an `Arc<Frame>`: the identity the bS needs comes for free, buffers are reused instead of
//! reallocated per picture, the pool size is a hard bound, and the borrow of the reference
//! frames (shared) and the current frame (exclusive, taken out of the pool) never overlap.

use crate::error::{Error, Result};
use crate::frame::{Frame, MbKind};
use crate::ledger::{Held, Ledger};
use crate::slice::{Mmco, RefMarking};
use crate::{Info, Picture};
use std::collections::VecDeque;
use std::sync::Arc;

/// The most frames the pool holds: the largest DPB (16) and the picture being decoded.
const MAX_SLOTS: u8 = 17;

/// Pictures in output order, each with its ledger charge (released when the caller drops it)
/// and its [`Frame::tag`].
pub(crate) type OutQueue = VecDeque<(Picture, Held, u64)>;

/// The reference marking of a frame (8.2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Marking {
    /// "unused for reference".
    Unused,
    /// "used for short-term reference".
    Short,
    /// "used for long-term reference" with its LongTermFrameIdx.
    Long(u32),
}

/// One non-empty frame buffer of C.4: a decoded frame or a "non-existing" frame (8.2.5.2).
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    /// Pool slot of the samples, the [`RefPic::id`](crate::frame::RefPic::id); None for a
    /// "non-existing" frame, which has no samples and is never output.
    pub slot: Option<u8>,
    /// FrameNum: frame_num of the frame (0 for the frame of an mmco5 picture, 8.2.1).
    pub frame_num: u32,
    pub marking: Marking,
    /// PicOrderCnt (after the mmco5 reset for an mmco5 picture: 0).
    pub poc: i32,
    /// "needed for output".
    pub output: bool,
    /// The output facts of the SPS the frame was decoded with, for cropping at output.
    pub info: Info,
    pub crop: [u32; 4],
}

/// A picture that has just been decoded and deblocked, with what marking and storage need.
pub(crate) struct Decoded {
    /// The slot and frame from [`Dpb::take_frame`].
    pub slot: u8,
    pub frame: Frame,
    /// PicOrderCnt from `PocState::next` (0 for an mmco5 picture).
    pub poc: i32,
    /// nal_ref_idc != 0.
    pub reference: bool,
    pub idr: bool,
    pub frame_num: u32,
    /// dec_ref_pic_marking() of the picture (None when nal_ref_idc is 0).
    pub marking: Option<RefMarking>,
    /// `Sps::info()` and `Sps::crop` of the active SPS.
    pub info: Info,
    pub crop: [u32; 4],
    /// Sps::max_num_ref_frames (sliding window) and `Sps::dpb_frames()` of the active SPS.
    pub max_num_ref_frames: u32,
    pub dpb_frames: usize,
    /// log2_max_frame_num of the active SPS (FrameNumWrap of the sliding window, MMCO picNumX).
    pub log2_max_frame_num: u32,
}

/// The decoded picture buffer, its frame pool and the marking state.
pub(crate) struct Dpb {
    ledger: Arc<Ledger>,
    /// Non-empty frame buffers in storage order, at most `size`.
    entries: Vec<Entry>,
    /// Frames by slot; None for a slot never allocated, freed after a size change, or lent out.
    pool: Vec<Option<Frame>>,
    /// DPB size in frames (from the SPS of the last IDR picture), 1..=16.
    size: usize,
    /// MaxLongTermFrameIdx; None is "no long-term frame indices".
    max_long_term_frame_idx: Option<u32>,
    /// PrevRefFrameNum (7.4.3).
    prev_ref_frame_num: u32,
    /// PicWidthInMbs, FrameHeightInMbs and `dpb_frames` of the last IDR picture (C.4.4 item 2).
    last_idr: Option<(usize, usize, usize)>,
}

/// MaxFrameNum (or MaxPicNum) of a frame_num of `log2` bits.
fn max_frame_num(log2: u32) -> i64 {
    1i64 << log2.min(16)
}

/// FrameNumWrap (8.2.4.1) of the short-term frame with `frame_num` while decoding `cur`.
fn frame_num_wrap(frame_num: u32, cur: u32, max: i64) -> i64 {
    let n = i64::from(frame_num);
    if frame_num > cur { n - max } else { n }
}

impl Dpb {
    /// An empty DPB. Allocates nothing: frames are charged to `ledger` as they are created.
    pub(crate) fn new(ledger: Arc<Ledger>) -> Self {
        Self {
            ledger,
            entries: Vec::new(),
            pool: Vec::new(),
            size: 16,
            max_long_term_frame_idx: None,
            prev_ref_frame_num: 0,
            last_idr: None,
        }
    }

    /// The non-empty frame buffers, in storage order.
    pub(crate) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The frame in pool slot `slot` when it holds a picture of the DPB.
    pub(crate) fn frame(&self, slot: u8) -> Option<&Frame> {
        if !self.entries.iter().any(|e| e.slot == Some(slot)) {
            return None;
        }
        self.pool.get(usize::from(slot))?.as_ref()
    }

    /// MaxLongTermFrameIdx (None: "no long-term frame indices"), for 8.2.4.3.2.
    #[allow(dead_code, reason = "part of the contract; read by tests only")]
    pub(crate) fn max_long_term_frame_idx(&self) -> Option<u32> {
        self.max_long_term_frame_idx
    }

    /// 8.2.5.2 with C.4.2, called by decoder.rs before the POC of every non-IDR picture with its
    /// frame_num: when frame_num is neither PrevRefFrameNum nor (PrevRefFrameNum + 1) %
    /// MaxFrameNum, a "non-existing" frame is inferred for each UnusedShortTermFrameNum
    /// (7-26), each marked by the sliding window and stored (bumping into `out` when the DPB
    /// is full). Done the same whether or not gaps_in_frame_num_value_allowed_flag is set.
    /// Updates PrevRefFrameNum.
    pub(crate) fn frame_num_gap(
        &mut self,
        frame_num: u32,
        log2_max_frame_num: u32,
        max_num_ref_frames: u32,
        out: &mut OutQueue,
    ) -> Result<()> {
        let max = max_frame_num(log2_max_frame_num);
        let prev = i64::from(self.prev_ref_frame_num);
        let cur = i64::from(frame_num);
        if cur >= max {
            return Err(Error::InvalidData("frame_num"));
        }
        if cur == prev || cur == (prev + 1) % max {
            return Ok(());
        }
        // The frames are never output, so their Info is a placeholder.
        let info = Info {
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            profile_idc: 0,
            level_idc: 0,
            chroma_format_idc: 1,
            bit_depth: 8,
            vui: None,
        };
        let mut unused = (prev + 1) % max;
        // The window holds at most 16 frames, so only the end of a long gap can stay in the DPB.
        if (cur - unused).rem_euclid(max) > 32 {
            unused = (cur - 32).rem_euclid(max);
        }
        while unused != cur {
            let n = u32::try_from(unused).map_err(|_| Error::InvalidData("frame_num"))?;
            self.sliding_window(n, max, max_num_ref_frames)?;
            self.entries
                .retain(|e| e.output || e.marking != Marking::Unused);
            self.make_room(out)?;
            self.entries.push(Entry {
                slot: None,
                frame_num: n,
                marking: Marking::Short,
                poc: 0,
                output: false,
                info: info.clone(),
                crop: [0; 4],
            });
            self.prev_ref_frame_num = n;
            unused = (unused + 1) % max;
        }
        Ok(())
    }

    /// C.4.3: a frame of `width_mbs` x `height_mbs` macroblocks for the picture about to be
    /// decoded, with every macroblock NotDecoded, and its slot. The other `MbInfo` fields and
    /// the samples of a reused frame are left from an earlier picture: [`Frame::zero_undecoded`]
    /// clears the samples no slice wrote before the picture is used.
    /// Reuses a free pool frame of that size, else allocates one ([`Frame::new`], charged).
    /// Errors: the limit errors of [`Frame::new`], and [`Error::InvalidData`] when no slot is
    /// free (cannot happen with `dpb_frames + 1` slots). A picture dropped after an error
    /// simply drops its frame: the slot is free again.
    pub(crate) fn take_frame(&mut self, width_mbs: u32, height_mbs: u32) -> Result<(u8, Frame)> {
        let slot = (0..MAX_SLOTS)
            .find(|&s| !self.entries.iter().any(|e| e.slot == Some(s)))
            .ok_or(Error::InvalidData("no free frame slot"))?;
        let cached = self.pool.get_mut(usize::from(slot)).and_then(Option::take);
        let (w, h) = (width_mbs as usize, height_mbs as usize);
        let frame = match cached {
            Some(mut f) if f.width_mbs == w && f.height_mbs == h => {
                for m in &mut f.mbs {
                    m.kind = MbKind::NotDecoded;
                }
                f
            }
            other => {
                drop(other);
                Frame::new(width_mbs, height_mbs, &self.ledger)?
            }
        };
        Ok((slot, frame))
    }

    /// C.4.4 then C.4.5 for the picture just decoded, in this order:
    /// 1. IDR: every frame "unused for reference"; with no_output_of_prior_pics_flag (or
    ///    inferred by C.4.4 item 2: a different size or dpb_frames than before) all frame
    ///    buffers are emptied without output, else all are output by bumping; the DPB size
    ///    becomes `pic.dpb_frames`; MaxLongTermFrameIdx is "no long-term frame indices", or 0
    ///    with long_term_reference_flag (the IDR picture then becomes Long(0)).
    /// 2. Non-IDR reference: 8.2.5.3 sliding window, or 8.2.5.4 MMCO 1 to 6 in order (mmco5:
    ///    all unused, then after the MMCOs bump everything out; the stored entry has
    ///    frame_num 0 and POC 0); mmco6 marks the current picture long-term. Then the frame
    ///    buffers neither needed for output nor used for reference are emptied.
    /// 3. Storage: a reference picture bumps until a buffer is free and is stored "needed for
    ///    output"; a non-reference picture follows C.4.5.2 (output at once when the DPB is full
    ///    and its POC is below every waiting picture's, else bump and store).
    ///
    /// Output pictures are cropped copies ([`Frame::output`]) appended to `out`. Errors:
    /// [`Error::InvalidData`] for an MMCO that names no picture or a full DPB that bumping
    /// cannot empty; the ledger errors of the output copies.
    pub(crate) fn finish_picture(&mut self, pic: Decoded, out: &mut OutQueue) -> Result<()> {
        let Decoded {
            slot,
            mut frame,
            mut poc,
            reference,
            idr,
            mut frame_num,
            marking,
            info,
            crop,
            max_num_ref_frames,
            dpb_frames,
            log2_max_frame_num,
        } = pic;
        let max = max_frame_num(log2_max_frame_num);
        let mut cur = if reference {
            Marking::Short
        } else {
            Marking::Unused
        };
        let mut mmco5 = false;
        if idr {
            let (no_output, long_term) = match marking {
                Some(RefMarking::Idr {
                    no_output_of_prior_pics,
                    long_term_reference,
                }) => (no_output_of_prior_pics, long_term_reference),
                _ => (false, false),
            };
            let dims = (frame.width_mbs, frame.height_mbs, dpb_frames);
            let changed = self.last_idr.is_some_and(|last| last != dims);
            self.last_idr = Some(dims);
            for e in &mut self.entries {
                e.marking = Marking::Unused;
            }
            if !(no_output || changed) {
                while self.bump(out)? {}
            }
            self.entries.clear();
            if changed {
                self.pool.clear();
            }
            self.size = dpb_frames.clamp(1, 16);
            if long_term {
                self.max_long_term_frame_idx = Some(0);
                cur = Marking::Long(0);
            } else {
                self.max_long_term_frame_idx = None;
            }
        } else if reference {
            match &marking {
                Some(RefMarking::Adaptive(ops)) => {
                    let (cleared, long) = self.adaptive(ops, frame_num, max)?;
                    mmco5 = cleared;
                    if let Some(idx) = long {
                        cur = Marking::Long(idx);
                    }
                }
                _ => self.sliding_window(frame_num, max, max_num_ref_frames)?,
            }
        }
        if mmco5 {
            // 8.2.1: the picture is inferred to have had frame_num 0 and POC 0.
            frame_num = 0;
            poc = 0;
        }
        if reference {
            self.prev_ref_frame_num = frame_num;
        }
        self.entries
            .retain(|e| e.output || e.marking != Marking::Unused);
        if mmco5 {
            while self.bump(out)? {}
        }

        if reference {
            self.make_room(out)?;
        } else {
            // C.4.5.2.
            while self.entries.len() >= self.size {
                if self.entries.iter().all(|e| !e.output || poc < e.poc) {
                    out.push_back(frame.output(&info, crop, poc, &self.ledger)?);
                    self.put_frame(slot, frame);
                    return Ok(());
                }
                self.bump(out)?;
            }
        }
        self.put_frame(slot, frame);
        self.entries.push(Entry {
            slot: Some(slot),
            frame_num,
            marking: cur,
            poc,
            output: true,
            info,
            crop,
        });
        Ok(())
    }

    /// End of stream (C.4.5.3 repeated): outputs every frame "needed for output" in POC order
    /// into `out`; frames still used for reference stay.
    pub(crate) fn flush(&mut self, out: &mut OutQueue) -> Result<()> {
        while self.bump(out)? {}
        Ok(())
    }

    /// Gives a frame back to its pool slot.
    fn put_frame(&mut self, slot: u8, frame: Frame) {
        let i = usize::from(slot);
        if self.pool.len() <= i {
            self.pool.resize_with(i + 1, || None);
        }
        if let Some(s) = self.pool.get_mut(i) {
            *s = Some(frame);
        }
    }

    /// Bumps until a frame buffer is empty (C.4.5.1 step 1, C.4.2).
    fn make_room(&mut self, out: &mut OutQueue) -> Result<()> {
        while self.entries.len() >= self.size {
            if !self.bump(out)? {
                return Err(Error::InvalidData("DPB full"));
            }
        }
        Ok(())
    }

    /// C.4.5.3: outputs the picture with the smallest POC (the earliest stored on a tie) among
    /// those needed for output, and empties its buffer when it is unused for reference.
    /// Returns false when no picture is waiting.
    fn bump(&mut self, out: &mut OutQueue) -> Result<bool> {
        let Some((i, e)) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.output)
            .min_by_key(|(_, e)| e.poc)
        else {
            return Ok(false);
        };
        let frame = e
            .slot
            .and_then(|s| self.pool.get_mut(usize::from(s)).and_then(Option::as_mut))
            .ok_or(Error::InvalidData("DPB frame"))?;
        out.push_back(frame.output(&e.info, e.crop, e.poc, &self.ledger)?);
        let unused = e.marking == Marking::Unused;
        if unused {
            self.entries.remove(i);
        } else if let Some(e) = self.entries.get_mut(i) {
            e.output = false;
        }
        Ok(true)
    }

    /// 8.2.5.3: when the reference frames fill Max(max_num_ref_frames, 1), the short-term frame
    /// with the smallest FrameNumWrap becomes unused (`cur` is the current frame_num).
    fn sliding_window(&mut self, cur: u32, max: i64, max_num_ref_frames: u32) -> Result<()> {
        let refs = self
            .entries
            .iter()
            .filter(|e| e.marking != Marking::Unused)
            .count();
        if refs < max_num_ref_frames.max(1) as usize {
            return Ok(());
        }
        let victim = self
            .entries
            .iter_mut()
            .filter(|e| e.marking == Marking::Short)
            .min_by_key(|e| frame_num_wrap(e.frame_num, cur, max));
        match victim {
            Some(e) => {
                e.marking = Marking::Unused;
                Ok(())
            }
            None => Err(Error::InvalidData("sliding window")),
        }
    }

    /// Index of the short-term entry with PicNum `cur - (diff_minus1 + 1)` (8-39).
    fn short_index(&self, cur: u32, diff_minus1: u32, max: i64) -> Result<usize> {
        let pic_num_x = i64::from(cur) - (i64::from(diff_minus1) + 1);
        self.entries
            .iter()
            .position(|e| {
                e.marking == Marking::Short && frame_num_wrap(e.frame_num, cur, max) == pic_num_x
            })
            .ok_or(Error::InvalidData("memory_management_control_operation"))
    }

    /// Marks the frame holding LongTermFrameIdx `idx`, if any, unused for reference.
    fn free_long_idx(&mut self, idx: u32) {
        for e in &mut self.entries {
            if e.marking == Marking::Long(idx) {
                e.marking = Marking::Unused;
            }
        }
    }

    /// 8.2.5.4 with `cur` the frame_num of the current picture. Returns whether an mmco5 was
    /// seen and the LongTermFrameIdx given to the current picture by an mmco6.
    fn adaptive(&mut self, ops: &[Mmco], cur: u32, max: i64) -> Result<(bool, Option<u32>)> {
        let mut mmco5 = false;
        let mut cur_long = None;
        for op in ops {
            match *op {
                Mmco::ShortUnused { diff_minus1 } => {
                    let i = self.short_index(cur, diff_minus1, max)?;
                    if let Some(e) = self.entries.get_mut(i) {
                        e.marking = Marking::Unused;
                    }
                }
                Mmco::LongUnused { long_term_pic_num } => {
                    let e = self
                        .entries
                        .iter_mut()
                        .find(|e| e.marking == Marking::Long(long_term_pic_num))
                        .ok_or(Error::InvalidData("memory_management_control_operation"))?;
                    e.marking = Marking::Unused;
                }
                Mmco::ShortToLong {
                    diff_minus1,
                    long_term_frame_idx,
                } => {
                    let i = self.short_index(cur, diff_minus1, max)?;
                    if self.entries.get(i).is_none_or(|e| e.slot.is_none()) {
                        return Err(Error::InvalidData("long-term index of a missing frame"));
                    }
                    self.free_long_idx(long_term_frame_idx);
                    if let Some(e) = self.entries.get_mut(i) {
                        e.marking = Marking::Long(long_term_frame_idx);
                    }
                }
                Mmco::MaxLongIdx { plus1 } => {
                    let max_idx = plus1.checked_sub(1);
                    self.max_long_term_frame_idx = max_idx;
                    for e in &mut self.entries {
                        if matches!(e.marking, Marking::Long(i) if max_idx.is_none_or(|m| i > m)) {
                            e.marking = Marking::Unused;
                        }
                    }
                }
                Mmco::ClearAll => {
                    for e in &mut self.entries {
                        e.marking = Marking::Unused;
                    }
                    self.max_long_term_frame_idx = None;
                    mmco5 = true;
                }
                Mmco::CurToLong {
                    long_term_frame_idx,
                } => {
                    self.free_long_idx(long_term_frame_idx);
                    cur_long = Some(long_term_frame_idx);
                }
            }
        }
        Ok((mmco5, cur_long))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ledger::SMALL;

    pub(crate) fn info() -> Info {
        Info {
            width: 16,
            height: 16,
            coded_width: 16,
            coded_height: 16,
            profile_idc: 66,
            level_idc: 40,
            chroma_format_idc: 1,
            bit_depth: 8,
            vui: None,
        }
    }

    pub(crate) fn new_dpb() -> Dpb {
        let l = Arc::new(Ledger::default());
        l.reset(SMALL + (1 << 20)).unwrap();
        Dpb::new(l)
    }

    pub(crate) fn idr(no_output: bool) -> Option<RefMarking> {
        Some(RefMarking::Idr {
            no_output_of_prior_pics: no_output,
            long_term_reference: false,
        })
    }

    /// Decodes a 1x1 macroblock picture with log2_max_frame_num 4 and finishes it. `marking`
    /// None is a non-reference picture; `cfg` is (dpb_frames, max_num_ref_frames). The first
    /// luma sample is `frame_num`, to tell pictures apart in the output.
    pub(crate) fn put(
        d: &mut Dpb,
        out: &mut OutQueue,
        poc: i32,
        frame_num: u32,
        marking: Option<RefMarking>,
        cfg: (usize, u32),
    ) -> Result<()> {
        let (slot, mut frame) = d.take_frame(1, 1)?;
        frame.planes[0][0] = frame_num as u8;
        let pic = Decoded {
            slot,
            frame,
            poc,
            reference: marking.is_some(),
            idr: matches!(marking, Some(RefMarking::Idr { .. })),
            frame_num,
            marking,
            info: info(),
            crop: [0; 4],
            max_num_ref_frames: cfg.1,
            dpb_frames: cfg.0,
            log2_max_frame_num: 4,
        };
        d.finish_picture(pic, out)
    }

    fn pocs(out: &OutQueue) -> Vec<i32> {
        out.iter().map(|(p, ..)| p.poc).collect()
    }

    fn markers(out: &OutQueue) -> Vec<u8> {
        out.iter().map(|(p, ..)| p.planes[0].data[0]).collect()
    }

    /// (frame_num, marking) of every entry.
    fn state(d: &Dpb) -> Vec<(u32, Marking)> {
        d.entries.iter().map(|e| (e.frame_num, e.marking)).collect()
    }

    fn ent(frame_num: u32, marking: Marking) -> Entry {
        Entry {
            slot: Some(frame_num as u8),
            frame_num,
            marking,
            poc: 0,
            output: false,
            info: info(),
            crop: [0; 4],
        }
    }

    /// A DPB of size 4 holding `entries`, none of them waiting for output.
    fn built(entries: Vec<Entry>) -> Dpb {
        let mut d = new_dpb();
        d.entries = entries;
        d.size = 4;
        d
    }

    fn adaptive(d: &mut Dpb, frame_num: u32, ops: Vec<Mmco>) -> Result<()> {
        let mut out = OutQueue::new();
        let marking = Some(RefMarking::Adaptive(ops));
        put(d, &mut out, 0, frame_num, marking, (4, 4))
    }

    #[test]
    fn bumping_order_and_sliding_window() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (2, 2);
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        put(&mut d, &mut out, 6, 1, Some(RefMarking::SlidingWindow), cfg).unwrap();
        assert!(out.is_empty());
        // The window drops the IDR frame; storing the third frame bumps POC 0.
        put(&mut d, &mut out, 2, 2, Some(RefMarking::SlidingWindow), cfg).unwrap();
        assert_eq!(pocs(&out), [0]);
        assert_eq!(state(&d), [(1, Marking::Short), (2, Marking::Short)]);
        d.flush(&mut out).unwrap();
        assert_eq!(pocs(&out), [0, 2, 6]);
        // References stay after the flush.
        assert_eq!(d.entries.len(), 2);
    }

    #[test]
    fn bumping_ties_go_to_the_earliest_stored() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (3, 3);
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        put(&mut d, &mut out, 4, 1, Some(RefMarking::SlidingWindow), cfg).unwrap();
        put(&mut d, &mut out, 4, 2, Some(RefMarking::SlidingWindow), cfg).unwrap();
        d.flush(&mut out).unwrap();
        assert_eq!(markers(&out), [0, 1, 2]);
    }

    #[test]
    fn non_reference_picture_is_output_at_once_when_lowest_and_full() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (1, 1);
        put(&mut d, &mut out, 4, 0, idr(false), cfg).unwrap();
        put(&mut d, &mut out, 2, 1, None, cfg).unwrap();
        assert_eq!(pocs(&out), [2]);
        // POC 6 is not below the waiting POC 4: bump it first.
        put(&mut d, &mut out, 6, 1, None, cfg).unwrap();
        assert_eq!(pocs(&out), [2, 4, 6]);
        assert_eq!(d.entries.len(), 1);
    }

    #[test]
    fn idr_with_no_output_of_prior_pics_drops_waiting_pictures() {
        for (no_output, want) in [(true, vec![0]), (false, vec![0, 4, 0])] {
            let mut d = new_dpb();
            let mut out = OutQueue::new();
            let cfg = (4, 2);
            put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
            put(&mut d, &mut out, 4, 1, Some(RefMarking::SlidingWindow), cfg).unwrap();
            put(&mut d, &mut out, 0, 0, idr(no_output), cfg).unwrap();
            assert_eq!(d.entries.len(), 1);
            d.flush(&mut out).unwrap();
            assert_eq!(pocs(&out), want);
        }
    }

    #[test]
    fn idr_with_a_new_dpb_size_infers_no_output_of_prior_pics() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (4, 2);
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        put(&mut d, &mut out, 4, 1, Some(RefMarking::SlidingWindow), cfg).unwrap();
        put(&mut d, &mut out, 0, 0, idr(false), (3, 2)).unwrap();
        assert!(out.is_empty());
        assert_eq!(d.size, 3);
    }

    #[test]
    fn sliding_window_drops_the_smallest_frame_num_wrap() {
        // frame_num 15 wraps to -1 while decoding frame_num 1; 0 is above it.
        let mut d = built(vec![ent(15, Marking::Short), ent(0, Marking::Short)]);
        let mut out = OutQueue::new();
        let marking = Some(RefMarking::SlidingWindow);
        put(&mut d, &mut out, 0, 1, marking, (4, 2)).unwrap();
        assert_eq!(state(&d), [(0, Marking::Short), (1, Marking::Short)]);
    }

    #[test]
    fn mmco1_marks_a_short_term_frame_unused() {
        let mut d = built(vec![
            ent(1, Marking::Short),
            ent(2, Marking::Short),
            ent(3, Marking::Short),
        ]);
        // picNumX = 4 - (1 + 1) = 2.
        adaptive(&mut d, 4, vec![Mmco::ShortUnused { diff_minus1: 1 }]).unwrap();
        let frame_nums: Vec<u32> = d.entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, [1, 3, 4]);
        let err = adaptive(&mut d, 5, vec![Mmco::ShortUnused { diff_minus1: 9 }]);
        assert_eq!(
            err.unwrap_err(),
            Error::InvalidData("memory_management_control_operation")
        );
    }

    #[test]
    fn mmco2_marks_a_long_term_frame_unused() {
        let mut d = built(vec![ent(1, Marking::Long(0)), ent(2, Marking::Long(1))]);
        let op = Mmco::LongUnused {
            long_term_pic_num: 1,
        };
        adaptive(&mut d, 3, vec![op]).unwrap();
        assert_eq!(state(&d), [(1, Marking::Long(0)), (3, Marking::Short)]);
    }

    #[test]
    fn mmco3_replaces_an_existing_long_term_index() {
        let mut d = built(vec![ent(1, Marking::Short), ent(2, Marking::Long(0))]);
        d.max_long_term_frame_idx = Some(1);
        // picNumX = 4 - (2 + 1) = 1.
        let op = Mmco::ShortToLong {
            diff_minus1: 2,
            long_term_frame_idx: 0,
        };
        adaptive(&mut d, 4, vec![op]).unwrap();
        assert_eq!(state(&d), [(1, Marking::Long(0)), (4, Marking::Short)]);
    }

    #[test]
    fn mmco4_trims_the_long_term_indices() {
        let long = || {
            vec![
                ent(1, Marking::Long(0)),
                ent(2, Marking::Long(1)),
                ent(3, Marking::Long(2)),
            ]
        };
        let mut d = built(long());
        adaptive(&mut d, 4, vec![Mmco::MaxLongIdx { plus1: 2 }]).unwrap();
        assert_eq!(d.max_long_term_frame_idx(), Some(1));
        assert_eq!(d.entries.len(), 3);
        assert_eq!(d.entries[1].marking, Marking::Long(1));
        let mut d = built(long());
        adaptive(&mut d, 4, vec![Mmco::MaxLongIdx { plus1: 0 }]).unwrap();
        assert_eq!(d.max_long_term_frame_idx(), None);
        assert_eq!(state(&d), [(4, Marking::Short)]);
    }

    #[test]
    fn mmco5_clears_the_dpb_and_resets_the_current_picture() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (4, 4);
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        put(&mut d, &mut out, 2, 1, Some(RefMarking::SlidingWindow), cfg).unwrap();
        let ops = RefMarking::Adaptive(vec![Mmco::ClearAll]);
        put(&mut d, &mut out, 7, 2, Some(ops), cfg).unwrap();
        assert_eq!(pocs(&out), [0, 2]);
        assert_eq!(state(&d), [(0, Marking::Short)]);
        assert_eq!(d.entries[0].poc, 0);
        assert_eq!(d.prev_ref_frame_num, 0);
        assert_eq!(d.max_long_term_frame_idx(), None);
    }

    #[test]
    fn mmco6_makes_the_current_picture_long_term() {
        let mut d = built(vec![ent(1, Marking::Long(0))]);
        let ops = vec![
            Mmco::MaxLongIdx { plus1: 1 },
            Mmco::CurToLong {
                long_term_frame_idx: 0,
            },
        ];
        adaptive(&mut d, 2, ops).unwrap();
        assert_eq!(state(&d), [(2, Marking::Long(0))]);
    }

    #[test]
    fn idr_with_long_term_reference_is_long_term_zero() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let m = Some(RefMarking::Idr {
            no_output_of_prior_pics: false,
            long_term_reference: true,
        });
        put(&mut d, &mut out, 0, 0, m, (2, 1)).unwrap();
        assert_eq!(state(&d), [(0, Marking::Long(0))]);
        assert_eq!(d.max_long_term_frame_idx(), Some(0));
    }

    #[test]
    fn a_gap_inserts_non_existing_frames() {
        let mut d = built(vec![ent(1, Marking::Short)]);
        d.prev_ref_frame_num = 1;
        let mut out = OutQueue::new();
        // frame_num 2 follows 1: no gap.
        d.frame_num_gap(2, 4, 4, &mut out).unwrap();
        assert_eq!(d.entries.len(), 1);
        d.frame_num_gap(5, 4, 4, &mut out).unwrap();
        let frame_nums: Vec<u32> = d.entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, [1, 2, 3, 4]);
        assert!(d.entries[1..].iter().all(|e| e.slot.is_none() && !e.output));
        assert_eq!(d.prev_ref_frame_num, 4);
        // frame_num 1 after PrevRefFrameNum 15 wraps through 0: one frame.
        let mut d = built(Vec::new());
        d.prev_ref_frame_num = 15;
        d.frame_num_gap(2, 4, 4, &mut out).unwrap();
        let frame_nums: Vec<u32> = d.entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, [0, 1]);
    }

    #[test]
    fn a_gap_slides_the_window() {
        let mut d = built(vec![ent(1, Marking::Short)]);
        d.prev_ref_frame_num = 1;
        let mut out = OutQueue::new();
        d.frame_num_gap(5, 4, 2, &mut out).unwrap();
        let frame_nums: Vec<u32> = d.entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, [3, 4]);
    }

    #[test]
    fn a_long_gap_is_cut_to_its_end() {
        let mut d = built(vec![ent(1, Marking::Short)]);
        d.prev_ref_frame_num = 1;
        let mut out = OutQueue::new();
        d.frame_num_gap(60000, 16, 2, &mut out).unwrap();
        let frame_nums: Vec<u32> = d.entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, [59998, 59999]);
        assert_eq!(d.prev_ref_frame_num, 59999);
    }

    #[test]
    fn the_pool_stays_within_dpb_frames_plus_one() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (2, 2);
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        for i in 1..20u32 {
            let marking = Some(RefMarking::SlidingWindow);
            put(&mut d, &mut out, 2 * i as i32, i % 16, marking, cfg).unwrap();
            assert!(d.pool.iter().flatten().count() <= 3);
        }
        d.flush(&mut out).unwrap();
        let want: Vec<i32> = (0..20).map(|i| 2 * i).collect();
        assert_eq!(pocs(&out), want);
    }
}
