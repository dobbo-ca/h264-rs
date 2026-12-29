//! The decoded picture buffer of an output-order conforming decoder (C.4) and decoded reference
//! picture marking (8.2.5) of frames and fields: the gaps in frame_num process (8.2.5.2, C.4.2),
//! the sliding window (8.2.5.3), memory_management_control_operation 1 to 6 (8.2.5.4), removal
//! before storage (C.4.4: IDR, no_output_of_prior_pics_flag, mmco5), storage (C.4.5.1, C.4.5.2)
//! and "bumping" (C.4.5.3).
//!
//! Frame storage: a pool of at most `dpb_frames + 1` (so at most 17) [`Frame`]s, each charged
//! to the ledger by [`Frame::new`]. A DPB [`Entry`] names its frame by pool slot, and that slot
//! number is in the reference picture identity [`RefPic::id`](crate::frame::RefPic::id). The
//! frame being decoded borrows a free frame from the pool ([`Dpb::take_frame`]; C.4.3: it is
//! not in the DPB yet) and gives it back with [`Dpb::finish_picture`]. A slot index instead of
//! an `Arc<Frame>`: the identity the bS needs comes for free, buffers are reused instead of
//! reallocated per picture, the pool size is a hard bound, and the borrow of the reference
//! frames (shared) and the current frame (exclusive, taken out of the pool) never overlap.

use crate::error::{Error, Result};
use crate::frame::Frame;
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

/// The reference marking of a field (8.2.5); a frame has that of its two fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Marking {
    /// "unused for reference".
    Unused,
    /// "used for short-term reference".
    Short,
    /// "used for long-term reference" with its LongTermFrameIdx.
    Long(u32),
}

/// One non-empty frame buffer of C.4: a decoded frame, one field or a field pair, or a
/// "non-existing" frame (8.2.5.2).
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    /// Pool slot of the samples, in the [`RefPic::id`](crate::frame::RefPic::id); None for a
    /// "non-existing" frame, which has no samples and is never output.
    pub slot: Option<u8>,
    /// FrameNum: frame_num of the frame (0 for the frame of an mmco5 picture, 8.2.1).
    pub frame_num: u32,
    /// Of the top and the bottom field; a field that was not decoded is unused.
    pub marking: [Marking; 2],
    /// TopFieldOrderCnt and BottomFieldOrderCnt, after the mmco5 reset for an mmco5 picture. A
    /// field without the other has its own value in both places.
    pub poc: [i32; 2],
    /// "needed for output".
    pub output: bool,
    /// The second field failed, so the frame is half what the stream meant it to be.
    pub damaged: bool,
    /// Storing its first field changed the marking of another picture (sliding window, mmco).
    pub marked_others: bool,
    /// The output facts of the SPS the frame was decoded with, for cropping at output.
    pub info: Info,
    pub crop: [u32; 4],
}

impl Entry {
    /// PicOrderCnt of the frame or field pair, or of the lone field (8-1).
    pub(crate) fn poc(&self) -> i32 {
        self.poc[0].min(self.poc[1])
    }

    /// The marking of field `parity` (1 top, 2 bottom). For the frame (0): that of both fields
    /// when they agree, else unused (a frame needs both, 8.2.4.2.1).
    pub(crate) fn marking(&self, parity: u8) -> Marking {
        let [top, bottom] = self.marking;
        match parity {
            1 => top,
            2 => bottom,
            _ if top == bottom => top,
            _ => Marking::Unused,
        }
    }

    /// Marks field `parity`, or both for the frame (0).
    fn mark(&mut self, parity: u8, marking: Marking) {
        match parity {
            1 => self.marking[0] = marking,
            2 => self.marking[1] = marking,
            _ => self.marking = [marking; 2],
        }
    }

    /// LongTermFrameIdx when a field is long-term.
    pub(crate) fn long_term_frame_idx(&self) -> Option<u32> {
        self.marking.iter().find_map(|&m| match m {
            Marking::Long(idx) => Some(idx),
            _ => None,
        })
    }

    /// Some field is used for reference.
    fn is_reference(&self) -> bool {
        self.marking != [Marking::Unused; 2]
    }
}

/// The picture numbers (8.2.4.1) as the current picture counts them: of frames for a frame, of
/// single fields for a field.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PicNums {
    frame_num: u32,
    /// Of the current picture: 0 a frame, 1 a top field, 2 a bottom field.
    pub parity: u8,
    max_frame_num: i64,
}

impl PicNums {
    pub(crate) fn new(frame_num: u32, parity: u8, log2_max_frame_num: u32) -> Self {
        Self {
            frame_num,
            parity,
            max_frame_num: max_frame_num(log2_max_frame_num),
        }
    }

    /// CurrPicNum.
    pub(crate) fn current(self) -> i64 {
        let n = i64::from(self.frame_num);
        if self.parity == 0 { n } else { 2 * n + 1 }
    }

    /// MaxPicNum.
    pub(crate) fn max(self) -> i64 {
        if self.parity == 0 {
            self.max_frame_num
        } else {
            2 * self.max_frame_num
        }
    }

    /// The parities of the pictures the current one can name.
    pub(crate) fn parities(self) -> &'static [u8] {
        if self.parity == 0 { &[0] } else { &[1, 2] }
    }

    /// FrameNumWrap of the short-term frame with `frame_num` (8-27).
    pub(crate) fn frame_num_wrap(self, frame_num: u32) -> i64 {
        let n = i64::from(frame_num);
        if frame_num > self.frame_num {
            n - self.max_frame_num
        } else {
            n
        }
    }

    /// PicNum (8-28, 8-30, 8-31) of the frame or field `parity` of `e` when it is short-term.
    pub(crate) fn pic_num(self, e: &Entry, parity: u8) -> Option<i64> {
        (e.marking(parity) == Marking::Short).then(|| {
            let wrap = self.frame_num_wrap(e.frame_num);
            if self.parity == 0 {
                wrap
            } else {
                2 * wrap + i64::from(parity == self.parity)
            }
        })
    }

    /// LongTermPicNum (8-29, 8-32, 8-33) of the frame or field `parity` of `e` when it is
    /// long-term.
    pub(crate) fn long_term_pic_num(self, e: &Entry, parity: u8) -> Option<u32> {
        match e.marking(parity) {
            Marking::Long(idx) if self.parity == 0 => Some(idx),
            Marking::Long(idx) => Some(
                idx.saturating_mul(2)
                    .saturating_add(u32::from(parity == self.parity)),
            ),
            _ => None,
        }
    }
}

/// A picture that has just been decoded and deblocked, with what marking and storage need.
/// The second field of a pair has the slot of the first, which the DPB may still hold: such a
/// picture is never an IDR picture and has no mmco5 (3.37).
pub(crate) struct Decoded {
    /// The slot and frame from [`Dpb::take_frame`].
    pub slot: u8,
    pub frame: Frame,
    /// The field order counts from `PocState::next`, before the mmco5 reset.
    pub poc: [i32; 2],
    /// 0 a frame, 1 a top field, 2 a bottom field.
    pub parity: u8,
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

/// What [`Dpb::finish_picture`] needs to take a picture's marking back.
struct Before {
    entries: Vec<Entry>,
    max_long_term_frame_idx: Option<u32>,
    prev_ref_frame_num: u32,
    /// Pictures in the output queue.
    queued: usize,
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

    /// Whether an IDR picture has been stored.
    pub(crate) fn has_idr(&self) -> bool {
        self.last_idr.is_some()
    }

    /// Whether `frame_num` is neither PrevRefFrameNum nor (PrevRefFrameNum + 1) % MaxFrameNum
    /// (7.4.3): a gap.
    pub(crate) fn is_gap(&self, frame_num: u32, log2_max_frame_num: u32) -> bool {
        let prev = i64::from(self.prev_ref_frame_num);
        let cur = i64::from(frame_num);
        cur != prev && cur != (prev + 1) % max_frame_num(log2_max_frame_num)
    }

    /// 8.2.5.2 with C.4.2, called by decoder.rs before the POC of every non-IDR picture with its
    /// frame_num: when frame_num is neither PrevRefFrameNum nor (PrevRefFrameNum + 1) %
    /// MaxFrameNum, a "non-existing" frame is inferred for each UnusedShortTermFrameNum
    /// (7-26), each marked by the sliding window and stored (bumping into `out` when the DPB
    /// is full). Done the same whether or not gaps_in_frame_num_value_allowed_flag is set
    /// (decoder.rs refuses the gap in a push without it). Updates PrevRefFrameNum.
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
        if !self.is_gap(frame_num, log2_max_frame_num) {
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
            frame_mbs_only: true,
            vui: None,
        };
        let mut unused = (prev + 1) % max;
        // The window holds at most 16 frames, so only the end of a long gap can stay in the DPB.
        if (cur - unused).rem_euclid(max) > 32 {
            unused = (cur - 32).rem_euclid(max);
        }
        while unused != cur {
            let n = u32::try_from(unused).map_err(|_| Error::InvalidData("frame_num"))?;
            let nums = PicNums::new(n, 0, log2_max_frame_num);
            let (entries, queued) = (self.entries.clone(), out.len());
            self.sliding_window(nums, max_num_ref_frames)?;
            self.entries.retain(|e| e.output || e.is_reference());
            if let Err(e) = self.make_room(out) {
                // Else a retry slides the window again.
                self.rewind(entries, out, queued);
                return Err(e);
            }
            self.entries.push(Entry {
                slot: None,
                frame_num: n,
                marking: [Marking::Short; 2],
                poc: [0; 2],
                output: false,
                damaged: false,
                marked_others: false,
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
    /// the samples of a reused frame are left from an earlier picture: decoder.rs refuses a
    /// picture that its slices do not cover, so none of them is seen.
    /// Reuses a free pool frame of that size, else allocates one ([`Frame::new`], charged).
    /// Errors: the limit errors of [`Frame::new`], and [`Error::InvalidData`] when no slot is
    /// free (cannot happen with `dpb_frames + 1` slots). A picture dropped after an error
    /// simply drops its frame: the slot is free again.
    pub(crate) fn take_frame(&mut self, width_mbs: u32, height_mbs: u32) -> Result<(u8, Frame)> {
        let slot = (0..MAX_SLOTS)
            .find(|&s| !self.entries.iter().any(|e| e.slot == Some(s)))
            .ok_or(Error::InvalidData("no free frame slot"))?;
        let cached = self.pool.get_mut(usize::from(slot)).and_then(Option::take);
        let frame = Frame::recycle(cached, width_mbs, height_mbs, &self.ledger)?;
        Ok((slot, frame))
    }

    /// Lends out the frame of the first field in `slot` for the second to be woven into;
    /// [`Dpb::finish_picture`] takes it back.
    pub(crate) fn lend_frame(&mut self, slot: u8) -> Result<Frame> {
        self.pool
            .get_mut(usize::from(slot))
            .and_then(Option::take)
            .ok_or(Error::InvalidData("DPB frame"))
    }

    /// The second field of the frame in `slot` failed: the frame is not output. Its first
    /// field stays a reference, and the frame counts as damaged while it is one.
    pub(crate) fn cancel_output(&mut self, slot: u8) {
        for e in self.entries.iter_mut().filter(|e| e.slot == Some(slot)) {
            e.output = false;
            e.damaged = true;
        }
        self.entries.retain(|e| e.output || e.is_reference());
    }

    /// The damaged frame of `frame_num`, the last reference frame, is sent again, as a frame
    /// (`parity` 0) or from its first field: what is left of it goes and PrevRefFrameNum steps
    /// back, as if it had never come. Should it fail again, the next frame_num is a gap. The
    /// other field alone does not replace it. A frame whose first field changed the marking of
    /// another picture stays: that cannot be undone, so lists would be short.
    pub(crate) fn forget_damaged(&mut self, frame_num: u32, parity: u8, log2_max_frame_num: u32) {
        if frame_num != self.prev_ref_frame_num {
            return;
        }
        let len = self.entries.len();
        self.entries.retain(|e| {
            let first = parity == 0 || e.marking(parity) != Marking::Unused;
            !(e.damaged && !e.marked_others && e.frame_num == frame_num && first)
        });
        if self.entries.len() < len {
            let max = max_frame_num(log2_max_frame_num);
            let prev = (i64::from(frame_num) + max - 1) % max;
            self.prev_ref_frame_num = u32::try_from(prev).unwrap_or(0);
        }
    }

    /// Whether a damaged frame is still used for reference.
    pub(crate) fn is_damaged(&self) -> bool {
        self.entries.iter().any(|e| e.damaged && e.is_reference())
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
    /// 3. Storage: a second field joins the buffer of its first without bumping (C.4.5.1). Else a
    ///    reference picture bumps until a buffer is free and is stored "needed for output"; a
    ///    non-reference picture follows C.4.5.2 (output at once when the DPB is full and its POC
    ///    is below every waiting picture's, else bump and store).
    ///
    /// A field is marked alone (8.2.5): the sliding window does not run for a second field whose
    /// first is short-term, and mmco 1, 2 and 3 act on one field.
    ///
    /// Output pictures are cropped copies ([`Frame::output`]) appended to `out`. Errors:
    /// [`Error::InvalidData`] for an MMCO that names no picture or a full DPB that bumping
    /// cannot empty; the ledger errors of the output copies. After an error the picture is
    /// not stored, and a non-IDR picture has marked nothing.
    pub(crate) fn finish_picture(&mut self, pic: Decoded, out: &mut OutQueue) -> Result<()> {
        let Decoded {
            slot,
            mut frame,
            mut poc,
            parity,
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
        let nums = PicNums::new(frame_num, parity, log2_max_frame_num);
        let mut cur = if reference {
            Marking::Short
        } else {
            Marking::Unused
        };
        let mut mmco5 = false;
        // The DPB before this picture: what fails is undone (`Dpb::undo`), and a change of
        // marking sets `Entry::marked_others`.
        let before = Before {
            entries: self.entries.clone(),
            max_long_term_frame_idx: self.max_long_term_frame_idx,
            prev_ref_frame_num: self.prev_ref_frame_num,
            queued: out.len(),
        };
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
                e.marking = [Marking::Unused; 2];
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
            // The entry of the first field when this is the second: no other entry has its slot.
            let first = self.entries.iter().position(|e| e.slot == Some(slot));
            let marked = match &marking {
                Some(RefMarking::Adaptive(ops)) => self.adaptive(ops, nums, first),
                _ => {
                    // 8.2.5.3: a short-term first field takes the second with it.
                    let joins = first
                        .and_then(|i| self.entries.get(i))
                        .is_some_and(|e| e.marking(3 - parity) == Marking::Short);
                    let slid = if joins {
                        Ok(())
                    } else {
                        self.sliding_window(nums, max_num_ref_frames)
                    };
                    slid.map(|()| (false, None))
                }
            };
            match marked {
                Ok((cleared, long)) => {
                    mmco5 = cleared;
                    if let Some(idx) = long {
                        cur = Marking::Long(idx);
                    }
                }
                Err(e) => {
                    // An operation list that fails partway leaves no trace.
                    self.undo(before, out, slot, frame);
                    return Err(e);
                }
            }
        }
        // An IDR picture has emptied the DPB: nothing to compare.
        let mut marked = self.entries.iter().zip(&before.entries);
        let marked_others = marked.any(|(e, b)| e.marking != b.marking);
        if mmco5 {
            // 8.2.1: the picture is inferred to have had frame_num 0, and its order counts
            // become relative to its own PicOrderCnt.
            frame_num = 0;
            let temp = poc[0].min(poc[1]);
            poc = poc.map(|p| p.saturating_sub(temp));
        }
        if reference {
            self.prev_ref_frame_num = frame_num;
        }
        self.entries.retain(|e| e.output || e.is_reference());
        // The output copies of a reference picture, which a limit can fail: the only places
        // left to fail once a non-IDR picture has marked others (an IDR picture has emptied
        // the DPB by now). A second field needs no room.
        let room = if mmco5 { self.flush(out) } else { Ok(()) }.and_then(|()| {
            if reference && !self.entries.iter().any(|e| e.slot == Some(slot)) {
                self.make_room(out)
            } else {
                Ok(())
            }
        });
        if let Err(e) = room {
            if !idr {
                self.undo(before, out, slot, frame);
            }
            return Err(e);
        }

        // C.4.5.1: the second field goes into the frame buffer of the first.
        if let Some(e) = self.entries.iter_mut().find(|e| e.slot == Some(slot)) {
            e.mark(parity, cur);
            match parity {
                2 => e.poc[1] = poc[1],
                _ => e.poc[0] = poc[0],
            }
            e.output = true;
            self.put_frame(slot, frame);
            return Ok(());
        }
        if !reference {
            // C.4.5.2.
            let lowest = poc[0].min(poc[1]);
            while self.entries.len() >= self.size {
                if self.entries.iter().all(|e| !e.output || lowest < e.poc()) {
                    out.push_back(frame.output(&info, crop, lowest, &self.ledger)?);
                    self.put_frame(slot, frame);
                    return Ok(());
                }
                self.bump(out)?;
            }
        }
        self.put_frame(slot, frame);
        let mut entry = Entry {
            slot: Some(slot),
            frame_num,
            marking: [Marking::Unused; 2],
            poc,
            output: true,
            damaged: false,
            marked_others,
            info,
            crop,
        };
        entry.mark(parity, cur);
        self.entries.push(entry);
        Ok(())
    }

    /// The picture in `slot` is not stored after all: its marking is taken back, so that no
    /// later picture misses a reference. What was output meanwhile stays output.
    fn undo(&mut self, before: Before, out: &OutQueue, slot: u8, frame: Frame) {
        self.max_long_term_frame_idx = before.max_long_term_frame_idx;
        self.prev_ref_frame_num = before.prev_ref_frame_num;
        self.rewind(before.entries, out, before.queued);
        // The frame stays that of the first field, which is not output.
        if self.entries.iter().any(|e| e.slot == Some(slot)) {
            self.put_frame(slot, frame);
            self.cancel_output(slot);
        }
    }

    /// Puts `entries` back, except that the pictures queued since `out` held `queued` stay
    /// output.
    fn rewind(&mut self, entries: Vec<Entry>, out: &OutQueue, queued: usize) {
        self.entries = entries;
        // Bumping takes the same pictures in the same order again.
        for _ in queued..out.len() {
            if let Some(e) = self.next_output().and_then(|i| self.entries.get_mut(i)) {
                e.output = false;
            }
        }
        self.entries.retain(|e| e.output || e.is_reference());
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

    /// The entry C.4.5.3 outputs next: the smallest POC (the earliest stored on a tie) among
    /// those needed for output.
    fn next_output(&self) -> Option<usize> {
        let waiting = self.entries.iter().enumerate().filter(|(_, e)| e.output);
        waiting.min_by_key(|(_, e)| e.poc()).map(|(i, _)| i)
    }

    /// C.4.5.3: outputs the picture of [`Dpb::next_output`] and empties its buffer when it is
    /// unused for reference. Returns false when no picture is waiting.
    fn bump(&mut self, out: &mut OutQueue) -> Result<bool> {
        let Some(i) = self.next_output() else {
            return Ok(false);
        };
        let Some(e) = self.entries.get(i) else {
            return Ok(false);
        };
        let frame = e
            .slot
            .and_then(|s| self.pool.get_mut(usize::from(s)).and_then(Option::as_mut))
            .ok_or(Error::InvalidData("DPB frame"))?;
        out.push_back(frame.output(&e.info, e.crop, e.poc(), &self.ledger)?);
        let unused = !e.is_reference();
        if unused {
            self.entries.remove(i);
        } else if let Some(e) = self.entries.get_mut(i) {
            e.output = false;
        }
        Ok(true)
    }

    /// 8.2.5.3: when the reference frames, field pairs and lone fields fill
    /// Max(max_num_ref_frames, 1), the one with a short-term field and the smallest FrameNumWrap
    /// becomes unused, both fields.
    fn sliding_window(&mut self, cur: PicNums, max_num_ref_frames: u32) -> Result<()> {
        let refs = self.entries.iter().filter(|e| e.is_reference()).count();
        if refs < max_num_ref_frames.max(1) as usize {
            return Ok(());
        }
        let victim = self
            .entries
            .iter_mut()
            .filter(|e| e.marking.contains(&Marking::Short))
            .min_by_key(|e| cur.frame_num_wrap(e.frame_num));
        match victim {
            Some(e) => {
                e.marking = [Marking::Unused; 2];
                Ok(())
            }
            None => Err(Error::InvalidData("sliding window")),
        }
    }

    /// The short-term frame or field with PicNum `CurrPicNum - (diff_minus1 + 1)` (8-39): the
    /// index of its entry, and its parity.
    fn short_pic(&self, cur: PicNums, diff_minus1: u32) -> Result<(usize, u8)> {
        let pic_num_x = cur.current() - (i64::from(diff_minus1) + 1);
        self.entries
            .iter()
            .enumerate()
            .flat_map(|(i, e)| cur.parities().iter().map(move |&p| (i, e, p)))
            .find(|&(_, e, p)| cur.pic_num(e, p) == Some(pic_num_x))
            .map(|(i, _, p)| (i, p))
            .ok_or(Error::InvalidData("memory_management_control_operation"))
    }

    /// Marks every field holding LongTermFrameIdx `idx` unused for reference, except in the
    /// entry `keep`: that of the picture about to get the index, whose other field keeps it.
    fn free_long_idx(&mut self, idx: u32, keep: Option<usize>) {
        for (i, e) in self.entries.iter_mut().enumerate() {
            if Some(i) == keep {
                continue;
            }
            for m in &mut e.marking {
                if *m == Marking::Long(idx) {
                    *m = Marking::Unused;
                }
            }
        }
    }

    /// 8.2.5.4 for the current picture `cur`, `first` the entry of its first field when it is a
    /// second field. Returns whether an mmco5 was seen and the LongTermFrameIdx given to the
    /// current picture by an mmco6.
    fn adaptive(
        &mut self,
        ops: &[Mmco],
        cur: PicNums,
        first: Option<usize>,
    ) -> Result<(bool, Option<u32>)> {
        let mut mmco5 = false;
        let mut cur_long = None;
        for op in ops {
            match *op {
                Mmco::ShortUnused { diff_minus1 } => {
                    let (i, p) = self.short_pic(cur, diff_minus1)?;
                    if let Some(e) = self.entries.get_mut(i) {
                        e.mark(p, Marking::Unused);
                    }
                }
                Mmco::LongUnused { long_term_pic_num } => {
                    let (e, p) = self
                        .entries
                        .iter_mut()
                        .find_map(|e| {
                            let p = *cur.parities().iter().find(|&&p| {
                                cur.long_term_pic_num(e, p) == Some(long_term_pic_num)
                            })?;
                            Some((e, p))
                        })
                        .ok_or(Error::InvalidData("memory_management_control_operation"))?;
                    e.mark(p, Marking::Unused);
                }
                Mmco::ShortToLong {
                    diff_minus1,
                    long_term_frame_idx,
                } => {
                    let (i, p) = self.short_pic(cur, diff_minus1)?;
                    if self.entries.get(i).is_none_or(|e| e.slot.is_none()) {
                        return Err(Error::InvalidData("long-term index of a missing frame"));
                    }
                    self.free_long_idx(long_term_frame_idx, Some(i));
                    if let Some(e) = self.entries.get_mut(i) {
                        e.mark(p, Marking::Long(long_term_frame_idx));
                    }
                }
                Mmco::MaxLongIdx { plus1 } => {
                    let max_idx = plus1.checked_sub(1);
                    self.max_long_term_frame_idx = max_idx;
                    for m in self.entries.iter_mut().flat_map(|e| &mut e.marking) {
                        if matches!(*m, Marking::Long(i) if max_idx.is_none_or(|x| i > x)) {
                            *m = Marking::Unused;
                        }
                    }
                }
                Mmco::ClearAll => {
                    for e in &mut self.entries {
                        e.marking = [Marking::Unused; 2];
                    }
                    self.max_long_term_frame_idx = None;
                    mmco5 = true;
                }
                Mmco::CurToLong {
                    long_term_frame_idx,
                } => {
                    self.free_long_idx(long_term_frame_idx, first);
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
            frame_mbs_only: true,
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
        put_pic(d, out, (0, None), [poc; 2], frame_num, marking, cfg).map(drop)
    }

    /// [`put`] of a frame or a field: `parity` 0 a frame, 1 a top and 2 a bottom field, and
    /// `first` the slot of the first field when this is the second. Returns the slot.
    pub(crate) fn put_pic(
        d: &mut Dpb,
        out: &mut OutQueue,
        (parity, first): (u8, Option<u8>),
        poc: [i32; 2],
        frame_num: u32,
        marking: Option<RefMarking>,
        cfg: (usize, u32),
    ) -> Result<u8> {
        let (slot, mut frame) = match first {
            None => d.take_frame(1, 1)?,
            // As weaving the second field will: the frame of the first, out of the pool.
            Some(slot) => (slot, d.pool[usize::from(slot)].take().unwrap()),
        };
        frame.planes[0][0] = frame_num as u8;
        let pic = Decoded {
            slot,
            frame,
            poc,
            parity,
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
        d.finish_picture(pic, out).map(|()| slot)
    }

    fn pocs(out: &OutQueue) -> Vec<i32> {
        out.iter().map(|(p, ..)| p.poc).collect()
    }

    fn markers(out: &OutQueue) -> Vec<u8> {
        out.iter().map(|(p, ..)| p.planes[0].data[0]).collect()
    }

    /// (frame_num, marking) of every entry.
    fn state(d: &Dpb) -> Vec<(u32, Marking)> {
        d.entries
            .iter()
            .map(|e| (e.frame_num, e.marking(0)))
            .collect()
    }

    /// (frame_num, [top, bottom] marking) of every entry.
    fn fields(d: &Dpb) -> Vec<(u32, [Marking; 2])> {
        d.entries.iter().map(|e| (e.frame_num, e.marking)).collect()
    }

    /// A reference field of the pair of `frame_num` (`at` as in [`put_pic`]) with adaptive
    /// marking `ops`, in a DPB of 4 frames.
    fn field(d: &mut Dpb, at: (u8, Option<u8>), frame_num: u32, ops: Vec<Mmco>) -> Result<u8> {
        let mut out = OutQueue::new();
        let marking = Some(RefMarking::Adaptive(ops));
        put_pic(d, &mut out, at, [0; 2], frame_num, marking, (4, 4))
    }

    fn ent(frame_num: u32, marking: Marking) -> Entry {
        Entry {
            slot: Some(frame_num as u8),
            frame_num,
            marking: [marking; 2],
            poc: [0; 2],
            output: false,
            damaged: false,
            marked_others: false,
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
        // An operation that fails undoes the ones before it.
        let op = Mmco::ShortUnused { diff_minus1: 1 };
        let before = state(&d);
        assert!(adaptive(&mut d, 5, vec![op, op]).is_err());
        assert_eq!(state(&d), before);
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
        assert_eq!(d.entries[1].marking, [Marking::Long(1); 2]);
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
        assert_eq!(d.entries[0].poc, [0; 2]);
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

    /// An output copy that fails for a limit: the picture is not stored, so it marked nothing
    /// and the same picture can be finished again.
    #[test]
    fn a_failed_output_copy_undoes_the_marking() {
        let cfg = (2, 2);
        for ops in [
            None,
            Some(vec![
                Mmco::MaxLongIdx { plus1: 1 },
                Mmco::ShortUnused { diff_minus1: 0 },
            ]),
            Some(vec![Mmco::ClearAll]),
        ] {
            let marking = ops.map_or(RefMarking::SlidingWindow, RefMarking::Adaptive);
            let run = |fail: bool| {
                let mut d = new_dpb();
                let mut out = OutQueue::new();
                put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
                let second = Some(RefMarking::SlidingWindow);
                put(&mut d, &mut out, 4, 1, second, cfg).unwrap();
                if fail {
                    // The frame of the next picture exists already; then there is room for
                    // one output copy at most, and for none without mmco5.
                    let (slot, frame) = d.take_frame(1, 1).unwrap();
                    d.put_frame(slot, frame);
                    let copy =
                        384 + size_of::<(Picture, Held, u64)>() + 3 * size_of::<crate::Plane>();
                    let spare = if marking == RefMarking::Adaptive(vec![Mmco::ClearAll]) {
                        copy
                    } else {
                        0
                    };
                    let free = SMALL + (1 << 20) - d.ledger.used() as usize - spare;
                    d.ledger.reserve(free).unwrap();
                    let before = (state(&d), d.prev_ref_frame_num, d.max_long_term_frame_idx);
                    let r = put(&mut d, &mut out, 8, 2, Some(marking.clone()), cfg);
                    assert_eq!(r, Err(Error::AllocLimit), "{marking:?}");
                    assert_eq!(out.len(), usize::from(spare > 0), "{marking:?}");
                    let after = (state(&d), d.prev_ref_frame_num, d.max_long_term_frame_idx);
                    assert_eq!(after, before, "{marking:?}");
                    d.ledger.release(free);
                }
                put(&mut d, &mut out, 8, 2, Some(marking.clone()), cfg).unwrap();
                d.flush(&mut out).unwrap();
                (state(&d), pocs(&out))
            };
            assert_eq!(run(true), run(false));
        }
    }

    /// The same in a frame_num gap, with more references than max_num_ref_frames: the window
    /// must not slide again when the gap is retried.
    #[test]
    fn a_failed_output_copy_in_a_gap_undoes_the_window() {
        let cfg = (2, 1);
        for spare in [0, 1] {
            let run = |fail: bool| {
                let mut d = new_dpb();
                let mut out = OutQueue::new();
                put(&mut d, &mut out, 4, 0, idr(false), cfg).unwrap();
                // Adaptive marking slides no window: two references where one is allowed.
                let ops = vec![Mmco::MaxLongIdx { plus1: 0 }];
                put(&mut d, &mut out, 0, 1, Some(RefMarking::Adaptive(ops)), cfg).unwrap();
                if fail {
                    let copy =
                        384 + size_of::<(Picture, Held, u64)>() + 3 * size_of::<crate::Plane>();
                    let free = SMALL + (1 << 20) - d.ledger.used() as usize - spare * copy;
                    d.ledger.reserve(free).unwrap();
                    let before = (state(&d), d.prev_ref_frame_num);
                    let r = d.frame_num_gap(3, 4, 1, &mut out);
                    assert_eq!(r, Err(Error::AllocLimit), "{spare}");
                    assert_eq!(out.len(), spare, "{spare}");
                    assert_eq!((state(&d), d.prev_ref_frame_num), before, "{spare}");
                    d.ledger.release(free);
                }
                d.frame_num_gap(3, 4, 1, &mut out).unwrap();
                d.flush(&mut out).unwrap();
                (state(&d), d.prev_ref_frame_num, pocs(&out))
            };
            assert_eq!(run(true), run(false));
        }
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

    const UNUSED: Marking = Marking::Unused;
    const SHORT: Marking = Marking::Short;

    fn to_long(diff_minus1: u32, long_term_frame_idx: u32) -> Mmco {
        Mmco::ShortToLong {
            diff_minus1,
            long_term_frame_idx,
        }
    }

    fn cur_to_long(long_term_frame_idx: u32) -> Mmco {
        Mmco::CurToLong {
            long_term_frame_idx,
        }
    }

    #[test]
    fn a_second_field_joins_the_first_without_window_or_bumping() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (1, 1);
        let sliding = || Some(RefMarking::SlidingWindow);
        // An IDR pair with equal field order counts.
        let slot = put_pic(&mut d, &mut out, (1, None), [0; 2], 0, idr(false), cfg).unwrap();
        put_pic(&mut d, &mut out, (2, Some(slot)), [0; 2], 0, sliding(), cfg).unwrap();
        assert!(out.is_empty());
        assert_eq!(fields(&d), [(0, [SHORT; 2])]);
        // The window drops the first pair for the first field of the next; storing it bumps.
        let slot = put_pic(&mut d, &mut out, (1, None), [5; 2], 1, sliding(), cfg).unwrap();
        assert_eq!(pocs(&out), [0]);
        put_pic(&mut d, &mut out, (2, Some(slot)), [4; 2], 1, sliding(), cfg).unwrap();
        assert_eq!(fields(&d), [(1, [SHORT; 2])]);
        assert_eq!(d.entries[0].poc, [5, 4]);
        d.flush(&mut out).unwrap();
        // One picture per pair, with the lower of the two counts.
        assert_eq!(pocs(&out), [0, 4]);
    }

    #[test]
    fn a_lone_field_is_output_with_its_own_order_count() {
        for marking in [idr(false), None] {
            let mut d = new_dpb();
            let mut out = OutQueue::new();
            put_pic(&mut d, &mut out, (2, None), [6; 2], 0, marking, (2, 1)).unwrap();
            d.flush(&mut out).unwrap();
            assert_eq!(pocs(&out), [6]);
        }
    }

    #[test]
    fn a_long_term_first_field_leaves_the_window_to_the_second() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (4, 2);
        let sliding = || Some(RefMarking::SlidingWindow);
        put_pic(&mut d, &mut out, (0, None), [0; 2], 0, idr(false), cfg).unwrap();
        let ops = vec![Mmco::MaxLongIdx { plus1: 1 }, cur_to_long(0)];
        let marking = Some(RefMarking::Adaptive(ops));
        let slot = put_pic(&mut d, &mut out, (1, None), [2; 2], 1, marking, cfg).unwrap();
        put_pic(&mut d, &mut out, (2, Some(slot)), [3; 2], 1, sliding(), cfg).unwrap();
        // Two reference frames fill max_num_ref_frames: the short-term one goes.
        let want = [(0, [UNUSED; 2]), (1, [Marking::Long(0), SHORT])];
        assert_eq!(fields(&d), want);
    }

    #[test]
    fn mmco1_marks_one_field_unused() {
        let mut d = built(vec![ent(1, SHORT), ent(2, SHORT)]);
        // Top field: CurrPicNum 9, the bottom field of frame_num 2 has PicNum 4.
        let ops = vec![Mmco::ShortUnused { diff_minus1: 4 }];
        let slot = field(&mut d, (1, None), 4, ops).unwrap();
        let want = [(1, [SHORT; 2]), (2, [SHORT, UNUSED]), (4, [SHORT, UNUSED])];
        assert_eq!(fields(&d), want);
        // The second field removes the first: opposite parity, PicNum 8.
        let ops = vec![Mmco::ShortUnused { diff_minus1: 0 }];
        field(&mut d, (2, Some(slot)), 4, ops).unwrap();
        assert_eq!(fields(&d)[2], (4, [UNUSED, SHORT]));
    }

    #[test]
    fn mmco2_marks_one_long_term_field_unused() {
        let mut d = built(vec![ent(1, Marking::Long(0)), ent(2, Marking::Long(1))]);
        // Top field: LongTermPicNum 2 is the bottom field of LongTermFrameIdx 1.
        let op = Mmco::LongUnused {
            long_term_pic_num: 2,
        };
        field(&mut d, (1, None), 3, vec![op]).unwrap();
        assert_eq!(fields(&d)[1], (2, [Marking::Long(1), UNUSED]));
        let op = Mmco::LongUnused {
            long_term_pic_num: 2,
        };
        let err = field(&mut d, (1, None), 4, vec![op]).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidData("memory_management_control_operation")
        );
    }

    #[test]
    fn mmco3_keeps_the_index_of_the_other_field_of_the_frame() {
        let mut d = built(vec![ent(1, SHORT), ent(2, Marking::Long(1))]);
        // Top field, CurrPicNum 9: the top field of frame_num 1 (PicNum 3) takes index 1 from
        // the other frame.
        let slot = field(&mut d, (1, None), 4, vec![to_long(5, 1)]).unwrap();
        let long = Marking::Long(1);
        assert_eq!(fields(&d), [(1, [long, SHORT]), (4, [SHORT, UNUSED])]);
        // Bottom field: the bottom field of frame_num 1 (PicNum 3) takes it too.
        field(&mut d, (2, Some(slot)), 4, vec![to_long(5, 1)]).unwrap();
        assert_eq!(fields(&d), [(1, [long; 2]), (4, [SHORT; 2])]);
    }

    #[test]
    fn mmco4_trims_single_fields() {
        let mut mixed = ent(2, Marking::Long(1));
        mixed.marking[1] = SHORT;
        let mut d = built(vec![ent(1, Marking::Long(0)), mixed]);
        field(&mut d, (1, None), 4, vec![Mmco::MaxLongIdx { plus1: 1 }]).unwrap();
        assert_eq!(fields(&d)[1], (2, [UNUSED, SHORT]));
    }

    #[test]
    fn mmco5_makes_the_order_counts_relative_to_the_picture() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (4, 4);
        let clear = || Some(RefMarking::Adaptive(vec![Mmco::ClearAll]));
        put(&mut d, &mut out, 0, 0, idr(false), cfg).unwrap();
        put_pic(&mut d, &mut out, (1, None), [10; 2], 1, clear(), cfg).unwrap();
        assert_eq!(pocs(&out), [0]);
        assert_eq!(fields(&d), [(0, [SHORT, UNUSED])]);
        assert_eq!(d.entries[0].poc, [0; 2]);
        put_pic(&mut d, &mut out, (0, None), [7, 5], 1, clear(), cfg).unwrap();
        assert_eq!(d.entries[0].poc, [2, 0]);
    }

    #[test]
    fn mmco6_on_a_second_field_keeps_the_index_of_the_first() {
        let mut d = built(vec![ent(3, Marking::Long(0))]);
        let slot = field(&mut d, (1, None), 4, vec![cur_to_long(0)]).unwrap();
        assert_eq!(fields(&d), [(4, [Marking::Long(0), UNUSED])]);
        field(&mut d, (2, Some(slot)), 4, vec![cur_to_long(0)]).unwrap();
        assert_eq!(fields(&d), [(4, [Marking::Long(0); 2])]);
    }

    #[test]
    fn an_idr_field_with_long_term_reference_is_long_term_zero() {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        let cfg = (2, 1);
        let m = Some(RefMarking::Idr {
            no_output_of_prior_pics: false,
            long_term_reference: true,
        });
        let slot = put_pic(&mut d, &mut out, (1, None), [0; 2], 0, m, cfg).unwrap();
        assert_eq!(fields(&d), [(0, [Marking::Long(0), UNUSED])]);
        let marking = Some(RefMarking::Adaptive(vec![cur_to_long(0)]));
        put_pic(&mut d, &mut out, (2, Some(slot)), [0; 2], 0, marking, cfg).unwrap();
        assert_eq!(fields(&d), [(0, [Marking::Long(0); 2])]);
    }
}
