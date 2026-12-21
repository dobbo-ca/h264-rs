//! From NAL units to output pictures: parameter sets, the first slice of each picture
//! (7.4.1.2.4), picture order count (8.2.1, frames), slice decoding (mb.rs), and at the end of
//! each picture deblocking (8.7), cropping and output.
//!
//! Output order: finished pictures wait in `pending` until an IDR picture, a picture with
//! memory_management_control_operation 5, or the end of the stream, and are then output sorted
//! by POC. This buffers a whole IDR period (a known ceiling); the DPB and bumping of C.4 (M1b)
//! replace it.

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::ledger::Ledger;
use crate::nal::{self, Nal};
use crate::ps::{self, ParamSets, PocType, Sps};
use crate::slice::{self, Mmco, RefMarking, SliceHeader, SliceType};
use crate::transform::{self, LevelScale};
use crate::{Info, Limits, Options, Picture, deblock, mb};

/// The slice header fields that 7.4.1.2.4 compares to find the first slice of a new picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PicId {
    frame_num: u32,
    pps_id: u8,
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
            non_ref: nal_ref_idc == 0,
            idr: h.idr,
            idr_pic_id: h.idr_pic_id,
            poc_lsb: h.pic_order_cnt_lsb,
            delta_bottom: h.delta_pic_order_cnt_bottom,
            delta: h.delta_pic_order_cnt,
        }
    }
}

/// The prev* variables of 8.2.1 carried from picture to picture.
#[derive(Debug, Default)]
struct PocState {
    /// prevPicOrderCntMsb and prevPicOrderCntLsb (type 0): of the previous reference picture.
    prev_msb: i64,
    prev_lsb: i64,
    /// prevFrameNumOffset and prevFrameNum (types 1 and 2): of the previous picture.
    prev_frame_num_offset: i64,
    prev_frame_num: i64,
}

impl PocState {
    /// PicOrderCnt (8-1) of the frame whose first slice header is `h`, and the prev* update for
    /// the next picture. With `mmco5` the value is the one after the reset of 8.2.1 (0).
    fn next(&mut self, h: &SliceHeader, sps: &Sps, nal_ref_idc: u8, mmco5: bool) -> Result<i32> {
        let is_ref = nal_ref_idc != 0;
        let frame_num = i64::from(h.frame_num);
        let max_frame_num = 1i64 << sps.log2_max_frame_num;
        // 8-6 and 8-11.
        let frame_num_offset = if h.idr {
            0
        } else if self.prev_frame_num > frame_num {
            self.prev_frame_num_offset.saturating_add(max_frame_num)
        } else {
            self.prev_frame_num_offset
        };
        let (top, bottom) = match &sps.poc {
            PocType::Lsb { log2_max_lsb } => {
                // 8.2.1.1.
                let max = 1i64 << *log2_max_lsb;
                let (prev_msb, prev_lsb) = if h.idr {
                    (0, 0)
                } else {
                    (self.prev_msb, self.prev_lsb)
                };
                let lsb = i64::from(h.pic_order_cnt_lsb);
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max / 2 {
                    prev_msb.saturating_add(max)
                } else if lsb > prev_lsb && lsb - prev_lsb > max / 2 {
                    prev_msb.saturating_sub(max)
                } else {
                    prev_msb
                };
                let top = msb.saturating_add(lsb);
                let bottom = top.saturating_add(i64::from(h.delta_pic_order_cnt_bottom));
                if is_ref {
                    // After mmco5: TopFieldOrderCnt of the picture after the reset.
                    (self.prev_msb, self.prev_lsb) = if mmco5 {
                        (0, top.saturating_sub(top.min(bottom)))
                    } else {
                        (msb, lsb)
                    };
                }
                (top, bottom)
            }
            PocType::Cycle {
                offset_for_non_ref_pic: non_ref,
                offset_for_top_to_bottom_field: t2b,
                offset_for_ref_frame: cycle,
                ..
            } => {
                // 8.2.1.2. The cycle has at most 255 entries.
                let n = cycle.len() as i64;
                let mut abs = if n != 0 {
                    frame_num_offset.saturating_add(frame_num)
                } else {
                    0
                };
                if !is_ref && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0i64;
                if abs > 0 {
                    let cycles = (abs - 1).checked_div(n).unwrap_or(0);
                    let in_cycle = (abs - 1).checked_rem(n).unwrap_or(0);
                    let per_cycle: i64 = cycle.iter().map(|&v| i64::from(v)).sum();
                    expected = cycles.saturating_mul(per_cycle);
                    for &v in cycle.iter().take(in_cycle as usize + 1) {
                        expected = expected.saturating_add(i64::from(v));
                    }
                }
                if !is_ref {
                    expected = expected.saturating_add(i64::from(*non_ref));
                }
                let [d0, d1] = h.delta_pic_order_cnt;
                let top = expected.saturating_add(i64::from(d0));
                let bottom = top.saturating_add(i64::from(*t2b) + i64::from(d1));
                (top, bottom)
            }
            PocType::Frame => {
                // 8.2.1.3.
                let t = frame_num_offset.saturating_add(frame_num);
                let t = if h.idr {
                    0
                } else if is_ref {
                    t.saturating_mul(2)
                } else {
                    t.saturating_mul(2).saturating_sub(1)
                };
                (t, t)
            }
        };
        // 7.4.3: after mmco5 the picture is inferred to have had frame_num 0, and the next
        // prevFrameNumOffset is 0.
        (self.prev_frame_num, self.prev_frame_num_offset) = if mmco5 {
            (0, 0)
        } else {
            (frame_num, frame_num_offset)
        };
        if mmco5 {
            return Ok(0);
        }
        i32::try_from(top.min(bottom)).map_err(|_| Error::InvalidData("picture order count"))
    }
}

/// The picture under construction.
struct Current<'l> {
    frame: Frame<'l>,
    id: PicId,
    info: Info,
    /// Sps::crop.
    crop: [u32; 4],
    scale: LevelScale,
    poc: i32,
    /// Slices decoded so far; the number of the next one.
    slices: u32,
    mmco5: bool,
}

/// Decodes NAL units in decoding order into pictures in output order.
pub(crate) struct Decoder<'l> {
    ledger: &'l Ledger,
    limits: Limits,
    options: Options,
    sets: ParamSets,
    poc: PocState,
    cur: Option<Current<'l>>,
    /// Pictures started (`Limits::max_pictures`).
    count: usize,
    /// Finished pictures of the current IDR period, in decoding order.
    pending: Vec<Picture>,
    /// Pictures in output order.
    out: Vec<Picture>,
}

impl<'l> Decoder<'l> {
    pub(crate) fn new(ledger: &'l Ledger, limits: &Limits, options: &Options) -> Self {
        Self {
            ledger,
            limits: *limits,
            options: *options,
            sets: ParamSets::default(),
            poc: PocState::default(),
            cur: None,
            count: 0,
            pending: Vec::new(),
            out: Vec::new(),
        }
    }

    /// Decodes one NAL unit.
    pub(crate) fn push_nal(&mut self, nal: &Nal<'_>) -> Result<()> {
        // 7.4.1.2.3: SEI, SPS, PPS, access unit delimiter, end of sequence and end of stream
        // follow the last slice of a picture.
        if (6..=11).contains(&nal.kind) {
            self.finish_picture()?;
        }
        match nal.kind {
            1 | 5 => self.slice(nal),
            2..=4 => Err(Error::Unsupported("data partitioning")),
            7 => {
                let (_held, rbsp) = nal::unescape(nal.payload, self.ledger)?;
                let sps = ps::parse_sps(&rbsp, &self.limits)?;
                self.sets.set_sps(sps, self.ledger)
            }
            8 => {
                let (_held, rbsp) = nal::unescape(nal.payload, self.ledger)?;
                let pps = ps::parse_pps(&rbsp)?;
                self.sets.set_pps(pps, self.ledger)
            }
            _ => Ok(()),
        }
    }

    /// Finishes the last picture when `complete` (drops it otherwise, after an error), then
    /// appends every finished picture to `out` in output order.
    pub(crate) fn finish(mut self, complete: bool, out: &mut Vec<Picture>) -> Result<()> {
        let mut r = Ok(());
        if complete {
            r = self.finish_picture();
        }
        self.flush();
        out.append(&mut self.out);
        r
    }

    fn slice(&mut self, nal: &Nal<'_>) -> Result<()> {
        let (_held, rbsp) = nal::unescape(nal.payload, self.ledger)?;
        let h = slice::parse(&rbsp, nal.ref_idc, nal.kind, &self.sets)?;
        if h.redundant_pic_cnt > 0 {
            // A redundant coded picture may be ignored; the primary one is decoded.
            return Ok(());
        }
        let pps = self.sets.pps(h.pps_id).ok_or(MISSING_PPS)?;
        if pps.cabac {
            return Err(Error::Unsupported("CABAC"));
        }
        if pps.transform_8x8_mode {
            return Err(Error::Unsupported("transform_8x8_mode_flag"));
        }
        if h.slice_type != SliceType::I {
            return Err(Error::Unsupported("P and B slices"));
        }
        let id = PicId::new(&h, nal.ref_idc);
        let same = self.cur.as_ref().is_some_and(|c| c.id == id);
        if h.first_mb_in_slice == 0 || !same {
            self.finish_picture()?;
            self.start_picture(&h, id, nal.ref_idc)?;
        }
        let Some(cur) = self.cur.as_mut() else {
            return Err(Error::InvalidData("slice without a picture"));
        };
        let pps = self.sets.pps(h.pps_id).ok_or(MISSING_PPS)?;
        let mut r = BitReader::new(&rbsp);
        r.skip(h.header_bits)?;
        let ctx = mb::SliceCtx {
            header: &h,
            pps,
            slice_num: cur.slices,
            scale: &cur.scale,
        };
        mb::decode_slice(&mut r, &ctx, &mut cur.frame)?;
        cur.slices = cur.slices.saturating_add(1);
        Ok(())
    }

    fn start_picture(&mut self, h: &SliceHeader, id: PicId, nal_ref_idc: u8) -> Result<()> {
        self.count = self.count.saturating_add(1);
        if self.count > self.limits.max_pictures {
            return Err(Error::PictureLimit);
        }
        let pps = self.sets.pps(h.pps_id).ok_or(MISSING_PPS)?;
        let sps = self.sets.sps(pps.sps_id).ok_or(MISSING_SPS)?;
        // mmco5 is repeated in every slice header of the picture (7.4.3.3).
        let mmco5 = match &h.marking {
            Some(RefMarking::Adaptive(ops)) => ops.contains(&Mmco::ClearAll),
            _ => false,
        };
        let poc = self.poc.next(h, sps, nal_ref_idc, mmco5)?;
        self.cur = Some(Current {
            frame: Frame::new(sps.width_mbs, sps.height_mbs, self.ledger)?,
            id,
            info: sps.info(),
            crop: sps.crop,
            scale: transform::level_scale(&pps.scaling_matrix(sps)),
            poc,
            slices: 0,
            mmco5,
        });
        Ok(())
    }

    /// Deblocks, crops and queues the picture under construction, if any.
    fn finish_picture(&mut self) -> Result<()> {
        let Some(mut cur) = self.cur.take() else {
            return Ok(());
        };
        if self.options.deblocking {
            deblock::deblock_frame(&mut cur.frame);
        }
        let (info, crop, poc) = (&cur.info, cur.crop, cur.poc);
        let pic = cur.frame.output(info, crop, poc, self.ledger)?;
        if cur.id.idr || cur.mmco5 {
            self.flush();
        }
        self.pending.push(pic);
        Ok(())
    }

    /// Outputs the pending pictures in POC order (stable: equal POCs keep decoding order).
    fn flush(&mut self) {
        self.pending.sort_by_key(|p| p.poc);
        self.out.append(&mut self.pending);
    }
}

const MISSING_PPS: Error = Error::InvalidData("slice of a missing PPS");
const MISSING_SPS: Error = Error::InvalidData("PPS of a missing SPS");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ps::tests::sps_rbsp;

    fn header(idr: bool, frame_num: u32, lsb: u32) -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::I,
            pps_id: 0,
            idr,
            frame_num,
            idr_pic_id: 0,
            pic_order_cnt_lsb: lsb,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0; 2],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred: false,
            num_ref_idx_active: [0; 2],
            ref_pic_list_modification: [Vec::new(), Vec::new()],
            pred_weights: None,
            marking: None,
            cabac_init_idc: 0,
            slice_qp: 26,
            disable_deblocking_filter_idc: 0,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            header_bits: 0,
        }
    }

    fn sps(poc_type: u32) -> Sps {
        let rbsp = sps_rbsp(66, poc_type, (1, 1), true, None, |_| {});
        ps::parse_sps(&rbsp, &Limits::default()).unwrap()
    }

    #[test]
    fn poc_type_0_wraps_the_lsb() {
        // 6-bit lsb: MaxPicOrderCntLsb 64.
        let sps = sps(0);
        let mut s = PocState::default();
        assert_eq!(s.next(&header(true, 0, 0), &sps, 3, false).unwrap(), 0);
        assert_eq!(s.next(&header(false, 1, 4), &sps, 2, false).unwrap(), 4);
        // A non-reference picture does not move prevPicOrderCnt.
        assert_eq!(s.next(&header(false, 2, 2), &sps, 0, false).unwrap(), 2);
        // lsb 62 after prev lsb 4: 62 - 4 > 32, so PicOrderCntMsb is -64 (8-3).
        assert_eq!(s.next(&header(false, 2, 62), &sps, 1, false).unwrap(), -2);
    }

    #[test]
    fn poc_type_2_follows_decoding_order() {
        // 4-bit frame_num: MaxFrameNum 16.
        let sps = sps(2);
        let mut s = PocState::default();
        assert_eq!(s.next(&header(true, 0, 0), &sps, 3, false).unwrap(), 0);
        assert_eq!(s.next(&header(false, 1, 0), &sps, 2, false).unwrap(), 2);
        assert_eq!(s.next(&header(false, 2, 0), &sps, 0, false).unwrap(), 3);
        assert_eq!(s.next(&header(false, 2, 0), &sps, 1, false).unwrap(), 4);
        // frame_num wraps: FrameNumOffset 16, so 2 * (16 + 0).
        assert_eq!(s.next(&header(false, 0, 0), &sps, 1, false).unwrap(), 32);
    }

    #[test]
    fn mmco5_resets_the_order_count() {
        let sps = sps(0);
        let mut s = PocState::default();
        s.next(&header(true, 0, 0), &sps, 3, false).unwrap();
        assert_eq!(s.next(&header(false, 1, 10), &sps, 2, true).unwrap(), 0);
        // After the reset prevPicOrderCntMsb is 0 and prevPicOrderCntLsb the picture's
        // tempPicOrderCnt (0 for a frame whose bottom field is not before the top).
        assert_eq!(s.next(&header(false, 1, 6), &sps, 2, false).unwrap(), 6);
    }

    #[test]
    fn a_new_picture_is_detected_by_the_7_4_1_2_4_fields() {
        let a = PicId::new(&header(false, 3, 8), 1);
        assert_eq!(a, PicId::new(&header(false, 3, 8), 2));
        assert_ne!(a, PicId::new(&header(false, 4, 8), 1));
        assert_ne!(a, PicId::new(&header(false, 3, 9), 1));
        assert_ne!(a, PicId::new(&header(false, 3, 8), 0));
        assert_ne!(a, PicId::new(&header(true, 3, 8), 1));
    }
}
