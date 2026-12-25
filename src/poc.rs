//! Picture order count of frames and fields (8.2.1): types 0, 1 and 2, and the prev* state
//! carried from picture to picture, including the reset after
//! memory_management_control_operation 5.

use crate::error::{Error, Result};
use crate::ps::{PocType, Sps};
use crate::slice::SliceHeader;

/// The prev* variables of 8.2.1 carried from picture to picture.
#[derive(Debug, Default)]
pub(crate) struct PocState {
    /// prevPicOrderCntMsb and prevPicOrderCntLsb (type 0): of the previous reference picture.
    prev_msb: i64,
    prev_lsb: i64,
    /// prevFrameNumOffset and prevFrameNum (types 1 and 2): of the previous picture.
    prev_frame_num_offset: i64,
    prev_frame_num: i64,
}

impl PocState {
    /// [TopFieldOrderCnt, BottomFieldOrderCnt] of the picture whose first slice header is `h`,
    /// and the prev* update for the next picture. A field has only its own value, given in both
    /// places, so the minimum is PicOrderCnt (8-1) for a frame and a field alike. With `mmco5`
    /// the values are still those the picture is decoded with (temporal direct and implicit
    /// weights use them); `Dpb::finish_picture` applies the reset of 8.2.1 when it stores the
    /// picture.
    pub(crate) fn next(
        &mut self,
        h: &SliceHeader,
        sps: &Sps,
        nal_ref_idc: u8,
        mmco5: bool,
    ) -> Result<[i32; 2]> {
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
        // 8-4, 8-5, 8-10 and 8-13: a field has the value of its own parity only.
        let (top, bottom) = match h.parity() {
            1 => (top, top),
            2 => (bottom, bottom),
            _ => (top, bottom),
        };
        let fit = |v| i32::try_from(v).map_err(|_| Error::InvalidData("picture order count"));
        Ok([fit(top)?, fit(bottom)?])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Limits;
    use crate::ps::{self, tests::sps_rbsp};
    use crate::slice::SliceType;

    /// The header of a slice with the given idr flag, frame_num and pic_order_cnt_lsb.
    pub(crate) fn header(idr: bool, frame_num: u32, lsb: u32) -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::I,
            pps_id: 0,
            idr,
            frame_num,
            field_pic: false,
            bottom_field: false,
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
        assert_eq!(s.next(&header(true, 0, 0), &sps, 3, false).unwrap(), [0; 2]);
        assert_eq!(
            s.next(&header(false, 1, 4), &sps, 2, false).unwrap(),
            [4; 2]
        );
        // A non-reference picture does not move prevPicOrderCnt.
        assert_eq!(
            s.next(&header(false, 2, 2), &sps, 0, false).unwrap(),
            [2; 2]
        );
        // lsb 62 after prev lsb 4: 62 - 4 > 32, so PicOrderCntMsb is -64 (8-3).
        assert_eq!(
            s.next(&header(false, 2, 62), &sps, 1, false).unwrap(),
            [-2; 2]
        );
    }

    #[test]
    fn poc_type_2_follows_decoding_order() {
        // 4-bit frame_num: MaxFrameNum 16.
        let sps = sps(2);
        let mut s = PocState::default();
        assert_eq!(s.next(&header(true, 0, 0), &sps, 3, false).unwrap(), [0; 2]);
        assert_eq!(
            s.next(&header(false, 1, 0), &sps, 2, false).unwrap(),
            [2; 2]
        );
        assert_eq!(
            s.next(&header(false, 2, 0), &sps, 0, false).unwrap(),
            [3; 2]
        );
        assert_eq!(
            s.next(&header(false, 2, 0), &sps, 1, false).unwrap(),
            [4; 2]
        );
        // frame_num wraps: FrameNumOffset 16, so 2 * (16 + 0).
        assert_eq!(
            s.next(&header(false, 0, 0), &sps, 1, false).unwrap(),
            [32; 2]
        );
    }

    #[test]
    fn mmco5_resets_the_order_count() {
        let sps = sps(0);
        let mut s = PocState::default();
        s.next(&header(true, 0, 0), &sps, 3, false).unwrap();
        assert_eq!(
            s.next(&header(false, 1, 10), &sps, 2, true).unwrap(),
            [10; 2]
        );
        // After the reset prevPicOrderCntMsb is 0 and prevPicOrderCntLsb the picture's
        // tempPicOrderCnt (0 for a frame whose bottom field is not before the top).
        assert_eq!(
            s.next(&header(false, 1, 6), &sps, 2, false).unwrap(),
            [6; 2]
        );
    }

    /// [`header`] of a top or bottom field.
    fn field(bottom: bool, idr: bool, frame_num: u32, lsb: u32) -> SliceHeader {
        let mut h = header(idr, frame_num, lsb);
        h.field_pic = true;
        h.bottom_field = bottom;
        h
    }

    #[test]
    fn poc_type_0_gives_a_field_its_own_value() {
        let sps = sps(0);
        let mut s = PocState::default();
        // An IDR pair with equal field order counts (8-4, 8-5).
        let h = field(false, true, 0, 0);
        assert_eq!(s.next(&h, &sps, 3, false).unwrap(), [0; 2]);
        let h = field(true, false, 0, 0);
        assert_eq!(s.next(&h, &sps, 3, false).unwrap(), [0; 2]);
        let h = field(false, false, 1, 4);
        assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [4; 2]);
        let h = field(true, false, 1, 5);
        assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [5; 2]);
    }

    #[test]
    fn poc_type_1_adds_the_field_offset_to_a_bottom_field() {
        let mut sps = sps(0);
        sps.poc = PocType::Cycle {
            delta_pic_order_always_zero: false,
            offset_for_non_ref_pic: -5,
            offset_for_top_to_bottom_field: 3,
            offset_for_ref_frame: vec![10],
        };
        let mut s = PocState::default();
        let h = field(false, true, 0, 0);
        assert_eq!(s.next(&h, &sps, 3, false).unwrap(), [0; 2]);
        let h = field(true, false, 0, 0);
        assert_eq!(s.next(&h, &sps, 3, false).unwrap(), [3; 2]);
        // 8-10: expectedPicOrderCnt 10, in a frame both deltas apply.
        let mut h = header(false, 1, 0);
        h.delta_pic_order_cnt = [1, 2];
        assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [11, 16]);
        // A field has delta_pic_order_cnt[0] only.
        let mut h = field(true, false, 1, 0);
        h.delta_pic_order_cnt = [1, 0];
        assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [14; 2]);
    }

    #[test]
    fn poc_type_2_gives_both_fields_of_a_pair_the_same_value() {
        let sps = sps(2);
        let mut s = PocState::default();
        for (bottom, idr, frame_num, want) in [
            (false, true, 0, 0),
            (true, false, 0, 0),
            (false, false, 1, 2),
            (true, false, 1, 2),
        ] {
            let h = field(bottom, idr, frame_num, 0);
            assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [want; 2]);
        }
    }

    #[test]
    fn mmco5_in_a_field_or_an_upside_down_frame_sets_prev_lsb() {
        let sps = sps(0);
        for h in [field(false, false, 1, 20), field(true, false, 1, 20)] {
            let mut s = PocState::default();
            s.next(&header(true, 0, 0), &sps, 3, false).unwrap();
            assert_eq!(s.next(&h, &sps, 2, true).unwrap(), [20; 2]);
            // prevPicOrderCntLsb 0: 50 - 0 > 32, so PicOrderCntMsb is -64.
            let h = header(false, 1, 50);
            assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [-14; 2]);
        }
        // Bottom field before the top: prevPicOrderCntLsb is TopFieldOrderCnt after the
        // reset, 20 - 14 = 6, so 37 is within half the range of it.
        let mut s = PocState::default();
        s.next(&header(true, 0, 0), &sps, 3, false).unwrap();
        let mut h = header(false, 1, 20);
        h.delta_pic_order_cnt_bottom = -6;
        assert_eq!(s.next(&h, &sps, 2, true).unwrap(), [20, 14]);
        let h = header(false, 1, 37);
        assert_eq!(s.next(&h, &sps, 2, false).unwrap(), [37; 2]);
    }
}
