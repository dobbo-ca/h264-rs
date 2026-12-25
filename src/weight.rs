//! Prediction weights (8.4.3) for weighted sample prediction (8.4.2.3): explicit weights from
//! pred_weight_table (P slices with weighted_pred_flag, B slices with weighted_bipred_idc 1),
//! implicit weights from POC distances (B slices with weighted_bipred_idc 2), and
//! DistScaleFactor (8-197, 8-198, 8-201, 8-202), which temporal direct (mvpred.rs) shares.

use crate::mb::SliceCtx;
use crate::slice::{SliceType, WeightEntry};

/// logWDC, w0C / w1C and o0C / o1C (8.4.3) of luma, Cb and Cr for one partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Weights {
    /// logWD of Y, Cb, Cr: luma_log2_weight_denom / chroma_log2_weight_denom (0..=7) when
    /// explicit, 5 when implicit.
    pub log_wd: [u32; 3],
    /// `[w0, w1]` of Y, Cb, Cr: explicit -128..=127 (or 2^logWD where the flag was 0), implicit
    /// 64 - (DistScaleFactor >> 2) and DistScaleFactor >> 2, or 32 and 32.
    pub w: [[i32; 2]; 3],
    /// `[o0, o1]` of Y, Cb, Cr: the coded offsets (-128..=127, 8-bit video), 0 when implicit.
    pub o: [[i32; 2]; 3],
}

/// The weights of a partition of slice `s` with refIdxL0 / refIdxL1 `ref_idx` (-1 where
/// predFlagLX is 0), or None when 8.4.2.3 selects default weighted prediction (8.4.2.3.1):
///
/// - P slice: explicit when `s.pps.weighted_pred`, else None.
/// - B slice: `s.pps.weighted_bipred_idc` 0 None; 1 explicit; 2 implicit when both indices are
///   >= 0, else None.
/// - Explicit (8-288..8-297): from `s.header.pred_weights` (`lists[X][refIdxLX]`), the entry of
///   an unused list left as 0.
/// - Implicit (8-277..8-283): logWD 5, offsets 0; pic0 = `s.refs[refIdxL0]`, pic1 =
///   `s.refs_l1[refIdxL1]`, currPicOrField POC `s.poc`. w0 = w1 = 32 when DiffPicOrderCnt(pic1,
///   pic0) is 0, either picture is long-term, or DistScaleFactor >> 2 is outside -64..=128;
///   else w0 = 64 - (DistScaleFactor >> 2), w1 = DistScaleFactor >> 2 (the same for Y, Cb, Cr).
/// - An index with no table entry or no picture gives None (mb.rs has rejected it before).
pub(crate) fn weights(s: &SliceCtx<'_>, ref_idx: [i8; 2]) -> Option<Weights> {
    let [r0, r1] = ref_idx.map(|r| usize::try_from(r).ok());
    match s.header.slice_type {
        SliceType::P if s.pps.weighted_pred && r0.is_some() => explicit(s, r0, r1),
        SliceType::B => match s.pps.weighted_bipred_idc {
            1 if r0.is_some() || r1.is_some() => explicit(s, r0, r1),
            2 => implicit(s, r0?, r1?),
            _ => None,
        },
        _ => None,
    }
}

/// Explicit mode (8-288..8-297) for the used lists `r0` / `r1`.
fn explicit(s: &SliceCtx<'_>, r0: Option<usize>, r1: Option<usize>) -> Option<Weights> {
    let pw = s.header.pred_weights.as_ref()?;
    let entry = |list: usize, r: Option<usize>| match r {
        None => Some(None),
        Some(i) => Some(Some(pw.lists.get(list)?.get(i)?)),
    };
    let (e0, e1) = (entry(0, r0)?, entry(1, r1)?);
    // (weight, offset) of component `c` (0 Y, 1 Cb, 2 Cr); 0 for an unused list.
    let pick = |c: usize, e: Option<&WeightEntry>| {
        e.map_or((0, 0), |e| match c {
            0 => (e.luma_weight, e.luma_offset),
            1 => (e.chroma_weight[0], e.chroma_offset[0]),
            _ => (e.chroma_weight[1], e.chroma_offset[1]),
        })
    };
    let wo = [0, 1, 2].map(|c| (pick(c, e0), pick(c, e1)));
    let c = pw.chroma_log2_denom;
    Some(Weights {
        log_wd: [pw.luma_log2_denom, c, c],
        w: wo.map(|(a, b)| [a.0, b.0]),
        o: wo.map(|(a, b)| [a.1, b.1]),
    })
}

/// Implicit mode (8-277..8-283) for refIdxL0 `i0` and refIdxL1 `i1`.
fn implicit(s: &SliceCtx<'_>, i0: usize, i1: usize) -> Option<Weights> {
    let p0 = s.refs.get(i0)?.as_ref()?;
    let p1 = s.refs_l1.get(i1)?.as_ref()?;
    let dsf = dist_scale_factor(s.poc, p0.poc(), p1.poc()).map(|d| d >> 2);
    let (w0, w1) = match dsf {
        Some(d) if !p0.long_term && !p1.long_term && (-64..=128).contains(&d) => (64 - d, d),
        _ => (32, 32),
    };
    Some(Weights {
        log_wd: [5; 3],
        w: [[w0, w1]; 3],
        o: [[0; 2]; 3],
    })
}

/// DistScaleFactor (8-197, 8-198) for the POCs of currPicOrField `cur`, pic0 `poc0` and pic1
/// `poc1`: tb = Clip3(-128, 127, cur - poc0) (8-201), td = Clip3(-128, 127, poc1 - poc0)
/// (8-202), tx = (16384 + Abs(td / 2)) / td, Clip3(-1024, 1023, (tb * tx + 32) >> 6). None when
/// td is 0 (DiffPicOrderCnt(pic1, pic0) == 0), where both callers fall back. The differences
/// are taken in i64, so any POCs work; `/` truncates toward zero and `>>` is arithmetic, as in
/// the spec.
pub(crate) fn dist_scale_factor(cur: i32, poc0: i32, poc1: i32) -> Option<i32> {
    let clip = |d: i64| d.clamp(-128, 127) as i32;
    let tb = clip(i64::from(cur) - i64::from(poc0));
    let td = clip(i64::from(poc1) - i64::from(poc0));
    if td == 0 {
        return None;
    }
    let tx = (16384 + (td / 2).abs()) / td;
    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{Frame, RefPic};
    use crate::ledger::Ledger;
    use crate::mbaff::FieldSlice;
    use crate::poc::tests::header;
    use crate::ps::{ScalingMatrix, parse_pps, tests::pps_rbsp};
    use crate::slice::PredWeights;
    use crate::transform::level_scale;
    use std::sync::Arc;

    #[test]
    fn dist_scale_factor_follows_8_197_and_8_198() {
        // tb 1, td 2: tx = 16385 / 2 = 8192, (8192 + 32) >> 6 = 128.
        assert_eq!(dist_scale_factor(1, 0, 2), Some(128));
        // tb 2, td 6: tx = 16387 / 6 = 2731, (5462 + 32) >> 6 = 85.
        assert_eq!(dist_scale_factor(2, 0, 6), Some(85));
        // tb -2, td -4: tx = 16386 / -4 = -4096 (toward zero), (8192 + 32) >> 6 = 128.
        assert_eq!(dist_scale_factor(0, 2, -2), Some(128));
        // tb -1, td 2: (-8192 + 32) >> 6 = -128 (arithmetic shift).
        assert_eq!(dist_scale_factor(-1, 0, 2), Some(-128));
        // tb clipped to 127, td 1: 127 * 16384 >> 6 = 32512, clipped to 1023.
        assert_eq!(dist_scale_factor(i32::MAX, 0, 1), Some(1023));
        // tb 127, td -1: tx = -16384, (-2080768 + 32) >> 6 = -32512, clipped to -1024.
        assert_eq!(dist_scale_factor(i32::MAX, 0, -1), Some(-1024));
        // DiffPicOrderCnt(pic1, pic0) == 0.
        assert_eq!(dist_scale_factor(7, 5, 5), None);
    }

    fn frame() -> Frame {
        let l = Arc::new(Ledger::default());
        l.reset(1 << 20).unwrap();
        Frame::new(1, 1, &l).unwrap()
    }

    /// A slice of `slice_type` at POC `poc` with one reference in each list, `(poc, long_term)`
    /// of `l0` and `l1`, and calls `f` on its context.
    fn run<R>(
        (slice_type, weighted_pred, bipred_idc): (SliceType, bool, u8),
        pred_weights: Option<PredWeights>,
        poc: i32,
        (l0, l1): ((i32, bool), (i32, bool)),
        f: impl FnOnce(&SliceCtx<'_>) -> R,
    ) -> R {
        let mut pps = parse_pps(&pps_rbsp((0, 3), false, 0, weighted_pred, |_| {})).unwrap();
        pps.weighted_bipred_idc = bipred_idc;
        let mut h = header(false, 0, 0);
        h.slice_type = slice_type;
        h.pred_weights = pred_weights;
        let scale = level_scale(&ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let (fa, fb) = (frame(), frame());
        let rp = |id, frame, (poc, long_term)| {
            Some(RefPic {
                id,
                frame,
                field_poc: [poc; 2],
                long_term,
            })
        };
        let refs = [rp(0, &fa, l0)];
        let refs_l1 = [rp(1, &fb, l1)];
        let s = SliceCtx {
            header: &h,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            scale8: &[[[0; 64]; 6]; 2],
            refs: &refs,
            refs_l1: &refs_l1,
            poc,
            direct_8x8_inference: true,
        };
        f(&s)
    }

    fn entry(k: i32) -> WeightEntry {
        WeightEntry {
            luma_weight: k,
            luma_offset: -k,
            chroma_weight: [k + 1, k + 2],
            chroma_offset: [k + 3, -k - 4],
        }
    }

    /// Two entries per list: list 0 k = 10, 11, list 1 k = 20, 21; luma denom 4, chroma 3.
    fn table() -> Option<PredWeights> {
        Some(PredWeights {
            luma_log2_denom: 4,
            chroma_log2_denom: 3,
            lists: [vec![entry(10), entry(11)], vec![entry(20), entry(21)]],
        })
    }

    #[test]
    fn explicit_p_weights_come_from_the_table() {
        let none = ((0, false), (0, false));
        let got = run((SliceType::P, true, 0), table(), 4, none, |s| {
            weights(s, [1, -1])
        });
        let want = Weights {
            log_wd: [4, 3, 3],
            w: [[11, 0], [12, 0], [13, 0]],
            o: [[-11, 0], [14, 0], [-15, 0]],
        };
        assert_eq!(got, Some(want));
        // weighted_pred_flag 0, an index past the table, no list-0 use: default.
        let off = run((SliceType::P, false, 0), table(), 4, none, |s| {
            weights(s, [0, -1])
        });
        assert_eq!(off, None);
        let far = run((SliceType::P, true, 0), table(), 4, none, |s| {
            weights(s, [2, -1])
        });
        assert_eq!(far, None);
        let no_table = run((SliceType::P, true, 0), None, 4, none, |s| {
            weights(s, [0, -1])
        });
        assert_eq!(no_table, None);
        let i = run((SliceType::I, true, 1), table(), 4, none, |s| {
            weights(s, [0, -1])
        });
        assert_eq!(i, None);
    }

    #[test]
    fn explicit_b_weights_use_both_lists_or_one() {
        let none = ((0, false), (0, false));
        let both = run((SliceType::B, false, 1), table(), 4, none, |s| {
            weights(s, [0, 1])
        });
        let want = Weights {
            log_wd: [4, 3, 3],
            w: [[10, 21], [11, 22], [12, 23]],
            o: [[-10, -21], [13, 24], [-14, -25]],
        };
        assert_eq!(both, Some(want));
        let l1 = run((SliceType::B, false, 1), table(), 4, none, |s| {
            weights(s, [-1, 0])
        });
        assert_eq!(l1.map(|w| (w.w[0], w.o[0])), Some(([0, 20], [0, -20])));
        let neither = run((SliceType::B, false, 1), table(), 4, none, |s| {
            weights(s, [-1, -1])
        });
        assert_eq!(neither, None);
        // weighted_bipred_idc 0, and 2 with one list: default.
        let idc0 = run((SliceType::B, true, 0), table(), 4, none, |s| {
            weights(s, [0, 0])
        });
        assert_eq!(idc0, None);
        let idc2 = run((SliceType::B, true, 2), table(), 4, none, |s| {
            weights(s, [0, -1])
        });
        assert_eq!(idc2, None);
    }

    /// The implicit `w` of Y for the POCs, `(cur, pic0, pic1)`, and long-term flags.
    fn implicit_w(cur: i32, p0: i32, p1: i32, long: (bool, bool)) -> Option<Weights> {
        let l = ((p0, long.0), (p1, long.1));
        run((SliceType::B, false, 2), None, cur, l, |s| {
            weights(s, [0, 0])
        })
    }

    #[test]
    fn implicit_weights_follow_8_280_to_8_283() {
        let w = |w0, w1| {
            Some(Weights {
                log_wd: [5; 3],
                w: [[w0, w1]; 3],
                o: [[0; 2]; 3],
            })
        };
        // DistScaleFactor 64 >> 2 = 16.
        assert_eq!(implicit_w(1, 0, 4, (false, false)), w(48, 16));
        // DistScaleFactor 128 >> 2 = 32.
        assert_eq!(implicit_w(2, 0, 4, (false, false)), w(32, 32));
        // Long-term pictures, DiffPicOrderCnt 0: 32 and 32.
        assert_eq!(implicit_w(1, 0, 4, (true, false)), w(32, 32));
        assert_eq!(implicit_w(1, 0, 4, (false, true)), w(32, 32));
        assert_eq!(implicit_w(1, 4, 4, (false, false)), w(32, 32));
        // 1023 >> 2 = 255 > 128 and -1024 >> 2 = -256 < -64.
        assert_eq!(implicit_w(10, 0, 1, (false, false)), w(32, 32));
        assert_eq!(implicit_w(-10, 0, 1, (false, false)), w(32, 32));
        // The bounds are inside: 512 >> 2 = 128 and -256 >> 2 = -64.
        assert_eq!(implicit_w(2, 0, 1, (false, false)), w(-64, 128));
        assert_eq!(implicit_w(-1, 0, 1, (false, false)), w(128, -64));
        // Extreme POCs do not overflow.
        assert!(implicit_w(i32::MIN, i32::MAX, 0, (false, false)).is_some());
    }

    #[test]
    fn implicit_weights_in_fields_take_the_order_count_of_each_field() {
        // The two fields of one frame, POCs 0 and 8 (parity 1 and 2), from a field of POC 2. As
        // a frame both would have POC 0.
        let pair = frame();
        let field = |parity| {
            Some(RefPic {
                id: parity,
                frame: &pair,
                field_poc: [0, 8],
                long_term: false,
            })
        };
        let luma = |l0, l1| {
            let none = ((0, false), (0, false));
            run((SliceType::B, false, 2), None, 2, none, |s| {
                let (refs, refs_l1) = ([field(l0)], [field(l1)]);
                let s = SliceCtx {
                    refs: &refs,
                    refs_l1: &refs_l1,
                    ..*s
                };
                weights(&s, [0, 0]).map(|w| w.w[0])
            })
        };
        // tb 2, td 8: DistScaleFactor 64.
        assert_eq!(luma(1, 2), Some([48, 16]));
        // tb -6, td -8: DistScaleFactor 192.
        assert_eq!(luma(2, 1), Some([16, 48]));
    }

    /// The weights of a field macroblock of parity `bottom` in the MBAFF slice `s` of a frame
    /// with the field order counts `poc`.
    fn field_weights(
        s: &SliceCtx<'_>,
        poc: [i32; 2],
        bottom: bool,
        ref_idx: [i8; 2],
    ) -> Option<Weights> {
        let view = FieldSlice::new(s, poc, bottom);
        weights(&view.ctx(s), ref_idx)
    }

    #[test]
    fn explicit_weights_of_an_mbaff_field_macroblock_are_those_of_ref_idx_over_2() {
        let none = ((0, false), (0, false));
        run((SliceType::B, false, 1), table(), 4, none, |s| {
            for bottom in [false, true] {
                // 8-284 and 8-285: refIdxL0 3 and refIdxL1 0 use the entries 1 and 0.
                for (field, frame) in [([3, 0], [1, 0]), ([0, 2], [0, 1]), ([2, -1], [1, -1])] {
                    let got = field_weights(s, [0, 0], bottom, field);
                    assert_eq!(got, weights(s, frame), "{bottom} {field:?}");
                }
                // Past twice the table.
                assert_eq!(field_weights(s, [0, 0], bottom, [4, 0]), None);
            }
        });
    }

    #[test]
    fn implicit_weights_of_an_mbaff_field_macroblock_take_field_order_counts() {
        // Frame 0 of list 0 has the field POCs 0 and 8, frame 0 of list 1 16 and 24; the current
        // frame 4 and 12.
        let (a, b) = (frame(), frame());
        let rp = |id, frame, field_poc| {
            Some(RefPic {
                id,
                frame,
                field_poc,
                long_term: false,
            })
        };
        let none = ((0, false), (0, false));
        run((SliceType::B, false, 2), None, 4, none, |s| {
            let (refs, refs_l1) = ([rp(0, &a, [0, 8])], [rp(4, &b, [16, 24])]);
            let s = SliceCtx {
                refs: &refs,
                refs_l1: &refs_l1,
                ..*s
            };
            let w = |w0, w1| {
                Some(Weights {
                    log_wd: [5; 3],
                    w: [[w0, w1]; 3],
                    o: [[0; 2]; 3],
                })
            };
            // A frame macroblock: POC 4 between frames of POC 0 and 16.
            assert_eq!(weights(&s, [0, 0]), w(48, 16));
            let field = |bottom, ref_idx| field_weights(&s, [4, 12], bottom, ref_idx);
            // The top field, POC 4: refIdx 0 is the top field of the frame, 1 the bottom one.
            assert_eq!(field(false, [0, 0]), w(48, 16));
            assert_eq!(field(false, [1, 0]), w(96, -32));
            assert_eq!(field(false, [0, 1]), w(54, 10));
            // The bottom field, POC 12: the same parity is the bottom field.
            assert_eq!(field(true, [0, 0]), w(48, 16));
            assert_eq!(field(true, [1, 1]), w(16, 48));
        });
    }
}
