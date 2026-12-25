//! MBAFF frames (mb_adaptive_frame_field_flag 1, field_pic_flag 0): neighbouring locations
//! (6.4.12.2, Table 6-4) and what a slice reads through them, the flag a skipped pair infers
//! (7.4.4), and the slice as a field macroblock sees it. [`Frame::mbs`] keeps the raster of the
//! frame: the pair at rows 2k and 2k + 1, top macroblock first.

use crate::frame::{Frame, MbInfo, MbKind, RefPic, blk_at};
use crate::intra::Neighbours;
use crate::mb::{SliceCtx, usable};
use crate::slice::SliceHeader;

/// The record of mbAddrN and (xW, yW) (6.4.12.2) for the location `(xn, yn)` of the macroblock
/// at column `mb_x`, row `mb_y` of `f`, which is a field macroblock with `field`, in blocks of
/// `max_w` x `max_h` samples. None when mbAddrN is not available in slice `slice`; the current
/// macroblock itself, not decoded yet, is not.
pub(crate) fn locate(
    f: &Frame,
    (mb_x, mb_y): (usize, usize),
    field: bool,
    slice: u32,
    (xn, yn): (isize, isize),
    (max_w, max_h): (isize, isize),
) -> Option<(&MbInfo, usize, usize)> {
    let pair_y = mb_y - mb_y % 2;
    let offset = |p: Pair| match p {
        Pair::Cur => (0, 0),
        Pair::A => (-1, 0),
        Pair::B => (0, -2),
        Pair::C => (1, -2),
        Pair::D => (-1, -2),
    };
    // A pair is available when its top macroblock is.
    let x_frame = |p: Pair| {
        let (dx, dy) = offset(p);
        f.avail::<true>(mb_x, pair_y, dx, dy, slice)
            .map(|m| !m.field)
    };
    let max = (max_w, max_h);
    let (pair, bottom, ym) =
        neighbour_location((xn, yn), max, !field, mb_y.is_multiple_of(2), x_frame)?;
    let (dx, dy) = offset(pair);
    let m = f.avail::<true>(mb_x, pair_y, dx, dy + isize::from(bottom), slice)?;
    let xw = usize::try_from(xn.rem_euclid(max_w)).ok()?;
    let yw = usize::try_from(ym.rem_euclid(max_h)).ok()?;
    Some((m, xw, yw))
}

/// The left neighbour of a macroblock for nC (9.2.1) and the CABAC contexts other than those of
/// ref_idx and mvd: the column left of it comes from one or two macroblocks, so this is the record
/// of mbAddrA (6.4.11.1) with the counts, coded_block_flag bits and coded_block_pattern bits of
/// that column gathered into the right column of its blocks. None when the pair to the left is not
/// available.
pub(crate) fn left_column(
    f: &Frame,
    pos: (usize, usize),
    field: bool,
    slice: u32,
) -> Option<MbInfo> {
    let at = |yn: isize, max: isize| locate(f, pos, field, slice, (-1, yn), (max, max));
    let (a, ..) = at(0, 16)?;
    // The DC blocks are those of mbAddrA, as is CodedBlockPatternChroma.
    let mut left = MbInfo {
        cbf: a.cbf & (7 << 24),
        cbp: a.cbp & 0x30,
        ..*a
    };
    let copy = |left: &mut MbInfo, to: usize, from: &MbInfo, i: usize| {
        if let (Some(t), Some(&n)) = (left.total_coeff.get_mut(to), from.total_coeff.get(i)) {
            *t = n;
            left.cbf |= ((from.cbf >> i) & 1) << to;
        }
    };
    for row in 0..4u8 {
        if let Some((m, _, yw)) = at(4 * isize::from(row), 16) {
            let to = blk_at(12, 4 * usize::from(row));
            copy(&mut left, to, m, blk_at(12, yw));
            if row.is_multiple_of(2) {
                // luma8x8BlkIdx 1 or 3.
                left.cbp |= ((m.cbp >> (2 * (yw / 8) + 1)) & 1) << (row + 1);
            }
        }
    }
    for row in 0..2u8 {
        if let Some((m, _, yw)) = at(4 * isize::from(row), 8) {
            // The right chroma block of the row, of Cb and then Cr.
            for c in [16, 20] {
                let to = c + 2 * usize::from(row) + 1;
                copy(&mut left, to, m, c + 2 * (yw / 4) + 1);
            }
        }
    }
    Some(left)
}

/// mbAddrA and mbAddrB as the CABAC contexts of ref_idx_lX (9.3.3.1.1.6) and mvd_lX
/// (9.3.3.1.1.7) read them: records of the right column of A and the bottom row of B, with the
/// vertical mvd of a neighbour of the other kind scaled (9-15, 9-16) and each ref_idx replaced by
/// its condTermFlag, 1 or 0 (9-12, 9-13).
pub(crate) fn motion_neighbours(
    f: &Frame,
    pos: (usize, usize),
    field: bool,
    slice: u32,
) -> [Option<MbInfo>; 2] {
    [false, true].map(|above| -> Option<MbInfo> {
        let at = |i: u8| {
            let n = 4 * isize::from(i);
            let loc = if above { (n, -1) } else { (-1, n) };
            locate(f, pos, field, slice, loc, (16, 16))
        };
        at(0)?;
        let mut view = MbInfo {
            kind: MbKind::Inter,
            ..MbInfo::default()
        };
        for i in 0..4u8 {
            let Some((m, xw, yw)) = at(i) else {
                continue;
            };
            let n = 4 * usize::from(i);
            let to = if above { blk_at(n, 12) } else { blk_at(12, n) };
            let from = blk_at(xw, yw);
            for (dst, src) in [(&mut view.mvd, &m.mvd), (&mut view.mvd_l1, &m.mvd_l1)] {
                if let (Some(dst), Some(&[x, y])) = (dst.get_mut(to), src.get(from)) {
                    let y = match (field, m.field) {
                        (true, false) => y / 2,
                        (false, true) => y.saturating_mul(2),
                        _ => y,
                    };
                    *dst = [x, y];
                }
            }
            // A partition starts at the first row or column of an 8x8 block.
            if !i.is_multiple_of(2) {
                continue;
            }
            let q = from / 4;
            let counts = m.kind == MbKind::Inter && !m.skip && (m.direct >> q) & 1 == 0;
            let above_zero = i8::from(!field && m.field);
            let lists = [
                (&mut view.ref_idx, &m.ref_idx),
                (&mut view.ref_idx_l1, &m.ref_idx_l1),
            ];
            for (dst, src) in lists {
                if let (Some(dst), Some(&r)) = (dst.get_mut(to / 4), src.get(q)) {
                    *dst = i8::from(counts && r > above_zero);
                }
            }
        }
        Some(view)
    })
}

/// What intra prediction (8.3) and Intra4x4PredMode (8.3.1.1) read of the neighbours of a
/// macroblock. A neighbour that constrained_intra_pred_flag hides is not available.
pub(crate) struct Intra<'a> {
    /// Availability; `a` is that of the upper half of the left column.
    pub nb: Neighbours,
    /// Availability of the lower half of the left column.
    pub left_lower: bool,
    /// Availability of p[-1, 7], above left of Intra_8x8 block 2 (8.3.2.2). It is not that of the
    /// left column below it, nor always that of the column above it.
    pub corner: bool,
    /// mbAddrB.
    pub above: Option<&'a MbInfo>,
    /// For each row of 4x4 blocks, the macroblock to the left and the row (yW) in it.
    pub left: [Option<(&'a MbInfo, usize)>; 4],
}

/// [`Intra`] of the macroblock at `pos`. Beside a pair of the other kind, the left column of a
/// frame macroblock alternates between the two field macroblocks, and that of a field macroblock
/// has one frame macroblock per half.
pub(crate) fn intra(
    f: &Frame,
    pos: (usize, usize),
    field: bool,
    slice: u32,
    constrained: bool,
) -> Intra<'_> {
    let at = |x: isize, y: isize| {
        locate(f, pos, field, slice, (x, y), (16, 16)).filter(|(m, ..)| usable(constrained, m))
    };
    // Two adjacent rows meet every macroblock of a half.
    let half = |y: isize| at(-1, y).is_some() && at(-1, y + 1).is_some();
    Intra {
        nb: Neighbours {
            a: half(0),
            b: at(0, -1).is_some(),
            c: at(16, -1).is_some(),
            d: at(-1, -1).is_some(),
        },
        left_lower: half(8),
        corner: at(-1, 7).is_some(),
        above: at(0, -1).map(|(m, ..)| m),
        left: [0, 4, 8, 12].map(|y| at(-1, y).map(|(m, _, yw)| (m, yw))),
    }
}

/// The inferred mb_field_decoding_flag (7.4.4) of the pair whose top macroblock is at `pos`:
/// that of the pair to the left, else of the one above, each in the same slice, else frame.
pub(crate) fn inferred_field(f: &Frame, pos: (usize, usize), slice: u32) -> bool {
    left_and_above(f, pos, slice)
        .next()
        .is_some_and(|m| m.field)
}

/// ctxIdxInc of mb_field_decoding_flag (9.3.3.1.1.2) of the pair whose top macroblock is at
/// `pos`: the number of field pairs among those to the left and above in the same slice.
pub(crate) fn field_flag_inc(f: &Frame, pos: (usize, usize), slice: u32) -> usize {
    left_and_above(f, pos, slice).filter(|m| m.field).count()
}

/// The top macroblocks of the pairs A and B (6.4.10) of the pair at `pos` that are available.
fn left_and_above(
    f: &Frame,
    (mb_x, mb_y): (usize, usize),
    slice: u32,
) -> impl Iterator<Item = &MbInfo> {
    [(-1, 0), (0, -2)]
        .into_iter()
        .filter_map(move |(dx, dy)| f.avail::<true>(mb_x, mb_y, dx, dy, slice))
}

/// What the field macroblocks of one parity change in their slice: a header with
/// field_pic_flag and bottom_field_flag set, twice the reference indices (7.4.5.1) with the
/// explicit weights of refIdx >> 1 (8-284, 8-285), lists of the fields of the listed frames,
/// the same parity first (8.4.2.1), and the order count of that field.
pub(crate) struct FieldSlice<'a> {
    header: SliceHeader,
    lists: [Vec<Option<RefPic<'a>>>; 2],
    poc: i32,
}

impl<'a> FieldSlice<'a> {
    /// The view of the top or, with `bottom`, the bottom field of the slice `s` of a frame whose
    /// field order counts are `field_poc`.
    pub(crate) fn new(s: &SliceCtx<'a>, field_poc: [i32; 2], bottom: bool) -> Self {
        let parity = 1 + u8::from(bottom);
        let mut header = s.header.clone();
        header.field_pic = true;
        header.bottom_field = bottom;
        header.num_ref_idx_active = header.num_ref_idx_active.map(|n| 2 * n);
        if let Some(weights) = &mut header.pred_weights {
            for list in &mut weights.lists {
                *list = list.iter().flat_map(|&e| [e, e]).collect();
            }
        }
        let lists = [s.refs, s.refs_l1].map(|list| {
            list.iter()
                .flat_map(|r| {
                    [parity, 3 - parity].map(|p| {
                        r.map(|r| RefPic {
                            id: (r.id & !3) | p,
                            ..r
                        })
                    })
                })
                .collect()
        });
        let [top, bottom_poc] = field_poc;
        Self {
            header,
            lists,
            poc: if bottom { bottom_poc } else { top },
        }
    }

    /// The context of these field macroblocks in the slice `s`.
    pub(crate) fn ctx<'b>(&'b self, s: &SliceCtx<'b>) -> SliceCtx<'b> {
        let [refs, refs_l1] = &self.lists;
        SliceCtx {
            header: &self.header,
            refs,
            refs_l1,
            poc: self.poc,
            ..*s
        }
    }
}

/// mbAddrX of Table 6-4: the current macroblock pair, or the pair to its left (A), above (B),
/// above right (C) or above left (D) (6.4.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pair {
    Cur,
    A,
    B,
    C,
    D,
}

/// mbAddrN and yM for the luma or chroma location `(xn, yn)` relative to the upper-left sample
/// of the current macroblock, for macroblocks of `max_w` x `max_h` samples (6-31 to 6-33).
/// `frame` is currMbFrameFlag and `top` mbIsTopMbFlag. `x_frame` gives mbAddrXFrameFlag of a
/// neighbouring pair, or None when that pair is not available; it is not asked about
/// [`Pair::Cur`].
///
/// Returns the pair of mbAddrN, whether mbAddrN is its bottom macroblock, and yM; None when
/// mbAddrN is not available. (xW, yW) then follows from (6-36) and (6-37).
pub(crate) fn neighbour_location(
    (xn, yn): (isize, isize),
    (max_w, max_h): (isize, isize),
    frame: bool,
    top: bool,
    x_frame: impl Fn(Pair) -> Option<bool>,
) -> Option<(Pair, bool, isize)> {
    if yn >= max_h || (xn >= max_w && yn >= 0) {
        return None;
    }
    if xn >= 0 && yn >= 0 {
        return Some((Pair::Cur, !top, yn));
    }
    let pair = if yn >= 0 || (xn < 0 && frame && !top) {
        Pair::A
    } else if xn < 0 {
        Pair::D
    } else if frame && !top {
        // Above a bottom frame macroblock is the top one of its pair; above right is nothing.
        return (xn < max_w).then_some((Pair::Cur, false, yn));
    } else if xn < max_w {
        Pair::B
    } else {
        Pair::C
    };
    let x_is_frame = x_frame(pair)?;
    let (bottom, ym) = if yn >= 0 {
        match (frame == x_is_frame, frame) {
            // Both pairs of one kind: the same macroblock of the pair, the same row.
            (true, _) => (!top, yn),
            // A frame macroblock beside a field pair: the rows alternate between the fields.
            (false, true) => (yn % 2 != 0, (yn + if top { 0 } else { max_h }) >> 1),
            // A field macroblock beside a frame pair: every other row of the two macroblocks.
            (false, false) => {
                let row = (yn << 1) + isize::from(!top);
                if yn < max_h / 2 {
                    (false, row)
                } else {
                    (true, row - max_h)
                }
            }
        }
    } else if pair == Pair::A {
        // The bottom frame macroblock, above and left of it.
        if x_is_frame {
            (false, yn)
        } else {
            (true, (yn + max_h) >> 1)
        }
    } else {
        // The pair above (B, C or D).
        match (frame, top, x_is_frame) {
            (false, true, true) => (true, yn.saturating_mul(2)),
            (false, true, false) => (false, yn),
            _ => (true, yn),
        }
    };
    Some((pair, bottom, ym))
}

#[cfg(test)]
mod tests {
    use super::Pair::{A, B, C, Cur, D};
    use super::*;
    use crate::ledger::Ledger;
    use std::sync::Arc;

    /// A frame of 2 x 4 macroblocks with those of `mbs`, `(x, y, kind, field)`, decoded.
    fn decoded(mbs: &[(usize, usize, MbKind, bool)]) -> Frame {
        let l = Arc::new(Ledger::default());
        l.reset(1 << 20).unwrap();
        let mut f = Frame::new(2, 4, &l).unwrap();
        for &(x, y, kind, field) in mbs {
            f.mbs[2 * y + x] = MbInfo {
                kind,
                field,
                ..MbInfo::default()
            };
        }
        f
    }

    #[test]
    fn a_skipped_pair_infers_the_flag_of_the_left_pair_else_of_the_one_above() {
        // Of the pair at (1, 2): left is a frame pair, above a field pair.
        let (i, frame, field) = (MbKind::Inter, false, true);
        let left = [(0, 2, i, frame), (0, 3, i, frame)];
        let above = [(1, 0, i, field), (1, 1, i, field)];
        let both = decoded(&[left, above].concat());
        assert!(!inferred_field(&both, (1, 2), 0));
        assert!(inferred_field(&decoded(&above), (1, 2), 0));
        assert!(!inferred_field(&decoded(&above), (1, 2), 1));
        assert!(!inferred_field(&decoded(&[]), (1, 2), 0));
    }

    #[test]
    fn constrained_intra_sees_the_left_column_of_the_other_kind_of_pair() {
        let (i, p) = (MbKind::I16x16, MbKind::Inter);
        // An intra macroblock over an inter one, as a frame pair left of a field macroblock:
        // only the upper half of its column is there.
        let f = decoded(&[(0, 0, i, false), (0, 1, p, false)]);
        for bottom in [0, 1] {
            let n = intra(&f, (1, bottom), true, 0, true);
            assert_eq!(
                (n.nb.a, n.left_lower, n.corner),
                (true, false, true),
                "{bottom}"
            );
            let n = intra(&f, (1, bottom), true, 0, false);
            assert_eq!((n.nb.a, n.left_lower), (true, true), "{bottom}");
        }
        // As a field pair left of a frame macroblock, every other row of its column is missing.
        let f = decoded(&[(0, 0, i, true), (0, 1, p, true)]);
        for bottom in [0, 1] {
            let n = intra(&f, (1, bottom), false, 0, true);
            assert_eq!((n.nb.a, n.left_lower), (false, false), "{bottom}");
            // Intra4x4PredMode reads one macroblock per block: the top one for even rows.
            assert!(n.left.iter().all(Option::is_some), "{bottom}");
            // p[-1, 7] is in an odd row, so of the bottom field.
            assert!(!n.corner, "{bottom}");
        }
        let f = decoded(&[(0, 0, p, true), (0, 1, i, true)]);
        for bottom in [0, 1] {
            let n = intra(&f, (1, bottom), false, 0, true);
            assert_eq!((n.nb.a, n.corner), (false, true), "{bottom}");
        }
    }

    #[test]
    fn cabac_neighbours_of_the_other_kind_of_pair() {
        // A frame pair left of a field macroblock: the upper macroblock is skipped, the lower
        // one has coded blocks, a reference index of 1 and a vertical mvd of 9.
        let i = MbKind::Inter;
        let mut f = decoded(&[(0, 0, i, false), (0, 1, i, false)]);
        f.mbs[0].skip = true;
        f.mbs[2] = MbInfo {
            cbp: 0x2F,
            cbf: 0x07FF_FFFF,
            total_coeff: [3; 24],
            ref_idx: [1; 4],
            mvd: [[5, 9]; 16],
            ..f.mbs[2]
        };
        let left = left_column(&f, (1, 0), true, 0).unwrap();
        // mbAddrA is the skipped macroblock; rows 8..16 of the column are in the lower one.
        assert!(left.skip);
        assert_eq!(left.cbp, 0b1000);
        assert_eq!(left.cbf >> 24, 0);
        for (blk, coded) in [(5, 0), (13, 1), (15, 1), (17, 0), (19, 1), (23, 1)] {
            assert_eq!((left.cbf >> blk) & 1, coded, "{blk}");
            assert_eq!(u32::from(left.total_coeff[blk]), 3 * coded, "{blk}");
        }
        let [a, b] = motion_neighbours(&f, (1, 0), true, 0);
        let a = a.unwrap();
        assert!(b.is_none());
        assert_eq!((a.ref_idx[1], a.ref_idx[3]), (0, 1));
        assert_eq!((a.mvd[5], a.mvd[13]), ([0, 0], [5, 4]));
        // The other way round, a field reference index of 1 is frame index 0.
        let mut f = decoded(&[(0, 0, i, true), (0, 1, i, true)]);
        for i in [0, 2] {
            f.mbs[i].ref_idx = [1; 4];
            f.mbs[i].ref_idx_l1 = [2; 4];
            f.mbs[i].mvd = [[5, 9]; 16];
        }
        let [a, _] = motion_neighbours(&f, (1, 0), false, 0);
        let a = a.unwrap();
        assert_eq!((a.ref_idx[1], a.ref_idx_l1[1], a.mvd[5]), (0, 1, [5, 18]));
    }

    #[test]
    fn mb_field_decoding_flag_counts_the_field_pairs_left_and_above() {
        let i = MbKind::Inter;
        let left = [(0, 2, i, true), (0, 3, i, true)];
        let above = [(1, 0, i, true), (1, 1, i, true)];
        let both = decoded(&[left, above].concat());
        assert_eq!(field_flag_inc(&both, (1, 2), 0), 2);
        assert_eq!(field_flag_inc(&decoded(&above), (1, 2), 0), 1);
        assert_eq!(field_flag_inc(&decoded(&above), (1, 2), 1), 0);
    }

    const T: bool = true;
    const F: bool = false;

    /// `(xN, yN)`, currMbFrameFlag, mbIsTopMbFlag, mbAddrXFrameFlag (None: not relevant), and
    /// mbAddrX, whether mbAddrN is mbAddrX + 1, yM (None: not available).
    type Row = (
        (isize, isize),
        bool,
        bool,
        Option<bool>,
        Option<(Pair, bool, isize)>,
    );

    fn check(max: (isize, isize), rows: &[Row]) {
        for &(n, frame, top, x_frame, want) in rows {
            let case = (n, max, frame, top, x_frame);
            for x in x_frame.map_or(vec![T, F], |x| vec![x]) {
                // Only mbAddrX answers, so asking about another pair fails the row.
                let pairs = |p: Pair| want.is_none_or(|(w, ..)| w == p && w != Cur).then_some(x);
                let got = neighbour_location(n, max, frame, top, pairs);
                assert_eq!(got, want, "{case:?}");
            }
            if want.is_some_and(|(w, ..)| w != Cur) {
                let got = neighbour_location(n, max, frame, top, |_| None);
                assert_eq!(got, None, "unavailable {case:?}");
            }
        }
    }

    /// Every row of Table 6-4, in its order, for luma.
    #[test]
    fn table_6_4() {
        check(
            (16, 16),
            &[
                // xN < 0, yN < 0
                ((-1, -1), T, T, None, Some((D, T, -1))),
                ((-1, -1), T, F, Some(T), Some((A, F, -1))),
                ((-1, -1), T, F, Some(F), Some((A, T, 7))),
                ((-1, -1), F, T, Some(T), Some((D, T, -2))),
                ((-1, -1), F, T, Some(F), Some((D, F, -1))),
                ((-1, -1), F, F, None, Some((D, T, -1))),
                // xN < 0, 0 <= yN < maxH
                ((-1, 5), T, T, Some(T), Some((A, F, 5))),
                ((-1, 4), T, T, Some(F), Some((A, F, 2))),
                ((-1, 5), T, T, Some(F), Some((A, T, 2))),
                ((-1, 5), T, F, Some(T), Some((A, T, 5))),
                ((-1, 4), T, F, Some(F), Some((A, F, 10))),
                ((-1, 5), T, F, Some(F), Some((A, T, 10))),
                ((-1, 7), F, T, Some(T), Some((A, F, 14))),
                ((-1, 8), F, T, Some(T), Some((A, T, 0))),
                ((-1, 5), F, T, Some(F), Some((A, F, 5))),
                ((-1, 7), F, F, Some(T), Some((A, F, 15))),
                ((-1, 8), F, F, Some(T), Some((A, T, 1))),
                ((-1, 5), F, F, Some(F), Some((A, T, 5))),
                // 0 <= xN < maxW, yN < 0
                ((0, -1), T, T, None, Some((B, T, -1))),
                ((15, -1), T, F, None, Some((Cur, F, -1))),
                ((0, -1), F, T, Some(T), Some((B, T, -2))),
                ((15, -1), F, T, Some(F), Some((B, F, -1))),
                ((0, -1), F, F, None, Some((B, T, -1))),
                // inside: CurrMbAddr
                ((0, 0), T, T, None, Some((Cur, F, 0))),
                ((15, 15), F, F, None, Some((Cur, T, 15))),
                // xN > maxW - 1, yN < 0
                ((16, -1), T, T, None, Some((C, T, -1))),
                ((16, -1), T, F, None, None),
                ((16, -1), F, T, Some(T), Some((C, T, -2))),
                ((16, -1), F, T, Some(F), Some((C, F, -1))),
                ((16, -1), F, F, None, Some((C, T, -1))),
                // xN > maxW - 1, 0 <= yN < maxH, and yN > maxH - 1
                ((16, 0), T, T, None, None),
                ((-1, 16), T, T, None, None),
                ((0, 16), F, F, None, None),
            ],
        );
    }

    /// The rows that depend on maxW or maxH, for 4:2:0 chroma.
    #[test]
    fn table_6_4_chroma() {
        check(
            (8, 8),
            &[
                ((-1, -1), T, F, Some(F), Some((A, T, 3))),
                ((-1, 3), T, F, Some(F), Some((A, T, 5))),
                ((-1, 3), F, T, Some(T), Some((A, F, 6))),
                ((-1, 4), F, T, Some(T), Some((A, T, 0))),
                ((-1, 3), F, F, Some(T), Some((A, F, 7))),
                ((-1, 4), F, F, Some(T), Some((A, T, 1))),
                ((8, -1), T, T, None, Some((C, T, -1))),
                ((8, 0), T, T, None, None),
                ((0, 8), T, T, None, None),
            ],
        );
    }
}
