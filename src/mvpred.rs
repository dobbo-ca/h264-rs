//! Luma motion vector prediction of P macroblocks (8.4.1): the neighbouring partitions A, B, C
//! and D (6.4.11.7 with 6.4.12 for frames), median and directional prediction (8.4.1.3,
//! 8.4.1.3.1, 8.4.1.3.2) and P_Skip (8.4.1.1). Pure functions of the frame's [`MbInfo`]
//! records: no bitstream access, no errors.
//!
//! Units: motion vectors are `[horizontal, vertical]` in quarter luma samples, as stored in
//! [`MbInfo::mv`]; reference indices are refIdxL0, -1 when the neighbour is not available,
//! is intra, or (B slices, M1d) does not use list 0.

use crate::frame::{Frame, MbInfo, blk_at};

/// A neighbouring partition as 8.4.1.3.2 outputs it: whether it is available, its refIdxL0
/// (-1 for unavailable and intra) and its mvL0 (0 for unavailable and intra).
#[derive(Clone, Copy)]
struct Nb {
    avail: bool,
    ref_idx: i8,
    mv: [i16; 2],
}

/// Not available: refIdxL0 -1, zero vector.
const NA: Nb = Nb {
    avail: false,
    ref_idx: -1,
    mv: [0, 0],
};

/// The neighbouring partition covering the luma location `(xn, yn)` relative to the upper-left
/// sample of the macroblock at `(mb_x, mb_y)` (6.4.12.1 for frames, then 8.4.1.3.2). Inside the
/// current macroblock the partition must be in `done`; outside, the macroblock must be
/// available in `slice`.
fn neighbour(
    f: &Frame,
    cur: &MbInfo,
    done: u16,
    (mb_x, mb_y): (usize, usize),
    slice: u32,
    xn: isize,
    yn: isize,
) -> Nb {
    // Right of the macroblock below its top row, and below it, is never available.
    if (xn > 15 && yn >= 0) || yn > 15 {
        return NA;
    }
    let dx = if xn < 0 {
        -1
    } else if xn > 15 {
        1
    } else {
        0
    };
    let dy = if yn < 0 { -1 } else { 0 };
    let (Ok(xw), Ok(yw)) = (
        usize::try_from(xn.rem_euclid(16)),
        usize::try_from(yn.rem_euclid(16)),
    ) else {
        return NA;
    };
    let blk = blk_at(xw, yw);
    let m = if dx == 0 && dy == 0 {
        // 6.4.11.7 step 7c: a partition that is not yet decoded is not available.
        if (done >> blk) & 1 == 0 {
            return NA;
        }
        cur
    } else {
        let Some(m) = f.avail(mb_x, mb_y, dx, dy, slice) else {
            return NA;
        };
        m
    };
    if m.kind.is_intra() {
        return Nb { avail: true, ..NA };
    }
    Nb {
        avail: true,
        ref_idx: m.ref_idx.get(blk / 4).copied().unwrap_or(-1),
        mv: m.mv.get(blk).copied().unwrap_or([0, 0]),
    }
}

/// Median(a, b, c) (8-212).
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.min(b).max(a.max(b).min(c))
}

/// mvpL0 (8.4.1.3) of the partition whose upper-left luma sample is `(x, y)` inside the
/// macroblock at column `mb_x`, row `mb_y`, of `w` x `h` luma samples, with refIdxL0
/// `ref_idx`.
///
/// - `cur` is the current macroblock's record as far as it is known: `mv` and `ref_idx` of the
///   partitions derived before this one (in mbPartIdx, then subMbPartIdx order). `done` has
///   bit luma4x4BlkIdx set for each 4x4 block of `cur` whose motion is already in `cur`; a
///   neighbouring location inside the current macroblock whose block is not in `done` is "not
///   yet decoded", hence not available (6.4.11.7: this decides C for the right-hand
///   sub-macroblock partitions).
/// - Neighbours outside the macroblock come from `f` through [`Frame::avail`] with `slice`
///   (6.4.12.1: A left, B above, C above right, D above left; xN > 15 with yN >= 0 is never
///   available).
/// - 16x8 (`w == 16 && h == 8`) and 8x16 (`w == 8 && h == 16`) partitions use the directional
///   rules of 8.4.1.3 first; everything else, and the directional cases that do not match,
///   the median of 8.4.1.3.1 (with its single-match and only-A rules).
pub(crate) fn predict(
    f: &Frame,
    cur: &MbInfo,
    done: u16,
    (mb_x, mb_y): (usize, usize),
    slice: u32,
    (x, y, w, h): (usize, usize, usize, usize),
    ref_idx: i8,
) -> [i16; 2] {
    let nb = |xn: isize, yn: isize| neighbour(f, cur, done, (mb_x, mb_y), slice, xn, yn);
    let (xi, yi, wi) = (x as isize, y as isize, w as isize);
    let a = nb(xi - 1, yi);
    let mut b = nb(xi, yi - 1);
    let mut c = nb(xi + wi, yi - 1);
    // 8-214: C is replaced by D when it is not available.
    if !c.avail {
        c = nb(xi - 1, yi - 1);
    }
    let directional = match (w, h, x, y) {
        (16, 8, _, 0) => Some(b),
        (16, 8, _, _) => Some(a),
        (8, 16, 0, _) => Some(a),
        (8, 16, _, _) => Some(c),
        _ => None,
    };
    if let Some(n) = directional.filter(|n| n.ref_idx == ref_idx) {
        return n.mv;
    }
    // 8-207..8-210: only A is available.
    if !b.avail && !c.avail && a.avail {
        b = a;
        c = a;
    }
    let all = [a, b, c];
    let mut same = all.iter().filter(|n| n.ref_idx == ref_idx);
    if let (Some(n), None) = (same.next(), same.next()) {
        return n.mv;
    }
    [
        median(a.mv[0], b.mv[0], c.mv[0]),
        median(a.mv[1], b.mv[1], c.mv[1]),
    ]
}

/// mvL0 of a P_Skip macroblock at column `mb_x`, row `mb_y` (8.4.1.1; its refIdxL0 is 0):
/// zero when mbAddrA or mbAddrB is not available or either has refIdxL0 0 with a zero vector,
/// otherwise [`predict`] for the whole 16x16 macroblock with refIdxL0 0.
pub(crate) fn p_skip(f: &Frame, (mb_x, mb_y): (usize, usize), slice: u32) -> [i16; 2] {
    let cur = MbInfo::default();
    let a = neighbour(f, &cur, 0, (mb_x, mb_y), slice, -1, 0);
    let b = neighbour(f, &cur, 0, (mb_x, mb_y), slice, 0, -1);
    let zero = |n: Nb| n.ref_idx == 0 && n.mv == [0, 0];
    if !a.avail || !b.avail || zero(a) || zero(b) {
        return [0, 0];
    }
    predict(f, &cur, 0, (mb_x, mb_y), slice, (0, 0, 16, 16), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::MbKind;
    use crate::ledger::Ledger;
    use std::sync::Arc;

    fn frame(w: u32, h: u32) -> Frame {
        let l = Arc::new(Ledger::default());
        l.reset(1 << 24).unwrap();
        Frame::new(w, h, &l).unwrap()
    }

    /// An Inter macroblock with one vector and reference index everywhere.
    fn inter(mv: [i16; 2], ref_idx: i8) -> MbInfo {
        MbInfo {
            kind: MbKind::Inter,
            mv: [mv; 16],
            ref_idx: [ref_idx; 4],
            ..MbInfo::default()
        }
    }

    /// The prediction of a partition of the macroblock at `pos` with nothing decoded inside
    /// it yet.
    fn pred(f: &Frame, pos: (usize, usize), part: (usize, usize, usize, usize), r: i8) -> [i16; 2] {
        predict(f, &MbInfo::default(), 0, pos, 0, part, r)
    }

    #[test]
    fn median_of_three() {
        let mut f = frame(3, 2);
        f.mbs[3] = inter([1, 10], 0); // A of (1, 1)
        f.mbs[1] = inter([5, -3], 0); // B
        f.mbs[2] = inter([3, 4], 0); // C
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 16), 0), [3, 4]);
    }

    #[test]
    fn single_match_wins() {
        let mut f = frame(3, 2);
        f.mbs[3] = inter([7, 7], 1);
        f.mbs[1] = inter([1, 1], 0);
        f.mbs[2] = inter([9, 9], 2);
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 16), 0), [1, 1]);
    }

    #[test]
    fn only_a_available_copies_a() {
        // The macroblock at (1, 0): B and C are outside the picture. A has refIdx 1, the
        // current partition 0: without 8-207..8-210 this would be the median (0, 0, 6).
        let mut f = frame(2, 1);
        f.mbs[0] = inter([6, -2], 1);
        assert_eq!(pred(&f, (1, 0), (0, 0, 16, 16), 0), [6, -2]);
    }

    #[test]
    fn intra_neighbour_is_available_with_ref_minus_one() {
        // B is intra (available, refIdx -1), C is not available: the only-A rule does not
        // apply, so with A at refIdx 1 the median of A, 0, 0 is 0.
        let mut f = frame(2, 2);
        f.mbs[2] = inter([6, -2], 1);
        f.mbs[1] = MbInfo {
            kind: MbKind::I16x16,
            ..MbInfo::default()
        };
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 16), 0), [0, 0]);
    }

    #[test]
    fn directional_16x8() {
        let mut f = frame(3, 2);
        f.mbs[3] = inter([1, 1], 0);
        f.mbs[1] = inter([9, 9], 0);
        f.mbs[2] = inter([4, 4], 0);
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 8), 0), [9, 9]);
        assert_eq!(pred(&f, (1, 1), (0, 8, 16, 8), 0), [1, 1]);
        // B has another refIdx: the median of (1, 1), (9, 9), (4, 4).
        f.mbs[1] = inter([9, 9], 1);
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 8), 0), [4, 4]);
    }

    #[test]
    fn directional_8x16() {
        let mut f = frame(3, 2);
        f.mbs[3] = inter([1, 1], 0);
        f.mbs[1] = inter([9, 9], 0);
        f.mbs[2] = inter([4, 4], 0);
        assert_eq!(pred(&f, (1, 1), (0, 0, 8, 16), 0), [1, 1]);
        assert_eq!(pred(&f, (1, 1), (8, 0, 8, 16), 0), [4, 4]);
        // C has another refIdx: A and B match, so the median of (1, 1), (9, 9), (20, 20).
        f.mbs[2] = inter([20, 20], 1);
        assert_eq!(pred(&f, (1, 1), (8, 0, 8, 16), 0), [9, 9]);
    }

    #[test]
    fn c_is_replaced_by_d_at_the_right_edge() {
        // Cur (1, 1) of 2 x 2: C is outside the picture, A and B are not decoded, D is.
        let mut f = frame(2, 2);
        f.mbs[0] = inter([5, 5], 0);
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 16), 0), [5, 5]);
    }

    #[test]
    fn c_of_the_last_block_of_quadrant_2_is_d() {
        // 6.4.11.7 NOTE 2: sub-partition 3 of quadrant 2 (4x4 at (4, 12)): C is block 12, which
        // is not decoded, so D (block 8 at (3, 11)) is used. Blocks 0..=10 are done.
        let f = frame(1, 1);
        let mut cur = MbInfo {
            kind: MbKind::Inter,
            ..MbInfo::default()
        };
        cur.mv[8] = [7, 7];
        cur.mv[9] = [1, 1];
        cur.mv[10] = [2, 2];
        let done = 0b0000_0111_1111_1111;
        // A = block 10, B = block 9, C -> D = block 8: median of (2, 2), (1, 1), (7, 7).
        assert_eq!(predict(&f, &cur, done, (0, 0), 0, (4, 12, 4, 4), 0), [2, 2]);
    }

    #[test]
    fn p_skip_cases() {
        let mut f = frame(2, 2);
        // No A: zero.
        assert_eq!(p_skip(&f, (0, 1), 0), [0, 0]);
        f.mbs[0] = inter([4, 4], 0);
        f.mbs[1] = inter([6, 2], 0);
        f.mbs[2] = inter([0, 0], 0);
        // A has refIdx 0 and a zero vector: zero.
        assert_eq!(p_skip(&f, (1, 1), 0), [0, 0]);
        // A moves, B moves: the prediction. C is outside, D = (4, 4); A = (3, 3), B = (6, 2).
        f.mbs[2] = inter([3, 3], 0);
        assert_eq!(p_skip(&f, (1, 1), 0), [4, 3]);
        // Another slice: A and B are not available.
        f.mbs[2].slice = 1;
        assert_eq!(p_skip(&f, (1, 1), 0), [0, 0]);
    }
}
