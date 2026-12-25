//! Luma motion vector prediction (8.4.1): the neighbouring partitions A, B, C and D (6.4.11.7
//! with 6.4.12, in MBAFF frames 6.4.12.2), median and directional prediction of list 0 or 1
//! (8.4.1.3, 8.4.1.3.1, 8.4.1.3.2), P_Skip (8.4.1.1) and the direct modes of B slices (8.4.1.2).
//! Pure functions of the frame's [`MbInfo`] records (and, for direct, the co-located picture's).
//!
//! Units: motion vectors are `[horizontal, vertical]` in quarter luma samples, as stored in
//! [`MbInfo::mv`] / [`MbInfo::mv_l1`]; reference indices are refIdxLX, -1 when the neighbour
//! is not available, is intra, or does not use list X.

use crate::error::{Error, Result};
use crate::frame::{BLK_XY, Frame, MbInfo, MbKind, RefPic, blk_at};
use crate::mb::SliceCtx;
use crate::mbaff;
use crate::weight::dist_scale_factor;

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
/// sample of the macroblock at `(mb_x, mb_y)` (6.4.12, then 8.4.1.3.2 for list `list`). Inside
/// the current macroblock the partition must be in `done`; outside, the macroblock must be
/// available in `slice`. In an MBAFF frame `cur.field` says which kind the current macroblock is.
fn neighbour<const MBAFF: bool>(
    f: &Frame,
    cur: &MbInfo,
    done: u16,
    (mb_x, mb_y): (usize, usize),
    slice: u32,
    list: usize,
    (xn, yn): (isize, isize),
) -> Nb {
    if MBAFF {
        return mbaff_neighbour(f, cur, done, (mb_x, mb_y), slice, list, (xn, yn));
    }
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
        let Some(m) = f.avail::<MBAFF>(mb_x, mb_y, dx, dy, slice) else {
            return NA;
        };
        m
    };
    motion(m, blk, list)
}

/// 8.4.1.3.2 for the 4x4 block `blk` of the available macroblock `m`.
fn motion(m: &MbInfo, blk: usize, list: usize) -> Nb {
    if m.kind.is_intra() {
        return Nb { avail: true, ..NA };
    }
    // predFlagLX 0: refIdxLXN -1 and a zero vector, as for intra.
    let ref_idx = m.ref_idx_lx(list).get(blk / 4).copied().unwrap_or(-1);
    if ref_idx < 0 {
        return Nb { avail: true, ..NA };
    }
    Nb {
        avail: true,
        ref_idx,
        mv: m.mv_lx(list).get(blk).copied().unwrap_or([0, 0]),
    }
}

/// [`neighbour`] in an MBAFF frame: the location by Table 6-4, and the vertical vector and
/// refIdx of a neighbour of the other kind in the units of the current macroblock (8-217 to
/// 8-220).
fn mbaff_neighbour(
    f: &Frame,
    cur: &MbInfo,
    done: u16,
    pos: (usize, usize),
    slice: u32,
    list: usize,
    (xn, yn): (isize, isize),
) -> Nb {
    let (m, blk) = match (usize::try_from(xn), usize::try_from(yn)) {
        (Ok(x), Ok(y)) if x < 16 && y < 16 => {
            let blk = blk_at(x, y);
            if (done >> blk) & 1 == 0 {
                return NA;
            }
            (cur, blk)
        }
        _ => {
            let max = (16, 16);
            let Some((m, xw, yw)) = mbaff::locate(f, pos, cur.field, slice, (xn, yn), max) else {
                return NA;
            };
            (m, blk_at(xw, yw))
        }
    };
    let mut n = motion(m, blk, list);
    if n.ref_idx >= 0 && cur.field != m.field {
        if cur.field {
            n.mv[1] /= 2;
            n.ref_idx = n.ref_idx.saturating_mul(2);
        } else {
            n.mv[1] = n.mv[1].saturating_mul(2);
            n.ref_idx /= 2;
        }
    }
    n
}

/// Median(a, b, c) (8-212).
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.min(b).max(a.max(b).min(c))
}

/// mvpLX (8.4.1.3) of list `list` (0 or 1) for the partition whose upper-left luma sample is
/// `(x, y)` inside the macroblock at column `mb_x`, row `mb_y`, of `w` x `h` luma samples, with
/// refIdxLX `ref_idx`.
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
pub(crate) fn predict<const MBAFF: bool>(
    f: &Frame,
    cur: &MbInfo,
    done: u16,
    (mb_x, mb_y): (usize, usize),
    slice: u32,
    (x, y, w, h): (usize, usize, usize, usize),
    (list, ref_idx): (usize, i8),
) -> [i16; 2] {
    let nb = |xn: isize, yn: isize| {
        neighbour::<MBAFF>(f, cur, done, (mb_x, mb_y), slice, list, (xn, yn))
    };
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
pub(crate) fn p_skip<const MBAFF: bool>(
    f: &Frame,
    (mb_x, mb_y): (usize, usize),
    field: bool,
    slice: u32,
) -> [i16; 2] {
    let cur = MbInfo {
        field,
        ..MbInfo::default()
    };
    let a = neighbour::<MBAFF>(f, &cur, 0, (mb_x, mb_y), slice, 0, (-1, 0));
    let b = neighbour::<MBAFF>(f, &cur, 0, (mb_x, mb_y), slice, 0, (0, -1));
    let zero = |n: Nb| n.ref_idx == 0 && n.mv == [0, 0];
    if !a.avail || !b.avail || zero(a) || zero(b) {
        return [0, 0];
    }
    predict::<MBAFF>(f, &cur, 0, (mb_x, mb_y), slice, (0, 0, 16, 16), (0, 0))
}

/// The motion of one 8x8 quadrant (mbPartIdx) of a macroblock predicted in direct mode
/// (8.4.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Direct {
    /// refIdxL0 and refIdxL1; -1 is predFlagLX 0 (Table 8-9). Temporal direct: both >= 0.
    pub ref_idx: [i8; 2],
    /// mvL0 and mvL1 of the quadrant's four 4x4 blocks by subMbPartIdx (luma4x4BlkIdx
    /// `4 * q + i`); [0, 0] for a list whose refIdx is -1.
    pub mv: [[[i16; 2]; 4]; 2],
}

/// vertMvScale of Table 8-8.
#[derive(Clone, Copy)]
enum VertMvScale {
    /// colPic was coded like the current picture: both frames or both fields.
    OneToOne,
    /// A field or field macroblock whose colPic is a frame.
    FrmToFld,
    /// A frame or frame macroblock whose colPic is a field of a field pair.
    FldToFrm,
}

/// mvCol, refIdxCol and the `RefPic::id` of refPicCol (8.4.1.2.1, 10114) for 4x4 block `blk`
/// of the co-located macroblock `col`: intra (or not decoded, or outside the picture) gives a
/// zero vector and refIdxCol -1; otherwise list 0 when its refIdx is >= 0, else list 1.
#[inline(always)]
fn col_block((col, blk): (Option<&MbInfo>, usize)) -> ([i16; 2], i8, u8) {
    let Some(m) = col.filter(|m| m.kind == MbKind::Inter) else {
        return ([0, 0], -1, 0);
    };
    let q = blk / 4;
    let list = usize::from(m.ref_idx.get(q).copied().unwrap_or(-1) < 0);
    let ref_idx = m.ref_idx_lx(list).get(q).copied().unwrap_or(-1);
    if ref_idx < 0 {
        return ([0, 0], -1, 0);
    }
    (
        m.mv_lx(list).get(blk).copied().unwrap_or([0, 0]),
        ref_idx,
        m.ref_id_lx(list).get(q).copied().unwrap_or(0),
    )
}

/// colPic's macroblock and block for block `blk` when vertMvScale is not One_To_One: mbAddrCol
/// and yM by Table 8-8. `row` is that of the co-located macroblock, for Frm_To_Fld of the upper
/// one of the two, and `odd` is CurrMbAddr's place in the column of two that shares it (read by
/// Fld_To_Frm). Out of line, so that the progressive path of [`direct`] stays small enough to be
/// inlined.
#[inline(never)]
fn col_scaled(
    pic: &Frame,
    (mb_x, row): (usize, usize),
    odd: usize,
    scale: VertMvScale,
    blk: usize,
) -> (Option<&MbInfo>, usize) {
    let (x, y) = BLK_XY.get(blk).copied().unwrap_or_default();
    let (row, blk) = match scale {
        VertMvScale::FrmToFld => (row + y / 8, blk_at(x, 2 * y % 16)),
        _ => (row, blk_at(x, 8 * odd + 4 * (y / 8))),
    };
    (pic.mb(mb_x, row), blk)
}

/// vertMvScale and the row of the co-located macroblock (of the upper one for Frm_To_Fld) in an
/// MBAFF frame (Tables 8-6 and 8-8): for the macroblock at `(mb_x, mb_y)`, a field macroblock
/// with `field`, of a frame of order count `poc`. colPic is a field of a field pair (AFRM with
/// FLD) or a frame (AFRM with AFRM). A frame macroblock reads the field, or the field pair of
/// macroblocks, of the field nearer in order count.
fn col_pair(
    pic1: &RefPic<'_>,
    (mb_x, mb_y): (usize, usize),
    field: bool,
    poc: i32,
) -> (VertMvScale, usize) {
    let pair = mb_y - mb_y % 2;
    // 0 the top field, 1 the bottom one (8-175, 8-176).
    let nearer = || {
        let [top, bottom] = pic1.field_poc;
        usize::from(top.abs_diff(poc) >= bottom.abs_diff(poc))
    };
    if pic1.frame.woven {
        // mbAddrCol5 is CurrMbAddr / 2 in the field: that of its parity for a field
        // macroblock. The records of a bottom field are in the second half of the frame.
        let half = pic1.frame.height_mbs / 2;
        return if field {
            (VertMvScale::OneToOne, half * (mb_y % 2) + mb_y / 2)
        } else {
            (VertMvScale::FldToFrm, half * nearer() + mb_y / 2)
        };
    }
    let col_field = pic1.frame.mb(mb_x, pair).is_some_and(|m| m.field);
    match (field, col_field) {
        (true, false) => (VertMvScale::FrmToFld, pair),
        (false, true) => (VertMvScale::FldToFrm, pair + nearer()),
        _ => (VertMvScale::OneToOne, mb_y),
    }
}

/// MinPositive (8-187).
fn min_positive(x: i8, y: i8) -> i8 {
    if x < 0 || y < 0 {
        return x.max(y);
    }
    x.min(y)
}

/// An i32 as an i16, saturating (conforming streams stay in range, NOTE 4 of 8.4.1.2.3).
fn sat(v: i32) -> i16 {
    i16::try_from(v.clamp(i32::from(i16::MIN), i32::from(i16::MAX))).unwrap_or(0)
}

/// 8.4.1.2: the direct motion of quadrant `q` (0..4) of the B macroblock at column `mb_x`, row
/// `mb_y` of `f`, for B_Skip and B_Direct_16x16 (called for q = 0, 1, 2, 3) and each
/// B_Direct_8x8 sub-macroblock of B_8x8. Spatial (`s.header.direct_spatial_mv_pred`, 8.4.1.2.2)
/// or temporal (8.4.1.2.3), both with the co-located blocks of 8.4.1.2.1
/// (`s.direct_8x8_inference` picks the corner block 5 * q for all four blocks). colPic is
/// `s.refs_l1[0]` (Table 8-6): for a frame whose RefPicList1[0] is a field pair, the field of
/// the pair nearer in POC (in an MBAFF field macroblock, that of its parity). mbAddrCol, yM and
/// vertMvScale follow Table 8-8; with `MBAFF`, `s` is the context of the pair's kind.
///
/// Errors ([`Error::InvalidData`]): RefPicList1[0] or a derived reference index naming no
/// picture; MapColToList0 finding refPicCol nowhere in RefPicList0.
pub(crate) fn direct<const MBAFF: bool>(
    s: &SliceCtx<'_>,
    f: &Frame,
    (mb_x, mb_y): (usize, usize),
    q: usize,
) -> Result<Direct> {
    let Some(Some(pic1)) = s.refs_l1.first() else {
        return Err(Error::InvalidData("RefPicList1[0]"));
    };
    // In an MBAFF frame: mb_field_decoding_flag of the pair.
    let field = s.header.field_pic;
    // vertMvScale and the row of the co-located macroblock (of the upper one for Frm_To_Fld).
    let (scale, row) = if MBAFF {
        col_pair(pic1, (mb_x, mb_y), field, s.poc)
    } else {
        // A woven frame was decoded as fields, any other as a frame (Table 8-7).
        let scale = match (field, pic1.frame.woven) {
            (true, false) => VertMvScale::FrmToFld,
            (false, true) => VertMvScale::FldToFrm,
            _ => VertMvScale::OneToOne,
        };
        // Whether colPic is a bottom field (Table 8-6).
        let bottom = match scale {
            VertMvScale::OneToOne => field && pic1.id & 3 == 2,
            VertMvScale::FrmToFld => false,
            VertMvScale::FldToFrm => {
                let [top, bottom] = pic1.field_poc;
                top.abs_diff(s.poc) >= bottom.abs_diff(s.poc)
            }
        };
        // The records of a bottom field are in the second half of its woven frame.
        let half = pic1.frame.height_mbs / 2 * usize::from(bottom);
        let row = match scale {
            VertMvScale::OneToOne => mb_y + half,
            VertMvScale::FrmToFld => 2 * mb_y,
            VertMvScale::FldToFrm => mb_y / 2 + half,
        };
        // FLD with AFRM: of a field pair of macroblocks, the one of this parity (mbAddrCol3).
        match scale {
            VertMvScale::FrmToFld
                if pic1.frame.mbaff && pic1.frame.mb(mb_x, row).is_some_and(|m| m.field) =>
            {
                (
                    VertMvScale::OneToOne,
                    row + usize::from(s.header.bottom_field),
                )
            }
            _ => (scale, row),
        }
    };
    // The co-located macroblock when vertMvScale is One_To_One: looked up once, this is the
    // progressive path.
    let same = pic1.frame.mb(mb_x, row);
    // Where the co-located block of subMbPartIdx i is (8.4.1.2.1), as [`col_block`] takes it.
    let col = |i: usize| {
        let blk = if s.direct_8x8_inference {
            5 * q
        } else {
            4 * q + i
        };
        match scale {
            VertMvScale::OneToOne => (same, blk),
            _ => col_scaled(pic1.frame, (mb_x, row), mb_y % 2, scale, blk),
        }
    };
    let mut out = Direct {
        ref_idx: [0, 0],
        mv: [[[0; 2]; 4]; 2],
    };
    if s.header.direct_spatial_mv_pred {
        // 8.4.1.2.2: A, B, C (C -> D) of the 16x16 partition, from the neighbours only.
        let cur = MbInfo {
            field: MBAFF && field,
            ..MbInfo::default()
        };
        let pos = (mb_x, mb_y);
        let slice = s.slice_num;
        let mut ref_idx = [-1i8; 2];
        for (list, r) in ref_idx.iter_mut().enumerate() {
            let nb =
                |xn: isize, yn: isize| neighbour::<MBAFF>(f, &cur, 0, pos, slice, list, (xn, yn));
            let (a, b) = (nb(-1, 0), nb(0, -1));
            let c = nb(16, -1);
            let c = if c.avail { c } else { nb(-1, -1) };
            *r = min_positive(a.ref_idx, min_positive(b.ref_idx, c.ref_idx));
        }
        if ref_idx[0] < 0 && ref_idx[1] < 0 {
            // directZeroPredictionFlag: both lists, refIdx 0, zero vectors.
            return Ok(out);
        }
        out.ref_idx = ref_idx;
        for (list, (r, mvs)) in ref_idx.iter().zip(out.mv.iter_mut()).enumerate() {
            if *r < 0 {
                continue;
            }
            let mvp = predict::<MBAFF>(f, &cur, 0, pos, slice, (0, 0, 16, 16), (list, *r));
            for (i, mv) in mvs.iter_mut().enumerate() {
                let (mv_col, ref_idx_col, _) = col_block(col(i));
                let col_zero = !pic1.long_term
                    && ref_idx_col == 0
                    && mv_col.iter().all(|c| c.unsigned_abs() <= 1);
                *mv = if *r == 0 && col_zero { [0, 0] } else { mvp };
            }
        }
        return Ok(out);
    }
    // 8.4.1.2.3: refIdxL0 is the same for the whole quadrant (it is the quadrant's refPicCol).
    let (_, ref_idx_col, ref_id_col) = col_block(col(0));
    let ref_idx_l0 = if ref_idx_col < 0 {
        0
    } else {
        // MapColToList0: for a field, the field of the current parity of a frame refPicCol;
        // for a frame, the frame that holds a field refPicCol.
        let id = match scale {
            VertMvScale::OneToOne => ref_id_col,
            VertMvScale::FrmToFld => (ref_id_col & !3) | s.header.parity(),
            VertMvScale::FldToFrm => ref_id_col & !3,
        };
        s.refs
            .iter()
            .position(|r| r.is_some_and(|r| r.id == id))
            .ok_or(Error::InvalidData("co-located reference"))?
    };
    let Some(Some(pic0)) = s.refs.get(ref_idx_l0) else {
        return Err(Error::InvalidData("reference picture"));
    };
    out.ref_idx = [
        i8::try_from(ref_idx_l0).map_err(|_| Error::InvalidData("reference index"))?,
        0,
    ];
    let dsf = if pic0.long_term {
        None
    } else {
        dist_scale_factor(s.poc, pic0.poc(), pic1.poc())
    };
    // (mvL0, mvL1) of one component of mvCol: 8-199 and 8-200, or 8-195 and 8-196.
    let split = |m: i16| match dsf {
        Some(d) => {
            let m = i32::from(m);
            let l0 = (d * m + 128) >> 8;
            (sat(l0), sat(l0 - m))
        }
        None => (m, 0),
    };
    let [m0, m1] = &mut out.mv;
    for i in 0..4 {
        let [cx, cy] = col_block(col(i)).0;
        // 8-193 and 8-194.
        let cy = match scale {
            VertMvScale::OneToOne => cy,
            VertMvScale::FrmToFld => cy / 2,
            VertMvScale::FldToFrm => cy.saturating_mul(2),
        };
        let ((x0, x1), (y0, y1)) = (split(cx), split(cy));
        if let (Some(a), Some(b)) = (m0.get_mut(i), m1.get_mut(i)) {
            *a = [x0, y0];
            *b = [x1, y1];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::RefPic;
    use crate::ledger::Ledger;
    use crate::slice::{SliceHeader, SliceType};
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
        predict::<false>(f, &MbInfo::default(), 0, pos, 0, part, (0, r))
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
        assert_eq!(
            predict::<false>(&f, &cur, done, (0, 0), 0, (4, 12, 4, 4), (0, 0)),
            [2, 2]
        );
    }

    #[test]
    fn p_skip_cases() {
        let mut f = frame(2, 2);
        // No A: zero.
        assert_eq!(p_skip::<false>(&f, (0, 1), false, 0), [0, 0]);
        f.mbs[0] = inter([4, 4], 0);
        f.mbs[1] = inter([6, 2], 0);
        f.mbs[2] = inter([0, 0], 0);
        // A has refIdx 0 and a zero vector: zero.
        assert_eq!(p_skip::<false>(&f, (1, 1), false, 0), [0, 0]);
        // A moves, B moves: the prediction. C is outside, D = (4, 4); A = (3, 3), B = (6, 2).
        f.mbs[2] = inter([3, 3], 0);
        assert_eq!(p_skip::<false>(&f, (1, 1), false, 0), [4, 3]);
        // Another slice: A and B are not available.
        f.mbs[2].slice = 1;
        assert_eq!(p_skip::<false>(&f, (1, 1), false, 0), [0, 0]);
    }

    #[test]
    fn list_1_reads_mv_l1_and_skips_unused_neighbours() {
        let mut f = frame(3, 2);
        // A has only list 0 (refIdxL1 -1): it does not match and contributes a zero vector.
        f.mbs[3] = inter([50, 50], 0);
        let l1 = |mv: [i16; 2], r: i8| MbInfo {
            kind: MbKind::Inter,
            ref_idx: [-1; 4],
            mv_l1: [mv; 16],
            ref_idx_l1: [r; 4],
            ..MbInfo::default()
        };
        f.mbs[1] = l1([9, 9], 0);
        f.mbs[2] = l1([4, 4], 1);
        let p = |r| predict::<false>(&f, &MbInfo::default(), 0, (1, 1), 0, (0, 0, 16, 16), (1, r));
        // Only B has refIdxL1 0.
        assert_eq!(p(0), [9, 9]);
        // Only C has refIdxL1 1.
        assert_eq!(p(1), [4, 4]);
        // List 0 of the same neighbours: A matches alone.
        assert_eq!(pred(&f, (1, 1), (0, 0, 16, 16), 0), [50, 50]);
    }

    fn colmb(mv: [[i16; 2]; 16], ref_idx: [i8; 4], ref_id: [u8; 4]) -> MbInfo {
        MbInfo {
            kind: MbKind::Inter,
            mv,
            ref_idx,
            ref_id,
            ..MbInfo::default()
        }
    }

    fn rp(id: u8, f: &Frame, poc: i32, long_term: bool) -> Option<RefPic<'_>> {
        Some(RefPic {
            id,
            frame: f,
            field_poc: [poc; 2],
            long_term,
        })
    }

    /// `direct` for slice number 0 of a B frame with POC `poc`.
    #[allow(clippy::too_many_arguments, reason = "test helper")]
    fn run(
        spatial: bool,
        d8: bool,
        poc: i32,
        refs: &[Option<RefPic<'_>>],
        refs_l1: &[Option<RefPic<'_>>],
        f: &Frame,
        pos: (usize, usize),
        q: usize,
    ) -> Result<Direct> {
        run_in((0, spatial, d8), poc, refs, refs_l1, f, (pos, q))
    }

    /// [`run`] with `parity` 0 a frame, 1 a top or 2 a bottom field; in an MBAFF frame `f`,
    /// that of the macroblock.
    fn run_in(
        (parity, spatial, d8): (u8, bool, bool),
        poc: i32,
        refs: &[Option<RefPic<'_>>],
        refs_l1: &[Option<RefPic<'_>>],
        f: &Frame,
        (pos, q): ((usize, usize), usize),
    ) -> Result<Direct> {
        let rbsp = crate::ps::tests::pps_rbsp((0, 3), false, 0, false, |_| {});
        let pps = crate::ps::parse_pps(&rbsp).unwrap();
        let scale = crate::transform::level_scale(&crate::ps::ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let header = SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::B,
            pps_id: 0,
            idr: false,
            frame_num: 1,
            field_pic: parity != 0,
            bottom_field: parity == 2,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred: spatial,
            num_ref_idx_active: [1, 1],
            ref_pic_list_modification: [Vec::new(), Vec::new()],
            pred_weights: None,
            marking: None,
            cabac_init_idc: 0,
            slice_qp: 26,
            disable_deblocking_filter_idc: 1,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            header_bits: 0,
        };
        let s = SliceCtx {
            header: &header,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            scale8: &[[[0; 64]; 6]; 2],
            refs,
            refs_l1,
            poc,
            direct_8x8_inference: d8,
        };
        if f.mbaff {
            direct::<true>(&s, f, pos, q)
        } else {
            direct::<false>(&s, f, pos, q)
        }
    }

    /// A 2 x 1 current frame whose A neighbour of (1, 0) has list 0 refIdx `a_ref` and mv
    /// (8, 8), and a colPic whose co-located macroblock is `col`.
    fn spatial(a_ref: i8, col: MbInfo, long_term: bool, d8: bool) -> Direct {
        let mut f = frame(2, 1);
        f.mbs[0] = inter([8, 8], a_ref);
        let mut c = frame(2, 1);
        c.mbs[1] = col;
        let l1 = [rp(2, &c, 4, long_term)];
        run(true, d8, 2, &[], &l1, &f, (1, 0), 0).unwrap()
    }

    #[test]
    fn spatial_min_positive_and_unused_list() {
        // A refIdx 1, B 0, C -1 -> 0 for list 0; nobody uses list 1 -> -1.
        let mut f = frame(3, 2);
        f.mbs[3] = inter([1, 1], 1);
        f.mbs[1] = inter([5, 6], 0);
        f.mbs[2] = MbInfo {
            kind: MbKind::Inter,
            ref_idx: [-1; 4],
            ..MbInfo::default()
        };
        let c = frame(3, 2);
        let l1 = [rp(2, &c, 4, false)];
        let d = run(true, true, 2, &[], &l1, &f, (1, 1), 0).unwrap();
        assert_eq!(d.ref_idx, [0, -1]);
        // The prediction of the 16x16 block: only B has refIdxL0 0.
        assert_eq!(d.mv[0], [[5, 6]; 4]);
        assert_eq!(d.mv[1], [[0, 0]; 4]);
    }

    #[test]
    fn spatial_c_is_replaced_by_d() {
        // Cur (2, 1) of 3 x 2: C is outside. A refIdx 2, B 3, D 1: MinPositive is 1 only with D.
        let mut f = frame(3, 2);
        f.mbs[4] = inter([1, 1], 2);
        f.mbs[2] = inter([2, 2], 3);
        f.mbs[1] = inter([7, 3], 1);
        let c = frame(3, 2);
        let l1 = [rp(2, &c, 4, false)];
        let d = run(true, true, 2, &[], &l1, &f, (2, 1), 0).unwrap();
        assert_eq!(d.ref_idx, [1, -1]);
        assert_eq!(d.mv[0], [[7, 3]; 4]);
    }

    #[test]
    fn spatial_direct_zero_prediction() {
        let mut f = frame(2, 2);
        // Nothing available at (0, 0).
        let c = frame(2, 2);
        let l1 = [rp(2, &c, 4, false)];
        let d = run(true, true, 2, &[], &l1, &f, (0, 0), 3).unwrap();
        assert_eq!((d.ref_idx, d.mv), ([0, 0], [[[0, 0]; 4]; 2]));
        // Intra neighbours: available, refIdx -1.
        f.mbs[0] = MbInfo {
            kind: MbKind::I16x16,
            ..MbInfo::default()
        };
        f.mbs[1] = f.mbs[0];
        f.mbs[2] = f.mbs[0];
        let d = run(true, true, 2, &[], &l1, &f, (1, 1), 0).unwrap();
        assert_eq!((d.ref_idx, d.mv), ([0, 0], [[[0, 0]; 4]; 2]));
    }

    #[test]
    fn spatial_col_zero_flag() {
        let still = colmb([[1, -1]; 16], [0; 4], [1; 4]);
        // colZeroFlag: the list with refIdx 0 gets zero vectors.
        let d = spatial(0, still, false, true);
        assert_eq!((d.ref_idx, d.mv[0]), ([0, -1], [[0, 0]; 4]));
        // Not when refIdxL0 is 1 (colZeroFlag only zeroes refIdx 0).
        assert_eq!(spatial(1, still, false, true).mv[0], [[8, 8]; 4]);
        // Not when RefPicList1[0] is long-term.
        assert_eq!(spatial(0, still, true, true).mv[0], [[8, 8]; 4]);
        // Not when mvCol is (2, 0).
        let moving = colmb([[2, 0]; 16], [0; 4], [1; 4]);
        assert_eq!(spatial(0, moving, false, true).mv[0], [[8, 8]; 4]);
        // Not when refIdxCol is 1.
        let other = colmb([[0, 0]; 16], [1; 4], [1; 4]);
        assert_eq!(spatial(0, other, false, true).mv[0], [[8, 8]; 4]);
        // A list 1 only co-located block counts too.
        let l1_only = MbInfo {
            kind: MbKind::Inter,
            ref_idx: [-1; 4],
            mv_l1: [[0, 1]; 16],
            ref_idx_l1: [0; 4],
            ..MbInfo::default()
        };
        assert_eq!(spatial(0, l1_only, false, true).mv[0], [[0, 0]; 4]);
    }

    #[test]
    fn spatial_direct_8x8_inference_uses_the_corner_block() {
        // Block 0 of quadrant 0 stands still, blocks 1..=3 move.
        let mut mv = [[5, 5]; 16];
        mv[0] = [0, 0];
        let col = colmb(mv, [0; 4], [1; 4]);
        assert_eq!(spatial(0, col, false, true).mv[0], [[0, 0]; 4]);
        assert_eq!(
            spatial(0, col, false, false).mv[0],
            [[0, 0], [8, 8], [8, 8], [8, 8]]
        );
    }

    /// Temporal direct at (0, 0) of 1 x 1 frames: current POC 2, RefPicList0 = `ids` (POC 0, in
    /// the given marking), RefPicList1[0] POC 4, co-located macroblock `col`.
    fn temporal(col: MbInfo, ids: &[u8], long_term: bool, d8: bool, q: usize) -> Result<Direct> {
        let f = frame(1, 1);
        let mut c = frame(1, 1);
        c.mbs[0] = col;
        let pool: Vec<Frame> = ids.iter().map(|_| frame(1, 1)).collect();
        let refs: Vec<_> = ids
            .iter()
            .zip(&pool)
            .map(|(&i, p)| rp(i, p, 0, long_term))
            .collect();
        run(false, d8, 2, &refs, &[rp(9, &c, 4, false)], &f, (0, 0), q)
    }

    #[test]
    fn temporal_scales_the_colocated_vector() {
        // DistScaleFactor 128: mvL0 = (128 * 8 + 128) >> 8 = 4, (128 * -6 + 128) >> 8 = -3.
        let col = colmb([[8, -6]; 16], [0; 4], [1; 4]);
        let d = temporal(col, &[1], false, true, 0).unwrap();
        assert_eq!(d.ref_idx, [0, 0]);
        assert_eq!(d.mv[0], [[4, -3]; 4]);
        assert_eq!(d.mv[1], [[-4, 3]; 4]);
        // Long-term pic0: mvL0 = mvCol, mvL1 = 0.
        let d = temporal(col, &[1], true, true, 0).unwrap();
        assert_eq!((d.mv[0], d.mv[1]), ([[8, -6]; 4], [[0, 0]; 4]));
    }

    #[test]
    fn temporal_equal_pocs_copy_the_vector() {
        let f = frame(1, 1);
        let mut c = frame(1, 1);
        c.mbs[0] = colmb([[8, -6]; 16], [0; 4], [1; 4]);
        let p0 = frame(1, 1);
        let (l0, l1) = ([rp(1, &p0, 4, false)], [rp(9, &c, 4, false)]);
        let d = run(false, true, 2, &l0, &l1, &f, (0, 0), 0).unwrap();
        assert_eq!((d.mv[0], d.mv[1]), ([[8, -6]; 4], [[0, 0]; 4]));
    }

    #[test]
    fn temporal_intra_colocated_gives_ref_zero_and_zero_vectors() {
        for col in [
            MbInfo {
                kind: MbKind::I4x4,
                ..MbInfo::default()
            },
            MbInfo::default(),
        ] {
            let d = temporal(col, &[1], false, true, 1).unwrap();
            assert_eq!((d.ref_idx, d.mv), ([0, 0], [[[0, 0]; 4]; 2]));
        }
    }

    #[test]
    fn temporal_maps_the_reference_picture_by_id() {
        let col = colmb([[8, -6]; 16], [1; 4], [7; 4]);
        let d = temporal(col, &[5, 6, 7], false, true, 0).unwrap();
        assert_eq!(d.ref_idx, [2, 0]);
        assert_eq!(
            temporal(col, &[5, 6], false, true, 0),
            Err(Error::InvalidData("co-located reference"))
        );
        // A list 1 only co-located quadrant uses mv_l1 and ref_id_l1.
        let l1_only = MbInfo {
            kind: MbKind::Inter,
            ref_idx: [-1; 4],
            mv_l1: [[8, -6]; 16],
            ref_idx_l1: [0; 4],
            ref_id_l1: [6; 4],
            ..MbInfo::default()
        };
        let d = temporal(l1_only, &[5, 6], false, true, 2).unwrap();
        assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [[4, -3]; 4]));
    }

    #[test]
    fn temporal_direct_8x8_inference_uses_the_corner_block() {
        let mut mv = [[0, 0]; 16];
        for (i, m) in mv.iter_mut().enumerate() {
            *m = [i as i16 * 8, 0];
        }
        let col = colmb(mv, [0; 4], [1; 4]);
        // Quadrant 1: corner block 5, mvCol (40, 0) -> (128 * 40 + 128) >> 8 = 20.
        let d = temporal(col, &[1], false, true, 1).unwrap();
        assert_eq!(d.mv[0], [[20, 0]; 4]);
        // Without inference each 4x4 block 4..=7 has its own vector.
        let d = temporal(col, &[1], false, false, 1).unwrap();
        assert_eq!(d.mv[0], [[16, 0], [20, 0], [24, 0], [28, 0]]);
    }

    #[test]
    fn temporal_direct_in_a_field_reads_the_half_of_the_colocated_field() {
        let f = frame(1, 1);
        // The woven frame of a field pair: the record of the top field, then of the bottom one.
        // The vector of each refers to one field (id 5 top, 6 bottom) of the frame in slot 1.
        let mut c = frame(1, 2);
        c.woven = true;
        c.mbs[0] = colmb([[8, -6]; 16], [0; 4], [5; 4]);
        c.mbs[1] = colmb([[16, 4]; 16], [0; 4], [6; 4]);
        let p = frame(1, 2);
        fn pic(id: u8, frame: &Frame, field_poc: [i32; 2]) -> Option<RefPic<'_>> {
            Some(RefPic {
                id,
                frame,
                field_poc,
                long_term: false,
            })
        }
        let l0 = [pic(6, &p, [0, 1]), pic(5, &p, [0, 1])];
        let run = |l1_id, c: &Frame| {
            let l1 = [pic(l1_id, c, [4, 6])];
            run_in((1, false, true), 2, &l0, &l1, &f, ((0, 0), 0))
        };
        // Top field of slot 9: tb 2, td 4, DistScaleFactor 128.
        let d = run(9 << 2 | 1, &c).unwrap();
        assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [[4, -3]; 4]));
        assert_eq!(d.mv[1], [[-4, 3]; 4]);
        // Bottom field: tb 1 (from POC 1), td 5, DistScaleFactor 51.
        let d = run(9 << 2 | 2, &c).unwrap();
        assert_eq!((d.ref_idx, d.mv[0]), ([0, 0], [[3, 1]; 4]));
        assert_eq!(d.mv[1], [[-13, -3]; 4]);
    }

    /// A RefPicList entry with both field POCs.
    fn field_rp(id: u8, frame: &Frame, field_poc: [i32; 2]) -> Option<RefPic<'_>> {
        Some(RefPic {
            id,
            frame,
            field_poc,
            long_term: false,
        })
    }

    #[test]
    fn temporal_direct_in_a_field_from_a_colocated_frame() {
        // A field of 1 x 2 macroblocks; colPic is a frame of 1 x 4. Field row 1 takes frame
        // rows 2 and 3 (mbAddrCol1), its quadrants 2 and 3 from row 3 at yM 8.
        let f = frame(1, 2);
        let mut c = frame(1, 4);
        let mut mv = [[0, 0]; 16];
        (mv[0], mv[8]) = ([8, -7], [16, 11]);
        // The frame refers to frame id 4; field list 0 has its top and bottom field.
        c.mbs[2] = colmb(mv, [0; 4], [4; 4]);
        mv[8] = [24, 13];
        c.mbs[3] = colmb(mv, [0; 4], [4; 4]);
        let p = frame(1, 4);
        let l0 = [field_rp(6, &p, [0, 0]), field_rp(5, &p, [0, 0])];
        let l1 = [field_rp(9 << 2 | 1, &c, [4, 4])];
        // A top field takes the top field (id 5, index 1); mvCol[1] is halved towards zero:
        // -7 / 2 = -3. DistScaleFactor 128.
        let run = |q| run_in((1, false, true), 2, &l0, &l1, &f, ((0, 1), q)).unwrap();
        let d = run(0);
        assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [[4, -1]; 4]));
        assert_eq!(d.mv[1], [[-4, 2]; 4]);
        // Quadrant 2: yCol 12, so the macroblock below and yM 8: its block 8.
        let d = run(2);
        assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [[12, 3]; 4]));
    }

    #[test]
    fn temporal_direct_in_a_frame_from_a_colocated_field() {
        // A frame of 1 x 4 macroblocks; colPic is a field of the woven pair. Frame rows 2 and 3
        // take field row 1 (mbAddrCol4), at yM 0 and 4, or 8 and 12.
        let f = frame(1, 4);
        let mut c = frame(1, 4);
        c.woven = true;
        let mut mv = [[0, 0]; 16];
        (mv[0], mv[2], mv[8], mv[10]) = ([8, 2], [8, 4], [8, 6], [8, 8]);
        // Top field records (row 1) and bottom field records (row 3), which refer to the
        // fields of the frame with ids 5 and 6.
        c.mbs[1] = colmb(mv, [0; 4], [5; 4]);
        c.mbs[3] = colmb([[16, -8]; 16], [0; 4], [6; 4]);
        let p = frame(1, 4);
        // The frame holding refPicCol (id 4) is index 1.
        let l0 = [field_rp(8, &p, [0, 0]), field_rp(4, &p, [0, 0])];
        let run = |field_poc, row, q| {
            let l1 = [field_rp(36, &c, field_poc)];
            run_in((0, false, true), 2, &l0, &l1, &f, ((0, row), q)).unwrap()
        };
        // The top field is nearer (POC 4 against 7): vertical 2 * mvCol. The pair has POC 4,
        // so DistScaleFactor is 128.
        for ((row, q), y) in [((2, 0), 2), ((2, 2), 4), ((3, 0), 6), ((3, 2), 8)] {
            let d = run([4, 7], row, q);
            assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [[4, y]; 4]), "{row} {q}");
        }
        // The bottom field is nearer, also when the distances are equal (then the pair has the
        // POC of pic0: mvCol is taken as it is).
        for (field_poc, mv) in [([7, 4], [8, -8]), ([0, 4], [16, -16])] {
            let d = run(field_poc, 2, 0);
            assert_eq!((d.ref_idx, d.mv[0]), ([1, 0], [mv; 4]), "{field_poc:?}");
        }
    }

    #[test]
    fn spatial_col_zero_flag_reads_the_unscaled_vector_of_the_other_structure() {
        // A frame whose colPic field moves by (0, 1): 2 in frame units, still colZeroFlag.
        let mut f = frame(2, 2);
        f.mbs[2] = inter([8, 8], 0);
        let mut c = frame(2, 2);
        c.woven = true;
        // The top field record of column 1.
        c.mbs[1] = colmb([[0, 1]; 16], [0; 4], [5; 4]);
        let l1 = [field_rp(8, &c, [4, 9])];
        let d = run(true, true, 2, &[], &l1, &f, (1, 1), 0).unwrap();
        assert_eq!((d.ref_idx, d.mv[0]), ([0, -1], [[0, 0]; 4]));
    }

    #[test]
    fn temporal_direct_in_a_field_from_a_colocated_mbaff_frame() {
        // colPic is an MBAFF frame of 1 x 4 macroblocks: a frame pair, then a field pair.
        let f = frame(1, 2);
        let mut c = frame(1, 4);
        c.mbaff = true;
        let mut mv = [[0, 0]; 16];
        mv[0] = [8, -7];
        c.mbs[0] = colmb(mv, [0; 4], [4; 4]);
        for (row, mv0, mv10, id) in [(2, [8, 2], [8, 4], 5), (3, [16, -8], [16, -4], 6)] {
            (mv[0], mv[10]) = (mv0, mv10);
            c.mbs[row] = MbInfo {
                field: true,
                ..colmb(mv, [0; 4], [id; 4])
            };
        }
        let p = frame(1, 4);
        let l0 = [field_rp(6, &p, [0, 0]), field_rp(5, &p, [0, 0])];
        let run = |parity: u8, row, q| {
            let l1 = [field_rp(9 << 2 | parity, &c, [4, 4])];
            let d = run_in((parity, false, true), 2, &l0, &l1, &f, ((0, row), q)).unwrap();
            (d.ref_idx, d.mv[0])
        };
        // The frame pair: Frm_To_Fld, the field of refPicCol (frame id 4) of this parity.
        assert_eq!(run(1, 0, 0), ([1, 0], [[4, -1]; 4]));
        // The field pair: the macroblock of this parity, One_To_One.
        assert_eq!(run(1, 1, 0), ([1, 0], [[4, 1]; 4]));
        assert_eq!(run(1, 1, 2), ([1, 0], [[4, 2]; 4]));
        assert_eq!(run(2, 1, 0), ([0, 0], [[8, -4]; 4]));
        assert_eq!(run(2, 1, 2), ([0, 0], [[8, -2]; 4]));
    }

    #[test]
    fn temporal_direct_in_an_mbaff_frame_from_a_colocated_field_pair() {
        // colPic: the records of the top field in rows 0 and 1, of the bottom one in 2 and 3.
        // The pair at rows 2 and 3 of the MBAFF frame takes field row 1 (mbAddrCol5).
        let mut f = frame(1, 4);
        f.mbaff = true;
        let mut c = frame(1, 4);
        c.woven = true;
        let mut mv = [[0, 0]; 16];
        (mv[0], mv[8], mv[10]) = ([8, 2], [8, 6], [8, 8]);
        c.mbs[1] = colmb(mv, [0; 4], [5; 4]);
        (mv[0], mv[8], mv[10]) = ([16, -8], [16, -6], [16, -4]);
        c.mbs[3] = colmb(mv, [0; 4], [6; 4]);
        let p = frame(1, 4);
        // Field macroblocks (rows 2 and 3): the field of their parity, One_To_One.
        let field = |parity: u8, q| {
            let l0 = [parity, 3 - parity].map(|i| field_rp(4 | i, &p, [0, 0]));
            let l1 = [field_rp(9 << 2 | parity, &c, [4, 4])];
            let pos = (0, 1 + usize::from(parity));
            let d = run_in((parity, false, true), 2, &l0, &l1, &f, (pos, q)).unwrap();
            (d.ref_idx, d.mv[0])
        };
        assert_eq!(field(1, 0), ([0, 0], [[4, 1]; 4]));
        assert_eq!(field(1, 2), ([0, 0], [[4, 4]; 4]));
        assert_eq!(field(2, 0), ([0, 0], [[8, -4]; 4]));
        assert_eq!(field(2, 2), ([0, 0], [[8, -2]; 4]));
        // Frame macroblocks: the field nearer in POC, Fld_To_Frm.
        let l0 = [field_rp(8, &p, [0, 0]), field_rp(4, &p, [0, 0])];
        let frm = |field_poc, row, q| {
            let l1 = [field_rp(36, &c, field_poc)];
            let d = run_in((0, false, true), 2, &l0, &l1, &f, ((0, row), q)).unwrap();
            (d.ref_idx, d.mv[0])
        };
        assert_eq!(frm([4, 7], 2, 0), ([1, 0], [[4, 2]; 4]));
        assert_eq!(frm([4, 7], 3, 0), ([1, 0], [[4, 6]; 4]));
        assert_eq!(frm([4, 7], 3, 2), ([1, 0], [[4, 8]; 4]));
        assert_eq!(frm([7, 4], 2, 0), ([1, 0], [[8, -8]; 4]));
        assert_eq!(frm([7, 4], 3, 0), ([1, 0], [[8, -6]; 4]));
    }

    #[test]
    fn missing_pictures_are_errors() {
        let f = frame(1, 1);
        let c = frame(1, 1);
        for spatial in [true, false] {
            let r = run(spatial, true, 2, &[], &[], &f, (0, 0), 0);
            assert_eq!(r, Err(Error::InvalidData("RefPicList1[0]")));
            let r = run(spatial, true, 2, &[], &[None], &f, (0, 0), 0);
            assert_eq!(r, Err(Error::InvalidData("RefPicList1[0]")));
        }
        // Temporal with RefPicList0[0] absent.
        let l1 = [rp(9, &c, 4, false)];
        let r = run(false, true, 2, &[None], &l1, &f, (0, 0), 0);
        assert_eq!(r, Err(Error::InvalidData("reference picture")));
    }

    #[test]
    fn extreme_vectors_saturate() {
        // tb 127, td 1: DistScaleFactor 1023; (1023 * -32768 + 128) >> 8 is far below i16::MIN.
        let f = frame(1, 1);
        let mut c = frame(1, 1);
        c.mbs[0] = colmb([[i16::MIN, i16::MAX]; 16], [0; 4], [1; 4]);
        let p0 = frame(1, 1);
        let (l0, l1) = ([rp(1, &p0, 0, false)], [rp(9, &c, 1, false)]);
        let d = run(false, true, 127, &l0, &l1, &f, (0, 0), 0).unwrap();
        assert_eq!(d.mv[0], [[i16::MIN, i16::MAX]; 4]);
        assert_eq!(d.mv[1], [[i16::MIN, i16::MAX]; 4]);
    }
}
