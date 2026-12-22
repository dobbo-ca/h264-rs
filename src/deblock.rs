//! The deblocking filter (8.7) of a whole frame, run once after all its slices are decoded:
//! per macroblock in address order, luma vertical edges left to right, then luma horizontal
//! edges top to bottom, then the same for Cb and Cr (8.7, 8.7.1); boundary strength (8.7.2.1),
//! thresholds from Tables 8-16 and 8-17 with qPav (8.7.2.2), and the bS < 4 and bS = 4 filters
//! (8.7.2.3, 8.7.2.4).

use crate::frame::{Frame, MbInfo, MbKind, blk_at};

/// Table 8-16: alpha' by indexA.
#[rustfmt::skip]
const ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13,
    15, 17, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162,
    182, 203, 226, 255, 255,
];

/// Table 8-16: beta' by indexB.
#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17,
    18, 18,
];

/// Table 8-17: t'C0 by bS (1, 2, 3) and indexA.
#[rustfmt::skip]
const TC0: [[u8; 52]; 3] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25,
    ],
];

/// One edge of one plane of the current macroblock: `bs` per run of samples along the edge
/// (4 luma samples or 2 chroma samples each), qPp / qPq and the offsets of the q macroblock.
struct Edge {
    vertical: bool,
    chroma: bool,
    bs: [u8; 4],
    qp_p: u8,
    qp_q: u8,
    offset_a: i8,
    offset_b: i8,
}

/// Thresholds of one edge (8.7.2.2).
struct Thresh {
    alpha: i32,
    beta: i32,
    index_a: usize,
    chroma: bool,
}

/// 8.7.2.1 for frame macroblocks: `p` and `q` hold the two sides of the edge (the same record
/// for an internal edge), `blk_p` and `blk_q` the luma4x4BlkIdx of the blocks holding p0 and
/// q0. Intra: 4 on a macroblock edge, else 3; 2 when either block has `total_coeff` > 0 (with
/// `transform_8x8` the block is the 8x8 one holding the sample);
/// 1 when the number of motion vectors or the set of reference pictures differs, or the
/// vectors differ by 4 or more quarter samples as the four bS 1 rules of 8.7.2.1 say.
fn boundary_strength(p: &MbInfo, q: &MbInfo, mb_edge: bool, blk_p: usize, blk_q: usize) -> u8 {
    if p.kind.is_intra() || q.kind.is_intra() {
        return if mb_edge { 4 } else { 3 };
    }
    let coded = |m: &MbInfo, b: usize| {
        let (first, n) = if m.transform_8x8 { (b & !3, 4) } else { (b, 1) };
        m.total_coeff.iter().skip(first).take(n).any(|&t| t > 0)
    };
    if coded(p, blk_p) || coded(q, blk_q) {
        return 2;
    }
    u8::from(motion_differs(motion(p, blk_p), motion(q, blk_q)))
}

/// One used motion vector: the id of its reference picture and the vector.
type Mv = (u8, [i16; 2]);

/// The motion vectors predicting the 4x4 block `blk` of an inter macroblock: list 0 first,
/// then list 1, only the lists with predFlagLX 1 (`ref_idx_lx` >= 0).
fn motion(m: &MbInfo, blk: usize) -> [Option<Mv>; 2] {
    let used = |list: usize| {
        let q = blk / 4;
        if *m.ref_idx_lx(list).get(q)? < 0 {
            return None;
        }
        Some((*m.ref_id_lx(list).get(q)?, *m.mv_lx(list).get(blk)?))
    };
    match (used(0), used(1)) {
        (Some(a), Some(b)) => [Some(a), Some(b)],
        (Some(a), None) | (None, Some(a)) => [Some(a), None],
        (None, None) => [None, None],
    }
}

/// The bS 1 motion rules of 8.7.2.1 (mixedModeEdgeFlag 0): the pictures are compared as a
/// multiset, without regard to the list or the index (NOTE 1).
fn motion_differs(p: [Option<Mv>; 2], q: [Option<Mv>; 2]) -> bool {
    let far = |a: [i16; 2], b: [i16; 2]| {
        (i32::from(a[0]) - i32::from(b[0])).abs() >= 4
            || (i32::from(a[1]) - i32::from(b[1])).abs() >= 4
    };
    match (p, q) {
        ([None, None], [None, None]) => false,
        ([Some(a), None], [Some(b), None]) => a.0 != b.0 || far(a.1, b.1),
        ([Some(a0), Some(a1)], [Some(b0), Some(b1)]) => {
            if a0.0 != a1.0 {
                if a0.0 == b0.0 && a1.0 == b1.0 {
                    far(a0.1, b0.1) || far(a1.1, b1.1)
                } else if a0.0 == b1.0 && a1.0 == b0.0 {
                    far(a0.1, b1.1) || far(a1.1, b0.1)
                } else {
                    true
                }
            } else if b0.0 == a0.0 && b1.0 == a0.0 {
                (far(a0.1, b0.1) || far(a1.1, b1.1)) && (far(a0.1, b1.1) || far(a1.1, b0.1))
            } else {
                true
            }
        }
        _ => true,
    }
}

/// The bS of each 4-sample segment of luma edge `n` (0..4), vertical or horizontal, of `q`;
/// `p` is the left or upper macroblock for `n` 0 and `q` itself otherwise.
fn edge_bs(p: &MbInfo, q: &MbInfo, vertical: bool, n: usize) -> [u8; 4] {
    let mut bs = [0; 4];
    for (i, s) in bs.iter_mut().enumerate() {
        let (qx, qy) = if vertical {
            (4 * n, 4 * i)
        } else {
            (4 * i, 4 * n)
        };
        let (px, py) = match (n, vertical) {
            (0, true) => (12, qy),
            (0, false) => (qx, 12),
            (_, true) => (qx - 4, qy),
            (_, false) => (qx, qy - 4),
        };
        *s = boundary_strength(p, q, n == 0, blk_at(px, py), blk_at(qx, qy));
    }
    bs
}

/// qPp or qPq of plane `c`.
fn plane_qp(m: &MbInfo, c: usize) -> u8 {
    match c {
        0 => m.qp_y,
        1 => m.qp_c[0],
        _ => m.qp_c[1],
    }
}

/// The left (`left`) or upper neighbour of macroblock `(mx, my)` when its edge is filtered:
/// decoded, and in the same slice when `cur.filter_idc` is 2 (filterLeftMbEdgeFlag and
/// filterTopMbEdgeFlag, 8.7).
fn neighbour(f: &Frame, mx: usize, my: usize, left: bool, cur: &MbInfo) -> Option<MbInfo> {
    let (x, y) = if left {
        (mx.checked_sub(1)?, my)
    } else {
        (mx, my.checked_sub(1)?)
    };
    let m = *f.mb(x, y)?;
    let same = cur.filter_idc != 2 || m.slice == cur.slice;
    if m.kind != MbKind::NotDecoded && same {
        Some(m)
    } else {
        None
    }
}

/// Filters one line of samples across an edge (8.7.2.3, 8.7.2.4). `pos` is the index of q0
/// and `step` the distance between successive samples across the edge. None when a sample
/// lies outside the plane (the line is left alone).
fn filter_line(plane: &mut [u8], pos: usize, step: usize, bs: u8, t: &Thresh) -> Option<()> {
    let at = |k: usize| {
        if k < 4 {
            pos.checked_sub((4 - k) * step)
        } else {
            pos.checked_add((k - 4) * step)
        }
    };
    let mut s = [0i32; 8];
    for (k, v) in s.iter_mut().enumerate() {
        *v = i32::from(*plane.get(at(k)?)?);
    }
    let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
    if bs == 0
        || (p0 - q0).abs() >= t.alpha
        || (p1 - p0).abs() >= t.beta
        || (q1 - q0).abs() >= t.beta
    {
        return Some(());
    }
    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    let (mut np1, mut np2, mut nq1, mut nq2) = (p1, p2, q1, q2);
    let np0;
    let nq0;
    if bs < 4 {
        let row = TC0.get(usize::from(bs).checked_sub(1)?)?;
        let tc0 = i32::from(*row.get(t.index_a)?);
        let tc = if t.chroma {
            tc0 + 1
        } else {
            tc0 + i32::from(ap < t.beta) + i32::from(aq < t.beta)
        };
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        np0 = (p0 + delta).clamp(0, 255);
        nq0 = (q0 - delta).clamp(0, 255);
        if !t.chroma && ap < t.beta {
            np1 = p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0);
        }
        if !t.chroma && aq < t.beta {
            nq1 = q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0);
        }
    } else {
        let near = (p0 - q0).abs() < (t.alpha >> 2) + 2;
        if !t.chroma && ap < t.beta && near {
            np0 = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
            np1 = (p2 + p1 + p0 + q0 + 2) >> 2;
            np2 = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
        } else {
            np0 = (2 * p1 + p0 + q1 + 2) >> 2;
        }
        if !t.chroma && aq < t.beta && near {
            nq0 = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
            nq1 = (p0 + q0 + q1 + q2 + 2) >> 2;
            nq2 = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3;
        } else {
            nq0 = (2 * q1 + q0 + p1 + 2) >> 2;
        }
    }
    let out = [p3, np2, np1, np0, nq0, nq1, nq2, q3];
    for (k, v) in out.into_iter().enumerate() {
        *plane.get_mut(at(k)?)? = v.clamp(0, 255) as u8;
    }
    Some(())
}

/// Filters the edge whose first q0 sample is `(x, y)`: 16 lines for luma, 8 for chroma.
fn filter_edge(plane: &mut [u8], stride: usize, x: usize, y: usize, e: &Edge) {
    let q_av = (i32::from(e.qp_p) + i32::from(e.qp_q) + 1) >> 1;
    let index = |offset: i8| (q_av + i32::from(offset)).clamp(0, 51) as usize;
    let (index_a, index_b) = (index(e.offset_a), index(e.offset_b));
    let t = Thresh {
        alpha: ALPHA.get(index_a).map_or(0, |&a| i32::from(a)),
        beta: BETA.get(index_b).map_or(0, |&b| i32::from(b)),
        index_a,
        chroma: e.chroma,
    };
    let run = if e.chroma { 2 } else { 4 };
    let step = if e.vertical { 1 } else { stride };
    for i in 0..4 * run {
        let (lx, ly) = if e.vertical { (x, y + i) } else { (x + i, y) };
        let bs = e.bs.get(i / run).copied().unwrap_or(0);
        // A line outside the plane cannot happen for a decoded macroblock.
        let _ = filter_line(plane, ly * stride + lx, step, bs, &t);
    }
}

/// Deblocks `f` in place. Everything comes from `f.mbs` ([`MbInfo`](crate::frame::MbInfo)):
///
/// - Macroblocks with kind NotDecoded are skipped, and an edge to one is not filtered.
/// - filterLeftMbEdgeFlag / filterTopMbEdgeFlag (8.7): 0 at the picture edge, when the
///   current macroblock's `filter_idc` is 1, or when it is 2 and the neighbour's `slice`
///   differs; internal edges are filtered unless `filter_idc` is 1.
/// - With `transform_8x8` the internal luma edges 1 and 3 (x or y = 4, 12) are not filtered.
/// - bS (8.7.2.1, frames): 4 on a macroblock edge when either side is intra, 3 on an internal
///   edge of an intra macroblock; for inter macroblocks 2 when either 4x4 block has
///   `total_coeff` > 0, else 1 when the number of vectors or the set of reference pictures
///   (`ref_id` / `ref_id_l1` of the lists with `ref_idx` >= 0, list and index ignored) differs
///   or the vectors differ by >= 4 as the four rules of 8.7.2.1 say.
/// - filterOffsetA/B: `filter_offset_a`/`filter_offset_b` of the macroblock containing q0
///   (the current one). qPp/qPq: `qp_y` for luma, `qp_c[0]`/`qp_c[1]` for Cb/Cr, of the
///   macroblock on each side (I_PCM already stored as described there).
/// - Chroma (4:2:0): edges 0 and 2 of the 4x4 luma grid, i.e. chroma x or y = 0 and 4 of each
///   macroblock, with the bS of the luma edge at the matching position (8.7.2).
pub(crate) fn deblock_frame(f: &mut Frame) {
    let width = f.width_mbs.max(1);
    let stride = f.stride;
    for addr in 0..f.mbs.len() {
        let Some(&cur) = f.mbs.get(addr) else { break };
        if cur.kind == MbKind::NotDecoded || cur.filter_idc == 1 {
            continue;
        }
        let (mx, my) = (addr % width, addr / width);
        let left = neighbour(f, mx, my, true, &cur);
        let top = neighbour(f, mx, my, false, &cur);
        // Per direction and luma edge: the p macroblock and the bS of its four segments,
        // computed once and shared by all three planes.
        let mut edges = [[None; 4]; 2];
        for (vertical, row) in [true, false].into_iter().zip(edges.iter_mut()) {
            for (n, slot) in row.iter_mut().enumerate() {
                // transform_size_8x8_flag 1: no luma edges 1 and 3 (8.7). Chroma keeps its
                // own edges, which read the slots of luma edges 0 and 2.
                let side = if n == 0 && vertical {
                    left
                } else if n == 0 {
                    top
                } else {
                    (!cur.transform_8x8 || n == 2).then_some(cur)
                };
                *slot = side.map(|p| (p, edge_bs(&p, &cur, vertical, n)));
            }
        }
        for (c, (plane, &stride)) in f.planes.iter_mut().zip(&stride).enumerate() {
            let chroma = c > 0;
            let size = if chroma { 8 } else { 16 };
            let count = if chroma { 2 } else { 4 };
            for (vertical, row) in [true, false].into_iter().zip(&edges) {
                for n in 0..count {
                    // Chroma edge n takes the bS of luma edge 2n (8.7.2).
                    let Some(&Some((p, bs))) = row.get(if chroma { 2 * n } else { n }) else {
                        continue;
                    };
                    let e = Edge {
                        vertical,
                        chroma,
                        bs,
                        qp_p: plane_qp(&p, c),
                        qp_q: plane_qp(&cur, c),
                        offset_a: cur.filter_offset_a,
                        offset_b: cur.filter_offset_b,
                    };
                    let (ox, oy) = (size * mx, size * my);
                    let (x, y) = if vertical {
                        (ox + 4 * n, oy)
                    } else {
                        (ox, oy + 4 * n)
                    };
                    filter_edge(plane, stride, x, y, &e);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Ledger;
    use std::sync::Arc;

    fn frame(l: &Arc<Ledger>, w: u32, kind: MbKind, qp: u8, idc: u8) -> Frame {
        l.reset(1 << 20).unwrap();
        let mut f = Frame::new(w, 1, l).unwrap();
        for m in &mut f.mbs {
            m.kind = kind;
            m.qp_y = qp;
            m.qp_c = [qp; 2];
            m.filter_idc = idc;
        }
        f
    }

    /// Luma rows are `lo` left of `x` and `hi` from `x` on.
    fn step(f: &mut Frame, x: usize, lo: u8, hi: u8) {
        let stride = f.stride[0];
        for row in f.planes[0].chunks_mut(stride) {
            for (i, s) in row.iter_mut().enumerate() {
                *s = if i < x { lo } else { hi };
            }
        }
    }

    #[test]
    fn tables_have_the_spec_shape() {
        assert_eq!((ALPHA[15], ALPHA[16], ALPHA[51]), (0, 4, 255));
        assert_eq!((BETA[15], BETA[16], BETA[51]), (0, 2, 18));
        assert_eq!((TC0[0][22], TC0[0][23], TC0[0][51]), (0, 1, 13));
        assert_eq!((TC0[1][20], TC0[1][21], TC0[1][51]), (0, 1, 17));
        assert_eq!((TC0[2][16], TC0[2][17], TC0[2][51]), (0, 1, 25));
    }

    #[test]
    fn strong_filter_on_a_macroblock_edge() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 2, MbKind::I16x16, 40, 0);
        step(&mut f, 16, 100, 110);
        deblock_frame(&mut f);
        for row in f.planes[0].chunks(32) {
            assert_eq!(
                row[11..21],
                [100, 100, 101, 103, 104, 106, 108, 109, 110, 110]
            );
            assert!(row[21..].iter().all(|&s| s == 110));
        }
    }

    #[test]
    fn normal_filter_on_an_internal_edge() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 1, MbKind::I4x4, 40, 0);
        step(&mut f, 8, 100, 110);
        deblock_frame(&mut f);
        for row in f.planes[0].chunks(16) {
            assert_eq!(row[5..10], [100, 102, 104, 106, 107]);
        }
    }

    #[test]
    fn idc_1_and_idc_2_across_slices_do_nothing() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 2, MbKind::I16x16, 40, 1);
        step(&mut f, 16, 100, 110);
        let before = f.planes[0].clone();
        deblock_frame(&mut f);
        assert_eq!(f.planes[0], before);
        for (i, m) in f.mbs.iter_mut().enumerate() {
            m.filter_idc = 2;
            m.slice = i as u32;
        }
        deblock_frame(&mut f);
        assert_eq!(f.planes[0], before);
    }

    #[test]
    fn pcm_side_uses_qp_zero() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 2, MbKind::Pcm, 0, 0);
        step(&mut f, 16, 100, 110);
        let before = f.planes[0].clone();
        deblock_frame(&mut f);
        assert_eq!(f.planes[0], before);
    }

    #[test]
    fn chroma_uses_the_chroma_filter() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 2, MbKind::I16x16, 40, 0);
        let stride = f.stride[1];
        for row in f.planes[1].chunks_mut(stride) {
            for (i, s) in row.iter_mut().enumerate() {
                *s = if i < 8 { 100 } else { 110 };
            }
        }
        deblock_frame(&mut f);
        // bS 4, chroma style: p0' = (2*p1 + p0 + q1 + 2) >> 2, q0' = (2*q1 + q0 + p1 + 2) >> 2.
        assert_eq!(f.planes[1][5..11], [100, 100, 103, 108, 110, 110]);
    }

    fn inter(mv: [i16; 2], ref_id: u8) -> MbInfo {
        MbInfo {
            kind: MbKind::Inter,
            mv: [mv; 16],
            ref_id: [ref_id; 4],
            ..MbInfo::default()
        }
    }

    #[test]
    fn coefficients_on_one_side_give_bs_2() {
        let p = inter([0, 0], 0);
        let mut q = inter([0, 0], 0);
        // q blocks left to right at rows 0..4 are 0, 2, 8, 10.
        q.total_coeff[2] = 1;
        assert_eq!(edge_bs(&p, &q, true, 0), [0, 2, 0, 0]);
        // The same block seen from the p side (its right column is 5, 7, 13, 15).
        let mut p2 = p;
        p2.total_coeff[13] = 3;
        assert_eq!(edge_bs(&p2, &inter([0, 0], 0), true, 0), [0, 0, 2, 0]);
        // Horizontal internal edge 1: p block above is 0..4, q below 2, 3, 6, 7.
        let mut m = inter([0, 0], 0);
        m.total_coeff[6] = 1;
        assert_eq!(edge_bs(&m, &m, false, 1), [0, 0, 2, 0]);
    }

    #[test]
    fn motion_difference_threshold_is_4_quarter_samples() {
        let p = inter([0, 0], 0);
        assert_eq!(edge_bs(&p, &inter([3, 0], 0), true, 0), [0; 4]);
        assert_eq!(edge_bs(&p, &inter([4, 0], 0), true, 0), [1; 4]);
        assert_eq!(edge_bs(&p, &inter([0, -4], 0), false, 0), [1; 4]);
        assert_eq!(edge_bs(&p, &inter([-3, 3], 0), false, 0), [0; 4]);
        // The extremes do not overflow.
        let (lo, hi) = (inter([i16::MIN; 2], 0), inter([i16::MAX; 2], 0));
        assert_eq!(edge_bs(&lo, &hi, true, 0), [1; 4]);
    }

    #[test]
    fn different_reference_pictures_give_bs_1() {
        let (p, q) = (inter([0, 0], 3), inter([0, 0], 4));
        assert_eq!(edge_bs(&p, &q, true, 0), [1; 4]);
        assert_eq!(edge_bs(&p, &inter([0, 0], 3), true, 0), [0; 4]);
        // Per 8x8 quadrant: only the lower left quadrant of q differs.
        let mut q = inter([0, 0], 3);
        q.ref_id[2] = 5;
        assert_eq!(edge_bs(&q, &q, false, 2), [1, 1, 0, 0]);
    }

    #[test]
    fn internal_edges_of_a_16x8_macroblock() {
        let mut m = inter([0, 0], 0);
        for v in &mut m.mv[8..] {
            *v = [0, 8];
        }
        assert_eq!(edge_bs(&m, &m, false, 1), [0; 4]);
        assert_eq!(edge_bs(&m, &m, false, 2), [1; 4]);
        assert_eq!(edge_bs(&m, &m, false, 3), [0; 4]);
        for n in 1..4 {
            assert_eq!(edge_bs(&m, &m, true, n), [0; 4]);
        }
    }

    #[test]
    fn intra_beside_inter_is_still_4_or_3() {
        let i = MbInfo {
            kind: MbKind::I4x4,
            ..MbInfo::default()
        };
        let p = inter([0, 0], 0);
        assert_eq!(edge_bs(&i, &p, true, 0), [4; 4]);
        assert_eq!(edge_bs(&p, &i, false, 0), [4; 4]);
        assert_eq!(edge_bs(&i, &i, true, 2), [3; 4]);
    }

    /// A B macroblock using both lists for every quadrant: `(picture id, vector)` per list.
    fn bi((id0, mv0): (u8, [i16; 2]), (id1, mv1): (u8, [i16; 2])) -> MbInfo {
        MbInfo {
            kind: MbKind::Inter,
            mv: [mv0; 16],
            ref_idx: [0; 4],
            ref_id: [id0; 4],
            mv_l1: [mv1; 16],
            ref_idx_l1: [0; 4],
            ref_id_l1: [id1; 4],
            ..MbInfo::default()
        }
    }

    /// A B macroblock using only list 1.
    fn l1_only(id: u8, mv: [i16; 2]) -> MbInfo {
        MbInfo {
            kind: MbKind::Inter,
            ref_idx: [-1; 4],
            mv_l1: [mv; 16],
            ref_idx_l1: [0; 4],
            ref_id_l1: [id; 4],
            ..MbInfo::default()
        }
    }

    fn bs0(p: &MbInfo, q: &MbInfo) -> [u8; 4] {
        edge_bs(p, q, true, 0)
    }

    #[test]
    fn bi_prediction_ignores_which_list_holds_which_picture() {
        let (a, b) = ((3, [0, 0]), (4, [9, -9]));
        // The same two pictures with the same vectors, the lists swapped.
        assert_eq!(bs0(&bi(a, b), &bi(b, a)), [0; 4]);
        // A vector of one picture differs by 4.
        assert_eq!(bs0(&bi(a, b), &bi(b, (3, [4, 0]))), [1; 4]);
        assert_eq!(bs0(&bi(a, b), &bi(b, (3, [3, -3]))), [0; 4]);
        // A different picture.
        assert_eq!(bs0(&bi(a, b), &bi(a, (5, [9, -9]))), [1; 4]);
    }

    #[test]
    fn a_different_number_of_vectors_gives_bs_1() {
        let (a, b) = ((3, [0, 0]), (4, [0, 0]));
        assert_eq!(bs0(&bi(a, b), &l1_only(4, [0, 0])), [1; 4]);
        assert_eq!(bs0(&l1_only(4, [0, 0]), &bi(a, b)), [1; 4]);
        assert_eq!(bs0(&bi(a, a), &l1_only(3, [0, 0])), [1; 4]);
    }

    #[test]
    fn one_vector_each_ignores_the_list() {
        // A P macroblock (list 0, picture 3) beside a B macroblock using list 1 only.
        let p = inter([2, 2], 3);
        assert_eq!(bs0(&p, &l1_only(3, [2, 2])), [0; 4]);
        assert_eq!(bs0(&p, &l1_only(3, [6, 2])), [1; 4]);
        assert_eq!(bs0(&p, &l1_only(4, [2, 2])), [1; 4]);
    }

    #[test]
    fn the_same_picture_twice_needs_both_conditions() {
        let id = 7;
        let m = |v0, v1| bi((id, v0), (id, v1));
        let (z, e) = ([0, 0], [8, 0]);
        // Only the list 0 / list 0, list 1 / list 1 pairing differs.
        assert_eq!(bs0(&m(z, e), &m(e, z)), [0; 4]);
        // Only the crossed pairing differs.
        assert_eq!(bs0(&m(z, e), &m(z, e)), [0; 4]);
        // Both differ.
        assert_eq!(bs0(&m(z, z), &m(e, e)), [1; 4]);
    }

    #[test]
    fn two_different_pictures_are_paired_by_picture() {
        let (z, e) = ([0, 0], [8, 0]);
        // Picture 3 moves by 8 between the two sides although list 0 vs list 0 matches.
        assert_eq!(bs0(&bi((3, z), (4, z)), &bi((3, e), (4, z))), [1; 4]);
        assert_eq!(bs0(&bi((3, z), (4, z)), &bi((4, z), (3, e))), [1; 4]);
        assert_eq!(bs0(&bi((3, z), (4, e)), &bi((4, e), (3, z))), [0; 4]);
    }

    #[test]
    fn coefficients_beat_bi_prediction_motion() {
        let mut q = bi((3, [0, 0]), (4, [0, 0]));
        q.total_coeff[0] = 1;
        assert_eq!(bs0(&bi((3, [0, 0]), (4, [0, 0])), &q), [2, 0, 0, 0]);
    }

    #[test]
    fn transform_8x8_has_no_internal_4x4_luma_edges() {
        let l = Arc::new(Ledger::default());
        for kind in [MbKind::Inter, MbKind::I4x4] {
            let run = |x: usize, transform_8x8: bool| {
                let mut f = frame(&l, 1, kind, 40, 0);
                for m in &mut f.mbs {
                    m.total_coeff = [1; 24];
                    m.transform_8x8 = transform_8x8;
                }
                step(&mut f, x, 100, 110);
                let before = f.planes[0].clone();
                deblock_frame(&mut f);
                f.planes[0] != before
            };
            assert!(!run(4, true));
            assert!(!run(12, true));
            assert!(run(4, false));
            assert!(run(8, true));
        }
    }

    #[test]
    fn bs_2_reads_the_whole_8x8_block() {
        let mut m = inter([0, 0], 0);
        m.total_coeff[3] = 1;
        assert_eq!(edge_bs(&m, &m, true, 2), [0, 2, 0, 0]);
        m.transform_8x8 = true;
        // Rows 0..4: p block 1 and q block 4; block 1 lies in the coded 8x8 block 0.
        assert_eq!(edge_bs(&m, &m, true, 2), [2, 2, 0, 0]);
        // Across a macroblock edge, only the coded side has the 8x8 transform.
        assert_eq!(edge_bs(&inter([0, 0], 0), &m, true, 0), [2, 2, 0, 0]);
    }
}
