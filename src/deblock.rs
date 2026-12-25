//! The deblocking filter (8.7) of a whole frame, run once after all its slices are decoded:
//! per macroblock in address order, luma vertical edges left to right, then luma horizontal
//! edges top to bottom, then the same for Cb and Cr (8.7, 8.7.1); boundary strength (8.7.2.1),
//! thresholds from Tables 8-16 and 8-17 with qPav (8.7.2.2), and the bS < 4 and bS = 4 filters
//! (8.7.2.3, 8.7.2.4).

use crate::frame::{Frame, MbInfo, MbKind};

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

/// One edge with its thresholds (8.7.2.2), as the line filters and `crate::simd` take it.
pub(crate) struct Filter {
    pub(crate) vertical: bool,
    pub(crate) chroma: bool,
    pub(crate) bs: [u8; 4],
    pub(crate) alpha: i32,
    pub(crate) beta: i32,
    /// t'C0 of each segment; None for bS 0 and 4.
    pub(crate) tc0: [Option<i32>; 4],
}

/// The luma4x4BlkIdx of the four blocks along vertical luma edge `n` (column `n`, top to
/// bottom) and along horizontal luma edge `n` (row `n`, left to right).
#[rustfmt::skip]
const COL_BLKS: [[u8; 4]; 4] = [[0, 2, 8, 10], [1, 3, 9, 11], [4, 6, 12, 14], [5, 7, 13, 15]];
#[rustfmt::skip]
const ROW_BLKS: [[u8; 4]; 4] = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];

/// Bit b is set when luma block b has coefficients for bS 2 (8.7.2.1): `total_coeff` > 0, with
/// `transform_8x8` anywhere in the 8x8 block holding it.
fn coded_mask(m: &MbInfo) -> u16 {
    let blocks = m.total_coeff.iter().take(16).rev();
    let mask = blocks.fold(0u16, |acc, &t| (acc << 1) | u16::from(t > 0));
    if m.transform_8x8 {
        ((mask | (mask >> 1) | (mask >> 2) | (mask >> 3)) & 0x1111) * 0xF
    } else {
        mask
    }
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
/// multiset, without regard to the list or the index (NOTE 1). Vertical components differ from
/// `min_y` quarter samples on: 4, and 2 in a field picture or for a field macroblock of
/// an MBAFF frame, whose units are field samples (NOTE 3).
fn motion_differs(p: [Option<Mv>; 2], q: [Option<Mv>; 2], min_y: i32) -> bool {
    let far = |a: [i16; 2], b: [i16; 2]| {
        (i32::from(a[0]) - i32::from(b[0])).abs() >= 4
            || (i32::from(a[1]) - i32::from(b[1])).abs() >= min_y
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

/// Every 4x4 block of `m` has the same motion, so [`motion_differs`] is false between any two
/// of them.
fn uniform_motion(m: &MbInfo) -> bool {
    (0..2).all(|list| {
        let (idx, id, mv) = (m.ref_idx_lx(list), m.ref_id_lx(list), m.mv_lx(list));
        // A fold for `mv`: `==` on its 64 bytes is a call to memcmp.
        let one_mv = mv.iter().fold(true, |same, &v| same & (v == mv[0]));
        *idx == [idx[0]; 4] && *id == [id[0]; 4] && one_mv
    })
}

/// The bS (8.7.2.1) of each 4-sample segment of luma edge `n` (0..4), vertical or horizontal, of
/// `q`; `p` is the left or upper macroblock for `n` 0 and `q` itself otherwise, `coded_p` and
/// `coded_q` their [`coded_mask`], `field` set in a field picture or for a field
/// macroblock of an MBAFF frame. Intra: 4 on a macroblock
/// edge (3 on a horizontal one in a field), else 3; 2 when either block is coded; 1 when the
/// number of motion vectors or the set of reference pictures differs, or the vectors differ as
/// the four bS 1 rules of 8.7.2.1 say ([`motion_differs`]).
fn luma_bs(
    p: &MbInfo,
    coded_p: u16,
    q: &MbInfo,
    coded_q: u16,
    vertical: bool,
    n: usize,
    field: bool,
) -> [u8; 4] {
    if p.kind.is_intra() || q.kind.is_intra() {
        let strong = n == 0 && (vertical || !field);
        return [if strong { 4 } else { 3 }; 4];
    }
    // P_Skip (skipped, not B_Skip): one vector and picture for all blocks, no coefficients.
    if n > 0 && q.skip && !q.direct_mb && coded_q == 0 {
        return [0; 4];
    }
    let blks = if vertical { &COL_BLKS } else { &ROW_BLKS };
    let min_y = if field { 2 } else { 4 };
    // Inside a macroblock of one motion only the coefficients can give a bS.
    let still = n > 0 && uniform_motion(q);
    let mut bs = [0; 4];
    // p0 of edge 0 lies in the last column or row of the neighbour.
    let (Some(blks_q), Some(blks_p)) = (blks.get(n), blks.get((n + 3) % 4)) else {
        return bs;
    };
    for ((s, &blk_q), &blk_p) in bs.iter_mut().zip(blks_q).zip(blks_p) {
        let (blk_p, blk_q) = (usize::from(blk_p), usize::from(blk_q));
        *s = if ((coded_p >> blk_p) | (coded_q >> blk_q)) & 1 != 0 {
            2
        } else {
            u8::from(!still && motion_differs(motion(p, blk_p), motion(q, blk_q), min_y))
        };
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

/// The left or upper neighbour, at `addr`, of a macroblock when their edge is filtered:
/// decoded, and in the same slice when `cur.filter_idc` is 2 (filterLeftMbEdgeFlag and
/// filterTopMbEdgeFlag, 8.7).
fn neighbour<'a>(mbs: &'a [MbInfo], addr: Option<usize>, cur: &MbInfo) -> Option<&'a MbInfo> {
    let m = mbs.get(addr?)?;
    let same = cur.filter_idc != 2 || m.slice == cur.slice;
    (m.kind != MbKind::NotDecoded && same).then_some(m)
}

/// Calls `filter(i, line)` for the `N` lines of the edge whose first q0 sample is `(x, y)`;
/// `line` holds p3, p2, p1, p0, q0, q1, q2, q3 and is stored back. Samples outside the plane
/// cannot happen for a decoded macroblock; such a line or edge is left alone.
#[allow(clippy::indexing_slicing, reason = "i < N, the length of every row")]
fn for_lines<const N: usize>(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    vertical: bool,
    mut filter: impl FnMut(usize, &mut [u8; 8]),
) {
    if vertical {
        let Some(first) = x.checked_sub(4) else {
            return;
        };
        for i in 0..N {
            let line = plane.get_mut((y + i) * stride + first..);
            if let Some(line) = line.and_then(|s| s.first_chunk_mut()) {
                filter(i, line);
            }
        }
        return;
    }
    let Some(top) = y.checked_sub(4) else { return };
    let start = top * stride + x;
    let Some(window) = plane.get_mut(start..start + 7 * stride + N) else {
        return;
    };
    let mut rows = [[0u8; N]; 8];
    for (row, src) in rows.iter_mut().zip(window.chunks(stride)) {
        if let Some(src) = src.first_chunk() {
            *row = *src;
        }
    }
    for i in 0..N {
        let mut line = rows.each_ref().map(|r| r[i]);
        filter(i, &mut line);
        for (row, v) in rows.iter_mut().zip(line) {
            row[i] = v;
        }
    }
    for (row, dst) in rows.iter().zip(window.chunks_mut(stride)) {
        if let Some(dst) = dst.first_chunk_mut() {
            *dst = *row;
        }
    }
}

/// filterSamplesFlag without the bS condition (8.7.2.2).
fn active(p1: i32, p0: i32, q0: i32, q1: i32, alpha: i32, beta: i32) -> bool {
    (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta
}

/// Luma, bS < 4 (8.7.2.3).
fn luma_normal(line: &mut [u8; 8], alpha: i32, beta: i32, tc0: i32) {
    let [_, p2, p1, p0, q0, q1, q2, _] = line.map(i32::from);
    if !active(p1, p0, q0, q1, alpha, beta) {
        return;
    }
    let ap = (p2 - p0).abs() < beta;
    let aq = (q2 - q0).abs() < beta;
    let tc = tc0 + i32::from(ap) + i32::from(aq);
    let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
    let [_, _, o1, o0, n0, n1, _, _] = line;
    *o0 = (p0 + delta).clamp(0, 255) as u8;
    *n0 = (q0 - delta).clamp(0, 255) as u8;
    if ap {
        let d = (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1;
        *o1 = (p1 + d.clamp(-tc0, tc0)).clamp(0, 255) as u8;
    }
    if aq {
        let d = (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1;
        *n1 = (q1 + d.clamp(-tc0, tc0)).clamp(0, 255) as u8;
    }
}

/// Luma, bS 4 (8.7.2.4). Every result is a rounded average of samples, so it fits u8.
fn luma_strong(line: &mut [u8; 8], alpha: i32, beta: i32) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = line.map(i32::from);
    if !active(p1, p0, q0, q1, alpha, beta) {
        return;
    }
    let near = (p0 - q0).abs() < (alpha >> 2) + 2;
    let [_, o2, o1, o0, n0, n1, n2, _] = line;
    if near && (p2 - p0).abs() < beta {
        *o0 = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
        *o1 = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
        *o2 = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
    } else {
        *o0 = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
    }
    if near && (q2 - q0).abs() < beta {
        *n0 = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
        *n1 = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
        *n2 = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
    } else {
        *n0 = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
}

/// Chroma (8.7.2.3, 8.7.2.4): `tc0` is t'C0 for bS < 4, None for bS 4.
fn chroma_line(line: &mut [u8; 8], alpha: i32, beta: i32, tc0: Option<i32>) {
    let [_, _, p1, p0, q0, q1, _, _] = line.map(i32::from);
    if !active(p1, p0, q0, q1, alpha, beta) {
        return;
    }
    let [_, _, _, o0, n0, _, _, _] = line;
    if let Some(tc0) = tc0 {
        let tc = tc0 + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        *o0 = (p0 + delta).clamp(0, 255) as u8;
        *n0 = (q0 - delta).clamp(0, 255) as u8;
    } else {
        *o0 = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        *n0 = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
}

/// Filters the edge whose first q0 sample is `(x, y)`: 16 lines for luma, 8 for chroma. Luma
/// bS is 4 on the whole edge or on none of it (8.7.2.1, frames).
fn filter_edge(plane: &mut [u8], stride: usize, x: usize, y: usize, e: &Edge) {
    let Some(filter) = thresholds(e) else {
        return;
    };
    if !crate::simd::deblock::filter_edge(plane, stride, x, y, &filter) {
        filter_scalar(plane, stride, x, y, &filter);
    }
}

/// `e` with its thresholds (8.7.2.2); None when no line of it can be filtered.
fn thresholds(e: &Edge) -> Option<Filter> {
    if e.bs == [0; 4] {
        return None;
    }
    let q_av = (i32::from(e.qp_p) + i32::from(e.qp_q) + 1) >> 1;
    let index = |offset: i8| (q_av + i32::from(offset)).clamp(0, 51) as usize;
    let (index_a, index_b) = (index(e.offset_a), index(e.offset_b));
    // alpha' or beta' is 0 below index 16: no line passes.
    if index_a < 16 || index_b < 16 {
        return None;
    }
    let (&alpha, &beta) = (ALPHA.get(index_a)?, BETA.get(index_b)?);
    // t'C0 of each segment; None for bS 0 and 4.
    let tc0 = e.bs.map(|bs| {
        let row = TC0.get(usize::from(bs).checked_sub(1)?)?;
        row.get(index_a).map(|&v| i32::from(v))
    });
    Some(Filter {
        vertical: e.vertical,
        chroma: e.chroma,
        bs: e.bs,
        alpha: i32::from(alpha),
        beta: i32::from(beta),
        tc0,
    })
}

/// [`filter_edge`] one line at a time, for what no kernel covers.
pub(crate) fn filter_scalar(plane: &mut [u8], stride: usize, x: usize, y: usize, edge: &Filter) {
    let &Filter {
        vertical: v,
        chroma,
        bs,
        alpha,
        beta,
        tc0,
    } = edge;
    if chroma {
        for_lines::<8>(plane, stride, x, y, v, |i, line| {
            match (bs.get(i / 2), tc0.get(i / 2)) {
                (Some(&4), _) => chroma_line(line, alpha, beta, None),
                (_, Some(&Some(tc0))) => chroma_line(line, alpha, beta, Some(tc0)),
                _ => {}
            }
        });
    } else if bs == [4; 4] {
        for_lines::<16>(plane, stride, x, y, v, |_, line| {
            luma_strong(line, alpha, beta)
        });
    } else {
        for_lines::<16>(plane, stride, x, y, v, |i, line| {
            if let Some(&Some(tc0)) = tc0.get(i / 4) {
                luma_normal(line, alpha, beta, tc0);
            }
        });
    }
}

/// Deblocks `f` in place. Everything comes from `f.mbs` ([`MbInfo`](crate::frame::MbInfo)):
///
/// - Macroblocks with kind NotDecoded are skipped, and an edge to one is not filtered.
/// - filterLeftMbEdgeFlag / filterTopMbEdgeFlag (8.7): 0 at the picture edge, when the
///   current macroblock's `filter_idc` is 1, or when it is 2 and the neighbour's `slice`
///   differs; internal edges are filtered unless `filter_idc` is 1.
/// - With `transform_8x8` the internal luma edges 1 and 3 (x or y = 4, 12) are not filtered.
/// - bS (8.7.2.1): 4 on a macroblock edge when either side is intra (3 on a horizontal one with
///   `field`), 3 on an internal edge of an intra macroblock; for inter macroblocks 2 when either
///   4x4 block has `total_coeff` > 0, else 1 when the number of vectors or the set of reference
///   pictures (`ref_id` / `ref_id_l1` of the lists with `ref_idx` >= 0, list and index ignored)
///   differs or the vectors differ by >= 4 (vertically 2 with `field`) as the four rules of
///   8.7.2.1 say.
/// - filterOffsetA/B: `filter_offset_a`/`filter_offset_b` of the macroblock containing q0
///   (the current one). qPp/qPq: `qp_y` for luma, `qp_c[0]`/`qp_c[1]` for Cb/Cr, of the
///   macroblock on each side (I_PCM already stored as described there).
/// - Chroma (4:2:0): edges 0 and 2 of the 4x4 luma grid, i.e. chroma x or y = 0 and 4 of each
///   macroblock, with the bS of the luma edge at the matching position (8.7.2).
pub(crate) fn deblock_frame(f: &mut Frame, field: bool) {
    let Frame {
        width_mbs,
        planes,
        stride,
        mbs,
        ..
    } = f;
    let width = (*width_mbs).max(1);
    let mbs: &[MbInfo] = mbs;
    for (addr, cur) in mbs.iter().enumerate() {
        if cur.kind == MbKind::NotDecoded || cur.filter_idc == 1 {
            continue;
        }
        let (mx, my) = (addr % width, addr / width);
        let left = neighbour(mbs, (mx > 0).then(|| addr - 1), cur);
        let top = neighbour(mbs, addr.checked_sub(width), cur);
        let coded = coded_mask(cur);
        // Per direction and luma edge: the p macroblock and the bS of its four segments,
        // computed once and shared by all three planes.
        let mut edges = [[None; 4]; 2];
        let sides = [(true, left), (false, top)];
        for ((vertical, side), row) in sides.into_iter().zip(edges.iter_mut()) {
            for (n, slot) in row.iter_mut().enumerate() {
                // transform_size_8x8_flag 1: no luma edges 1 and 3 (8.7). Chroma keeps its
                // own edges, which read the slots of luma edges 0 and 2.
                *slot = if n == 0 {
                    side.map(|p| (p, luma_bs(p, coded_mask(p), cur, coded, vertical, n, field)))
                } else {
                    (!cur.transform_8x8 || n == 2)
                        .then(|| (cur, luma_bs(cur, coded, cur, coded, vertical, n, field)))
                };
            }
        }
        for (c, (plane, &stride)) in planes.iter_mut().zip(stride.iter()).enumerate() {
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
                        qp_p: plane_qp(p, c),
                        qp_q: plane_qp(cur, c),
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

/// The member of a macroblock pair, `[top, bottom]`, that `bottom` (0 or 1) selects.
fn of<T>(pair: [T; 2], bottom: usize) -> T {
    let [t, b] = pair;
    if bottom == 0 { t } else { b }
}

/// The left edge of a macroblock of an MBAFF frame beside a pair of the other kind
/// (mixedModeEdgeFlag 1): the p macroblock changes with the line, so each line is filtered on
/// its own, in eight groups with their own bS and qPp. `left` is that pair, `bottom` the place
/// of `cur` in its own, `row` its row of macroblocks in `planes`, which [`rows_of`] gives: every
/// other row of the picture for a field macroblock.
fn mixed_left_edge(
    planes: &mut [(&mut [u8], usize); 3],
    mx: usize,
    row: usize,
    cur: &MbInfo,
    bottom: usize,
    left: [Option<&MbInfo>; 2],
) {
    // The member of the left pair that group `i` lies in.
    let side = |i: usize| of(left, if cur.field { i / 4 } else { i % 2 });
    let coded = coded_mask(cur);
    let bs: [u8; 8] = std::array::from_fn(|i| {
        let Some(p) = side(i) else { return 0 };
        if p.kind.is_intra() || cur.kind.is_intra() {
            return 4;
        }
        // The row of 4x4 blocks of p that the lines of the group lie in.
        let p_row = if cur.field { i % 4 } else { 2 * bottom + i / 4 };
        let (q, p_blks) = (COL_BLKS[0].get(i / 2), COL_BLKS[3].get(p_row));
        let (Some(&q), Some(&p_blk)) = (q, p_blks) else {
            return 0;
        };
        // Without coefficients the mixed edge itself gives bS 1.
        1 + u8::from((coded >> q | coded_mask(p) >> p_blk) & 1 != 0)
    });
    for (c, (plane, stride)) in planes.iter_mut().enumerate() {
        let chroma = c > 0;
        let size = if chroma { 8 } else { 16 };
        for line in 0..size {
            // Chroma line k lies in group k; luma line l in the group of its own field.
            let i = match (chroma, cur.field) {
                (true, _) => line,
                (false, true) => line / 2,
                (false, false) => 2 * (line / 4) + line % 2,
            };
            let (Some(p), Some(&bs)) = (side(i), bs.get(i)) else {
                continue;
            };
            let e = Edge {
                vertical: true,
                chroma,
                bs: [bs; 4],
                qp_p: plane_qp(p, c),
                qp_q: plane_qp(cur, c),
                offset_a: cur.filter_offset_a,
                offset_b: cur.filter_offset_b,
            };
            let Some(f) = thresholds(&e) else { continue };
            let y = size * row + line;
            for_lines::<1>(plane, *stride, size * mx, y, true, |_, s| {
                match (chroma, f.tc0[0]) {
                    (true, tc0) => chroma_line(s, f.alpha, f.beta, tc0),
                    (false, Some(tc0)) => luma_normal(s, f.alpha, f.beta, tc0),
                    (false, None) => luma_strong(s, f.alpha, f.beta),
                }
            });
        }
    }
}

/// The three planes from row `first` on, `step` picture rows from one row to the next.
fn rows_of(
    planes: &mut [Vec<u8>; 3],
    stride: [usize; 3],
    (first, step): (usize, usize),
) -> [(&mut [u8], usize); 3] {
    let [y, cb, cr] = planes;
    let [sy, scb, scr] = stride;
    [(y, sy), (cb, scb), (cr, scr)].map(|(plane, stride)| {
        let plane = plane.get_mut(first * stride..).unwrap_or_default();
        (plane, step * stride)
    })
}

/// [`deblock_frame`] for an MBAFF frame: the macroblock pairs in address order, the top
/// macroblock of a pair first. A field macroblock is filtered in its field, every other row of
/// its pair, and has the two field rules: a vertical vector limit of 2, and bS 3, not 4, on a
/// horizontal macroblock edge with an intra side, which a frame macroblock under a field pair
/// shares. Such a frame macroblock filters its top edge once against each field, in field rows.
/// An edge between a frame pair and a field pair has bS at least 1.
pub(crate) fn deblock_mbaff(f: &mut Frame) {
    let Frame {
        width_mbs,
        height_mbs,
        planes,
        stride,
        mbs,
        ..
    } = f;
    let width = (*width_mbs).max(1);
    let mbs: &[MbInfo] = mbs;
    for pair in 0..width * (*height_mbs / 2) {
        let (mx, my) = (pair % width, pair / width);
        for bottom in 0..2 {
            let addr = (2 * my + bottom) * width + mx;
            let Some(cur) = mbs.get(addr) else { continue };
            if cur.kind == MbKind::NotDecoded || cur.filter_idc == 1 {
                continue;
            }
            // The pairs to the left and above, top macroblock first.
            let left = [0, 1].map(|b| {
                let at = (mx > 0).then(|| (2 * my + b) * width + mx - 1);
                neighbour(mbs, at, cur)
            });
            let above = [0, 1].map(|b| {
                let at = (my > 0).then(|| (2 * my - 2 + b) * width + mx);
                neighbour(mbs, at, cur)
            });
            let field = cur.field;
            let mixed = left.iter().flatten().any(|p| p.field != field);
            let above_field = above.iter().flatten().any(|p| p.field);
            let coded = coded_mask(cur);
            // The bS of a macroblock edge with `p`, of the same or another pair.
            let mb_edge = |p: &MbInfo, vertical: bool| {
                let bs = luma_bs(p, coded_mask(p), cur, coded, vertical, 0, field || p.field);
                if p.field == field {
                    bs
                } else {
                    bs.map(|s| s.max(1))
                }
            };
            // The rows of the macroblock: the first one and the step in the picture, and its
            // row of macroblocks there.
            let own = if field {
                ((bottom, 2), my)
            } else {
                ((0, 1), 2 * my + bottom)
            };
            // The top edge: the p macroblock and the rows it is filtered in.
            let top = if !field && bottom == 1 {
                let upper = neighbour(mbs, addr.checked_sub(width), cur);
                [upper.map(|p| (p, own)), None]
            } else if !field && above_field {
                [0, 1].map(|b| of(above, b).map(|p| (p, ((b, 2), my))))
            } else {
                // The bottom frame macroblock above, whose rows of either field a field
                // macroblock meets, or the macroblock of its parity in a field pair.
                let p = of(above, if above_field { bottom } else { 1 });
                [p.map(|p| (p, own)), None]
            };
            let top = top.map(|t| t.map(|(p, at)| (p, mb_edge(p, false), at)));
            let left_same = of(left, bottom)
                .filter(|_| !mixed)
                .map(|p| (p, mb_edge(p, true)));
            // Internal luma edges 1, 2 and 3, per direction.
            let internal = [true, false].map(|vertical| {
                [1, 2, 3].map(|n| {
                    (!cur.transform_8x8 || n == 2)
                        .then(|| luma_bs(cur, coded, cur, coded, vertical, n, field))
                })
            });
            let edge = |c: usize, p: &MbInfo, vertical: bool, bs: [u8; 4]| Edge {
                vertical,
                chroma: c > 0,
                bs,
                qp_p: plane_qp(p, c),
                qp_q: plane_qp(cur, c),
                offset_a: cur.filter_offset_a,
                offset_b: cur.filter_offset_b,
            };

            // Vertical edges, then horizontal ones.
            let (rows, row) = own;
            if mixed {
                let mut view = rows_of(planes, *stride, rows);
                mixed_left_edge(&mut view, mx, row, cur, bottom, left);
            }
            for (vertical, internal) in [true, false].into_iter().zip(&internal) {
                if !vertical {
                    for &(p, bs, (rows, row)) in top.iter().flatten() {
                        let mut view = rows_of(planes, *stride, rows);
                        for (c, (plane, stride)) in view.iter_mut().enumerate() {
                            let size = if c == 0 { 16 } else { 8 };
                            let e = edge(c, p, false, bs);
                            filter_edge(plane, *stride, size * mx, size * row, &e);
                        }
                    }
                }
                let mut view = rows_of(planes, *stride, rows);
                for (c, (plane, stride)) in view.iter_mut().enumerate() {
                    let size = if c == 0 { 16 } else { 8 };
                    let (x, y) = (size * mx, size * row);
                    if let Some((p, bs)) = left_same.filter(|_| vertical) {
                        filter_edge(plane, *stride, x, y, &edge(c, p, true, bs));
                    }
                    for (n, bs) in (1..).zip(internal) {
                        // Chroma has one internal edge, with the bS of luma edge 2 (8.7.2).
                        let Some(bs) = *bs else { continue };
                        if c > 0 && n != 2 {
                            continue;
                        }
                        let at = if c > 0 { 4 } else { 4 * n };
                        let (x, y) = if vertical { (x + at, y) } else { (x, y + at) };
                        filter_edge(plane, *stride, x, y, &edge(c, cur, vertical, bs));
                    }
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
        deblock_frame(&mut f, false);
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
        deblock_frame(&mut f, false);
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
        deblock_frame(&mut f, false);
        assert_eq!(f.planes[0], before);
        for (i, m) in f.mbs.iter_mut().enumerate() {
            m.filter_idc = 2;
            m.slice = i as u32;
        }
        deblock_frame(&mut f, false);
        assert_eq!(f.planes[0], before);
    }

    #[test]
    fn pcm_side_uses_qp_zero() {
        let l = Arc::new(Ledger::default());
        let mut f = frame(&l, 2, MbKind::Pcm, 0, 0);
        step(&mut f, 16, 100, 110);
        let before = f.planes[0].clone();
        deblock_frame(&mut f, false);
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
        deblock_frame(&mut f, false);
        // bS 4, chroma style: p0' = (2*p1 + p0 + q1 + 2) >> 2, q0' = (2*q1 + q0 + p1 + 2) >> 2.
        assert_eq!(f.planes[1][5..11], [100, 100, 103, 108, 110, 110]);
    }

    /// `luma_bs` with the coded masks of its two sides.
    fn edge_bs(p: &MbInfo, q: &MbInfo, vertical: bool, n: usize) -> [u8; 4] {
        luma_bs(p, coded_mask(p), q, coded_mask(q), vertical, n, false)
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
                deblock_frame(&mut f, false);
                f.planes[0] != before
            };
            assert!(!run(4, true));
            assert!(!run(12, true));
            assert!(run(4, false));
            assert!(run(8, true));
        }
    }

    #[test]
    fn a_field_picture_has_bs_3_on_horizontal_macroblock_edges() {
        let l = Arc::new(Ledger::default());
        // Rows 13..19 across the edge between two intra macroblocks, one above the other. In
        // the field, row 18 is changed by the internal edge below, not by the edge between them.
        for (field, want) in [
            (false, [101, 103, 104, 106, 108, 109]),
            (true, [100, 102, 104, 106, 107, 108]),
        ] {
            l.reset(1 << 20).unwrap();
            let mut f = Frame::new(1, 2, &l).unwrap();
            for m in &mut f.mbs {
                m.kind = MbKind::I16x16;
                m.qp_y = 40;
                m.qp_c = [40; 2];
            }
            f.planes[0][..16 * 16].fill(100);
            f.planes[0][16 * 16..].fill(110);
            deblock_frame(&mut f, field);
            let column: Vec<u8> = (13..19).map(|y| f.planes[0][16 * y]).collect();
            assert_eq!(column, want, "{field}");
        }
        // The vertical edges keep bS 4.
        let mut f = frame(&l, 2, MbKind::I16x16, 40, 0);
        step(&mut f, 16, 100, 110);
        deblock_frame(&mut f, true);
        assert_eq!(f.planes[0][13..19], [101, 103, 104, 106, 108, 109]);
    }

    #[test]
    fn a_field_picture_compares_vertical_vectors_in_field_samples() {
        let p = inter([0, 0], 0);
        let bs = |mv, field| {
            let q = inter(mv, 0);
            luma_bs(&p, coded_mask(&p), &q, coded_mask(&q), false, 0, field)
        };
        assert_eq!(bs([0, 2], false), [0; 4]);
        assert_eq!(bs([0, 2], true), [1; 4]);
        assert_eq!(bs([0, 1], true), [0; 4]);
        assert_eq!(bs([2, 0], true), [0; 4]);
    }

    /// An MBAFF frame of two pairs of `mb` at QP 40, one above the other or with `beside` side
    /// by side, of field macroblocks as `field` says for each. The samples of the first pair are
    /// 100, of the second `other`.
    fn two_pairs(l: &Arc<Ledger>, beside: bool, mb: MbInfo, field: [bool; 2], other: u8) -> Frame {
        l.reset(1 << 20).unwrap();
        let (w, h) = if beside { (2, 2) } else { (1, 4) };
        let mut f = Frame::new(w, h, l).unwrap();
        for (i, m) in f.mbs.iter_mut().enumerate() {
            let pair = if beside { i % 2 } else { i / 2 };
            *m = MbInfo {
                qp_y: 40,
                qp_c: [40; 2],
                field: field[pair],
                ..mb
            };
        }
        for (c, plane) in f.planes.iter_mut().enumerate() {
            let n = if c == 0 { 16 } else { 8 };
            for (i, s) in plane.iter_mut().enumerate() {
                let second = if beside {
                    i % (2 * n) >= n
                } else {
                    i >= 2 * n * n
                };
                *s = if second { other } else { 100 };
            }
        }
        f
    }

    fn column(f: &Frame, c: usize, x: usize) -> Vec<u8> {
        f.planes[c].chunks(f.stride[c]).map(|row| row[x]).collect()
    }

    #[test]
    fn a_field_macroblock_edge_of_mbaff_is_filtered_in_field_rows_with_bs_3() {
        let l = Arc::new(Ledger::default());
        let intra = MbInfo {
            kind: MbKind::I16x16,
            ..MbInfo::default()
        };
        // Between two field pairs, and between a frame pair and a field pair below, whose
        // field macroblocks both meet the bottom frame macroblock (not the top one, at QP 0).
        for upper in [true, false] {
            let mut f = two_pairs(&l, false, intra, [upper, true], 110);
            if !upper {
                f.mbs[0].qp_y = 0;
                f.mbs[0].qp_c = [0; 2];
            }
            deblock_mbaff(&mut f);
            assert_eq!(
                column(&f, 0, 0)[26..38],
                [100, 100, 102, 102, 104, 104, 106, 106, 107, 107, 108, 108],
                "{upper}"
            );
            assert_eq!(
                column(&f, 1, 0)[13..19],
                [100, 104, 104, 106, 106, 110],
                "{upper}"
            );
        }
        // A frame pair under a field pair: the top macroblock filters its edge once against
        // each field, in field rows. Its internal edges then see those rows as neighbours.
        let mut f = two_pairs(&l, false, intra, [true, false], 110);
        deblock_mbaff(&mut f);
        assert_eq!(
            column(&f, 0, 0)[28..40],
            [102, 102, 104, 104, 106, 106, 107, 108, 109, 109, 109, 110]
        );
        assert_eq!(column(&f, 1, 0)[13..19], [100, 104, 104, 106, 106, 110]);
        // Two frame pairs keep bS 4.
        let mut f = two_pairs(&l, false, intra, [false, false], 110);
        deblock_mbaff(&mut f);
        assert_eq!(column(&f, 0, 0)[29..35], [101, 103, 104, 106, 108, 109]);
        // disable_deblocking_filter_idc 2 leaves the edge to another slice.
        let mut f = two_pairs(&l, false, intra, [true, false], 110);
        for m in &mut f.mbs[2..] {
            m.slice = 1;
            m.filter_idc = 2;
        }
        let before = f.planes.clone();
        deblock_mbaff(&mut f);
        assert_eq!(f.planes, before);
    }

    #[test]
    fn an_mbaff_left_edge_between_a_frame_and_a_field_pair_changes_p_with_the_line() {
        let l = Arc::new(Ledger::default());
        // Inter without motion differences: bS 1 on the mixed edge, 2 beside coefficients. The
        // top macroblock of the left pair has them in block 13 (right column, third row), the
        // bottom one has QP 0, which filters nothing.
        let edge = |field: [bool; 2]| {
            let mut f = two_pairs(&l, true, inter([0, 0], 0), field, 140);
            f.mbs[0].total_coeff[13] = 1;
            f.mbs[2].qp_y = 0;
            f.mbs[2].qp_c = [0; 2];
            f
        };
        let rows =
            |of: &[(usize, u8)]| -> Vec<u8> { of.iter().flat_map(|&(n, v)| vec![v; n]).collect() };

        // A field pair right of a frame pair: both field macroblocks meet the upper one of the
        // left pair in their upper half, its third block row in their lines 4 and 5.
        let mut f = edge([false, true]);
        deblock_mbaff(&mut f);
        let p0 = rows(&[(8, 106), (4, 107), (4, 106), (16, 100)]);
        let q0 = rows(&[(8, 134), (4, 133), (4, 134), (16, 140)]);
        assert_eq!(column(&f, 0, 15), p0);
        assert_eq!(column(&f, 0, 16), q0);
        let chroma = rows(&[(4, 105), (2, 106), (2, 105), (8, 100)]);
        assert_eq!(column(&f, 1, 7), chroma);
        assert_eq!(column(&f, 2, 7), chroma);

        // A frame pair right of a field pair: the lines alternate between the two fields, and
        // the bottom frame macroblock meets the lower half of each.
        let mut f = edge([true, false]);
        deblock_mbaff(&mut f);
        let lines = |of: &[(usize, u8)], other: u8| -> Vec<u8> {
            rows(of).iter().flat_map(|&v| [v, other]).collect()
        };
        assert_eq!(
            column(&f, 0, 15),
            lines(&[(8, 106), (4, 107), (4, 106)], 100)
        );
        assert_eq!(
            column(&f, 0, 16),
            lines(&[(8, 134), (4, 133), (4, 134)], 140)
        );
        let chroma = lines(&[(4, 105), (2, 106), (2, 105)], 100);
        assert_eq!(column(&f, 1, 7), chroma);

        // The offsets of the q macroblock and disable_deblocking_filter_idc 2 apply.
        for offset in [true, false] {
            let mut f = edge([false, true]);
            for i in [1, 3] {
                if offset {
                    f.mbs[i].filter_offset_a = -12;
                } else {
                    f.mbs[i].slice = 1;
                    f.mbs[i].filter_idc = 2;
                }
            }
            let before = f.planes.clone();
            deblock_mbaff(&mut f);
            assert_eq!(f.planes, before, "{offset}");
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

    /// The per-line filter and the per-segment bS derivation that `filter_edge` and `luma_bs`
    /// replaced, kept as references.
    mod reference {
        use super::super::*;
        use crate::frame::blk_at;

        struct Thresh {
            alpha: i32,
            beta: i32,
            index_a: usize,
            chroma: bool,
        }

        /// Filters one line of samples across an edge (8.7.2.3, 8.7.2.4). `pos` is the index
        /// of q0 and `step` the distance between successive samples across the edge.
        fn filter_line(
            plane: &mut [u8],
            pos: usize,
            step: usize,
            bs: u8,
            t: &Thresh,
        ) -> Option<()> {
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

        pub(super) fn filter_edge(plane: &mut [u8], stride: usize, x: usize, y: usize, e: &Edge) {
            let q_av = (i32::from(e.qp_p) + i32::from(e.qp_q) + 1) >> 1;
            let index = |offset: i8| (q_av + i32::from(offset)).clamp(0, 51) as usize;
            let (index_a, index_b) = (index(e.offset_a), index(e.offset_b));
            let t = Thresh {
                alpha: i32::from(ALPHA[index_a]),
                beta: i32::from(BETA[index_b]),
                index_a,
                chroma: e.chroma,
            };
            let run = if e.chroma { 2 } else { 4 };
            let step = if e.vertical { 1 } else { stride };
            for i in 0..4 * run {
                let (lx, ly) = if e.vertical { (x, y + i) } else { (x + i, y) };
                filter_line(plane, ly * stride + lx, step, e.bs[i / run], &t).unwrap();
            }
        }

        fn boundary_strength(
            p: &MbInfo,
            q: &MbInfo,
            mb_edge: bool,
            blk_p: usize,
            blk_q: usize,
        ) -> u8 {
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
            u8::from(motion_differs(motion(p, blk_p), motion(q, blk_q), 4))
        }

        pub(super) fn edge_bs(p: &MbInfo, q: &MbInfo, vertical: bool, n: usize) -> [u8; 4] {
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
    }

    /// Deterministic pseudo-random numbers (xorshift64).
    struct Rng(u64);

    impl Rng {
        /// A value in 0..n.
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % u64::from(n)) as u32
        }

        fn pick(&mut self, of: &[i32]) -> i32 {
            of[self.below(of.len() as u32) as usize]
        }

        /// `from` plus or minus one of `of`, as a sample.
        fn near(&mut self, from: i32, of: &[i32]) -> i32 {
            let sign = if self.below(2) == 0 { 1 } else { -1 };
            (from + sign * self.pick(of)).clamp(0, 255)
        }
    }

    #[test]
    fn filter_edge_equals_the_per_line_filter() {
        const STRIDE: usize = 32;
        const LUMA_BS: [[u8; 4]; 6] = [
            [0; 4],
            [1, 2, 3, 0],
            [0, 0, 0, 1],
            [3; 4],
            [2, 0, 1, 0],
            [4; 4],
        ];
        const CHROMA_BS: [[u8; 4]; 2] = [[4, 0, 2, 4], [0, 4, 4, 1]];
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut changed = 0;
        let offsets = [(0, 0), (12, -12), (-12, 12), (3, 0), (0, -5)];
        for qp in 0..=51u8 {
            for (offset_a, offset_b) in offsets {
                let index = |o: i8| (i32::from(qp) + i32::from(o)).clamp(0, 51) as usize;
                let alpha = i32::from(ALPHA[index(offset_a)]);
                let beta = i32::from(BETA[index(offset_b)]);
                // Differences on both sides of every threshold, and arbitrary ones.
                let near = (alpha >> 2) + 2;
                let across = [0, 1, near - 1, near, (alpha - 1).max(0), alpha, 40, 255];
                let along = [0, 1, (beta - 1).max(0), beta, 3, 100];
                for (vertical, chroma) in
                    [(true, false), (false, false), (true, true), (false, true)]
                {
                    let extra: &[[u8; 4]] = if chroma { &CHROMA_BS } else { &[] };
                    for &bs in LUMA_BS.iter().chain(extra) {
                        let mut plane: Vec<u8> =
                            (0..STRIDE * STRIDE).map(|_| rng.below(256) as u8).collect();
                        let step = if vertical { 1 } else { STRIDE };
                        for i in 0..16 {
                            let (x, y) = if vertical { (8, 8 + i) } else { (8 + i, 8) };
                            let pos = y * STRIDE + x;
                            let p0 = rng.below(256) as i32;
                            let q0 = rng.near(p0, &across);
                            let (p1, q1) = (rng.near(p0, &along), rng.near(q0, &along));
                            let (p2, q2) = (rng.near(p0, &along), rng.near(q0, &along));
                            let (p3, q3) = (rng.near(p2, &along), rng.near(q2, &along));
                            let line = [p3, p2, p1, p0, q0, q1, q2, q3];
                            for (k, v) in line.into_iter().enumerate() {
                                plane[pos + k * step - 4 * step] = v as u8;
                            }
                        }
                        let e = Edge {
                            vertical,
                            chroma,
                            bs,
                            qp_p: qp,
                            qp_q: qp,
                            offset_a,
                            offset_b,
                        };
                        let before = plane.clone();
                        let mut want = plane.clone();
                        reference::filter_edge(&mut want, STRIDE, 8, 8, &e);
                        filter_edge(&mut plane, STRIDE, 8, 8, &e);
                        assert_eq!(plane, want, "qp {qp} bs {bs:?} {vertical} {chroma}");
                        changed += usize::from(plane != before);
                    }
                }
            }
        }
        assert!(changed > 1000, "{changed}");
    }

    /// A macroblock with few distinct values, so that every bS rule is hit.
    fn random_mb(rng: &mut Rng) -> MbInfo {
        let mut m = inter([0, 0], 0);
        let v = |rng: &mut Rng| {
            let x = rng.pick(&[0, 3, 4, -4]) as i16;
            [x, rng.pick(&[0, 0, 8]) as i16]
        };
        match rng.below(8) {
            0 => m.kind = MbKind::I4x4,
            // P_Skip: one vector and picture, no coefficients.
            1 => {
                m.skip = true;
                m.mv = [v(rng); 16];
                m.ref_id = [rng.below(2) as u8; 4];
            }
            kind => {
                // 2: B_Skip.
                m.skip = kind == 2;
                m.direct_mb = kind == 2;
                m.transform_8x8 = kind == 3;
                // Uniform vectors half the time, for edges that reach bS 0.
                let uniform = (rng.below(2) == 0).then(|| (v(rng), v(rng)));
                for blk in 0..16 {
                    (m.mv[blk], m.mv_l1[blk]) = uniform.unwrap_or_else(|| (v(rng), v(rng)));
                    m.total_coeff[blk] = u8::from(kind != 2 && rng.below(12) == 0);
                }
                for q in 0..4 {
                    m.ref_idx[q] = rng.pick(&[-1, 0, 0]) as i8;
                    m.ref_idx_l1[q] = rng.pick(&[-1, -1, 0]) as i8;
                    m.ref_id[q] = rng.pick(&[1, 1, 2]) as u8;
                    m.ref_id_l1[q] = rng.pick(&[1, 1, 2]) as u8;
                }
                // One picture per list half the time: with uniform vectors, one motion.
                if rng.below(2) == 0 {
                    (m.ref_idx, m.ref_idx_l1) = ([m.ref_idx[0]; 4], [m.ref_idx_l1[0]; 4]);
                    (m.ref_id, m.ref_id_l1) = ([m.ref_id[0]; 4], [m.ref_id_l1[0]; 4]);
                }
            }
        }
        m
    }

    #[test]
    fn uniform_motion_sees_every_block() {
        let same = bi((1, [8, -8]), (2, [4, 4]));
        assert!(uniform_motion(&same));
        for blk in 0..16 {
            for c in 0..2 {
                let (mut l0, mut l1) = (same, same);
                l0.mv[blk][c] += 1;
                l1.mv_l1[blk][c] += 1;
                assert!(!uniform_motion(&l0) && !uniform_motion(&l1), "{blk} {c}");
            }
        }
        for q in 0..4 {
            let mut m = [same; 4];
            (m[0].ref_idx[q], m[1].ref_idx_l1[q]) = (1, 1);
            (m[2].ref_id[q], m[3].ref_id_l1[q]) = (3, 3);
            assert!(m.iter().all(|m| !uniform_motion(m)), "{q}");
        }
    }

    #[test]
    fn luma_bs_equals_the_per_segment_derivation() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for case in 0..20_000 {
            let (p, q) = (random_mb(&mut rng), random_mb(&mut rng));
            for vertical in [true, false] {
                for n in 0..4 {
                    let p = if n == 0 { &p } else { &q };
                    assert_eq!(
                        edge_bs(p, &q, vertical, n),
                        reference::edge_bs(p, &q, vertical, n),
                        "case {case} {vertical} {n}"
                    );
                }
            }
        }
    }
}
