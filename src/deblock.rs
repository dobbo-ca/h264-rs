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

/// Thresholds of one edge (8.7.2.2).
struct Thresh {
    alpha: i32,
    beta: i32,
    index_a: usize,
    chroma: bool,
}

/// 8.7.2.1 for frame macroblocks: `p` and `q` hold the two sides of the edge (the same record
/// for an internal edge). M1b adds the inter rules here (2 when either 4x4 block has
/// `total_coeff` > 0, then motion).
fn boundary_strength(p: &MbInfo, q: &MbInfo, mb_edge: bool) -> u8 {
    match (p.kind.is_intra() || q.kind.is_intra(), mb_edge) {
        (false, _) => 0,
        (true, true) => 4,
        (true, false) => 3,
    }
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
fn neighbour(f: &Frame<'_>, mx: usize, my: usize, left: bool, cur: &MbInfo) -> Option<MbInfo> {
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
/// - bS (8.7.2.1, frames): 4 on a macroblock edge when either side is intra, 3 on an internal
///   edge of an intra macroblock; for later inter macroblocks 2 when either 4x4 block has
///   `total_coeff` > 0, else motion rules (M1b).
/// - filterOffsetA/B: `filter_offset_a`/`filter_offset_b` of the macroblock containing q0
///   (the current one). qPp/qPq: `qp_y` for luma, `qp_c[0]`/`qp_c[1]` for Cb/Cr, of the
///   macroblock on each side (I_PCM already stored as described there).
/// - Chroma (4:2:0): edges 0 and 2 of the 4x4 luma grid, i.e. chroma x or y = 0 and 4 of each
///   macroblock, with the bS of the luma edge at the matching position (8.7.2).
pub(crate) fn deblock_frame(f: &mut Frame<'_>) {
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
        for (c, (plane, &stride)) in f.planes.iter_mut().zip(&stride).enumerate() {
            let chroma = c > 0;
            let size = if chroma { 8 } else { 16 };
            let edges = if chroma { 2 } else { 4 };
            for vertical in [true, false] {
                for n in 0..edges {
                    let side = if n > 0 {
                        Some(cur)
                    } else if vertical {
                        left
                    } else {
                        top
                    };
                    let Some(p) = side else { continue };
                    let bs = boundary_strength(&p, &cur, n == 0);
                    let e = Edge {
                        vertical,
                        chroma,
                        bs: [bs; 4],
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

    fn frame(l: &Ledger, w: u32, kind: MbKind, qp: u8, idc: u8) -> Frame<'_> {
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
    fn step(f: &mut Frame<'_>, x: usize, lo: u8, hi: u8) {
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
        let l = Ledger::default();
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
        let l = Ledger::default();
        let mut f = frame(&l, 1, MbKind::I4x4, 40, 0);
        step(&mut f, 8, 100, 110);
        deblock_frame(&mut f);
        for row in f.planes[0].chunks(16) {
            assert_eq!(row[5..10], [100, 102, 104, 106, 107]);
        }
    }

    #[test]
    fn idc_1_and_idc_2_across_slices_do_nothing() {
        let l = Ledger::default();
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
        let l = Ledger::default();
        let mut f = frame(&l, 2, MbKind::Pcm, 0, 0);
        step(&mut f, 16, 100, 110);
        let before = f.planes[0].clone();
        deblock_frame(&mut f);
        assert_eq!(f.planes[0], before);
    }

    #[test]
    fn chroma_uses_the_chroma_filter() {
        let l = Ledger::default();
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
}
