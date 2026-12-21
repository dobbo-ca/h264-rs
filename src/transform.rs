//! Scaling and inverse transforms of 4x4 blocks for 8-bit 4:2:0 (8.5): chroma QP (8.5.8,
//! Table 8-15), LevelScale4x4 (8.5.9), the Intra_16x16 luma DC transform (8.5.10), the 2x2
//! chroma DC transform (8.5.11), scaling and the 4x4 inverse transform of a residual block
//! (8.5.12), and adding the residual to the prediction with clipping (8-299, 8.5.14).
//!
//! Index conventions: lists from the bitstream (coefficient levels, scaling lists) are in
//! zig-zag scan order (Table 8-13, frame macroblocks); 4x4 arrays here are raster,
//! `4 * i + j` for c_ij with i the row and j the column (8.5.14 writes u_ij at x + j, y + i).
//! QP values are QP'Y and QP'C, which equal QPY and QPC for 8-bit video.
//!
//! All arithmetic on coefficient values is wrapping or saturating: levels come from the
//! bitstream and a malformed stream must not overflow (debug builds check overflow).

use crate::frame::blk_at;
use crate::ps::ScalingMatrix;

/// LevelScale4x4(m, i, j) of one scaling list (8-313): `[qP % 6][4 * i + j]`.
pub(crate) type ListScale = [[i32; 16]; 6];

/// LevelScale4x4 for the six 4x4 lists of [`ScalingMatrix::l4`], in its order: Y, Cb, Cr
/// intra, then Y, Cb, Cr inter.
pub(crate) type LevelScale = [ListScale; 6];

/// Table 8-13, zig-zag row: raster position `4 * i + j` of c_ij for scan index idx.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Table 8-15: QPC for qPI = 30..=51.
const QPC: [u8; 22] = [
    29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
];

/// The matrix v of 8-315: columns m0, m1, m2 for qP % 6 = 0..=5.
const NORM_ADJUST: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// QPC of Table 8-15 for a chroma component: qPI = Clip3(0, 51, `qp_y` + `offset`) (8-311),
/// `offset` being chroma_qp_index_offset for Cb and second_chroma_qp_index_offset for Cr
/// (-12..=12), `qp_y` 0..=51.
pub(crate) fn chroma_qp(qp_y: u8, offset: i32) -> u8 {
    let qpi = i32::from(qp_y).saturating_add(offset).clamp(0, 51);
    if qpi < 30 {
        return u8::try_from(qpi).unwrap_or(0);
    }
    let idx = usize::try_from(qpi - 30).unwrap_or(0);
    QPC.get(idx).copied().unwrap_or(39)
}

/// LevelScale4x4 (8.5.9, 8-313) of every 4x4 list of `m`: weightScale4x4 is the list in
/// raster order (inverse zig-zag of 8.5.6), times normAdjust4x4 (8-314, 8-315). Called once
/// per picture.
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 16 or 6"
)]
pub(crate) fn level_scale(m: &ScalingMatrix) -> LevelScale {
    let mut out = [[[0; 16]; 6]; 6];
    for (list, scale) in m.l4.iter().zip(out.iter_mut()) {
        let mut weight = [0i32; 16];
        for (&w, &pos) in list.iter().zip(ZIGZAG.iter()) {
            weight[pos] = i32::from(w);
        }
        for (qm, row) in scale.iter_mut().enumerate() {
            for (pos, slot) in row.iter_mut().enumerate() {
                let norm = match (pos / 4 % 2, pos % 4 % 2) {
                    (0, 0) => NORM_ADJUST[qm][0],
                    (1, 1) => NORM_ADJUST[qm][1],
                    _ => NORM_ADJUST[qm][2],
                };
                *slot = weight[pos] * norm;
            }
        }
    }
    out
}

/// 4-point transform of 8-320 applied to one row or column (the matrix is symmetric).
fn hadamard4(v: [i32; 4]) -> [i32; 4] {
    let [v0, v1, v2, v3] = v;
    let (a, b) = (v0.wrapping_add(v1), v0.wrapping_sub(v1));
    let (c, d) = (v2.wrapping_add(v3), v2.wrapping_sub(v3));
    [
        a.wrapping_add(c),
        a.wrapping_sub(c),
        b.wrapping_sub(d),
        b.wrapping_add(d),
    ]
}

/// The Intra_16x16 luma DC (8.5.10): `c` is Intra16x16DCLevel in scan order (as read by
/// cavlc::residual_block), `qp` QP'Y, `ls` LevelScale4x4 of list 0 (Y intra). Returns dcY,
/// scaled, indexed by luma4x4BlkIdx (Figure 8-6: dcY_ij belongs to the 4x4 block at row i,
/// column j of the macroblock; map with `frame::blk_at(4 * j, 4 * i)`).
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "fixed-size arrays, every index below 16 or 4"
)]
pub(crate) fn luma_dc(c: &[i32; 16], qp: u8, ls: &ListScale) -> [i32; 16] {
    let mut m = [0i32; 16];
    for (&v, &pos) in c.iter().zip(ZIGZAG.iter()) {
        m[pos] = v;
    }
    let mut t = [0i32; 16];
    for i in 0..4 {
        let r = hadamard4([m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]]);
        t[4 * i..4 * i + 4].copy_from_slice(&r);
    }
    let qp = u32::from(qp.min(51));
    let scale = ls[(qp % 6) as usize][0];
    let mut out = [0i32; 16];
    for j in 0..4 {
        let col = hadamard4([t[j], t[4 + j], t[8 + j], t[12 + j]]);
        for (i, &f) in col.iter().enumerate() {
            let prod = f.wrapping_mul(scale);
            out[blk_at(4 * j, 4 * i)] = if qp >= 36 {
                prod.wrapping_shl(qp / 6 - 6)
            } else {
                prod.wrapping_add(1 << (5 - qp / 6)) >> (6 - qp / 6)
            };
        }
    }
    out
}

/// The chroma DC of one component (8.5.11, 4:2:0): `c` is ChromaDCLevel in raster order
/// c = [[c0, c1], [c2, c3]] (8-304), `qp` QP'C of the component, `ls` LevelScale4x4 of its
/// list (1 for Cb, 2 for Cr). Returns dcC, scaled (8-326), indexed by chroma4x4BlkIdx (0 top
/// left, 1 top right, 2 bottom left, 3 bottom right).
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 6"
)]
pub(crate) fn chroma_dc(c: &[i32; 4], qp: u8, ls: &ListScale) -> [i32; 4] {
    let [c0, c1, c2, c3] = *c;
    let (s0, s1) = (c0.wrapping_add(c1), c0.wrapping_sub(c1));
    let (s2, s3) = (c2.wrapping_add(c3), c2.wrapping_sub(c3));
    let f = [
        s0.wrapping_add(s2),
        s1.wrapping_add(s3),
        s0.wrapping_sub(s2),
        s1.wrapping_sub(s3),
    ];
    let qp = u32::from(qp.min(51));
    let scale = ls[(qp % 6) as usize][0];
    f.map(|v| v.wrapping_mul(scale).wrapping_shl(qp / 6) >> 5)
}

/// Scaling of one 4x4 block (8.5.12.1): `c` is the 16 levels in scan order (for an AC block,
/// `c[0]` is ignored and `c[1..]` are scan positions 1..=15, so the caller puts the 15
/// Intra16x16ACLevel or ChromaACLevel values at `c[1..]`). `dc`: for Intra_16x16 luma and for
/// chroma, the already scaled DC from [`luma_dc`] or [`chroma_dc`], stored as d_00 unchanged;
/// None for Intra_4x4 luma, where c_00 is scaled like the others. Returns d in raster order.
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 16 or 6"
)]
pub(crate) fn dequant_4x4(c: &[i32; 16], dc: Option<i32>, qp: u8, ls: &ListScale) -> [i32; 16] {
    let qp = u32::from(qp.min(51));
    let row = &ls[(qp % 6) as usize];
    let mut d = [0i32; 16];
    for (idx, (&level, &pos)) in c.iter().zip(ZIGZAG.iter()).enumerate() {
        let prod = level.wrapping_mul(row[pos]);
        d[pos] = match dc {
            Some(dc) if idx == 0 => dc,
            _ if qp >= 24 => prod.wrapping_shl(qp / 6 - 4),
            _ => prod.wrapping_add(1 << (3 - qp / 6)) >> (4 - qp / 6),
        };
    }
    d
}

/// One-dimensional inverse transform of 8-338..8-345 (also 8-346..8-353 for columns).
fn idct4(d: [i32; 4]) -> [i32; 4] {
    let [d0, d1, d2, d3] = d;
    let e0 = d0.wrapping_add(d2);
    let e1 = d0.wrapping_sub(d2);
    let e2 = (d1 >> 1).wrapping_sub(d3);
    let e3 = d1.wrapping_add(d3 >> 1);
    [
        e0.wrapping_add(e3),
        e1.wrapping_add(e2),
        e1.wrapping_sub(e2),
        e0.wrapping_sub(e3),
    ]
}

/// The 4x4 inverse transform of `d` (8.5.12.2, raster order), r_ij = (h_ij + 32) >> 6, added to
/// the prediction already in `plane` at `(x, y)` with Clip1 to 0..=255 (8-299): the block's
/// samples become the reconstructed ones. `x` and `y` are sample coordinates in `plane`
/// (`stride` samples per row); samples outside the plane are left alone.
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "fixed-size arrays, every index below 16 or 4"
)]
pub(crate) fn idct_add(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 16]) {
    let mut f = [0i32; 16];
    for i in 0..4 {
        let r = idct4([d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]]);
        f[4 * i..4 * i + 4].copy_from_slice(&r);
    }
    for j in 0..4 {
        let col = idct4([f[j], f[4 + j], f[8 + j], f[12 + j]]);
        let px = x.saturating_add(j);
        if px >= stride {
            continue;
        }
        for (i, &h) in col.iter().enumerate() {
            let at = y
                .saturating_add(i)
                .saturating_mul(stride)
                .saturating_add(px);
            if let Some(p) = plane.get_mut(at) {
                let v = i32::from(*p).wrapping_add(h.wrapping_add(32) >> 6);
                *p = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> ScalingMatrix {
        ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        }
    }

    #[test]
    fn chroma_qp_table() {
        assert_eq!(chroma_qp(29, 0), 29);
        assert_eq!(chroma_qp(30, 0), 29);
        assert_eq!(chroma_qp(39, 0), 35);
        assert_eq!(chroma_qp(51, 0), 39);
        assert_eq!(chroma_qp(0, -12), 0);
        assert_eq!(chroma_qp(10, -12), 0);
        assert_eq!(chroma_qp(51, 12), 39);
        assert_eq!(chroma_qp(20, 12), 31);
        assert_eq!(chroma_qp(40, -12), 28);
        assert_eq!(chroma_qp(42, 0), 37);
        assert_eq!(chroma_qp(45, 0), 38);
        assert_eq!(chroma_qp(48, 0), 39);
    }

    #[test]
    fn flat_level_scale_is_16_norm_adjust() {
        let ls = level_scale(&flat());
        for list in &ls {
            assert_eq!(list[0][0], 160);
            assert_eq!(list[0][1], 208);
            assert_eq!(list[0][5], 256);
            assert_eq!(list[5][15], 16 * 29);
            assert_eq!(list[5][10], 16 * 18);
        }
    }

    #[test]
    fn level_scale_follows_zigzag() {
        let mut m = flat();
        // Scan index 2 is raster position 4 (c10).
        m.l4[0][2] = 32;
        let ls = level_scale(&m);
        assert_eq!(ls[0][0][4], 32 * 13);
        assert_eq!(ls[0][0][1], 16 * 13);
    }

    #[test]
    fn dc_only_block_is_a_flat_offset() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[0] = 1;
        // qp 24: d00 = 160, every residual sample (160 + 32) >> 6 = 3.
        let d = dequant_4x4(&c, None, 24, &ls[0]);
        assert_eq!(d[0], 160);
        let mut plane = [100u8; 16];
        idct_add(&mut plane, 4, 0, 0, &d);
        assert_eq!(plane, [103u8; 16]);
    }

    #[test]
    fn dequant_zigzag_and_low_qp_rounding() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[1] = 1;
        c[2] = 1;
        c[15] = 1;
        let d = dequant_4x4(&c, None, 24, &ls[0]);
        assert_eq!((d[1], d[4], d[15]), (208, 208, 16 * 16));
        // qp 0: (c * LS + 8) >> 4.
        let d = dequant_4x4(&c, None, 0, &ls[0]);
        assert_eq!((d[1], d[4], d[15]), (13, 13, 16));
    }

    #[test]
    fn dc_argument_replaces_coefficient_zero() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[0] = 99;
        assert_eq!(dequant_4x4(&c, Some(-7), 30, &ls[0])[0], -7);
    }

    #[test]
    fn luma_dc_all_ones_and_mapping() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[0] = 1;
        // qp 36: f = 1 everywhere, dcY = 1 * 160 << 0.
        assert_eq!(luma_dc(&c, 36, &ls[0]), [160; 16]);
        // Scan index 1 is c01: f_ij = (+1, +1, -1, -1) along j; block (row 0, col 2) is
        // luma4x4BlkIdx 4.
        let mut c = [0i32; 16];
        c[1] = 1;
        let dc = luma_dc(&c, 36, &ls[0]);
        assert_eq!(dc[0], 160);
        assert_eq!(dc[1], 160);
        assert_eq!(dc[4], -160);
        assert_eq!(dc[5], -160);
        assert_eq!(dc[2], 160);
        // Low qp rounds: qp 0: (1 * 160 + 32) >> 6 = 3.
        c = [0; 16];
        c[0] = 1;
        assert_eq!(luma_dc(&c, 0, &ls[0]), [3; 16]);
    }

    #[test]
    fn chroma_dc_transform() {
        let ls = level_scale(&flat());
        // qp 0: (f * 160) >> 5.
        assert_eq!(chroma_dc(&[1, 0, 0, 0], 0, &ls[1]), [5; 4]);
        // Signs of 8-324: rows (c0 + c1 + c2 + c3, c0 - c1 + c2 - c3, c0 + c1 - c2 - c3,
        // c0 - c1 - c2 + c3).
        assert_eq!(chroma_dc(&[0, 1, 0, 0], 0, &ls[1]), [5, -5, 5, -5]);
        assert_eq!(chroma_dc(&[0, 0, 1, 0], 0, &ls[1]), [5, 5, -5, -5]);
        assert_eq!(chroma_dc(&[0, 0, 0, 1], 0, &ls[1]), [5, -5, -5, 5]);
        // qp 12: << 2.
        assert_eq!(chroma_dc(&[1, 0, 0, 0], 12, &ls[1]), [20; 4]);
    }

    #[test]
    fn idct_clips_and_skips_outside() {
        let mut d = [0i32; 16];
        d[0] = 64 * 300;
        let mut plane = [10u8; 16];
        idct_add(&mut plane, 4, 0, 0, &d);
        assert_eq!(plane, [255u8; 16]);
        d[0] = -64 * 300;
        idct_add(&mut plane, 4, 0, 0, &d);
        assert_eq!(plane, [0u8; 16]);
        // Block hanging off the right edge and the bottom: only inside samples change.
        let mut plane = [0u8; 16];
        d[0] = 64;
        idct_add(&mut plane, 4, 2, 2, &d);
        let want = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1];
        assert_eq!(plane, want);
        // Far outside: nothing happens, no panic.
        idct_add(&mut plane, 4, usize::MAX, usize::MAX, &d);
        assert_eq!(plane, want);
    }

    #[test]
    fn extreme_values_do_not_panic() {
        let ls = level_scale(&flat());
        for qp in [0u8, 23, 24, 35, 36, 51, 255] {
            let c16 = [i32::MAX; 16];
            let d = dequant_4x4(&c16, None, qp, &ls[0]);
            let mut plane = [128u8; 16];
            idct_add(&mut plane, 4, 0, 0, &d);
            let _ = luma_dc(&[i32::MIN; 16], qp, &ls[0]);
            let _ = chroma_dc(&[i32::MAX, i32::MIN, i32::MAX, i32::MIN], qp, &ls[1]);
        }
        let mut plane = [0u8; 16];
        idct_add(&mut plane, 4, 0, 0, &[i32::MIN; 16]);
        idct_add(&mut plane, 4, 0, 0, &[i32::MAX; 16]);
    }

    #[test]
    fn dc_plus_ac_known_block() {
        // d = [64, 0, 0, 0 / 0 ...] plus d01 = 64: horizontal ramp. Row transform of
        // [64, 64, 0, 0]: e0 = 64, e1 = 64, e2 = 32, e3 = 64 -> [128, 96, 32, 0]; columns
        // repeat it; (v + 32) >> 6 = [2, 2, 1, 0].
        let mut d = [0i32; 16];
        d[0] = 64;
        d[1] = 64;
        let mut plane = [50u8; 16];
        idct_add(&mut plane, 4, 0, 0, &d);
        for row in plane.chunks(4) {
            assert_eq!(row, [52, 52, 51, 50]);
        }
    }
}
