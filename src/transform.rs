//! Scaling and inverse transforms of 4x4 blocks for 8-bit 4:2:0 (8.5): chroma QP (8.5.8,
//! Table 8-15), LevelScale4x4 (8.5.9), the Intra_16x16 luma DC transform (8.5.10), the 2x2
//! chroma DC transform (8.5.11), scaling and the 4x4 inverse transform of a residual block
//! (8.5.12), and adding the residual to the prediction with clipping (8-299, 8.5.14). For
//! transform_size_8x8_flag: LevelScale8x8 (8.5.9), scaling and the 8x8 inverse transform of a
//! luma residual block (8.5.13).
//!
//! Index conventions: lists from the bitstream (coefficient levels, scaling lists) are in scan
//! order: zig-zag (Table 8-13), or for the coefficient levels of a field macroblock the field
//! scan; 4x4 arrays here are raster, `4 * i + j` for c_ij with i the row and j the column
//! (8.5.14 writes u_ij at x + j, y + i).
//! QP values are QP'Y and QP'C, which equal QPY and QPC for 8-bit video.
//!
//! All arithmetic on coefficient values is wrapping or saturating: levels come from the
//! bitstream and a malformed stream must not overflow (debug builds check overflow).

use crate::frame::blk_at;
use crate::ps::ScalingMatrix;
use crate::simd;

/// LevelScale4x4(m, i, j) of one scaling list (8-313): `[qP % 6][4 * i + j]`.
pub(crate) type ListScale = [[i32; 16]; 6];

/// LevelScale4x4 for the six 4x4 lists of [`ScalingMatrix::l4`], in its order: Y, Cb, Cr
/// intra, then Y, Cb, Cr inter.
pub(crate) type LevelScale = [ListScale; 6];

/// LevelScale8x8(m, i, j) of one 8x8 scaling list (8-316): `[qP % 6][8 * i + j]`.
pub(crate) type ListScale8 = [[i32; 64]; 6];

/// LevelScale8x8 for the two 8x8 lists of [`ScalingMatrix::l8`] (ScalingList8x8[2 * iYCbCr +
/// mbIsInterFlag], 8.5.9; 4:2:0 has luma 8x8 blocks only): Y intra, then Y inter.
pub(crate) type LevelScale8 = [ListScale8; 2];

/// Table 8-13, zig-zag row: raster position `4 * i + j` of c_ij for scan index idx.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Table 8-13, field scan row: as [`ZIGZAG`], for the coefficient levels of a field macroblock.
const FIELD: [usize; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Table 8-14, 8x8 zig-zag row: raster position `8 * i + j` of c_ij for scan index idx.
const ZIGZAG8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Table 8-14, 8x8 field scan row: as [`ZIGZAG8`], for the coefficient levels of a field
/// macroblock.
const FIELD8: [usize; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 10, 3, 18, 41, 49, 57, 26, 11, 4, 19, 34,
    42, 50, 58, 27, 12, 5, 20, 35, 43, 51, 59, 28, 13, 6, 21, 36, 44, 52, 60, 29, 14, 22, 37, 45,
    53, 61, 30, 7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// The matrix v of 8-318: columns m0..m5 for qP % 6 = 0..=5.
const NORM_ADJUST8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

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
pub(crate) fn luma_dc(c: &[i32; 16], qp: u8, ls: &ListScale, field: bool) -> [i32; 16] {
    let scan = if field { &FIELD } else { &ZIGZAG };
    let mut m = [0i32; 16];
    for (&v, &pos) in c.iter().zip(scan.iter()) {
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
/// None for Intra_4x4 luma, where c_00 is scaled like the others. `field`: the levels are in
/// field scan order, not zig-zag. Returns d in raster order.
pub(crate) fn dequant_4x4(
    c: &[i32; 16],
    dc: Option<i32>,
    qp: u8,
    ls: &ListScale,
    field: bool,
) -> [i32; 16] {
    // A copy of the loop per scan: with the table known, its positions need no bounds checks.
    if field {
        dequant_scan(c, dc, qp, ls, &FIELD)
    } else {
        dequant_scan(c, dc, qp, ls, &ZIGZAG)
    }
}

#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 16 or 6"
)]
fn dequant_scan(
    c: &[i32; 16],
    dc: Option<i32>,
    qp: u8,
    ls: &ListScale,
    scan: &[usize; 16],
) -> [i32; 16] {
    let qp = u32::from(qp.min(51));
    let row = &ls[(qp % 6) as usize];
    let mut d = [0i32; 16];
    for (idx, (&level, &pos)) in c.iter().zip(scan.iter()).enumerate() {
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

/// Clip1 of prediction plus residual, r = (h + 32) >> 6 (8-299, 8-303).
fn add_sample(p: &mut u8, h: i32) {
    let r = h.wrapping_add(32) >> 6;
    *p = i32::from(*p).wrapping_add(r).clamp(0, 255) as u8;
}

/// Adds the transformed rows `r` to the `N` x `N` block at `(x, y)`; samples outside the plane
/// are left alone.
fn add_rows<const N: usize>(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    r: &[[i32; N]; N],
) {
    let room = stride.saturating_sub(x).min(N);
    for (i, row) in r.iter().enumerate() {
        let at = y.saturating_add(i).saturating_mul(stride).saturating_add(x);
        let Some(rest) = plane.get_mut(at..) else {
            continue;
        };
        if let Some(out) = rest.first_chunk_mut::<N>()
            && room == N
        {
            for (p, &h) in out.iter_mut().zip(row) {
                add_sample(p, h);
            }
        } else {
            for (p, &h) in rest.iter_mut().zip(row).take(room) {
                add_sample(p, h);
            }
        }
    }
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
    #[cfg(target_arch = "aarch64")]
    if simd::transform::add4(plane, stride, x, y, d) {
        return;
    }
    // With only d_00 non-zero both passes copy it to every h_ij, whatever its value.
    let mut h = [[d[0]; 4]; 4];
    if d.iter().skip(1).any(|&v| v != 0) {
        let mut f = [[0i32; 4]; 4];
        for (out, &row) in f.iter_mut().zip(d.as_chunks::<4>().0) {
            *out = idct4(row);
        }
        for j in 0..4 {
            let col = idct4([f[0][j], f[1][j], f[2][j], f[3][j]]);
            for (row, v) in h.iter_mut().zip(col) {
                row[j] = v;
            }
        }
    }
    add_rows(plane, stride, x, y, &h);
}

/// The per-sample form of [`idct_add`].
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "fixed-size arrays, every index below 16 or 4"
)]
pub(crate) fn idct_add_ref(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 16]) {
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

/// LevelScale8x8 (8.5.9, 8-316..8-318) of both 8x8 lists of `m` (`l8[0]` Y intra, `l8[1]` Y
/// inter): weightScale8x8 is the list in raster order (inverse 8x8 zig-zag of 8.5.7, Table
/// 8-14), times normAdjust8x8(m, i, j) of 8-317 / 8-318. Called once per picture.
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 64 or 6"
)]
pub(crate) fn level_scale_8x8(m: &ScalingMatrix) -> LevelScale8 {
    let mut out = [[[0; 64]; 6]; 2];
    for (list, scale) in m.l8.iter().zip(out.iter_mut()) {
        for (&w, &pos) in list.iter().zip(ZIGZAG8.iter()) {
            let (i, j) = (pos / 8, pos % 8);
            // Column of v selected by the position class of 8-317, in its order.
            let class = if (i % 4, j % 4) == (0, 0) {
                0
            } else if (i % 2, j % 2) == (1, 1) {
                1
            } else if (i % 4, j % 4) == (2, 2) {
                2
            } else if (i % 4, j % 2) == (0, 1) || (i % 2, j % 4) == (1, 0) {
                3
            } else if (i % 4, j % 4) == (0, 2) || (i % 4, j % 4) == (2, 0) {
                4
            } else {
                5
            };
            for (row, v) in scale.iter_mut().zip(NORM_ADJUST8.iter()) {
                row[pos] = i32::from(w) * v[class];
            }
        }
    }
    out
}

/// Scaling of one 8x8 luma block (8.5.13.1): `c` is LumaLevel8x8 in 8x8 scan order (Table
/// 8-14; CAVLC already interleaved by mb.rs), `qp` QP'Y, `ls` LevelScale8x8 of the block's
/// list (`[0]` Intra_8x8, `[1]` inter). `field`: the levels are in field scan order, not
/// zig-zag. qP >= 36: (c * LS) << (qP / 6 - 6) (8-356); otherwise
/// (c * LS + 2^(5 - qP / 6)) >> (6 - qP / 6) (8-357). Returns d in raster order `8 * i + j`
/// (i row, j column). Wrapping arithmetic.
pub(crate) fn dequant_8x8(c: &[i32; 64], qp: u8, ls: &ListScale8, field: bool) -> [i32; 64] {
    // A copy of the loop per scan, as in `dequant_4x4`.
    if field {
        dequant_scan_8x8(c, qp, ls, &FIELD8)
    } else {
        dequant_scan_8x8(c, qp, ls, &ZIGZAG8)
    }
}

#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size arrays, every index below 64 or 6"
)]
fn dequant_scan_8x8(c: &[i32; 64], qp: u8, ls: &ListScale8, scan: &[usize; 64]) -> [i32; 64] {
    let qp = u32::from(qp.min(51));
    let row = &ls[(qp % 6) as usize];
    let mut d = [0i32; 64];
    for (&level, &pos) in c.iter().zip(scan.iter()) {
        let prod = level.wrapping_mul(row[pos]);
        d[pos] = if qp >= 36 {
            prod.wrapping_shl(qp / 6 - 6)
        } else {
            prod.wrapping_add(1 << (5 - qp / 6)) >> (6 - qp / 6)
        };
    }
    d
}

/// One-dimensional inverse transform of 8-358..8-381 (rows; 8-382..8-405 for columns).
fn idct8(d: [i32; 8]) -> [i32; 8] {
    let [d0, d1, d2, d3, d4, d5, d6, d7] = d;
    let e0 = d0.wrapping_add(d4);
    let e1 = d5.wrapping_sub(d3).wrapping_sub(d7).wrapping_sub(d7 >> 1);
    let e2 = d0.wrapping_sub(d4);
    let e3 = d1.wrapping_add(d7).wrapping_sub(d3).wrapping_sub(d3 >> 1);
    let e4 = (d2 >> 1).wrapping_sub(d6);
    let e5 = d7.wrapping_sub(d1).wrapping_add(d5).wrapping_add(d5 >> 1);
    let e6 = d2.wrapping_add(d6 >> 1);
    let e7 = d3.wrapping_add(d5).wrapping_add(d1).wrapping_add(d1 >> 1);

    let f0 = e0.wrapping_add(e6);
    let f1 = e1.wrapping_add(e7 >> 2);
    let f2 = e2.wrapping_add(e4);
    let f3 = e3.wrapping_add(e5 >> 2);
    let f4 = e2.wrapping_sub(e4);
    let f5 = (e3 >> 2).wrapping_sub(e5);
    let f6 = e0.wrapping_sub(e6);
    let f7 = e7.wrapping_sub(e1 >> 2);

    [
        f0.wrapping_add(f7),
        f2.wrapping_add(f5),
        f4.wrapping_add(f3),
        f6.wrapping_add(f1),
        f6.wrapping_sub(f1),
        f4.wrapping_sub(f3),
        f2.wrapping_sub(f5),
        f0.wrapping_sub(f7),
    ]
}

/// The 8x8 inverse transform of `d` (8.5.13.2, 8-358..8-405, raster order), then
/// r_ij = (m_ij + 32) >> 6 (8-406), added to the prediction already in `plane` at `(x, y)`
/// with Clip1 to 0..=255 (8-303). Samples outside the plane are left alone, as in [`idct_add`].
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "fixed-size arrays, every index below 64 or 8"
)]
pub(crate) fn idct8_add(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 64]) {
    if simd::transform::add8(plane, stride, x, y, d) {
        return;
    }
    // With only d_00 non-zero both passes copy it to every m_ij, whatever its value.
    let mut m = [[d[0]; 8]; 8];
    if d.iter().skip(1).any(|&v| v != 0) {
        let mut g = [[0i32; 8]; 8];
        for (out, &row) in g.iter_mut().zip(d.as_chunks::<8>().0) {
            *out = idct8(row);
        }
        for j in 0..8 {
            let col = idct8(std::array::from_fn(|i| g[i][j]));
            for (row, v) in m.iter_mut().zip(col) {
                row[j] = v;
            }
        }
    }
    add_rows(plane, stride, x, y, &m);
}

/// The per-sample form of [`idct8_add`].
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "fixed-size arrays, every index below 64 or 8"
)]
pub(crate) fn idct8_add_ref(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 64]) {
    let mut g = [0i32; 64];
    for i in 0..8 {
        let r = idct8(std::array::from_fn(|j| d[8 * i + j]));
        g[8 * i..8 * i + 8].copy_from_slice(&r);
    }
    for j in 0..8 {
        let col = idct8(std::array::from_fn(|i| g[8 * i + j]));
        let px = x.saturating_add(j);
        if px >= stride {
            continue;
        }
        for (i, &m) in col.iter().enumerate() {
            let at = y
                .saturating_add(i)
                .saturating_mul(stride)
                .saturating_add(px);
            if let Some(p) = plane.get_mut(at) {
                let v = i32::from(*p).wrapping_add(m.wrapping_add(32) >> 6);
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
        let d = dequant_4x4(&c, None, 24, &ls[0], false);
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
        let d = dequant_4x4(&c, None, 24, &ls[0], false);
        assert_eq!((d[1], d[4], d[15]), (208, 208, 16 * 16));
        // qp 0: (c * LS + 8) >> 4.
        let d = dequant_4x4(&c, None, 0, &ls[0], false);
        assert_eq!((d[1], d[4], d[15]), (13, 13, 16));
    }

    #[test]
    fn dc_argument_replaces_coefficient_zero() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[0] = 99;
        assert_eq!(dequant_4x4(&c, Some(-7), 30, &ls[0], false)[0], -7);
    }

    #[test]
    fn luma_dc_all_ones_and_mapping() {
        let ls = level_scale(&flat());
        let mut c = [0i32; 16];
        c[0] = 1;
        // qp 36: f = 1 everywhere, dcY = 1 * 160 << 0.
        assert_eq!(luma_dc(&c, 36, &ls[0], false), [160; 16]);
        // Scan index 1 is c01: f_ij = (+1, +1, -1, -1) along j; block (row 0, col 2) is
        // luma4x4BlkIdx 4.
        let mut c = [0i32; 16];
        c[1] = 1;
        let dc = luma_dc(&c, 36, &ls[0], false);
        assert_eq!(dc[0], 160);
        assert_eq!(dc[1], 160);
        assert_eq!(dc[4], -160);
        assert_eq!(dc[5], -160);
        assert_eq!(dc[2], 160);
        // Low qp rounds: qp 0: (1 * 160 + 32) >> 6 = 3.
        c = [0; 16];
        c[0] = 1;
        assert_eq!(luma_dc(&c, 0, &ls[0], false), [3; 16]);
    }

    #[test]
    fn the_field_scan_runs_down_the_columns_first() {
        let ls = level_scale(&flat());
        // Table 8-13, field row: c_ij of scan index 0..16, as 10 * i + j.
        let c_ij = [0, 10, 1, 20, 30, 11, 21, 31, 2, 12, 22, 32, 3, 13, 23, 33];
        for (idx, v) in c_ij.into_iter().enumerate() {
            let mut c = [0i32; 16];
            c[idx] = 1;
            let d = dequant_4x4(&c, None, 24, &ls[0], true);
            let want = Some(4 * (v / 10) + v % 10);
            assert_eq!(d.iter().position(|&v| v != 0), want, "{idx}");
        }
        // The luma DC levels too: scan index 1 is c10, rows of dcY (+1, +1, -1, -1).
        let mut c = [0i32; 16];
        c[1] = 1;
        let dc = luma_dc(&c, 36, &ls[0], true);
        assert_eq!((dc[1], dc[2], dc[8]), (160, 160, -160));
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
            let d = dequant_4x4(&c16, None, qp, &ls[0], true);
            let mut plane = [128u8; 16];
            idct_add(&mut plane, 4, 0, 0, &d);
            let _ = luma_dc(&[i32::MIN; 16], qp, &ls[0], true);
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

    #[test]
    fn zigzag8_spot_values_and_permutation() {
        for (idx, pos) in [(0usize, 0), (1, 1), (2, 8), (3, 16), (35, 56), (63, 63)] {
            assert_eq!(ZIGZAG8.get(idx), Some(&pos));
        }
        let mut sorted = ZIGZAG8;
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..64));
    }

    #[test]
    fn flat_level_scale_8x8_position_classes() {
        let ls = level_scale_8x8(&flat());
        for list in &ls {
            assert_eq!(list[0][0], 16 * 20);
            assert_eq!(list[0][1], 16 * 19);
            assert_eq!(list[0][9], 16 * 18);
            assert_eq!(list[0][18], 16 * 32);
            assert_eq!(list[0][2], 16 * 25);
            assert_eq!(list[0][10], 16 * 24);
            assert_eq!(list[5][18], 16 * 58);
        }
    }

    #[test]
    fn level_scale_8x8_follows_zigzag() {
        let mut m = flat();
        // Scan index 2 is raster position 8 (c10) of the inter list.
        m.l8[1][2] = 32;
        let ls = level_scale_8x8(&m);
        assert_eq!(ls[1][0][8], 32 * 19);
        assert_eq!(ls[1][0][1], 16 * 19);
        assert_eq!(ls[0][0][8], 16 * 19);
    }

    #[test]
    fn dequant_8x8_rounding_and_order() {
        let ls = level_scale_8x8(&flat());
        let mut c = [0i32; 64];
        c[0] = 1;
        for (qp, want) in [(0, 5), (35, 288), (36, 320), (51, 1792)] {
            assert_eq!(dequant_8x8(&c, qp, &ls[0], false)[0], want);
        }
        let mut c = [0i32; 64];
        c[3] = 1;
        assert_eq!(dequant_8x8(&c, 36, &ls[0], false)[16], 16 * 25);
    }

    #[test]
    fn the_8x8_field_scan_places_the_levels_of_table_8_14() {
        let ls = level_scale_8x8(&flat());
        // Table 8-14, field row: c_ij of these scan indices, as 10 * i + j.
        for (idx, v) in [(1, 10), (3, 1), (13, 41), (22, 4), (43, 74), (63, 77)] {
            let mut c = [0i32; 64];
            c[idx] = 1;
            let d = dequant_8x8(&c, 36, &ls[0], true);
            let want = Some(8 * (v / 10) + v % 10);
            assert_eq!(d.iter().position(|&v| v != 0), want, "{idx}");
        }
        let mut sorted = FIELD8;
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..64));
    }

    #[test]
    fn idct8_dc_only_is_a_flat_offset() {
        let mut d = [0i32; 64];
        d[0] = 64 * 3;
        let mut plane = [100u8; 64];
        idct8_add(&mut plane, 8, 0, 0, &d);
        assert_eq!(plane, [103u8; 64]);
    }

    #[test]
    fn idct8_single_ac_known_blocks() {
        // One coefficient of 64 in the first row or column, worked through 8-358..8-406.
        let cases: [(usize, [u8; 8]); 3] = [
            (1, [130, 129, 129, 128, 128, 127, 127, 127]),
            (2, [129, 129, 128, 127, 127, 128, 129, 129]),
            (3, [129, 128, 127, 127, 129, 130, 128, 127]),
        ];
        for (k, want) in cases {
            let mut d = [0i32; 64];
            d[k] = 64;
            let mut plane = [128u8; 64];
            idct8_add(&mut plane, 8, 0, 0, &d);
            for row in plane.chunks(8) {
                assert_eq!(row, want);
            }
            let mut d = [0i32; 64];
            d[8 * k] = 64;
            let mut plane = [128u8; 64];
            idct8_add(&mut plane, 8, 0, 0, &d);
            for (row, &v) in plane.chunks(8).zip(want.iter()) {
                assert_eq!(row, [v; 8]);
            }
        }
    }

    #[test]
    fn idct8_clips_and_skips_outside() {
        let mut d = [0i32; 64];
        d[0] = 64 * 300;
        let mut plane = [10u8; 64];
        idct8_add(&mut plane, 8, 0, 0, &d);
        assert_eq!(plane, [255u8; 64]);
        d[0] = -64 * 300;
        idct8_add(&mut plane, 8, 0, 0, &d);
        assert_eq!(plane, [0u8; 64]);
        // Hanging off the right edge and the bottom: only the inside sample changes.
        d[0] = 64;
        idct8_add(&mut plane, 8, 7, 7, &d);
        assert_eq!(plane.iter().filter(|&&v| v != 0).count(), 1);
        assert_eq!(plane.last(), Some(&1));
        idct8_add(&mut plane, 8, usize::MAX, usize::MAX, &d);
        assert_eq!(plane.iter().filter(|&&v| v != 0).count(), 1);
    }

    #[test]
    fn extreme_values_8x8_do_not_panic() {
        let ls = level_scale_8x8(&ScalingMatrix {
            l4: [[255; 16]; 6],
            l8: [[255; 64]; 2],
        });
        let mut plane = [128u8; 64];
        for qp in 0..=u8::MAX {
            for level in [i32::MIN, i32::MAX] {
                for field in [false, true] {
                    let d = dequant_8x8(&[level; 64], qp, &ls[1], field);
                    idct8_add(&mut plane, 8, 0, 0, &d);
                }
            }
        }
        idct8_add(&mut plane, 8, 0, 0, &[i32::MIN; 64]);
        idct8_add(&mut plane, 8, 0, 0, &[i32::MAX; 64]);
    }

    /// Coefficient blocks: extremes, small values and random bits, dense, sparse and DC-only.
    fn blocks<const N: usize>() -> Vec<[i32; N]> {
        const EDGE: [i32; 9] = [i32::MIN, i32::MAX, -1, 0, 1, 31, -32, 64 * 255, -64 * 255];
        let mut s = 1u32;
        let mut next = move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s ^ (s >> 16)
        };
        let mut out = Vec::new();
        for v in EDGE.into_iter().chain([i32::MAX - 31, i32::MAX - 32]) {
            let mut d = [0; N];
            d[0] = v;
            out.push(d);
            out.push([v; N]);
            for k in 1..N {
                let mut d = [0; N];
                d[k] = v;
                out.push(d);
            }
        }
        for n in 0..600 {
            out.push(std::array::from_fn(|_| match n % 3 {
                0 => next() as i32,
                1 => (next() % 2001) as i32 - 1000,
                _ => EDGE[next() as usize % EDGE.len()],
            }));
        }
        out
    }

    #[test]
    fn row_adders_match_per_sample_references() {
        const S: usize = 16;
        let src: Vec<u8> = (0..S * S).map(|i| (i * 37 % 256) as u8).collect();
        // (stride, x, y, plane length): inside, over each edge, short last row, far outside.
        let places = [
            (S, 0, 0, S * S),
            (S, 3, 5, S * S),
            (S, 14, 2, S * S),
            (S, 16, 0, S * S),
            (S, 2, 14, S * S),
            (S, 4, 4, 6 * S + 6),
            (0, 0, 0, S * S),
            (S, usize::MAX, 0, S * S),
            (S, 0, usize::MAX, S * S),
        ];
        for (stride, x, y, len) in places {
            let start = &src[..len];
            for d in blocks::<16>() {
                let (mut got, mut want) = (start.to_vec(), start.to_vec());
                idct_add(&mut got, stride, x, y, &d);
                idct_add_ref(&mut want, stride, x, y, &d);
                assert_eq!(got, want, "4x4 at {stride} {x} {y} {len}: {d:?}");
            }
            for d in blocks::<64>() {
                let (mut got, mut want) = (start.to_vec(), start.to_vec());
                idct8_add(&mut got, stride, x, y, &d);
                idct8_add_ref(&mut want, stride, x, y, &d);
                assert_eq!(got, want, "8x8 at {stride} {x} {y} {len}: {d:?}");
            }
        }
    }
}
