//! Intra prediction of 8-bit 4:2:0 frames: Intra_4x4 (8.3.1.2, 9 modes), Intra_8x8 (8.3.2.2,
//! reference sample filtering and 9 modes), Intra_16x16 (8.3.3, 4 modes) and chroma (8.3.4, 4
//! modes). Each function writes the prediction straight into the
//! plane; the caller then adds the residual on top (transform::idct_add). Neighbouring samples
//! are read from the same plane: they are reconstructed and not yet deblocked.

use crate::error::{Error, Result};
use crate::frame::BLK_XY;

/// Which macroblocks around the current one may be used for intra prediction: A left, B above,
/// C above right, D above left (6.4.11.1 / 6.4.12). The caller (mb.rs) sets a flag when the
/// macroblock is inside the picture, already decoded, in the same slice
/// ([`Frame::avail`](crate::frame::Frame::avail)), and, when constrained_intra_pred_flag is 1,
/// intra coded (always true in an I slice). Availability inside the current macroblock (which
/// 4x4 blocks are already decoded) is worked out here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Neighbours {
    pub a: bool,
    pub b: bool,
    pub c: bool,
    pub d: bool,
}

/// Intra_4x4 prediction (8.3.1.2.1 to 8.3.1.2.9) of block `blk` (luma4x4BlkIdx) of the
/// macroblock at macroblock column `mb_x`, row `mb_y`, with Intra4x4PredMode `mode` (0..=8,
/// already derived by mb.rs with 8.3.1.1). Writes the 4x4 samples at
/// `(16 * mb_x + BLK_XY[blk].0, 16 * mb_y + BLK_XY[blk].1)` of `plane` (luma, `stride`
/// samples per row).
///
/// The neighbouring samples p[x, -1] (x = -1..=7) and p[-1, y] (y = 0..=3) are marked
/// available from `nb` and the block position (8.3.1.2 with 6.4.12, Table 6-3): the samples
/// above right of blocks 3 and 11 are not available (that block is decoded later), nor those
/// of blocks 7, 13 and 15 (right of the macroblock below its top row); block 5 takes them
/// from C. When p[4..=7, -1] are not available but p[3, -1] is, they are replaced by
/// p[3, -1].
///
/// Errors: [`Error::InvalidData`] when `mode` is above 8 or needs samples that are not
/// available (8.3.1.2: Vertical needs above, Horizontal left, ...; DC never fails).
pub(crate) fn pred_4x4(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    blk: usize,
    mode: u8,
    nb: Neighbours,
) -> Result<()> {
    let (e, dc, x0, y0) = edge_4x4(plane, stride, mb_x, mb_y, blk, mode, nb)?;
    put(plane, stride, x0, y0, &angular::<4>(mode, &e, dc));
    Ok(())
}

/// The filtered or substituted neighbours, the DC value and the position of the block of
/// [`pred_4x4`], and its errors.
fn edge_4x4(
    plane: &[u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    blk: usize,
    mode: u8,
    nb: Neighbours,
) -> Result<(Edge, i32, usize, usize)> {
    let &(bx, by) = BLK_XY
        .get(blk)
        .ok_or(Error::InvalidData("intra4x4 block index"))?;
    let left = bx > 0 || nb.a;
    let top = by > 0 || nb.b;
    let top_left = match (bx > 0, by > 0) {
        (true, true) => true,
        (true, false) => nb.b,
        (false, true) => nb.a,
        (false, false) => nb.d,
    };
    // Table 6-3: right of the macroblock (x = 16) is C on the top row, never below it; inside
    // the macroblock blocks 3 and 11 would need a block that is decoded later.
    let top_right = if by == 0 {
        if bx + 4 < 16 { nb.b } else { nb.c }
    } else {
        bx + 4 < 16 && blk != 3 && blk != 11
    };
    let ok = match mode {
        0 | 3 | 7 => top,
        1 | 8 => left,
        2 => true,
        4..=6 => top && left && top_left,
        _ => return Err(Error::InvalidData("intra4x4 pred mode")),
    };
    if !ok {
        return Err(Error::InvalidData("intra4x4 neighbours not available"));
    }
    let x0 = mb_x.saturating_mul(16).saturating_add(bx);
    let y0 = mb_y.saturating_mul(16).saturating_add(by);
    let nt = if top_right { 8 } else { 4 };
    let mut e = load(plane, stride, x0, y0, (nt, 4), [top, left, top_left]);
    if top && !top_right {
        let p3 = e.top.get(4).copied().unwrap_or(0);
        for s in e.top.iter_mut().skip(5).take(4) {
            *s = p3;
        }
    }
    let dc = match (top, left) {
        (true, true) => (sum(&e.top, 0, 4) + sum(&e.left, 0, 4) + 4) >> 3,
        (false, true) => (sum(&e.left, 0, 4) + 2) >> 2,
        (true, false) => (sum(&e.top, 0, 4) + 2) >> 2,
        (false, false) => 128,
    };
    Ok((e, dc, x0, y0))
}

/// Intra_8x8 prediction (8.3.2.2) of the 8x8 block `blk` (luma8x8BlkIdx 0..=3, raster in the
/// macroblock: upper-left sample `(8 * (blk % 2), 8 * (blk / 2))`, 6.4.5) of the macroblock at
/// `(mb_x, mb_y)` with Intra8x8PredMode `mode` (0..=8, already derived by mb.rs with 8.3.2.1).
/// Writes the 8x8 samples at `(16 * mb_x + 8 * (blk % 2), 16 * mb_y + 8 * (blk / 2))` of
/// `plane` (luma, `stride` samples per row).
///
/// The 25 neighbouring samples p[x, -1] (x = -1..=15) and p[-1, y] (y = 0..=7) are marked
/// available from `nb` and the block position (8.3.2.2 with 6.4.12, Table 6-3). Above: blocks 0
/// and 1 from B, 2 and 3 inside. Above right (x = 8..=15): block 0 from B, block 1 from C,
/// block 2 inside (block 1 is decoded before it), block 3 never. Above left: block 0 D, 1 B,
/// 2 A, 3 inside. Left: blocks 0 and 2 from A, 1 and 3 inside. When p[8..=15, -1] are not
/// available but p[7, -1] is, they take the value of p[7, -1] (8.3.2.2). Then the reference
/// sample filter (8.3.2.2.1, 8-78..8-88) and the mode (8.3.2.2.2 to 8.3.2.2.10).
///
/// Errors: [`Error::InvalidData`] when `mode` is above 8 or needs samples that are not
/// available: Vertical, Diagonal_Down_Left and Vertical_Left need above; Horizontal and
/// Horizontal_Up need left; Diagonal_Down_Right, Vertical_Right and Horizontal_Down need above,
/// left and above left; DC never fails. Also `blk` above 3.
pub(crate) fn pred_8x8(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    blk: usize,
    mode: u8,
    nb: Neighbours,
) -> Result<()> {
    pred_8x8_corner(plane, stride, mb_x, mb_y, blk, mode, (nb, nb.a))
}

/// [`pred_8x8`] where the availability of p[-1, 7], above left of block 2, is `corner` and not
/// `nb.a`: beside a pair of the other kind, a macroblock of an MBAFF frame may have one without
/// the other. The other blocks do not read `corner`.
pub(crate) fn pred_8x8_corner(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    blk: usize,
    mode: u8,
    (nb, corner): (Neighbours, bool),
) -> Result<()> {
    let (e, dc, x0, y0) = edge_8x8(plane, stride, mb_x, mb_y, blk, mode, (nb, corner))?;
    put(plane, stride, x0, y0, &angular::<8>(mode, &e, dc));
    Ok(())
}

/// The filtered or substituted neighbours, the DC value and the position of the block of
/// [`pred_8x8_corner`], and its errors.
fn edge_8x8(
    plane: &[u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    blk: usize,
    mode: u8,
    (nb, corner): (Neighbours, bool),
) -> Result<(Edge, i32, usize, usize)> {
    if blk > 3 {
        return Err(Error::InvalidData("intra8x8 block index"));
    }
    let (bx, by) = (8 * (blk % 2), 8 * (blk / 2));
    let left = bx > 0 || nb.a;
    let top = by > 0 || nb.b;
    let top_left = match (bx > 0, by > 0) {
        (true, true) => true,
        (true, false) => nb.b,
        (false, true) => corner,
        (false, false) => nb.d,
    };
    let top_right = match blk {
        0 => nb.b,
        1 => nb.c,
        2 => true,
        _ => false,
    };
    let ok = match mode {
        0 | 3 | 7 => top,
        1 | 8 => left,
        2 => true,
        4..=6 => top && left && top_left,
        _ => return Err(Error::InvalidData("intra8x8 pred mode")),
    };
    if !ok {
        return Err(Error::InvalidData("intra8x8 neighbours not available"));
    }
    let x0 = mb_x.saturating_mul(16).saturating_add(bx);
    let y0 = mb_y.saturating_mul(16).saturating_add(by);
    let nt = if top_right { 16 } else { 8 };
    let mut e = load(plane, stride, x0, y0, (nt, 8), [top, left, top_left]);
    if top && !top_right {
        let p7 = e.top.get(8).copied().unwrap_or(0);
        for s in e.top.iter_mut().skip(9) {
            *s = p7;
        }
    }
    let mut f = Edge {
        top: smooth(&e.top, 16, top_left),
        left: smooth(&e.left, 8, top_left),
    };
    // p'[-1, -1] is only read by modes 4 to 6, which need above and left: 8-84 is the only one
    // of 8-82..8-84 whose result can be seen.
    let corner = (at(&e.top, 0) + 2 * at(&e.top, -1) + at(&e.left, 0) + 2) >> 2;
    f.top[0] = corner;
    f.left[0] = corner;
    let dc = match (top, left) {
        (true, true) => (sum(&f.top, 0, 8) + sum(&f.left, 0, 8) + 8) >> 4,
        (false, true) => (sum(&f.left, 0, 8) + 4) >> 3,
        (true, false) => (sum(&f.top, 0, 8) + 4) >> 3,
        (false, false) => 128,
    };
    Ok((f, dc, x0, y0))
}

/// Intra_16x16 prediction (8.3.3.1 to 8.3.3.4: Vertical, Horizontal, DC, Plane) of the luma
/// block of the macroblock at `(mb_x, mb_y)`: writes 16x16 samples at
/// `(16 * mb_x, 16 * mb_y)`. `mode` is Intra16x16PredMode (0..=3) from mb_type (Table 7-11).
///
/// Errors: [`Error::InvalidData`] when `mode` is above 3 or needs unavailable neighbours
/// (Plane needs A, B and D).
pub(crate) fn pred_16x16(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    mode: u8,
    nb: Neighbours,
) -> Result<()> {
    if mode > 3 {
        return Err(Error::InvalidData("intra16x16 pred mode"));
    }
    let x0 = mb_x.saturating_mul(16);
    let y0 = mb_y.saturating_mul(16);
    let e = load(plane, stride, x0, y0, (16, 16), [nb.b, nb.a, nb.d]);
    if mode == 2 {
        let (t, l) = (sum(&e.top, 0, 16), sum(&e.left, 0, 16));
        let dc = match (nb.b, nb.a) {
            (true, true) => (t + l + 16) >> 5,
            (false, true) => (l + 8) >> 4,
            (true, false) => (t + 8) >> 4,
            (false, false) => 128,
        };
        put(plane, stride, x0, y0, &[[clip(dc); 16]; 16]);
        return Ok(());
    }
    directional::<16>(plane, stride, (x0, y0), 5, &e, nb, mode)
}

/// Chroma intra prediction (8.3.4.1 to 8.3.4.4: DC, Horizontal, Vertical, Plane; note the
/// order differs from Intra_16x16) of one 8x8 chroma block (4:2:0) of the macroblock at
/// `(mb_x, mb_y)`: writes 8x8 samples at `(8 * mb_x, 8 * mb_y)` of `plane` (Cb or Cr; the
/// caller calls it once per component with the same mode). DC is derived per 4x4 chroma block
/// with the neighbour rules of 8.3.4.1, which depend on the block position. `mode` is
/// intra_chroma_pred_mode (0..=3).
///
/// Errors: [`Error::InvalidData`] when `mode` is above 3 or needs unavailable neighbours.
pub(crate) fn pred_chroma(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    mode: u8,
    nb: Neighbours,
) -> Result<()> {
    if mode > 3 {
        return Err(Error::InvalidData("intra chroma pred mode"));
    }
    let x0 = mb_x.saturating_mul(8);
    let y0 = mb_y.saturating_mul(8);
    let e = load(plane, stride, x0, y0, (8, 8), [nb.b, nb.a, nb.d]);
    if mode != 0 {
        // Table 8-5 lists Horizontal before Vertical: map to the 16x16 numbering.
        let kind = match mode {
            1 => 1,
            2 => 0,
            _ => 3,
        };
        return directional::<8>(plane, stride, (x0, y0), 34, &e, nb, kind);
    }
    chroma_dc(plane, stride, (x0, y0), &e, [nb.a; 2], nb.b);
    Ok(())
}

/// [`pred_chroma`] with mode 0 (DC) of a field macroblock of an MBAFF frame of whose left column
/// only one half may be used: `left` is that of the upper and of the lower four rows, `top` that
/// of the samples above.
pub(crate) fn pred_chroma_dc(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    left: [bool; 2],
    top: bool,
) {
    let x0 = mb_x.saturating_mul(8);
    let y0 = mb_y.saturating_mul(8);
    let have = [top, left != [false; 2], false];
    let e = load(plane, stride, x0, y0, (8, 8), have);
    chroma_dc(plane, stride, (x0, y0), &e, left, top);
}

/// The DC prediction of the four chroma blocks (8.3.4.1) from the edge `e`, with the availability
/// of the upper and lower half of the left column and of the samples above.
fn chroma_dc(
    plane: &mut [u8],
    stride: usize,
    (x0, y0): (usize, usize),
    e: &Edge,
    [upper, lower]: [bool; 2],
    top: bool,
) {
    for &(xo, yo) in BLK_XY.iter().take(4) {
        let left = if yo == 0 { upper } else { lower };
        let st = sum(&e.top, xo, 4);
        let sl = sum(&e.left, yo, 4);
        let top_only = (st + 2) >> 2;
        let left_only = (sl + 2) >> 2;
        let dc = if xo > 0 && yo == 0 {
            // 8.3.4.1: this block prefers the samples above.
            match (top, left) {
                (true, _) => top_only,
                (false, true) => left_only,
                (false, false) => 128,
            }
        } else if xo == 0 && yo > 0 {
            match (left, top) {
                (true, _) => left_only,
                (false, true) => top_only,
                (false, false) => 128,
            }
        } else {
            match (top, left) {
                (true, true) => (st + sl + 4) >> 3,
                (false, true) => left_only,
                (true, false) => top_only,
                (false, false) => 128,
            }
        };
        put(plane, stride, x0 + xo, y0 + yo, &[[clip(dc); 4]; 4]);
    }
}

/// Neighbouring samples of a block: `top[i + 1]` is p[i, -1] and `left[i + 1]` is p[-1, i];
/// index 0 of both is p[-1, -1].
struct Edge {
    top: [i32; 17],
    left: [i32; 17],
}

/// Sample (x, y) of `plane`; 0 outside the buffer (only reached for samples the caller marked
/// unavailable by mistake).
fn rd(plane: &[u8], stride: usize, x: usize, y: usize) -> i32 {
    plane
        .get(y.wrapping_mul(stride).wrapping_add(x))
        .map_or(0, |&v| i32::from(v))
}

/// Reads the available neighbours of the block at `(x0, y0)`: `nt` samples above (and above
/// right), `nl` to the left; `have` is [above, left, above left].
fn load(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    (nt, nl): (usize, usize),
    have: [bool; 3],
) -> Edge {
    let mut e = Edge {
        top: [0; 17],
        left: [0; 17],
    };
    let (xm, ym) = (x0.wrapping_sub(1), y0.wrapping_sub(1));
    if have[2] {
        let v = rd(plane, stride, xm, ym);
        e.top[0] = v;
        e.left[0] = v;
    }
    if have[0] {
        // The row above as one slice; past the end of the buffer the samples stay 0.
        let start = ym.wrapping_mul(stride).wrapping_add(x0);
        let row = plane.get(start..).unwrap_or_default();
        for (s, &v) in e.top.iter_mut().skip(1).take(nt).zip(row) {
            *s = i32::from(v);
        }
    }
    if have[1] {
        for (i, s) in e.left.iter_mut().skip(1).take(nl).enumerate() {
            *s = rd(plane, stride, xm, y0 + i);
        }
    }
    e
}

/// p[i, -1] (or p[-1, i]) of an edge array, i >= -1.
fn at(a: &[i32; 17], i: i32) -> i32 {
    usize::try_from(i + 1)
        .ok()
        .and_then(|k| a.get(k))
        .copied()
        .unwrap_or(0)
}

/// Sum of `n` samples p[first + i] of an edge array.
fn sum(a: &[i32; 17], first: usize, n: usize) -> i32 {
    a.iter().skip(first + 1).take(n).sum()
}

/// Clip1 of an 8-bit sample.
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Writes the rows of an `N` x `N` block at `(x0, y0)`; samples past the end of `plane` are
/// left alone.
fn put<const N: usize>(plane: &mut [u8], stride: usize, x0: usize, y0: usize, rows: &[[u8; N]; N]) {
    for (y, row) in rows.iter().enumerate() {
        let at = (y0 + y).saturating_mul(stride).saturating_add(x0);
        let Some(rest) = plane.get_mut(at..) else {
            continue;
        };
        match rest.first_chunk_mut::<N>() {
            Some(out) => *out = *row,
            None => {
                for (s, &v) in rest.iter_mut().zip(row) {
                    *s = v;
                }
            }
        }
    }
}

/// (q[i] + q[i + 1] + 1) >> 1 of a line of neighbours.
#[allow(
    clippy::indexing_slicing,
    reason = "the callers stay inside the line, see angular"
)]
fn avg(q: &[i32; 26], i: usize) -> u8 {
    clip((q[i] + q[i + 1] + 1) >> 1)
}

/// The [1 2 1] filter of a line of neighbours, centred on q[c].
#[allow(
    clippy::indexing_slicing,
    reason = "the callers stay inside the line, see angular"
)]
fn tap(q: &[i32; 26], c: usize) -> u8 {
    clip((q[c - 1] + 2 * q[c] + q[c + 1] + 2) >> 2)
}

/// The `N` x `N` prediction (`N` is 4 or 8) of Intra_4x4 (8.3.1.2.1 to 8.3.1.2.9) or
/// Intra_8x8 (8.3.2.2.2 to 8.3.2.2.10, `e` filtered), whose formulas differ only in size; DC
/// (`dc`) is mode 2. Each directional mode filters a line of values once and copies its rows
/// out of it.
#[allow(
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "N is at most 8, so every index is inside the fixed-size arrays"
)]
fn angular<const N: usize>(mode: u8, e: &Edge, dc: i32) -> [[u8; N]; N] {
    // q is p[-1, N - 1] up to p[-1, 0], then p[-1, -1] at q[N], then p[0, -1] to
    // p[2N - 1, -1], and that last sample once more (mode 3, sample (N - 1, N - 1)).
    let mut q = [0i32; 26];
    for (s, &v) in q[..N].iter_mut().rev().zip(&e.left[1..]) {
        *s = v;
    }
    q[N..=3 * N].copy_from_slice(&e.top[..=2 * N]);
    q[3 * N + 1] = q[3 * N];
    let mut out = [[0; N]; N];
    match mode {
        0 => {
            let mut row = [0; N];
            for (s, &v) in row.iter_mut().zip(&q[N + 1..]) {
                *s = clip(v);
            }
            out = [row; N];
        }
        1 => {
            for (row, &v) in out.iter_mut().zip(&e.left[1..]) {
                *row = [clip(v); N];
            }
        }
        3 => {
            let mut line = [0; 15];
            for (k, s) in line.iter_mut().take(2 * N - 1).enumerate() {
                *s = tap(&q, N + 2 + k);
            }
            for (y, row) in out.iter_mut().enumerate() {
                row.copy_from_slice(&line[y..y + N]);
            }
        }
        4 => {
            let mut line = [0; 15];
            for (k, s) in line.iter_mut().take(2 * N - 1).enumerate() {
                *s = tap(&q, k + 1);
            }
            for (y, row) in out.iter_mut().enumerate() {
                row.copy_from_slice(&line[N - 1 - y..2 * N - 1 - y]);
            }
        }
        5 => {
            // Row y is row y - 2 moved right by one, behind a value from the left edge.
            for y in 0..N {
                let mut row = [0; N];
                if y < 2 {
                    for (x, s) in row.iter_mut().enumerate() {
                        *s = if y == 0 {
                            avg(&q, N + x)
                        } else {
                            tap(&q, N + x)
                        };
                    }
                } else {
                    row[0] = tap(&q, N + 1 - y);
                    row[1..].copy_from_slice(&out[y - 2][..N - 1]);
                }
                out[y] = row;
            }
        }
        6 => {
            let mut line = [0; 22];
            for (m, s) in line.iter_mut().take(3 * N - 2).enumerate() {
                *s = if m > 2 * N - 2 {
                    tap(&q, m + 1 - N)
                } else if m % 2 == 0 {
                    avg(&q, m / 2)
                } else {
                    tap(&q, m / 2 + 1)
                };
            }
            for (y, row) in out.iter_mut().enumerate() {
                let from = 2 * (N - 1 - y);
                row.copy_from_slice(&line[from..from + N]);
            }
        }
        7 => {
            let (mut even, mut odd) = ([0; 11], [0; 11]);
            let pairs = even.iter_mut().zip(&mut odd).take(3 * N / 2 - 1);
            for (i, (a, b)) in pairs.enumerate() {
                *a = avg(&q, N + 1 + i);
                *b = tap(&q, N + 2 + i);
            }
            for (y, row) in out.iter_mut().enumerate() {
                let line = if y % 2 == 0 { &even } else { &odd };
                row.copy_from_slice(&line[y / 2..y / 2 + N]);
            }
        }
        8 => {
            // Past the last left sample p[-1, N - 1] = q[0] repeats.
            let mut line = [clip(q[0]); 22];
            for (z, s) in line.iter_mut().take(2 * N - 2).enumerate() {
                *s = if z == 2 * N - 3 {
                    clip((q[1] + 3 * q[0] + 2) >> 2)
                } else if z % 2 == 0 {
                    avg(&q, N - 2 - z / 2)
                } else {
                    tap(&q, N - 2 - z / 2)
                };
            }
            for (y, row) in out.iter_mut().enumerate() {
                row.copy_from_slice(&line[2 * y..2 * y + N]);
            }
        }
        _ => out = [[clip(dc); N]; N],
    }
    out
}

/// Writes `f(x, y)` clipped to 0..=255 into the `n` x `n` block at `(x0, y0)`.
#[cfg(test)]
fn fill(
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    n: i32,
    f: impl Fn(i32, i32) -> i32,
) {
    for y in 0..n {
        for x in 0..n {
            let i = (y0 + y as usize)
                .saturating_mul(stride)
                .saturating_add(x0 + x as usize);
            if let Some(s) = plane.get_mut(i) {
                *s = f(x, y).clamp(0, 255) as u8;
            }
        }
    }
}

/// Vertical (`kind` 0), Horizontal (1) and Plane (3) prediction of an `N` x `N` block; `k` is
/// 5 for Intra_16x16 (8-124) and 34 for chroma (8-146).
#[allow(
    clippy::indexing_slicing,
    reason = "N is 8 or 16, so every index is inside the fixed-size arrays"
)]
fn directional<const N: usize>(
    plane: &mut [u8],
    stride: usize,
    (x0, y0): (usize, usize),
    k: i32,
    e: &Edge,
    nb: Neighbours,
    kind: u8,
) -> Result<()> {
    let mut out = [[0; N]; N];
    match kind {
        0 if nb.b => {
            let mut row = [0; N];
            for (s, &v) in row.iter_mut().zip(&e.top[1..]) {
                *s = clip(v);
            }
            out = [row; N];
        }
        1 if nb.a => {
            for (row, &v) in out.iter_mut().zip(&e.left[1..]) {
                *row = [clip(v); N];
            }
        }
        3 if nb.a && nb.b && nb.d => {
            let n = N as i32;
            let half = n / 2;
            let grad = |a: &[i32; 17]| -> i32 {
                (0..half)
                    .map(|i| (i + 1) * (at(a, half + i) - at(a, half - 2 - i)))
                    .sum()
            };
            let b = (k * grad(&e.top) + 32) >> 6;
            let c = (k * grad(&e.left) + 32) >> 6;
            let a = 16 * (at(&e.left, n - 1) + at(&e.top, n - 1));
            let m = half - 1;
            for (y, row) in (0..n).zip(out.iter_mut()) {
                for (x, s) in (0..n).zip(row.iter_mut()) {
                    *s = clip((a + b * (x - m) + c * (y - m) + 16) >> 5);
                }
            }
        }
        _ => return Err(Error::InvalidData("intra neighbours not available")),
    }
    put(plane, stride, x0, y0, &out);
    Ok(())
}

/// The per-sample form of [`directional`].
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "internal helper shared by two callers"
)]
fn directional_ref(
    plane: &mut [u8],
    stride: usize,
    (x0, y0): (usize, usize),
    n: i32,
    k: i32,
    e: &Edge,
    nb: Neighbours,
    kind: u8,
) -> Result<()> {
    match kind {
        0 if nb.b => fill(plane, stride, x0, y0, n, |x, _| at(&e.top, x)),
        1 if nb.a => fill(plane, stride, x0, y0, n, |_, y| at(&e.left, y)),
        3 if nb.a && nb.b && nb.d => {
            let half = n / 2;
            let grad = |a: &[i32; 17]| -> i32 {
                (0..half)
                    .map(|i| (i + 1) * (at(a, half + i) - at(a, half - 2 - i)))
                    .sum()
            };
            let b = (k * grad(&e.top) + 32) >> 6;
            let c = (k * grad(&e.left) + 32) >> 6;
            let a = 16 * (at(&e.left, n - 1) + at(&e.top, n - 1));
            let m = half - 1;
            let pred = |x: i32, y: i32| (a + b * (x - m) + c * (y - m) + 16) >> 5;
            fill(plane, stride, x0, y0, n, pred);
        }
        _ => return Err(Error::InvalidData("intra neighbours not available")),
    }
    Ok(())
}

/// One Intra_4x4 prediction sample (8.3.1.2.1 to 8.3.1.2.9) for modes other than DC (`dc`).
#[cfg(test)]
fn pred4(mode: u8, e: &Edge, x: i32, y: i32, dc: i32) -> i32 {
    let t = |i: i32| at(&e.top, i);
    let l = |i: i32| at(&e.left, i);
    match mode {
        0 => t(x),
        1 => l(y),
        3 if x == 3 && y == 3 => (t(6) + 3 * t(7) + 2) >> 2,
        3 => (t(x + y) + 2 * t(x + y + 1) + t(x + y + 2) + 2) >> 2,
        4 if x > y => (t(x - y - 2) + 2 * t(x - y - 1) + t(x - y) + 2) >> 2,
        4 if x < y => (l(y - x - 2) + 2 * l(y - x - 1) + l(y - x) + 2) >> 2,
        4 => (t(0) + 2 * t(-1) + l(0) + 2) >> 2,
        5 => {
            let z = 2 * x - y;
            let xx = x - (y >> 1);
            match z {
                0 | 2 | 4 | 6 => (t(xx - 1) + t(xx) + 1) >> 1,
                1 | 3 | 5 => (t(xx - 2) + 2 * t(xx - 1) + t(xx) + 2) >> 2,
                -1 => (l(0) + 2 * t(-1) + t(0) + 2) >> 2,
                _ => (l(y - 1) + 2 * l(y - 2) + l(y - 3) + 2) >> 2,
            }
        }
        6 => {
            let z = 2 * y - x;
            let yy = y - (x >> 1);
            match z {
                0 | 2 | 4 | 6 => (l(yy - 1) + l(yy) + 1) >> 1,
                1 | 3 | 5 => (l(yy - 2) + 2 * l(yy - 1) + l(yy) + 2) >> 2,
                -1 => (l(0) + 2 * t(-1) + t(0) + 2) >> 2,
                _ => (t(x - 1) + 2 * t(x - 2) + t(x - 3) + 2) >> 2,
            }
        }
        7 => {
            let xx = x + (y >> 1);
            if y % 2 == 0 {
                (t(xx) + t(xx + 1) + 1) >> 1
            } else {
                (t(xx) + 2 * t(xx + 1) + t(xx + 2) + 2) >> 2
            }
        }
        8 => {
            let z = x + 2 * y;
            let yy = y + (x >> 1);
            match z {
                0 | 2 | 4 => (l(yy) + l(yy + 1) + 1) >> 1,
                1 | 3 => (l(yy) + 2 * l(yy + 1) + l(yy + 2) + 2) >> 2,
                5 => (l(2) + 3 * l(3) + 2) >> 2,
                _ => l(3),
            }
        }
        _ => dc,
    }
}

/// The reference sample filter of Intra_8x8 along one edge of `n` samples (8-78..8-81 above,
/// 8-85..8-88 left): [1 2 1], where a missing p[-1, -1] and the sample past the end repeat
/// their neighbour. Index 0 of the result is left 0.
fn smooth(p: &[i32; 17], n: usize, top_left: bool) -> [i32; 17] {
    // p[-1, -1], the `n` samples and the one past the end, with the two repeats written in.
    let mut q = [0; 18];
    for (d, &s) in q.iter_mut().zip(p) {
        *d = s;
    }
    if !top_left {
        q[0] = q[1];
    }
    if let Some([last, past]) = q.get_mut(n..).and_then(<[i32]>::first_chunk_mut) {
        *past = *last;
    }
    let mut out = [0; 17];
    for (s, &[a, b, c]) in out.iter_mut().skip(1).zip(q.array_windows()).take(n) {
        *s = (a + 2 * b + c + 2) >> 2;
    }
    out
}

/// One Intra_8x8 prediction sample (8.3.2.2.2 to 8.3.2.2.10) from the filtered neighbours
/// p' in `e`, for modes other than DC (`dc`).
#[cfg(test)]
fn pred8(mode: u8, e: &Edge, x: i32, y: i32, dc: i32) -> i32 {
    let t = |i: i32| at(&e.top, i);
    let l = |i: i32| at(&e.left, i);
    let avg = |a: i32, b: i32| (a + b + 1) >> 1;
    let tap = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    match mode {
        0 => t(x),
        1 => l(y),
        3 if x == 7 && y == 7 => (t(14) + 3 * t(15) + 2) >> 2,
        3 => tap(t(x + y), t(x + y + 1), t(x + y + 2)),
        4 if x > y => tap(t(x - y - 2), t(x - y - 1), t(x - y)),
        4 if x < y => tap(l(y - x - 2), l(y - x - 1), l(y - x)),
        4 => tap(t(0), t(-1), l(0)),
        5 => {
            let z = 2 * x - y;
            let xx = x - (y >> 1);
            match z {
                -1 => tap(l(0), t(-1), t(0)),
                _ if z < -1 => tap(l(y - 2 * x - 1), l(y - 2 * x - 2), l(y - 2 * x - 3)),
                _ if z % 2 == 0 => avg(t(xx - 1), t(xx)),
                _ => tap(t(xx - 2), t(xx - 1), t(xx)),
            }
        }
        6 => {
            let z = 2 * y - x;
            let yy = y - (x >> 1);
            match z {
                -1 => tap(l(0), t(-1), t(0)),
                _ if z < -1 => tap(t(x - 2 * y - 1), t(x - 2 * y - 2), t(x - 2 * y - 3)),
                _ if z % 2 == 0 => avg(l(yy - 1), l(yy)),
                _ => tap(l(yy - 2), l(yy - 1), l(yy)),
            }
        }
        7 => {
            let xx = x + (y >> 1);
            if y % 2 == 0 {
                avg(t(xx), t(xx + 1))
            } else {
                tap(t(xx), t(xx + 1), t(xx + 2))
            }
        }
        8 => {
            let z = x + 2 * y;
            let yy = y + (x >> 1);
            match z {
                14.. => l(7),
                13 => (l(6) + 3 * l(7) + 2) >> 2,
                _ if z % 2 == 0 => avg(l(yy), l(yy + 1)),
                _ => tap(l(yy), l(yy + 1), l(yy + 2)),
            }
        }
        _ => dc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: usize = 32;
    const ALL: Neighbours = Neighbours {
        a: true,
        b: true,
        c: true,
        d: true,
    };
    const NONE: Neighbours = Neighbours {
        a: false,
        b: false,
        c: false,
        d: false,
    };
    const A: Neighbours = Neighbours { a: true, ..NONE };
    const B: Neighbours = Neighbours { b: true, ..NONE };
    const NO_A: Neighbours = Neighbours { a: false, ..ALL };
    const NO_B: Neighbours = Neighbours { b: false, ..ALL };
    const NO_D: Neighbours = Neighbours { d: false, ..ALL };

    /// 32x32 plane (2x2 macroblocks) with a known gradient.
    fn grad() -> Vec<u8> {
        let mut v = vec![0u8; S * S];
        for (i, s) in v.iter_mut().enumerate() {
            *s = ((i % S) * 5 + (i / S) * 3) as u8;
        }
        v
    }

    fn px(p: &[u8], x: usize, y: usize) -> i32 {
        i32::from(p[y * S + x])
    }

    #[test]
    fn flat_plane_gives_flat_prediction_in_every_mode() {
        for mode in 0..=8 {
            for (blk, &(bx, by)) in BLK_XY.iter().enumerate() {
                let mut p = vec![50u8; S * S];
                pred_4x4(&mut p, S, 1, 1, blk, mode, ALL).unwrap();
                assert_eq!(px(&p, 16 + bx, 16 + by), 50);
            }
        }
        for mode in 0..=3 {
            let mut p = vec![77u8; S * S];
            pred_16x16(&mut p, S, 1, 1, mode, ALL).unwrap();
            assert!(p[16 * S + 16..16 * S + 32].iter().all(|&v| v == 77));
            let mut p = vec![77u8; S * S];
            pred_chroma(&mut p, S, 1, 1, mode, ALL).unwrap();
            assert!(p[8 * S + 8..8 * S + 16].iter().all(|&v| v == 77));
        }
    }

    #[test]
    fn intra4x4_vertical_horizontal_dc() {
        let src = grad();
        let mut p = src.clone();
        pred_4x4(&mut p, S, 1, 1, 0, 0, ALL).unwrap();
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(p[(16 + y) * S + 16 + x], src[15 * S + 16 + x]);
            }
        }
        let mut p = src.clone();
        pred_4x4(&mut p, S, 1, 1, 0, 1, ALL).unwrap();
        assert_eq!(p[18 * S + 19], src[18 * S + 15]);
        let mut p = src.clone();
        pred_4x4(&mut p, S, 1, 1, 0, 2, ALL).unwrap();
        let t: i32 = (16..20).map(|x| px(&src, x, 15)).sum();
        let l: i32 = (16..20).map(|y| px(&src, 15, y)).sum();
        assert_eq!(px(&p, 17, 17), (t + l + 4) >> 3);
        let mut p = src.clone();
        pred_4x4(&mut p, S, 1, 1, 0, 2, B).unwrap();
        assert_eq!(px(&p, 16, 16), (t + 2) >> 2);
        pred_4x4(&mut p, S, 1, 1, 0, 2, A).unwrap();
        assert_eq!(px(&p, 16, 16), (l + 2) >> 2);
        let mut p = vec![9u8; S * S];
        pred_4x4(&mut p, S, 0, 0, 0, 2, NONE).unwrap();
        assert_eq!(p[0], 128);
    }

    #[test]
    fn intra4x4_diagonal_down_left_and_substitution() {
        // Block 0, top row p[x,-1] = x * 10 for x in 0..8 (all available).
        let mut p = vec![0u8; S * S];
        for x in 0..8 {
            p[15 * S + 16 + x] = (x * 10) as u8;
        }
        pred_4x4(&mut p, S, 1, 1, 0, 3, ALL).unwrap();
        assert_eq!(px(&p, 16, 16), 10); // (0 + 20 + 20 + 2) >> 2
        assert_eq!(px(&p, 19, 19), (60 + 3 * 70 + 2) >> 2);
        // Block 5 without C: p[4..7] repeat p[3].
        let mut p = vec![0u8; S * S];
        for x in 0..4 {
            p[15 * S + 28 + x] = 40;
        }
        pred_4x4(&mut p, S, 1, 1, 5, 3, B).unwrap();
        assert_eq!(px(&p, 31, 19), 40);
        // Block 3 never has top right (block 4 is decoded later): its samples are ignored.
        let mut p = vec![0u8; S * S];
        for x in 0..4 {
            p[19 * S + 20 + x] = 40;
            p[19 * S + 24 + x] = 200;
        }
        pred_4x4(&mut p, S, 1, 1, 3, 3, ALL).unwrap();
        assert_eq!(px(&p, 23, 23), 40);
    }

    #[test]
    fn intra4x4_errors() {
        let mut p = grad();
        assert!(pred_4x4(&mut p, S, 1, 1, 0, 9, ALL).is_err());
        assert!(pred_4x4(&mut p, S, 1, 1, 16, 0, ALL).is_err());
        assert!(pred_4x4(&mut p, S, 0, 0, 0, 0, NONE).is_err());
        assert!(pred_4x4(&mut p, S, 0, 1, 0, 1, NONE).is_err());
        assert!(pred_4x4(&mut p, S, 1, 1, 0, 4, NO_D).is_err());
        // Inside the macroblock block 3 has all of its neighbours.
        assert!(pred_4x4(&mut p, S, 0, 0, 3, 5, NONE).is_ok());
        assert!(pred_4x4(&mut p, S, 0, 0, 3, 3, NONE).is_ok());
    }

    #[test]
    fn intra16x16_modes() {
        let src = grad();
        let mut p = src.clone();
        pred_16x16(&mut p, S, 1, 1, 0, ALL).unwrap();
        assert_eq!(px(&p, 20, 30), px(&src, 20, 15));
        let mut p = src.clone();
        pred_16x16(&mut p, S, 1, 1, 1, ALL).unwrap();
        assert_eq!(px(&p, 20, 30), px(&src, 15, 30));
        let t: i32 = (16..32).map(|x| px(&src, x, 15)).sum();
        let l: i32 = (16..32).map(|y| px(&src, 15, y)).sum();
        let mut p = src.clone();
        pred_16x16(&mut p, S, 1, 1, 2, ALL).unwrap();
        assert_eq!(px(&p, 16, 16), (t + l + 16) >> 5);
        pred_16x16(&mut p, S, 1, 1, 2, A).unwrap();
        assert_eq!(px(&p, 31, 31), (l + 8) >> 4);
        pred_16x16(&mut p, S, 1, 1, 2, B).unwrap();
        assert_eq!(px(&p, 31, 31), (t + 8) >> 4);
        pred_16x16(&mut p, S, 0, 0, 2, NONE).unwrap();
        assert_eq!(px(&p, 0, 0), 128);
        assert!(pred_16x16(&mut p, S, 0, 0, 0, NONE).is_err());
        assert!(pred_16x16(&mut p, S, 1, 1, 4, ALL).is_err());
        assert!(pred_16x16(&mut p, S, 1, 1, 3, NO_D).is_err());
    }

    #[test]
    fn intra16x16_plane_clips() {
        let mut p = vec![0u8; S * S];
        for i in 8..16 {
            p[15 * S + 16 + i] = 255;
            p[(16 + i) * S + 15] = 255;
        }
        pred_16x16(&mut p, S, 1, 1, 3, ALL).unwrap();
        // a = 8160, H = V = 9180, b = c = 717.
        assert_eq!(px(&p, 16, 16), 0);
        assert_eq!(px(&p, 31, 31), 255);
    }

    #[test]
    fn chroma_dc_per_block_rules() {
        let mut src = vec![0u8; S * S];
        for i in 0..8 {
            src[7 * S + 8 + i] = 10 * (i as u8 + 1); // above
            src[(8 + i) * S + 7] = i as u8 + 1; // left
        }
        let st = |o: usize| (0..4).map(|i| px(&src, 8 + o + i, 7)).sum::<i32>();
        let sl = |o: usize| (0..4).map(|i| px(&src, 7, 8 + o + i)).sum::<i32>();
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 0, ALL).unwrap();
        assert_eq!(px(&p, 8, 8), (st(0) + sl(0) + 4) >> 3);
        assert_eq!(px(&p, 12, 8), (st(4) + 2) >> 2);
        assert_eq!(px(&p, 8, 12), (sl(4) + 2) >> 2);
        assert_eq!(px(&p, 15, 15), (st(4) + sl(4) + 4) >> 3);
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 0, A).unwrap();
        assert_eq!(px(&p, 12, 8), (sl(0) + 2) >> 2);
        assert_eq!(px(&p, 15, 15), (sl(4) + 2) >> 2);
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 0, B).unwrap();
        assert_eq!(px(&p, 8, 12), (st(0) + 2) >> 2);
        assert_eq!(px(&p, 15, 15), (st(4) + 2) >> 2);
        pred_chroma(&mut p, S, 0, 0, 0, NONE).unwrap();
        assert_eq!(px(&p, 3, 3), 128);
    }

    #[test]
    fn chroma_other_modes() {
        let src = grad();
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 1, ALL).unwrap();
        assert_eq!(px(&p, 12, 10), px(&src, 7, 10));
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 2, ALL).unwrap();
        assert_eq!(px(&p, 12, 10), px(&src, 12, 7));
        // A linear ramp is reproduced exactly by Plane prediction.
        let mut p = src.clone();
        pred_chroma(&mut p, S, 1, 1, 3, ALL).unwrap();
        assert_eq!(px(&p, 8, 8), px(&src, 8, 8));
        assert_eq!(px(&p, 15, 15), px(&src, 15, 15));
        assert!(pred_chroma(&mut p, S, 1, 1, 4, ALL).is_err());
        assert!(pred_chroma(&mut p, S, 1, 1, 1, NO_A).is_err());
        assert!(pred_chroma(&mut p, S, 1, 1, 2, NO_B).is_err());
    }

    /// Neighbours of block 0 of macroblock (1, 1): p[x, -1] = 10 x (x 0..=15),
    /// p[-1, y] = 200 - 10 y (y 0..=7), p[-1, -1] = 60.
    fn edges8() -> Vec<u8> {
        let mut p = vec![0u8; S * S];
        for x in 0..16 {
            p[15 * S + 16 + x] = (10 * x) as u8;
        }
        for y in 0..8 {
            p[(16 + y) * S + 15] = (200 - 10 * y) as u8;
        }
        p[15 * S + 15] = 60;
        p
    }

    fn run8(mode: u8, nb: Neighbours, want: &[(usize, usize, i32)]) {
        let mut p = edges8();
        pred_8x8(&mut p, S, 1, 1, 0, mode, nb).unwrap();
        for &(x, y, v) in want {
            assert_eq!(px(&p, 16 + x, 16 + y), v, "mode {mode} at ({x}, {y})");
        }
    }

    #[test]
    fn intra8x8_every_mode() {
        // Filtered: p'[0, -1] = 18, p'[15, -1] = 148, p'[-1, 0] = 163, p'[-1, 7] = 133,
        // p'[-1, -1] = 80; the inner samples of both ramps are unchanged.
        run8(0, ALL, &[(0, 0, 18), (0, 7, 18), (1, 7, 10), (7, 3, 70)]);
        run8(1, ALL, &[(0, 0, 163), (5, 7, 133), (3, 1, 190)]);
        run8(2, ALL, &[(0, 0, 99), (7, 7, 99)]);
        run8(3, ALL, &[(0, 0, 15), (7, 6, 140), (7, 7, 146)]);
        run8(
            4,
            ALL,
            &[(0, 0, 85), (1, 0, 32), (0, 1, 149), (7, 0, 60), (0, 7, 141)],
        );
        run8(
            5,
            ALL,
            &[
                (0, 0, 49),
                (7, 0, 65),
                (1, 1, 32),
                (0, 1, 85),
                (0, 2, 149),
                (1, 7, 170),
            ],
        );
        run8(
            6,
            ALL,
            &[
                (0, 0, 122),
                (0, 1, 177),
                (1, 1, 149),
                (1, 0, 85),
                (2, 0, 32),
                (7, 1, 30),
            ],
        );
        run8(7, ALL, &[(0, 0, 14), (0, 1, 15), (7, 6, 105), (7, 7, 110)]);
        run8(
            8,
            ALL,
            &[
                (0, 0, 177),
                (1, 0, 181),
                (6, 3, 137),
                (7, 3, 135),
                (7, 7, 133),
            ],
        );
    }

    #[test]
    fn intra8x8_filter_and_dc_availability() {
        // Without p[-1, -1] the first sample of each edge repeats itself.
        run8(0, NO_D, &[(0, 0, 3)]);
        run8(1, NO_D, &[(0, 0, 198)]);
        run8(2, B, &[(4, 4, 35)]);
        run8(2, A, &[(4, 4, 165)]);
        run8(2, NONE, &[(4, 4, 128)]);
    }

    #[test]
    fn intra8x8_above_right() {
        // Block 3 never has above right: p[7, -1] is repeated.
        let mut p = vec![40u8; S * S];
        p[7 * S + 16..7 * S + 24].fill(200);
        pred_8x8(&mut p, S, 0, 0, 3, 3, NONE).unwrap();
        assert_eq!(px(&p, 15, 15), 40);
        // Block 1 takes it from C, or repeats p[7, -1] without C.
        let mut src = vec![40u8; S * S];
        src[15 * S + 16..15 * S + 24].fill(200);
        let mut p = src.clone();
        let no_c = Neighbours { c: false, ..ALL };
        pred_8x8(&mut p, S, 0, 1, 1, 3, no_c).unwrap();
        assert_eq!(px(&p, 15, 23), 40);
        let mut p = src.clone();
        pred_8x8(&mut p, S, 0, 1, 1, 3, ALL).unwrap();
        assert_eq!(px(&p, 15, 23), 200);
        // Block 2 reads it from block 1 of the same macroblock.
        let mut p = vec![40u8; S * S];
        p[23 * S + 24..23 * S + 32].fill(200);
        pred_8x8(&mut p, S, 1, 1, 2, 3, NONE).unwrap();
        assert_eq!(px(&p, 23, 31), 200);
    }

    #[test]
    fn intra8x8_errors_and_picture_edge() {
        let mut p = grad();
        for mode in [0, 1, 3, 4, 5, 6, 7, 8, 9] {
            assert!(pred_8x8(&mut p, S, 0, 0, 0, mode, NONE).is_err());
        }
        assert!(pred_8x8(&mut p, S, 1, 1, 0, 4, NO_D).is_err());
        assert!(pred_8x8(&mut p, S, 1, 1, 4, 2, ALL).is_err());
        for blk in 0..4 {
            for mode in 0..=8 {
                assert!(pred_8x8(&mut p, S, 1, 1, blk, mode, ALL).is_ok());
            }
        }
    }

    /// Planes with random, extreme and flat samples.
    fn planes() -> [Vec<u8>; 3] {
        let mut s = 1u32;
        let mut random = vec![0u8; S * S];
        for v in &mut random {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (s >> 24) as u8;
        }
        let mut extreme = random.clone();
        for v in &mut extreme {
            *v = if *v < 128 { 0 } else { 255 };
        }
        [random, extreme, vec![255; S * S]]
    }

    /// All 16 availability combinations.
    fn all_neighbours() -> impl Iterator<Item = Neighbours> {
        (0..16).map(|i| Neighbours {
            a: i & 1 != 0,
            b: i & 2 != 0,
            c: i & 4 != 0,
            d: i & 8 != 0,
        })
    }

    /// Macroblock positions: inside, on the picture edges and past them.
    const AT: [(usize, usize); 6] = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2), (5, 5)];

    /// Plane lengths: whole, and ending inside a block's row.
    const LENS: [usize; 2] = [S * S, 20 * S + 19];

    #[test]
    fn block_rows_match_per_sample_references() {
        for src in planes() {
            for len in LENS {
                for nb in all_neighbours() {
                    for (mb_x, mb_y) in AT {
                        for mode in 0..=9 {
                            let case = (mode, nb, mb_x, mb_y, len);
                            for blk in 0..16 {
                                let mut got = src[..len].to_vec();
                                let mut want = got.clone();
                                let ok = pred_4x4(&mut got, S, mb_x, mb_y, blk, mode, nb).is_ok();
                                let edge = edge_4x4(&want, S, mb_x, mb_y, blk, mode, nb);
                                assert_eq!(ok, edge.is_ok(), "4x4 {blk} {case:?}");
                                if let Ok((e, dc, x0, y0)) = edge {
                                    fill(&mut want, S, x0, y0, 4, |x, y| pred4(mode, &e, x, y, dc));
                                }
                                assert_eq!(got, want, "4x4 {blk} {case:?}");
                            }
                            for blk in 0..4 {
                                let mut got = src[..len].to_vec();
                                let mut want = got.clone();
                                let ok = pred_8x8(&mut got, S, mb_x, mb_y, blk, mode, nb).is_ok();
                                let edge = edge_8x8(&want, S, mb_x, mb_y, blk, mode, (nb, nb.a));
                                assert_eq!(ok, edge.is_ok(), "8x8 {blk} {case:?}");
                                if let Ok((e, dc, x0, y0)) = edge {
                                    fill(&mut want, S, x0, y0, 8, |x, y| pred8(mode, &e, x, y, dc));
                                }
                                assert_eq!(got, want, "8x8 {blk} {case:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn macroblock_rows_match_per_sample_references() {
        for src in planes() {
            for len in LENS {
                for nb in all_neighbours() {
                    for (mb_x, mb_y) in AT {
                        for kind in [0, 1, 3] {
                            let case = (kind, nb, mb_x, mb_y, len);
                            let have = [nb.b, nb.a, nb.d];
                            let (x0, y0) = (16 * mb_x, 16 * mb_y);
                            let e = load(&src[..len], S, x0, y0, (16, 16), have);
                            let mut got = src[..len].to_vec();
                            let mut want = got.clone();
                            let a = directional::<16>(&mut got, S, (x0, y0), 5, &e, nb, kind);
                            let b = directional_ref(&mut want, S, (x0, y0), 16, 5, &e, nb, kind);
                            assert_eq!(a.is_ok(), b.is_ok(), "16x16 {case:?}");
                            assert_eq!(got, want, "16x16 {case:?}");
                            let (x0, y0) = (8 * mb_x, 8 * mb_y);
                            let e = load(&src[..len], S, x0, y0, (8, 8), have);
                            let mut got = src[..len].to_vec();
                            let mut want = got.clone();
                            let a = directional::<8>(&mut got, S, (x0, y0), 34, &e, nb, kind);
                            let b = directional_ref(&mut want, S, (x0, y0), 8, 34, &e, nb, kind);
                            assert_eq!(a.is_ok(), b.is_ok(), "chroma {case:?}");
                            assert_eq!(got, want, "chroma {case:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn edge_load_and_smoothing_match_per_sample_references() {
        for src in planes() {
            for len in LENS {
                let plane = &src[..len];
                // The last rows end inside the row above; the last position is outside.
                for (x0, y0) in [
                    (0, 0),
                    (0, 1),
                    (8, 8),
                    (24, 16),
                    (16, 21),
                    (28, 4),
                    (80, 80),
                ] {
                    let e = load(plane, S, x0, y0, (16, 16), [true; 3]);
                    for i in 0..16 {
                        let above = rd(plane, S, x0 + i, y0.wrapping_sub(1));
                        assert_eq!(e.top[i + 1], above, "{x0} {y0} {len} {i}");
                    }
                    for n in [8, 16] {
                        for top_left in [false, true] {
                            let mut want = [0; 17];
                            for i in 0..n as i32 {
                                let prev = if i > 0 || top_left { i - 1 } else { i };
                                let next = if i + 1 < n as i32 { i + 1 } else { i };
                                want[i as usize + 1] =
                                    (at(&e.top, prev) + 2 * at(&e.top, i) + at(&e.top, next) + 2)
                                        >> 2;
                            }
                            assert_eq!(smooth(&e.top, n, top_left), want, "{x0} {y0} {len} {n}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_blocks_match_per_sample_fill() {
        // The DC paths of Intra_16x16 and chroma.
        let [src, ..] = planes();
        for len in LENS {
            for (x0, y0) in [(0, 0), (16, 16), (28, 8), (40, 40)] {
                let mut got = src[..len].to_vec();
                let mut want = got.clone();
                put(&mut got, S, x0, y0, &[[9; 16]; 16]);
                fill(&mut want, S, x0, y0, 16, |_, _| 9);
                assert_eq!(got, want, "{x0} {y0} {len}");
            }
        }
    }
}
