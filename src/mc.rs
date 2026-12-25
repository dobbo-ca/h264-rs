//! Inter prediction samples (8.4.2): `predict` for a list-0 partition without weighting
//! (8.4.2.3.1 with predFlagL1 0) and [`predict_bi`] for one or two lists with the default or a
//! weighted combination (8.4.2.3). Both use the luma 6-tap quarter-sample interpolation
//! (8.4.2.2.1, Table 8-12) and the chroma eighth-sample bilinear interpolation (8.4.2.2.2), with
//! reference sample coordinates clamped into the reference picture (8-239/8-240 for luma, 8-262
//! to 8-269 for chroma).
//!
//! The prediction is written straight into the current frame at the partition; mb.rs then adds
//! the residual on top with [`crate::transform::idct_add`], as for intra.

use crate::frame::Frame;
use crate::simd;
use crate::weight::Weights;
use std::array::from_fn;

/// The largest reference window: a 16x16 luma block and the 5 more rows and columns of the
/// 6-tap filter.
const WINDOW: usize = 21 * 21;

/// The parities [`predict_bi`] takes for frames.
#[cfg(test)]
const FRAMES: (u8, [u8; 2]) = (0, [0; 2]);

/// One plane of the reference picture; reads outside it are clamped (8-239, 8-240, 8-262 to
/// 8-269). `w` and `h` are at least 1.
struct Ref<'a> {
    data: &'a [u8],
    stride: usize,
    w: i32,
    h: i32,
}

impl<'a> Ref<'a> {
    /// The `ww` x `wh` samples from `(x0, y0)` on: the plane itself when they are all inside
    /// it, else a copy in `buf` with the coordinates clamped into the plane (8-239, 8-240,
    /// 8-262 to 8-269). `ww` is at least 1.
    fn window(
        &self,
        (x0, y0): (i32, i32),
        (ww, wh): (usize, usize),
        buf: &'a mut Option<[u8; WINDOW]>,
    ) -> Win<'a> {
        if x0 >= 0 && y0 >= 0 && x0 + ww as i32 <= self.w && y0 + wh as i32 <= self.h {
            let at = y0 as usize * self.stride + x0 as usize;
            if let Some(s) = self.data.get(at..) {
                let stride = self.stride;
                return Win { s, stride };
            }
        }
        // Only here: most windows are inside the plane and need no buffer.
        let buf = buf.insert([0; WINDOW]);
        for (row, y) in buf.chunks_exact_mut(ww).take(wh).zip(y0..) {
            let at = y.clamp(0, self.h - 1) as usize * self.stride;
            for (o, x) in row.iter_mut().zip(x0..) {
                let i = at + x.clamp(0, self.w - 1) as usize;
                *o = self.data.get(i).copied().unwrap_or(0);
            }
        }
        Win { s: buf, stride: ww }
    }
}

/// A reference window: rows `stride` apart, from its top-left sample on.
#[derive(Clone, Copy)]
pub(crate) struct Win<'a> {
    s: &'a [u8],
    stride: usize,
}

impl Win<'_> {
    /// `N` samples of row `y` from column `x`.
    pub(crate) fn row<const N: usize>(self, x: usize, y: usize) -> [u8; N] {
        let tail = self.s.get(y * self.stride + x..);
        let row = tail.and_then(<[u8]>::first_chunk);
        row.copied().unwrap_or([0; N])
    }

    /// `row` from each of the columns `x..x + 6`, with one bounds check when the data holds
    /// all `N + 5` samples.
    #[inline]
    pub(crate) fn six<const N: usize>(self, x: usize, y: usize) -> [[u8; N]; 6] {
        let at = y * self.stride + x;
        if let Some(s) = self.s.get(at..at + N + 5) {
            let row = |k: usize| s.get(k..).and_then(<[u8]>::first_chunk).copied();
            return from_fn(|k| row(k).unwrap_or([0; N]));
        }
        from_fn(|k| self.row(x + k, y))
    }
}

/// Clip1Y.
fn clip1(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// The 6-tap filter of 8.4.2.2.1 over six rows of samples at offsets -2..=3 (8-241, 8-242);
/// -2550..=10710.
#[allow(clippy::indexing_slicing)] // i < W, from_fn
fn tap<const W: usize>([a, b, c, d, e, f]: [[u8; W]; 6]) -> [i16; W] {
    from_fn(|i| {
        let v = |r: &[u8; W]| i16::from(r[i]);
        v(&a) + v(&f) - 5 * (v(&b) + v(&e)) + 20 * (v(&c) + v(&d))
    })
}

/// b, h, s, m from their intermediate values (8-243, 8-244, 8-248, 8-249).
#[allow(clippy::indexing_slicing)] // i < W, from_fn
fn half<const W: usize>(v1: &[i16; W]) -> [u8; W] {
    from_fn(|i| ((v1[i] + 16) >> 5).clamp(0, 255) as u8)
}

/// j (8-246, 8-247) of block row `j`: the filter over the b1 values of window rows
/// `j..j + 6`, `j` below 16.
#[allow(clippy::indexing_slicing)] // j + k <= 20 and i < W
fn centre<const W: usize>(b1: &[[i16; W]; 21], j: usize) -> [u8; W] {
    from_fn(|i| {
        let v = |k: usize| i32::from(b1[j + k][i]);
        let j1 = v(0) + v(5) - 5 * (v(1) + v(4)) + 20 * (v(2) + v(3));
        clip1((j1 + 512) >> 10) as u8
    })
}

/// The rounded average of two rows (8-250 to 8-261).
#[allow(clippy::indexing_slicing)] // i < W, from_fn
fn avg<const W: usize>(p: [u8; W], q: [u8; W]) -> [u8; W] {
    from_fn(|i| ((u16::from(p[i]) + u16::from(q[i]) + 1) >> 1) as u8)
}

/// Writes `row(j)` to row `j < bh` of the `W` wide block in `buf`.
fn rows<const W: usize>(buf: &mut [u8; 256], bh: usize, row: impl Fn(usize) -> [u8; W]) {
    let (out, _) = buf.as_chunks_mut::<W>();
    for (j, o) in out.iter_mut().take(bh).enumerate() {
        *o = row(j);
    }
}

/// The luma prediction of a `W` x `bh` block (`bh` at most 16) at fraction `(fx, fy)` in
/// quarter samples (Table 8-12, 8-250 to 8-261). `win` starts 2 rows and columns before the
/// block's integer position. G is the sample there, H right of it, M below it; b is right of
/// G, h below G, m below H, s right of M.
fn luma<const W: usize>(buf: &mut [u8; 256], win: Win<'_>, bh: usize, (fx, fy): (i32, i32)) {
    let g = |dx: usize, dy: usize, j: usize| win.row::<W>(2 + dx, 2 + dy + j);
    // b1 of window row y.
    let b1 = |y: usize| tap::<W>(from_fn(|k| win.row(k, y)));
    let b = |j: usize| half(&b1(j + 2));
    let s = |j: usize| half(&b1(j + 3));
    // The vertical half sample of the column `dx` right of G.
    let vertical = |dx: usize, j: usize| half(&tap::<W>(from_fn(|k| win.row(2 + dx, j + k))));
    let h = |j: usize| vertical(0, j);
    let m = |j: usize| vertical(1, j);
    match (fx, fy) {
        (0, 0) => rows(buf, bh, |j| g(0, 0, j)),
        (0, 1) => rows(buf, bh, |j| avg(g(0, 0, j), h(j))),
        (0, 2) => rows(buf, bh, h),
        (0, 3) => rows(buf, bh, |j| avg(g(0, 1, j), h(j))),
        (1, 0) => rows(buf, bh, |j| avg(g(0, 0, j), b(j))),
        (1, 1) => rows(buf, bh, |j| avg(b(j), h(j))),
        (1, 3) => rows(buf, bh, |j| avg(h(j), s(j))),
        (2, 0) => rows(buf, bh, b),
        (3, 0) => rows(buf, bh, |j| avg(g(1, 0, j), b(j))),
        (3, 1) => rows(buf, bh, |j| avg(b(j), m(j))),
        (3, 3) => rows(buf, bh, |j| avg(m(j), s(j))),
        // The positions that need j: b1 of every window row once.
        _ => {
            let mut mid = [[0; W]; 21];
            for (y, row) in mid.iter_mut().take(bh + 5).enumerate() {
                *row = b1(y);
            }
            let c = |j: usize| centre(&mid, j);
            // b (dy 0) or s (dy 1) from the rows already filtered.
            #[allow(clippy::indexing_slicing)] // j < 16, dy <= 1
            let kept = |dy: usize, j: usize| half(&mid[j + 2 + dy]);
            match (fx, fy) {
                (1, 2) => rows(buf, bh, |j| avg(h(j), c(j))),
                (2, 1) => rows(buf, bh, |j| avg(kept(0, j), c(j))),
                (2, 3) => rows(buf, bh, |j| avg(c(j), kept(1, j))),
                (3, 2) => rows(buf, bh, |j| avg(c(j), m(j))),
                _ => rows(buf, bh, c),
            }
        }
    }
}

/// The chroma prediction (8-270) of a `W` x `bh` block at fraction `(fx, fy)` in eighth
/// samples; `win` starts at the block's integer position. The sum is at most 16352.
#[allow(clippy::indexing_slicing)] // i < W, from_fn
fn chroma<const W: usize>(buf: &mut [u8; 256], win: Win<'_>, bh: usize, (fx, fy): (i32, i32)) {
    if (fx, fy) == (0, 0) {
        return rows::<W>(buf, bh, |j| win.row(0, j));
    }
    let weights = [(8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy];
    let [wa, wb, wc, wd] = weights.map(|v| v as u16);
    rows::<W>(buf, bh, |j| {
        let (a, b) = (win.row::<W>(0, j), win.row::<W>(1, j));
        let (c, d) = (win.row::<W>(0, j + 1), win.row::<W>(1, j + 1));
        from_fn(|i| {
            let sum = wa * u16::from(a[i])
                + wb * u16::from(b[i])
                + wc * u16::from(c[i])
                + wd * u16::from(d[i]);
            ((sum + 32) >> 6) as u8
        })
    });
}

/// Predicts one partition: luma samples `(x..x + w, y..y + h)` of `dst` (picture
/// coordinates, `w` and `h` in 4, 8, 16) from `src` displaced by `mv` (quarter luma samples),
/// and chroma samples `(x / 2.., y / 2..)` of size `w / 2` x `h / 2` of both chroma planes
/// from the same planes of `src` with the chroma vector `mv` in eighth chroma samples
/// (8.4.1.4, frames).
///
/// Reference reads: luma xInt = Clip3(0, 16 * src.width_mbs - 1, ..), yInt with
/// 16 * src.height_mbs; chroma with 8 * width_mbs, 8 * height_mbs (a field of `src` has half the
/// height). No read is ever outside
/// `src`, whatever `mv` is (i32 arithmetic: |mv| <= 32768, picture <= 16384 samples). Writes
/// outside `dst` are skipped. Nothing fails, so there is no Result.
#[cfg(test)]
pub(crate) fn predict(
    dst: &mut Frame,
    src: &Frame,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    mv: [i16; 2],
) {
    predict_bi(dst, (x, y), (w, h), [Some((src, mv)), None], None, FRAMES);
}

/// Interpolates component `c` of the partition at `(px, py)` of size `(bw, bh)` (component
/// samples) from `src` displaced by `mv` into `buf`, row stride `bw`. `field` is the parity of
/// the field of `src` to read (1 top, 2 bottom) and `current` that of the field being predicted,
/// both 0 in a frame. False when `src` has no samples of that component.
fn interpolate(
    buf: &mut [u8; 256],
    src: &Frame,
    c: usize,
    (px, py): (usize, usize),
    (bw, bh): (usize, usize),
    mv: [i16; 2],
    [field, current]: [u8; 2],
) -> bool {
    if src.width_mbs == 0 || src.height_mbs == 0 {
        return false;
    }
    let (Some(data), Some(&stride)) = (src.planes.get(c), src.stride.get(c)) else {
        return false;
    };
    let sub = if c == 0 { 1 } else { 2 };
    let mut r = Ref {
        data,
        stride,
        w: (16 * src.width_mbs / sub) as i32,
        h: (16 * src.height_mbs / sub) as i32,
    };
    let [mvx, mut mvy] = mv.map(i32::from);
    // A field is every other row of its frame (8.4.2.1), and between fields of opposite parity
    // the chroma vector moves by a quarter of a chroma row (Table 8-10).
    if field != 0 {
        let first = if field == 2 { stride } else { 0 };
        r.data = data.get(first..).unwrap_or_default();
        r.stride = 2 * stride;
        r.h /= 2;
        if c > 0 {
            mvy += 2 * (i32::from(current) - i32::from(field));
        }
    }
    // Bits of the vector below a whole sample; samples the filter reads besides the block,
    // and how many of them lie before it.
    let (shift, extra, lead) = if c == 0 { (2, 5, 2) } else { (3, 1, 0) };
    let mask = (1 << shift) - 1;
    let frac = (mvx & mask, mvy & mask);
    let bh = bh.min(16);
    let origin = (
        px as i32 + (mvx >> shift) - lead,
        py as i32 + (mvy >> shift) - lead,
    );
    let mut window = None;
    let win = r.window(origin, (bw + extra, bh + extra), &mut window);
    let done = match c {
        0 => simd::mc::luma(buf, win, (bw, bh), frac),
        _ => simd::mc::chroma(buf, win, (bw, bh), frac),
    };
    if done {
        return true;
    }
    match (c, bw) {
        (0, 16) => luma::<16>(buf, win, bh, frac),
        (0, 8) => luma::<8>(buf, win, bh, frac),
        (0, 4) => luma::<4>(buf, win, bh, frac),
        (1.., 8) => chroma::<8>(buf, win, bh, frac),
        (1.., 4) => chroma::<4>(buf, win, bh, frac),
        (1.., 2) => chroma::<2>(buf, win, bh, frac),
        _ => return false,
    }
    true
}

/// One sample of weighted prediction from list 0 and / or list 1 (8.4.2.3.1, 8.4.2.3.2):
/// `p` the interpolated samples, `wt` the `(logWD, [w0, w1], [o0, o1])` of the component.
fn combine(p: [Option<i32>; 2], wt: Option<(u32, [i32; 2], [i32; 2])>) -> i32 {
    let one = |p: i32, lw: u32, w: i32, o: i32| {
        if lw >= 1 {
            clip1(((p * w + (1 << (lw - 1))) >> lw) + o)
        } else {
            clip1(p * w + o)
        }
    };
    match (p, wt) {
        ([Some(a), None] | [None, Some(a)], None) => a,
        ([Some(a), Some(b)], None) => (a + b + 1) >> 1,
        ([Some(a), None], Some((lw, w, o))) => one(a, lw.min(15), w[0], o[0]),
        ([None, Some(b)], Some((lw, w, o))) => one(b, lw.min(15), w[1], o[1]),
        ([Some(a), Some(b)], Some((lw, w, o))) => {
            let lw = lw.min(15);
            clip1(((a * w[0] + b * w[1] + (1 << lw)) >> (lw + 1)) + ((o[0] + o[1] + 1) >> 1))
        }
        ([None, None], _) => 0,
    }
}

/// Predicts partition `(x, y)`, `(w, h)` of `dst` (picture luma coordinates, `w` and `h`
/// in 4, 8, 16; chroma at half of each) from up to two references and combines them (8.4.2.3).
///
/// - `refs[X]` is `Some((frame of RefPicListX[refIdxLX], mvLX))` when predFlagLX is 1. Each
///   is interpolated exactly as `predict` (8.4.2.2, clamped reads) into stack buffers of the
///   partition size (no allocation).
/// - `wt` None: default weighted prediction (8.4.2.3.1): one list is copied (8-271, 8-272),
///   two are averaged `(a + b + 1) >> 1` (8-273).
/// - `wt` Some: weighted prediction (8.4.2.3.2) per component with its logWD, w and o: list 0
///   only 8-274, list 1 only 8-275, both 8-276; Clip1 to 0..=255. i32 arithmetic (|w| <= 128,
///   logWD <= 7: no overflow).
/// - `parity` is that of the field `dst` (1 top, 2 bottom) and of the field of each reference
///   frame to predict from; all 0 for frames. When `dst` is an MBAFF frame a `dst` parity is
///   that of a field macroblock, and `(x, y)` counts the rows of its field.
///
/// Never panics: both `refs` None writes nothing; writes outside `dst` are skipped.
pub(crate) fn predict_bi(
    dst: &mut Frame,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    refs: [Option<(&Frame, [i16; 2])>; 2],
    wt: Option<&Weights>,
    (current, fields): (u8, [u8; 2]),
) {
    if refs.iter().all(Option::is_none) {
        return;
    }
    let dst_width_mbs = dst.width_mbs;
    // A field macroblock of an MBAFF frame writes every other row, from that of its parity.
    let field_mb = dst.mbaff && current != 0;
    // Not cleared between components: an interpolation fills its whole block, and the buffer
    // of an unused list has no part in the result.
    let mut bufs = [[0u8; 256]; 2];
    for (c, (out, mut out_stride)) in dst.planes.iter_mut().zip(dst.stride).enumerate() {
        let mut out = out.as_mut_slice();
        if field_mb {
            let first = if current == 2 { out_stride } else { 0 };
            out = out.get_mut(first..).unwrap_or_default();
            out_stride *= 2;
        }
        let sub = if c == 0 { 1 } else { 2 };
        let (bw, bh) = (w / sub, h / sub);
        let (px, py) = (x / sub, y / sub);
        let mut have = [false; 2];
        for (((buf, have), r), field) in bufs.iter_mut().zip(&mut have).zip(refs).zip(fields) {
            if let Some((src, mv)) = r {
                let parity = [field, current];
                *have = interpolate(buf, src, c, (px, py), (bw, bh), mv, parity);
            }
        }
        let wp = wt.map(|t| {
            let lw = t.log_wd.get(c).copied().unwrap_or(0);
            let w = t.w.get(c).copied().unwrap_or([0; 2]);
            (lw, w, t.o.get(c).copied().unwrap_or([0; 2]))
        });
        let [b0, b1] = &bufs;
        let [h0, h1] = have;
        // Weights 32/32 with logWD 5 and offsets 0 (8-276) are the plain average (8-273).
        let plain = wp.is_none_or(|t| t == (5, [32, 32], [0, 0]));
        // Samples per row inside `dst`.
        let n = bw.min((16 * dst_width_mbs / sub).saturating_sub(px));
        // The whole block in one kernel when all of its columns are inside `dst`.
        if n == bw
            && let Some(out) = out.get_mut(py * out_stride + px..)
            && simd::mc::combine((out, out_stride), [b0, b1], (bw, bh), have, wp)
        {
            continue;
        }
        for j in 0..bh {
            let at = (py + j) * out_stride + px;
            let row = j * bw..j * bw + n;
            let out = out.get_mut(at..at + n);
            let (Some(out), Some(a), Some(b)) = (out, b0.get(row.clone()), b1.get(row)) else {
                continue;
            };
            match (h0, h1) {
                (true, false) if wp.is_none() => out.copy_from_slice(a),
                (false, true) if wp.is_none() => out.copy_from_slice(b),
                (true, true) if plain => {
                    for ((s, &a), &b) in out.iter_mut().zip(a).zip(b) {
                        *s = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
                    }
                }
                _ => {
                    for ((s, &a), &b) in out.iter_mut().zip(a).zip(b) {
                        let p = [h0.then(|| i32::from(a)), h1.then(|| i32::from(b))];
                        *s = combine(p, wp) as u8;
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

    /// A source and a destination frame of 2 x 2 macroblocks.
    fn frames() -> (Frame, Frame) {
        let l = Arc::new(Ledger::default());
        l.reset(1 << 20).unwrap();
        (Frame::new(2, 2, &l).unwrap(), Frame::new(2, 2, &l).unwrap())
    }

    fn fill(f: &mut Frame, c: usize, v: impl Fn(usize, usize) -> usize) {
        let stride = f.stride[c];
        for (i, s) in f.planes[c].iter_mut().enumerate() {
            *s = v(i % stride, i / stride) as u8;
        }
    }

    fn px(f: &Frame, c: usize, x: usize, y: usize) -> u8 {
        f.planes[c][y * f.stride[c] + x]
    }

    #[test]
    fn integer_mv_copies() {
        let (mut src, mut dst) = frames();
        fill(&mut src, 0, |x, y| (x * 7 + y * 13) % 251);
        fill(&mut src, 1, |x, y| (x * 5 + y * 3) % 251);
        fill(&mut src, 2, |x, y| (x * 3 + y * 11) % 251);
        // Luma (+2, -2) samples, chroma (+1, -1).
        predict(&mut dst, &src, (16, 16), (16, 16), [8, -8]);
        for j in 0..16 {
            for i in 0..16 {
                let (x, y) = (16 + i, 16 + j);
                assert_eq!(px(&dst, 0, x, y), px(&src, 0, (x + 2).min(31), y - 2));
            }
        }
        for j in 0..8 {
            for i in 0..8 {
                let (x, y) = (8 + i, 8 + j);
                assert_eq!(px(&dst, 1, x, y), px(&src, 1, (x + 1).min(15), y - 1));
                assert_eq!(px(&dst, 2, x, y), px(&src, 2, (x + 1).min(15), y - 1));
            }
        }
        // Nothing outside the partition was touched.
        assert_eq!(px(&dst, 0, 15, 16), 0);
        assert_eq!(px(&dst, 1, 7, 8), 0);
    }

    #[test]
    fn far_vectors_replicate_the_corner_and_never_panic() {
        let (mut src, mut dst) = frames();
        fill(&mut src, 0, |x, y| (x * 7 + y * 13) % 251);
        fill(&mut src, 1, |x, y| (x * 5 + y * 3) % 251);
        fill(&mut src, 2, |x, y| (x * 3 + y * 11) % 251);
        predict(&mut dst, &src, (0, 0), (16, 16), [i16::MIN, i16::MIN]);
        assert_eq!(px(&dst, 0, 15, 15), px(&src, 0, 0, 0));
        assert_eq!(px(&dst, 1, 7, 7), px(&src, 1, 0, 0));
        predict(&mut dst, &src, (0, 0), (16, 16), [i16::MAX, i16::MAX]);
        assert_eq!(px(&dst, 0, 5, 9), px(&src, 0, 31, 31));
        assert_eq!(px(&dst, 2, 3, 3), px(&src, 2, 15, 15));
        // Partly and wholly outside the destination: skipped.
        predict(&mut dst, &src, (24, 24), (16, 16), [3, 1]);
        predict(&mut dst, &src, (100, 100), (16, 16), [-3, -1]);
    }

    #[test]
    fn half_and_quarter_sample_of_a_step_edge() {
        let (mut src, mut dst) = frames();
        fill(&mut src, 0, |x, _| if x < 8 { 0 } else { 100 });
        // b at x = 7: (20 * 100 - 5 * 100 + 100 + 16) >> 5 = 50; at x = 6: negative, clipped;
        // at x = 8: (2000 + 2000 - 500 + 100 + 16) >> 5 = 113; at x = 9: 3116 >> 5 = 97.
        predict(&mut dst, &src, (0, 0), (16, 16), [2, 0]);
        assert_eq!([6, 7, 8, 9].map(|x| px(&dst, 0, x, 3)), [0, 50, 113, 97]);
        predict(&mut dst, &src, (0, 0), (16, 16), [1, 0]);
        assert_eq!(px(&dst, 0, 7, 3), 25);
        predict(&mut dst, &src, (0, 0), (16, 16), [3, 0]);
        assert_eq!(px(&dst, 0, 7, 3), 75);
        // j of a horizontal step: j1 = 32 * b1, (51200 + 512) >> 10 = 50 = b.
        predict(&mut dst, &src, (0, 0), (16, 16), [2, 2]);
        assert_eq!(px(&dst, 0, 7, 7), 50);
    }

    #[test]
    fn every_quarter_position_on_a_ramp() {
        let (mut src, mut dst) = frames();
        fill(&mut src, 0, |x, y| 4 * x + 2 * y);
        // Pixel (10, 10): G = 60, H = 64, M = 62, b = 62, h = 61, j = 63, m = 65, s = 64.
        let cases = [
            ([0, 1], 61), // d
            ([0, 2], 61), // h
            ([0, 3], 62), // n
            ([1, 0], 61), // a
            ([1, 1], 62), // e
            ([2, 0], 62), // b
            ([2, 2], 63), // j
            ([3, 0], 63), // c
            ([3, 3], 65), // r
        ];
        for (mv, want) in cases {
            predict(&mut dst, &src, (8, 8), (8, 8), mv);
            assert_eq!(px(&dst, 0, 10, 10), want, "mv {mv:?}");
        }
    }

    #[test]
    fn chroma_eighth_samples() {
        let (mut src, mut dst) = frames();
        fill(&mut src, 1, |x, _| 16 * x);
        fill(&mut src, 2, |_, y| 16 * y);
        // Chroma vector (3, 0): (40 * A + 24 * B + 32) >> 6 with A = 32, 48 and B = A + 16.
        predict(&mut dst, &src, (4, 0), (4, 4), [3, 0]);
        assert_eq!([px(&dst, 1, 2, 0), px(&dst, 1, 3, 0)], [38, 54]);
        // Chroma vector (0, 5): (24 * A + 40 * C + 32) >> 6 with A = 16, C = 32.
        predict(&mut dst, &src, (0, 0), (4, 4), [0, 5]);
        assert_eq!(px(&dst, 2, 0, 1), 26);
        // Vector (-3, 0): xInt -1, xFrac 5, at chroma x = 4: (24 * A + 40 * B + 32) >> 6.
        predict(&mut dst, &src, (8, 0), (4, 4), [-3, 0]);
        assert_eq!(px(&dst, 1, 4, 0), 58);
    }

    /// A frame of 2 x 2 macroblocks with every sample `v`.
    fn flat(v: u8) -> Frame {
        let (mut f, _) = frames();
        for c in 0..3 {
            fill(&mut f, c, |_, _| usize::from(v));
        }
        f
    }

    /// The same `logWD`, weights and offsets for Y, Cb and Cr.
    fn wt(log_wd: u32, w: [i32; 2], o: [i32; 2]) -> Weights {
        Weights {
            log_wd: [log_wd; 3],
            w: [w; 3],
            o: [o; 3],
        }
    }

    /// Predicts the 8x8 partition at (8, 8) and returns luma (9, 9) and Cb (5, 5).
    fn run(refs: [Option<(&Frame, [i16; 2])>; 2], w: Option<&Weights>) -> [u8; 2] {
        let mut dst = flat(9);
        predict_bi(&mut dst, (8, 8), (8, 8), refs, w, FRAMES);
        [px(&dst, 0, 9, 9), px(&dst, 1, 5, 5)]
    }

    #[test]
    fn default_bi_prediction_averages_with_rounding() {
        let (a, b) = (flat(40), flat(45));
        // (40 + 45 + 1) >> 1 (8-273).
        let r = [Some((&a, [0, 0])), Some((&b, [0, 0]))];
        assert_eq!(run(r, None), [43, 43]);
        let c = flat(46);
        let r = [Some((&a, [0, 0])), Some((&c, [0, 0]))];
        assert_eq!(run(r, None), [43, 43]);
    }

    #[test]
    fn default_single_list_copies_and_list_slot_does_not_matter() {
        let (mut src, mut d0) = frames();
        fill(&mut src, 0, |x, y| (x * 7 + y * 13) % 251);
        fill(&mut src, 1, |x, y| (x * 5 + y * 3) % 251);
        fill(&mut src, 2, |x, y| (x * 3 + y * 11) % 251);
        let mut d1 = flat(0);
        predict(&mut d0, &src, (16, 0), (16, 16), [-5, 6]);
        let refs = [None, Some((&src, [-5, 6]))];
        predict_bi(&mut d1, (16, 0), (16, 16), refs, None, FRAMES);
        assert_eq!(d0.planes, d1.planes);
    }

    #[test]
    fn only_the_partition_is_written_and_no_reference_writes_nothing() {
        let a = flat(40);
        let mut dst = flat(9);
        predict_bi(
            &mut dst,
            (8, 8),
            (8, 8),
            [Some((&a, [0, 0])), None],
            None,
            FRAMES,
        );
        assert_eq!([px(&dst, 0, 8, 8), px(&dst, 0, 15, 15)], [40, 40]);
        assert_eq!(
            [px(&dst, 0, 7, 8), px(&dst, 0, 8, 16), px(&dst, 1, 4, 3)],
            [9; 3]
        );
        assert_eq!(px(&dst, 1, 4, 4), 40);
        let before = dst.planes.clone();
        let w = wt(5, [32, 32], [0; 2]);
        predict_bi(&mut dst, (0, 0), (16, 16), [None, None], Some(&w), FRAMES);
        assert_eq!(dst.planes, before);
    }

    #[test]
    fn explicit_single_list_follows_8_274_and_8_275() {
        let (a, b) = (flat(40), flat(80));
        let r0 = [Some((&a, [0, 0])), None];
        let r1 = [None, Some((&b, [0, 0]))];
        // logWD 0: 40 * 2 + 3.
        assert_eq!(run(r0, Some(&wt(0, [2, 9], [3, 9]))), [83, 83]);
        // logWD 5: ((40 * 48 + 16) >> 5) - 4 = 56.
        assert_eq!(run(r0, Some(&wt(5, [48, 9], [-4, 9]))), [56, 56]);
        // List 1: ((80 * 24 + 16) >> 5) + 1 = 61.
        assert_eq!(run(r1, Some(&wt(5, [9, 24], [9, 1]))), [61, 61]);
    }

    #[test]
    fn explicit_bi_prediction_follows_8_276() {
        let (a, b) = (flat(40), flat(80));
        let r = [Some((&a, [0, 0])), Some((&b, [0, 0]))];
        // ((40 * 48 + 80 * 16 + 32) >> 6) + ((3 + 4 + 1) >> 1) = 50 + 4.
        assert_eq!(run(r, Some(&wt(5, [48, 16], [3, 4]))), [54, 54]);
        // logWD 0: (40 + 80 + 1) >> 1 = 60; offsets (1 + 2 + 1) >> 1 = 2, (-3 + 0 + 1) >> 1 = -1.
        assert_eq!(run(r, Some(&wt(0, [1, 1], [1, 2]))), [62, 62]);
        assert_eq!(run(r, Some(&wt(0, [1, 1], [-3, 0]))), [59, 59]);
    }

    #[test]
    fn weighted_prediction_clips_and_survives_extreme_values() {
        let (a, b) = (flat(40), flat(250));
        let r0 = [Some((&a, [0, 0])), None];
        assert_eq!(run(r0, Some(&wt(0, [127, 0], [127, 0]))), [255, 255]);
        assert_eq!(run(r0, Some(&wt(0, [-128, 0], [0, 0]))), [0, 0]);
        assert_eq!(run(r0, Some(&wt(0, [1, 0], [-128, 0]))), [0, 0]);
        // ((40 * 127 + 64) >> 7) + 127 = 167.
        assert_eq!(run(r0, Some(&wt(7, [127, 0], [127, 0]))), [167, 167]);
        let r = [Some((&b, [0, 0])), Some((&b, [0, 0]))];
        assert_eq!(run(r, Some(&wt(7, [127, 127], [127, 127]))), [255, 255]);
        assert_eq!(run(r, Some(&wt(7, [-128, -128], [-128, -128]))), [0, 0]);
    }

    /// The per-sample form of 8.4.2.2, kept as the reference for the block kernels.
    mod reference {
        use super::super::{Ref, clip1};

        /// The 6-tap filter of 8.4.2.2.1, applied to the samples at offsets -2..=3.
        const TAPS: [i32; 6] = [1, -5, 20, 20, -5, 1];

        impl Ref<'_> {
            /// The sample at `(x, y)` clamped into the plane.
            fn at(&self, x: i32, y: i32) -> i32 {
                let (x, y) = (x.clamp(0, self.w - 1), y.clamp(0, self.h - 1));
                i32::from(self.data[y as usize * self.stride + x as usize])
            }

            /// b1 (8-241) of the half sample right of `(x, y)`; also aa, bb, gg, s1, hh.
            fn tap_h(&self, x: i32, y: i32) -> i32 {
                TAPS.iter()
                    .zip(-2..)
                    .map(|(c, k)| c * self.at(x + k, y))
                    .sum()
            }

            /// h1 (8-242) of the half sample below `(x, y)`; also cc, dd, ee, m1, ff.
            fn tap_v(&self, x: i32, y: i32) -> i32 {
                TAPS.iter()
                    .zip(-2..)
                    .map(|(c, k)| c * self.at(x, y + k))
                    .sum()
            }

            /// j1 (8-246): the filter over the b1 values of six rows.
            fn j1(&self, x: i32, y: i32) -> i32 {
                TAPS.iter()
                    .zip(-2..)
                    .map(|(c, k)| c * self.tap_h(x, y + k))
                    .sum()
            }
        }

        /// b, h, s, m from their intermediate value (8-243, 8-244, 8-248, 8-249).
        fn half(v1: i32) -> i32 {
            clip1((v1 + 16) >> 5)
        }

        /// The luma prediction sample for integer position `(x, y)` and fraction `(fx, fy)`
        /// in quarter samples (Table 8-12, 8-250 to 8-261). G is `(x, y)`, H `(x + 1, y)`,
        /// M `(x, y + 1)`; b is right of G, h below G, m below H, s right of M.
        pub(super) fn luma(r: &Ref<'_>, x: i32, y: i32, fx: i32, fy: i32) -> i32 {
            let g = |dx: i32, dy: i32| r.at(x + dx, y + dy);
            let b = || half(r.tap_h(x, y));
            let h = || half(r.tap_v(x, y));
            let j = || clip1((r.j1(x, y) + 512) >> 10);
            let s = || half(r.tap_h(x, y + 1));
            let m = || half(r.tap_v(x + 1, y));
            let avg = |p: i32, q: i32| (p + q + 1) >> 1;
            match (fx, fy) {
                (0, 1) => avg(g(0, 0), h()),
                (0, 2) => h(),
                (0, 3) => avg(g(0, 1), h()),
                (1, 0) => avg(g(0, 0), b()),
                (1, 1) => avg(b(), h()),
                (1, 2) => avg(h(), j()),
                (1, 3) => avg(h(), s()),
                (2, 0) => b(),
                (2, 1) => avg(b(), j()),
                (2, 2) => j(),
                (2, 3) => avg(j(), s()),
                (3, 0) => avg(g(1, 0), b()),
                (3, 1) => avg(b(), m()),
                (3, 2) => avg(j(), m()),
                (3, 3) => avg(m(), s()),
                _ => g(0, 0),
            }
        }

        /// The chroma prediction sample (8-270) for integer position `(x, y)` and fraction
        /// `(fx, fy)` in eighth samples.
        pub(super) fn chroma(r: &Ref<'_>, x: i32, y: i32, fx: i32, fy: i32) -> i32 {
            let (a, b) = (r.at(x, y), r.at(x + 1, y));
            let (c, d) = (r.at(x, y + 1), r.at(x + 1, y + 1));
            ((8 - fx) * (8 - fy) * a + fx * (8 - fy) * b + (8 - fx) * fy * c + fx * fy * d + 32)
                >> 6
        }
    }

    /// Partition sizes in luma samples.
    const PARTITIONS: [(usize, usize); 7] =
        [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];

    /// A 4 x 4 macroblock frame of pseudo-random samples; with `extreme` only 0 and 255.
    fn noise(seed: u32, extreme: bool) -> Frame {
        let l = Arc::new(Ledger::default());
        l.reset(1 << 20).unwrap();
        let mut f = Frame::new(4, 4, &l).unwrap();
        let mut state = seed;
        for s in f.planes.iter_mut().flatten() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (state >> 24) as u8;
            *s = match extreme {
                true if v < 128 => 0,
                true => 255,
                false => v,
            };
        }
        f
    }

    /// The reference samples of component `c`, row stride `bw` (as `interpolate` writes).
    fn expected(
        src: &Frame,
        c: usize,
        (px, py): (usize, usize),
        (bw, bh): (usize, usize),
        mv: [i16; 2],
    ) -> [u8; 256] {
        let sub = if c == 0 { 1 } else { 2 };
        let r = Ref {
            data: &src.planes[c],
            stride: src.stride[c],
            w: (16 * src.width_mbs / sub) as i32,
            h: (16 * src.height_mbs / sub) as i32,
        };
        let [mvx, mvy] = mv.map(i32::from);
        let mut out = [0; 256];
        for j in 0..bh {
            for i in 0..bw {
                let (ix, iy) = ((px + i) as i32, (py + j) as i32);
                let v = if c == 0 {
                    reference::luma(&r, ix + (mvx >> 2), iy + (mvy >> 2), mvx & 3, mvy & 3)
                } else {
                    reference::chroma(&r, ix + (mvx >> 3), iy + (mvy >> 3), mvx & 7, mvy & 7)
                };
                out[j * bw + i] = v as u8;
            }
        }
        out
    }

    /// All 64 chroma and (with them) all 16 luma fractions, all block sizes, with the window
    /// inside, flush with, over each edge and corner of, and far outside the picture.
    #[test]
    fn block_kernels_equal_the_per_sample_reference() {
        // Whole chroma samples (two luma samples each) from the block at luma (16, 16).
        const D: [i16; 9] = [-4000, -11, -9, -7, 0, 3, 15, 22, 4000];
        let sources = [noise(1, false), noise(2, true)];
        for (n, (w, h)) in PARTITIONS.into_iter().enumerate() {
            for f in 0..64i16 {
                for (i, dx) in D.into_iter().enumerate() {
                    for (k, dy) in D.into_iter().enumerate() {
                        let mv = [8 * dx + f % 8, 8 * dy + f / 8];
                        let src = &sources[(n + i + k) % 2];
                        for c in 0..3 {
                            let sub = if c == 0 { 1 } else { 2 };
                            let (at, size) = ((16 / sub, 16 / sub), (w / sub, h / sub));
                            let mut got = [0; 256];
                            assert!(interpolate(&mut got, src, c, at, size, mv, [0; 2]));
                            let want = expected(src, c, at, size, mv);
                            assert_eq!(got, want, "c {c} size {size:?} mv {mv:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_field_reference_reads_its_rows_and_shifts_chroma_by_parity() {
        let src = noise(3, false);
        let l = Arc::new(Ledger::default());
        l.reset(1 << 20).unwrap();
        for parity in [1u8, 2] {
            // The field as a frame of its own.
            let mut field = Frame::new(4, 2, &l).unwrap();
            for c in 0..3 {
                let stride = src.stride[c];
                let rows = src.planes[c].chunks(stride).skip(usize::from(parity - 1));
                let to = field.planes[c].chunks_mut(stride);
                for (to, from) in to.zip(rows.step_by(2)) {
                    to.copy_from_slice(from);
                }
            }
            for current in [1u8, 2] {
                // Table 8-10, by the parity of the reference and of the current field.
                let shift = match (parity, current) {
                    (1, 2) => 2,
                    (2, 1) => -2,
                    _ => 0,
                };
                for [mvx, mvy] in [[0, 0], [5, -3], [-400, 400], [13, 22], [0, 2]] {
                    for c in 0..3 {
                        let (at, size) = if c == 0 {
                            ((16, 0), (16, 16))
                        } else {
                            ((8, 0), (8, 8))
                        };
                        let dy = if c == 0 { 0 } else { shift };
                        let (mut got, mut want) = ([0; 256], [0; 256]);
                        let mv = [mvx, mvy];
                        let fields = [parity, current];
                        assert!(interpolate(&mut got, &src, c, at, size, mv, fields));
                        let mv = [mvx, mvy + dy];
                        assert!(interpolate(&mut want, &field, c, at, size, mv, [0; 2]));
                        assert_eq!(got, want, "c {c} fields {fields:?} mv {mv:?}");
                    }
                }
            }
        }
    }

    /// Reference windows of stride 21: noise, noise of 0 and 255, flat 0 and 255, and every
    /// alignment of a 0 / 255 pattern that drives the 6-tap filter, once and twice, to its
    /// largest and smallest values.
    fn windows() -> Vec<[u8; WINDOW]> {
        // 255 under the positive taps (1, 20, 20, 1), 0 under the two -5.
        const PEAK: [bool; 6] = [true, false, true, true, false, true];
        let mut state = 7u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let mut out = vec![[0; WINDOW], [255; WINDOW]];
        for _ in 0..4 {
            out.push(from_fn(|_| noise()));
            out.push(from_fn(|_| if noise() < 128 { 0 } else { 255 }));
        }
        for sx in 0..6 {
            for sy in 0..6 {
                out.push(from_fn(|i| {
                    let same = PEAK[(i % 21 + sx) % 6] == PEAK[(i / 21 + sy) % 6];
                    if same { 255 } else { 0 }
                }));
            }
        }
        out
    }

    /// `Win::six` against `row` at every position of a window whose data ends inside a row,
    /// up to and past that end.
    #[test]
    fn six_rows_equal_row_at_and_past_the_end_of_the_data() {
        let data: [u8; 40] = from_fn(|i| i as u8 + 1);
        let win = Win {
            s: &data,
            stride: 9,
        };
        for y in 0..6 {
            for x in 0..12 {
                let rows: [[u8; 4]; 6] = from_fn(|k| win.row(x + k, y));
                assert_eq!(win.six::<4>(x, y), rows, "{x} {y}");
            }
        }
    }

    type Kernel = fn(&mut [u8; 256], Win<'_>, usize, (i32, i32));

    /// The kernels of this CPU's tier against the scalar block functions: every width, height
    /// and fraction.
    #[test]
    fn simd_interpolation_equals_scalar() {
        let scalar_tier = simd::tier() == simd::Tier::Scalar;
        let luma_fns: [(usize, Kernel); 3] = [(16, luma::<16>), (8, luma::<8>), (4, luma::<4>)];
        let chroma_fns: [(usize, Kernel); 3] =
            [(8, chroma::<8>), (4, chroma::<4>), (2, chroma::<2>)];
        for data in windows() {
            let win = Win {
                s: &data,
                stride: 21,
            };
            for bh in [2, 4, 8, 16] {
                for (fns, fracs, is_luma) in [(luma_fns, 4, true), (chroma_fns, 8, false)] {
                    for (bw, scalar) in fns {
                        for frac in (0..fracs).flat_map(|x| (0..fracs).map(move |y| (x, y))) {
                            let (mut want, mut got) = ([0; 256], [0; 256]);
                            scalar(&mut want, win, bh, frac);
                            let done = if is_luma {
                                simd::mc::luma(&mut got, win, (bw, bh), frac)
                            } else {
                                simd::mc::chroma(&mut got, win, (bw, bh), frac)
                            };
                            let at = (is_luma, bw, bh, frac);
                            assert_eq!(done, !scalar_tier && frac != (0, 0), "{at:?}");
                            if done {
                                assert_eq!(got, want, "{at:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The average and weighted kernels of this CPU's tier against `combine` per sample: every
    /// block size and list use, extreme weights, offsets and samples, and a plane that ends
    /// inside the last row.
    #[test]
    fn simd_combine_equals_scalar() {
        const W: [i32; 8] = [-128, -1, 0, 1, 32, 64, 127, 128];
        const O: [i32; 3] = [-128, 0, 127];
        const SIZES: [(usize, usize); 12] = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (4, 2),
            (2, 4),
            (2, 2),
            (16, 2),
            (2, 16),
        ];
        const STRIDE: usize = 20;
        let scalar_tier = simd::tier() == simd::Tier::Scalar;
        let data = windows();
        // Noise, noise of 0 and 255, and the two flat buffers.
        let buf = |i: usize| -> [u8; 256] { from_fn(|k| data[i][k]) };
        let pairs = [(2, 4), (3, 5), (1, 1), (0, 1)].map(|(a, b)| [buf(a), buf(b)]);
        let mut weights = vec![None];
        for log_wd in 0..8 {
            for w0 in W {
                for w1 in W {
                    for o0 in O {
                        for o1 in O {
                            weights.push(Some((log_wd, [w0, w1], [o0, o1])));
                        }
                    }
                }
            }
        }
        for (bw, bh) in SIZES {
            for have in [[true, false], [false, true], [true, true]] {
                for (k, &wp) in weights.iter().enumerate() {
                    let bufs = &pairs[k % pairs.len()];
                    // The last row of a 16 wide block does not fit.
                    let mut want = vec![9u8; STRIDE * bh - 5];
                    let mut got = want.clone();
                    for j in 0..bh {
                        let Some(row) = want.get_mut(j * STRIDE..j * STRIDE + bw) else {
                            continue;
                        };
                        for (i, s) in row.iter_mut().enumerate() {
                            let p = [0, 1].map(|l| have[l].then(|| i32::from(bufs[l][j * bw + i])));
                            *s = combine(p, wp) as u8;
                        }
                    }
                    let [a, b] = bufs;
                    let out = (&mut got[..], STRIDE);
                    let done = simd::mc::combine(out, [a, b], (bw, bh), have, wp);
                    let copy = wp.is_none() && have != [true, true];
                    assert_eq!(done, !scalar_tier && !copy, "{bw}x{bh} {have:?} {wp:?}");
                    if done {
                        assert_eq!(got, want, "{bw}x{bh} {have:?} {wp:?}");
                    }
                }
            }
        }
    }

    /// Copy, average and weighted rows against `combine` over the reference samples, with
    /// extreme weights and offsets, inside the picture and partly outside it.
    #[test]
    fn combined_rows_equal_the_per_sample_reference() {
        const W: [i32; 8] = [-128, -1, 0, 1, 32, 64, 127, 128];
        const O: [i32; 3] = [-128, 0, 127];
        let sources = [noise(3, false), noise(4, true)];
        let mvs = [[5, -7], [-13, 22]];
        let mut weights = vec![None];
        for log_wd in 0..8 {
            for w0 in W {
                for w1 in W {
                    for o0 in O {
                        for o1 in O {
                            weights.push(Some(wt(log_wd, [w0, w1], [o0, o1])));
                        }
                    }
                }
            }
        }
        for (x, y) in [(16, 16), (56, 60)] {
            let (w, h) = (16, 8);
            let mut samples = Vec::new();
            for c in 0..3 {
                let sub = if c == 0 { 1 } else { 2 };
                let (at, size) = ((x / sub, y / sub), (w / sub, h / sub));
                samples.push([0, 1].map(|l| expected(&sources[l], c, at, size, mvs[l])));
            }
            for used in [[true, false], [false, true], [true, true]] {
                let refs = [0, 1].map(|l| used[l].then_some((&sources[l], mvs[l])));
                for t in &weights {
                    let mut got = noise(5, false);
                    let mut want = noise(5, false);
                    predict_bi(&mut got, (x, y), (w, h), refs, t.as_ref(), FRAMES);
                    for (c, p) in samples.iter().enumerate() {
                        let sub = if c == 0 { 1 } else { 2 };
                        let (bw, stride) = (w / sub, want.stride[c]);
                        let wp = t.as_ref().map(|t| (t.log_wd[c], t.w[c], t.o[c]));
                        for j in 0..h / sub {
                            for i in 0..bw {
                                let (ox, oy) = (x / sub + i, y / sub + j);
                                if ox >= stride || oy >= 64 / sub {
                                    continue;
                                }
                                let k = j * bw + i;
                                let s = [0, 1].map(|l| used[l].then(|| i32::from(p[l][k])));
                                want.planes[c][oy * stride + ox] = combine(s, wp) as u8;
                            }
                        }
                    }
                    assert_eq!(got.planes, want.planes, "at {x},{y} {used:?} {t:?}");
                }
            }
        }
    }
}
