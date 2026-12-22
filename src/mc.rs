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
use crate::weight::Weights;

/// The 6-tap filter of 8.4.2.2.1, applied to the samples at offsets -2..=3.
const TAPS: [i32; 6] = [1, -5, 20, 20, -5, 1];

/// One plane of the reference picture; reads outside it are clamped (8-239, 8-240, 8-262 to
/// 8-269). `w` and `h` are at least 1.
struct Ref<'a> {
    data: &'a [u8],
    stride: usize,
    w: i32,
    h: i32,
}

impl Ref<'_> {
    /// The sample at `(x, y)` clamped into the plane.
    fn at(&self, x: i32, y: i32) -> i32 {
        let (x, y) = (x.clamp(0, self.w - 1), y.clamp(0, self.h - 1));
        let i = y as usize * self.stride + x as usize;
        self.data.get(i).map_or(0, |&s| i32::from(s))
    }

    /// b1 (8-241) of the half sample right of `(x, y)`; also aa, bb, gg, s1, hh by row.
    fn tap_h(&self, x: i32, y: i32) -> i32 {
        TAPS.iter()
            .zip(-2..)
            .map(|(c, k)| c * self.at(x + k, y))
            .sum()
    }

    /// h1 (8-242) of the half sample below `(x, y)`; also cc, dd, ee, m1, ff by column.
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

/// Clip1Y.
fn clip1(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// b, h, s, m from their intermediate value (8-243, 8-244, 8-248, 8-249).
fn half(v1: i32) -> i32 {
    clip1((v1 + 16) >> 5)
}

/// The luma prediction sample for integer position `(x, y)` and fraction `(fx, fy)` in
/// quarter samples (Table 8-12, 8-250 to 8-261). G is `(x, y)`, H `(x + 1, y)`, M `(x, y + 1)`;
/// b is right of G, h below G, m below H, s right of M.
fn luma(r: &Ref<'_>, x: i32, y: i32, fx: i32, fy: i32) -> i32 {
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
fn chroma(r: &Ref<'_>, x: i32, y: i32, fx: i32, fy: i32) -> i32 {
    let (a, b) = (r.at(x, y), r.at(x + 1, y));
    let (c, d) = (r.at(x, y + 1), r.at(x + 1, y + 1));
    ((8 - fx) * (8 - fy) * a + fx * (8 - fy) * b + (8 - fx) * fy * c + fx * fy * d + 32) >> 6
}

/// Predicts one partition: luma samples `(x..x + w, y..y + h)` of `dst` (picture
/// coordinates, `w` and `h` in 4, 8, 16) from `src` displaced by `mv` (quarter luma samples),
/// and chroma samples `(x / 2.., y / 2..)` of size `w / 2` x `h / 2` of both chroma planes
/// from the same planes of `src` with the chroma vector `mv` in eighth chroma samples
/// (8.4.1.4, frames).
///
/// Reference reads: luma xInt = Clip3(0, 16 * src.width_mbs - 1, ..), yInt with
/// 16 * src.height_mbs; chroma with 8 * width_mbs, 8 * height_mbs. No read is ever outside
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
    predict_bi(dst, (x, y), (w, h), [Some((src, mv)), None], None);
}

/// Interpolates component `c` of the partition at `(px, py)` of size `(bw, bh)` (component
/// samples) from `src` displaced by `mv` into `buf`, row stride `bw`. False when `src` has no
/// samples of that component.
fn interpolate(
    buf: &mut [u8; 256],
    src: &Frame,
    c: usize,
    (px, py): (usize, usize),
    (bw, bh): (usize, usize),
    mv: [i16; 2],
) -> bool {
    if src.width_mbs == 0 || src.height_mbs == 0 {
        return false;
    }
    let (Some(data), Some(&stride)) = (src.planes.get(c), src.stride.get(c)) else {
        return false;
    };
    let sub = if c == 0 { 1 } else { 2 };
    let r = Ref {
        data,
        stride,
        w: (16 * src.width_mbs / sub) as i32,
        h: (16 * src.height_mbs / sub) as i32,
    };
    let [mvx, mvy] = mv.map(i32::from);
    for j in 0..bh {
        for i in 0..bw {
            let (ix, iy) = ((px + i) as i32, (py + j) as i32);
            let v = if c == 0 {
                luma(&r, ix + (mvx >> 2), iy + (mvy >> 2), mvx & 3, mvy & 3)
            } else {
                chroma(&r, ix + (mvx >> 3), iy + (mvy >> 3), mvx & 7, mvy & 7)
            };
            if let Some(s) = buf.get_mut(j * bw + i) {
                *s = v as u8;
            }
        }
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
///
/// Never panics: both `refs` None writes nothing; writes outside `dst` are skipped.
pub(crate) fn predict_bi(
    dst: &mut Frame,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    refs: [Option<(&Frame, [i16; 2])>; 2],
    wt: Option<&Weights>,
) {
    if refs.iter().all(Option::is_none) {
        return;
    }
    let dst_width_mbs = dst.width_mbs;
    for (c, (out, out_stride)) in dst.planes.iter_mut().zip(dst.stride).enumerate() {
        let sub = if c == 0 { 1 } else { 2 };
        let (bw, bh) = (w / sub, h / sub);
        let (px, py) = (x / sub, y / sub);
        let mut bufs = [[0u8; 256]; 2];
        let mut have = [false; 2];
        for ((buf, have), r) in bufs.iter_mut().zip(&mut have).zip(refs) {
            if let Some((src, mv)) = r {
                *have = interpolate(buf, src, c, (px, py), (bw, bh), mv);
            }
        }
        let wp = wt.map(|t| {
            let lw = t.log_wd.get(c).copied().unwrap_or(0);
            let w = t.w.get(c).copied().unwrap_or([0; 2]);
            (lw, w, t.o.get(c).copied().unwrap_or([0; 2]))
        });
        let [b0, b1] = bufs;
        let [h0, h1] = have;
        let sample = |b: &[u8; 256], used: bool, i: usize| {
            b.get(i).filter(|_| used).map(|&v| i32::from(v))
        };
        let out_w = 16 * dst_width_mbs / sub;
        for oy in py..py + bh {
            for ox in px..(px + bw).min(out_w) {
                let i = (oy - py) * bw + (ox - px);
                let v = combine([sample(&b0, h0, i), sample(&b1, h1, i)], wp);
                if let Some(s) = out.get_mut(oy * out_stride + ox) {
                    *s = v as u8;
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
        predict_bi(&mut dst, (8, 8), (8, 8), refs, w);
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
        predict_bi(&mut d1, (16, 0), (16, 16), refs, None);
        assert_eq!(d0.planes, d1.planes);
    }

    #[test]
    fn only_the_partition_is_written_and_no_reference_writes_nothing() {
        let a = flat(40);
        let mut dst = flat(9);
        predict_bi(&mut dst, (8, 8), (8, 8), [Some((&a, [0, 0])), None], None);
        assert_eq!([px(&dst, 0, 8, 8), px(&dst, 0, 15, 15)], [40, 40]);
        assert_eq!(
            [px(&dst, 0, 7, 8), px(&dst, 0, 8, 16), px(&dst, 1, 4, 3)],
            [9; 3]
        );
        assert_eq!(px(&dst, 1, 4, 4), 40);
        let before = dst.planes.clone();
        let w = wt(5, [32, 32], [0; 2]);
        predict_bi(&mut dst, (0, 0), (16, 16), [None, None], Some(&w));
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
}
