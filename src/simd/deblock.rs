//! Deblocking edge kernels (8.7.2.3, 8.7.2.4): one edge of 16 luma or 8 chroma lines in i16
//! lanes, 16 lines at a time with AVX2 and 8 with NEON. The line filters of `crate::deblock` are
//! the reference.

use super::{Tier, tier};
use crate::deblock::Filter;

/// What the kernels take of one edge.
struct Params {
    chroma: bool,
    /// bS 4.
    strong: bool,
    alpha: i16,
    beta: i16,
    /// For bS < 4, t'C0 of each line; -1 where the line is not filtered.
    tc0: [i16; 16],
}

impl Params {
    /// The samples of p3..q3 that the filters can change: p0 and q0 of chroma, p1..q1 of luma
    /// bS < 4 (8.7.2.3, 8.7.2.4). The others need no store.
    fn changed(&self) -> std::ops::Range<usize> {
        if self.chroma {
            3..5
        } else if self.strong {
            0..8
        } else {
            2..6
        }
    }
}

/// Writes the samples of [`Params::changed`] from `line`, p3..q3 across a vertical edge, to
/// `dst`. Their sizes are fixed, so each case is one store.
#[inline]
fn put(dst: &mut [u8; 8], line: [u8; 8], params: &Params) {
    let [_, _, p1, p0, q0, q1, _, _] = line;
    if params.chroma {
        let [_, _, _, o0, n0, _, _, _] = dst;
        (*o0, *n0) = (p0, q0);
    } else if !params.strong {
        let [_, _, o1, o0, n0, n1, _, _] = dst;
        (*o1, *o0, *n0, *n1) = (p1, p0, q0, q1);
    } else {
        *dst = line;
    }
}

/// Filters the edge whose first q0 sample is `(x, y)` with the kernel of this CPU. False when
/// there is none, when a chroma edge mixes bS 4 with lower ones, or when the samples of the edge
/// do not all lie in `plane`: the plane is then untouched.
pub(crate) fn filter_edge(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    edge: &Filter,
) -> bool {
    let strong = edge.bs == [4; 4];
    if edge.chroma && !strong && edge.bs.contains(&4) {
        return false;
    }
    let lines = if edge.chroma { 8 } else { 16 };
    // p3 of the first line, the rows from it to the last one and the bytes used of each.
    let (first, rows, width) = if edge.vertical {
        let first = x.checked_sub(4).map(|left| y * stride + left);
        (first, lines - 1, 8)
    } else {
        let first = y.checked_sub(4).map(|top| top * stride + x);
        (first, 7, lines)
    };
    let Some(first) = first else { return false };
    let Some(window) = plane.get_mut(first..first + rows * stride + width) else {
        return false;
    };
    if stride < width {
        return false;
    }
    // One value per segment: 4 lines of luma, 2 of chroma, which has no lines 8..16.
    let [a, b, c, d] = edge.tc0.map(|t| t.map_or(-1, |t| t as i16));
    let tc0 = if edge.chroma {
        [a, a, b, b, c, c, d, d, -1, -1, -1, -1, -1, -1, -1, -1]
    } else {
        [a, a, a, a, b, b, b, b, c, c, c, c, d, d, d, d]
    };
    let params = Params {
        chroma: edge.chroma,
        strong,
        alpha: edge.alpha as i16,
        beta: edge.beta as i16,
        tc0,
    };
    match tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: `tier` returns Avx2 only on a CPU that has AVX2.
            unsafe { avx2::edge(window, stride, edge.vertical, &params) };
            true
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: `tier` returns Neon only on a CPU that has NEON.
            unsafe { neon::edge(window, stride, edge.vertical, &params) };
            true
        }
        _ => false,
    }
}

/// The filters of one line per lane, written once for both vector types. The expanding module
/// gives the type `V` of i16 lanes and its operations; a comparison gives -1 in its true lanes.
/// `v` holds p3, p2, p1, p0, q0, q1, q2, q3.
macro_rules! filters {
    ($feature:tt) => {
        /// filterSamplesFlag without the bS condition (8.7.2.2).
        #[target_feature(enable = $feature)]
        fn active([p1, p0, q0, q1]: [V; 4], alpha: V, beta: V) -> V {
            let flat = and(lt(abd(p1, p0), beta), lt(abd(q1, q0), beta));
            and(lt(abd(p0, q0), alpha), flat)
        }

        /// p1' or q1' of luma bS < 4, from the samples of its side; changed where `on`.
        #[target_feature(enable = $feature)]
        fn second(x2: V, x1: V, mid: V, tc0: V, on: V) -> V {
            let d = sra::<1>(sub(add(x2, mid), shl::<1>(x1)));
            add(x1, and(min(max(d, sub(splat(0), tc0)), tc0), on))
        }

        /// bS < 4 (8.7.2.3); `tc0` is -1 in a lane that is not filtered.
        #[target_feature(enable = $feature)]
        fn normal(v: [V; 8], alpha: V, beta: V, tc0: V, chroma: bool) -> [V; 8] {
            let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
            let zero = splat(0);
            let on = and(active([p1, p0, q0, q1], alpha, beta), lt(splat(-1), tc0));
            let (ap, aq) = if chroma {
                (zero, zero)
            } else {
                (lt(abd(p2, p0), beta), lt(abd(q2, q0), beta))
            };
            let tc = if chroma {
                add(tc0, splat(1))
            } else {
                sub(sub(tc0, ap), aq)
            };
            let delta = add(shl::<2>(sub(q0, p0)), sub(p1, q1));
            let delta = sra::<3>(add(delta, splat(4)));
            let delta = and(min(max(delta, sub(zero, tc)), tc), on);
            let mid = sra::<1>(add(add(p0, q0), splat(1)));
            let n1 = second(p2, p1, mid, tc0, and(on, ap));
            let m1 = second(q2, q1, mid, tc0, and(on, aq));
            [p3, p2, n1, add(p0, delta), sub(q0, delta), m1, q2, q3]
        }

        /// p0', p1' and p2' of bS 4 (8.7.2.4), and with p and q swapped those of q. `on` is
        /// where the line is filtered, `long` where this side takes the longer filter.
        #[target_feature(enable = $feature)]
        fn strong_side([p3, p2, p1, p0]: [V; 4], [q0, q1]: [V; 2], on: V, long: V) -> [V; 3] {
            let (two, four) = (splat(2), splat(4));
            let sum = add(add(p1, p0), q0);
            let short = add(add(shl::<1>(p1), p0), add(q1, two));
            let n0 = add(add(p2, shl::<1>(sum)), add(q1, four));
            let n1 = add(add(p2, sum), two);
            let n2 = add(add(shl::<1>(add(p3, p2)), p2), add(sum, four));
            let n0 = select(long, sra::<3>(n0), sra::<2>(short));
            [
                select(on, n0, p0),
                select(long, sra::<2>(n1), p1),
                select(long, sra::<3>(n2), p2),
            ]
        }

        /// bS 4 (8.7.2.4).
        #[target_feature(enable = $feature)]
        fn strong(v: [V; 8], alpha: V, beta: V, chroma: bool) -> [V; 8] {
            let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
            let on = active([p1, p0, q0, q1], alpha, beta);
            let near = if chroma {
                splat(0)
            } else {
                and(on, lt(abd(p0, q0), add(sra::<2>(alpha), splat(2))))
            };
            let long_p = and(near, lt(abd(p2, p0), beta));
            let long_q = and(near, lt(abd(q2, q0), beta));
            let [n0, n1, n2] = strong_side([p3, p2, p1, p0], [q0, q1], on, long_p);
            let [m0, m1, m2] = strong_side([q3, q2, q1, q0], [p0, p1], on, long_q);
            [p3, n2, n1, n0, m0, m1, m2, q3]
        }

        #[target_feature(enable = $feature)]
        fn filter(v: [V; 8], params: &Params, tc0: V) -> [V; 8] {
            let (alpha, beta) = (splat(params.alpha), splat(params.beta));
            if params.strong {
                strong(v, alpha, beta, params.chroma)
            } else {
                normal(v, alpha, beta, tc0, params.chroma)
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Params, put};
    use std::arch::x86_64::*;

    type V = __m256i;

    #[target_feature(enable = "avx2")]
    #[inline]
    fn splat(x: i16) -> V {
        _mm256_set1_epi16(x)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn add(a: V, b: V) -> V {
        _mm256_add_epi16(a, b)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn sub(a: V, b: V) -> V {
        _mm256_sub_epi16(a, b)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn shl<const N: i32>(a: V) -> V {
        _mm256_slli_epi16::<N>(a)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn sra<const N: i32>(a: V) -> V {
        _mm256_srai_epi16::<N>(a)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn abd(a: V, b: V) -> V {
        _mm256_abs_epi16(_mm256_sub_epi16(a, b))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn lt(a: V, b: V) -> V {
        _mm256_cmpgt_epi16(b, a)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn and(a: V, b: V) -> V {
        _mm256_and_si256(a, b)
    }

    /// `a` in the lanes of `mask`, else `b`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn select(mask: V, a: V, b: V) -> V {
        _mm256_blendv_epi8(b, a, mask)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn min(a: V, b: V) -> V {
        _mm256_min_epi16(a, b)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn max(a: V, b: V) -> V {
        _mm256_max_epi16(a, b)
    }

    filters!("avx2");

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load8(src: &[u8; 8]) -> __m128i {
        // SAFETY: `src` is 8 readable bytes, all that is read; no alignment is needed.
        unsafe { _mm_loadl_epi64(src.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load16(src: &[u8; 16]) -> __m128i {
        // SAFETY: `src` is 16 readable bytes; no alignment is needed.
        unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load_tc0(src: &[i16; 16]) -> V {
        // SAFETY: `src` is 32 readable bytes; no alignment is needed.
        unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
    }

    /// Stores the low 8 bytes of `v`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn store8(dst: &mut [u8; 8], v: __m128i) {
        // SAFETY: `dst` is 8 writable bytes, all that is written; no alignment is needed.
        unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast(), v) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store16(dst: &mut [u8; 16], v: __m128i) {
        // SAFETY: `dst` is 16 writable bytes; no alignment is needed.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), v) }
    }

    /// Transposes 16 lines of 8 samples (the low half of each) into 8 columns of 16.
    #[target_feature(enable = "avx2")]
    fn columns(lines: [__m128i; 16]) -> [__m128i; 8] {
        let mut a = [_mm_setzero_si128(); 8];
        for (a, [x, y]) in a.iter_mut().zip(lines.as_chunks::<2>().0) {
            *a = _mm_unpacklo_epi8(*x, *y);
        }
        let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
        let (b0, b1) = (_mm_unpacklo_epi16(a0, a1), _mm_unpackhi_epi16(a0, a1));
        let (b2, b3) = (_mm_unpacklo_epi16(a2, a3), _mm_unpackhi_epi16(a2, a3));
        let (b4, b5) = (_mm_unpacklo_epi16(a4, a5), _mm_unpackhi_epi16(a4, a5));
        let (b6, b7) = (_mm_unpacklo_epi16(a6, a7), _mm_unpackhi_epi16(a6, a7));
        let (c0, c1) = (_mm_unpacklo_epi32(b0, b2), _mm_unpackhi_epi32(b0, b2));
        let (c2, c3) = (_mm_unpacklo_epi32(b4, b6), _mm_unpackhi_epi32(b4, b6));
        let (c4, c5) = (_mm_unpacklo_epi32(b1, b3), _mm_unpackhi_epi32(b1, b3));
        let (c6, c7) = (_mm_unpacklo_epi32(b5, b7), _mm_unpackhi_epi32(b5, b7));
        [
            _mm_unpacklo_epi64(c0, c2),
            _mm_unpackhi_epi64(c0, c2),
            _mm_unpacklo_epi64(c1, c3),
            _mm_unpackhi_epi64(c1, c3),
            _mm_unpacklo_epi64(c4, c6),
            _mm_unpackhi_epi64(c4, c6),
            _mm_unpacklo_epi64(c5, c7),
            _mm_unpackhi_epi64(c5, c7),
        ]
    }

    /// The reverse of [`columns`]: line `2 * i` is the low half of vector `i`, line `2 * i + 1`
    /// the high half.
    #[target_feature(enable = "avx2")]
    fn line_pairs(cols: [__m128i; 8]) -> [__m128i; 8] {
        let [c0, c1, c2, c3, c4, c5, c6, c7] = cols;
        let (a0, a1) = (_mm_unpacklo_epi8(c0, c1), _mm_unpackhi_epi8(c0, c1));
        let (a2, a3) = (_mm_unpacklo_epi8(c2, c3), _mm_unpackhi_epi8(c2, c3));
        let (a4, a5) = (_mm_unpacklo_epi8(c4, c5), _mm_unpackhi_epi8(c4, c5));
        let (a6, a7) = (_mm_unpacklo_epi8(c6, c7), _mm_unpackhi_epi8(c6, c7));
        let (b0, b1) = (_mm_unpacklo_epi16(a0, a2), _mm_unpackhi_epi16(a0, a2));
        let (b2, b3) = (_mm_unpacklo_epi16(a4, a6), _mm_unpackhi_epi16(a4, a6));
        let (b4, b5) = (_mm_unpacklo_epi16(a1, a3), _mm_unpackhi_epi16(a1, a3));
        let (b6, b7) = (_mm_unpacklo_epi16(a5, a7), _mm_unpackhi_epi16(a5, a7));
        let (d0, d1) = (_mm_unpacklo_epi32(b0, b2), _mm_unpackhi_epi32(b0, b2));
        let (d2, d3) = (_mm_unpacklo_epi32(b1, b3), _mm_unpackhi_epi32(b1, b3));
        let (d4, d5) = (_mm_unpacklo_epi32(b4, b6), _mm_unpackhi_epi32(b4, b6));
        let (d6, d7) = (_mm_unpacklo_epi32(b5, b7), _mm_unpackhi_epi32(b5, b7));
        [d0, d1, d2, d3, d4, d5, d6, d7]
    }

    /// `window` starts at p3 of the first line and ends with the last sample of the edge.
    #[target_feature(enable = "avx2")]
    pub(super) fn edge(window: &mut [u8], stride: usize, vertical: bool, params: &Params) {
        // p3..q3 of 16 lines; a chroma edge uses the lower 8 lanes and leaves the rest 0.
        let cols = if vertical {
            let mut lines = [_mm_setzero_si128(); 16];
            for (i, line) in lines.iter_mut().enumerate() {
                if let Some(src) = window.get(i * stride..).and_then(<[u8]>::first_chunk) {
                    *line = load8(src);
                }
            }
            columns(lines)
        } else {
            let mut rows = [_mm_setzero_si128(); 8];
            for (i, row) in rows.iter_mut().enumerate() {
                let src = window.get(i * stride..);
                if params.chroma {
                    if let Some(src) = src.and_then(<[u8]>::first_chunk) {
                        *row = load8(src);
                    }
                } else if let Some(src) = src.and_then(<[u8]>::first_chunk) {
                    *row = load16(src);
                }
            }
            rows
        };
        let mut v = [splat(0); 8];
        for (v, col) in v.iter_mut().zip(cols) {
            *v = _mm256_cvtepu8_epi16(col);
        }
        let v = filter(v, params, load_tc0(&params.tc0));
        let mut cols = [_mm_setzero_si128(); 8];
        for (col, v) in cols.iter_mut().zip(v) {
            let high = _mm256_extracti128_si256::<1>(v);
            *col = _mm_packus_epi16(_mm256_castsi256_si128(v), high);
        }
        if vertical {
            let pairs = line_pairs(cols);
            for i in 0..16 {
                let tail = window.get_mut(i * stride..);
                let dst = tail.and_then(<[u8]>::first_chunk_mut);
                if let (Some(dst), Some(&two)) = (dst, pairs.get(i / 2)) {
                    let high = _mm_unpackhi_epi64(two, two);
                    let mut line = [0; 8];
                    store8(&mut line, if i % 2 == 0 { two } else { high });
                    put(dst, line, params);
                }
            }
        } else {
            for i in params.changed() {
                let Some(&row) = cols.get(i) else { continue };
                let tail = window.get_mut(i * stride..);
                if params.chroma {
                    if let Some(dst) = tail.and_then(<[u8]>::first_chunk_mut) {
                        store8(dst, row);
                    }
                } else if let Some(dst) = tail.and_then(<[u8]>::first_chunk_mut) {
                    store16(dst, row);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Params, put};
    use std::arch::aarch64::*;

    type V = int16x8_t;

    #[target_feature(enable = "neon")]
    #[inline]
    fn splat(x: i16) -> V {
        vdupq_n_s16(x)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn add(a: V, b: V) -> V {
        vaddq_s16(a, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn sub(a: V, b: V) -> V {
        vsubq_s16(a, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn shl<const N: i32>(a: V) -> V {
        vshlq_n_s16::<N>(a)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn sra<const N: i32>(a: V) -> V {
        vshrq_n_s16::<N>(a)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn abd(a: V, b: V) -> V {
        vabdq_s16(a, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn lt(a: V, b: V) -> V {
        vreinterpretq_s16_u16(vcltq_s16(a, b))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn and(a: V, b: V) -> V {
        vandq_s16(a, b)
    }

    /// `a` in the lanes of `mask`, else `b`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn select(mask: V, a: V, b: V) -> V {
        vbslq_s16(vreinterpretq_u16_s16(mask), a, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn min(a: V, b: V) -> V {
        vminq_s16(a, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn max(a: V, b: V) -> V {
        vmaxq_s16(a, b)
    }

    filters!("neon");

    #[target_feature(enable = "neon")]
    #[inline]
    fn load8(src: &[u8; 8]) -> uint8x8_t {
        // SAFETY: `src` is 8 readable bytes; no alignment is needed.
        unsafe { vld1_u8(src.as_ptr()) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn load_tc0(src: &[i16; 8]) -> V {
        // SAFETY: `src` is 8 readable i16.
        unsafe { vld1q_s16(src.as_ptr()) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn store8(dst: &mut [u8; 8], v: uint8x8_t) {
        // SAFETY: `dst` is 8 writable bytes; no alignment is needed.
        unsafe { vst1_u8(dst.as_mut_ptr(), v) }
    }

    /// Transposes 8 vectors of 8 bytes; its own reverse.
    #[target_feature(enable = "neon")]
    fn transpose(rows: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
        let (a, b) = (vtrn_u8(r0, r1), vtrn_u8(r2, r3));
        let (c, d) = (vtrn_u8(r4, r5), vtrn_u8(r6, r7));
        let pair = |x, y| vtrn_u16(vreinterpret_u16_u8(x), vreinterpret_u16_u8(y));
        let (e, f) = (pair(a.0, b.0), pair(a.1, b.1));
        let (g, h) = (pair(c.0, d.0), pair(c.1, d.1));
        let quad = |x, y| vtrn_u32(vreinterpret_u32_u16(x), vreinterpret_u32_u16(y));
        let (s, t) = (quad(e.0, g.0), quad(f.0, h.0));
        let (u, w) = (quad(e.1, g.1), quad(f.1, h.1));
        let out = [s.0, t.0, u.0, w.0, s.1, t.1, u.1, w.1];
        let mut cols = rows;
        for (col, v) in cols.iter_mut().zip(out) {
            *col = vreinterpret_u8_u32(v);
        }
        cols
    }

    /// `window` starts at p3 of the first line and ends with the last sample of the edge.
    #[target_feature(enable = "neon")]
    pub(super) fn edge(window: &mut [u8], stride: usize, vertical: bool, params: &Params) {
        // Eight lines at a time. Lines 8..16 of a luma edge start 8 rows further down a
        // vertical edge and 8 samples further along a horizontal one.
        let next = if vertical { 8 * stride } else { 8 };
        let halves = if params.chroma { 1 } else { 2 };
        let tc0 = params.tc0.as_chunks::<8>().0;
        for (half, tc0) in tc0.iter().take(halves).enumerate() {
            let Some(part) = window.get_mut(half * next..) else {
                return;
            };
            // The lines of a vertical edge, else the rows p3..q3.
            let mut rows = [vdup_n_u8(0); 8];
            for (i, row) in rows.iter_mut().enumerate() {
                if let Some(src) = part.get(i * stride..).and_then(<[u8]>::first_chunk) {
                    *row = load8(src);
                }
            }
            if vertical {
                rows = transpose(rows);
            }
            let mut v = [splat(0); 8];
            for (v, row) in v.iter_mut().zip(rows) {
                *v = vreinterpretq_s16_u16(vmovl_u8(row));
            }
            let v = filter(v, params, load_tc0(tc0));
            for (row, v) in rows.iter_mut().zip(v) {
                *row = vqmovun_s16(v);
            }
            if vertical {
                for (i, row) in transpose(rows).into_iter().enumerate() {
                    let tail = part.get_mut(i * stride..);
                    if let Some(dst) = tail.and_then(<[u8]>::first_chunk_mut) {
                        let mut line = [0; 8];
                        store8(&mut line, row);
                        put(dst, line, params);
                    }
                }
            } else {
                for i in params.changed() {
                    let tail = part.get_mut(i * stride..);
                    let dst = tail.and_then(<[u8]>::first_chunk_mut);
                    if let (Some(dst), Some(&row)) = (dst, rows.get(i)) {
                        store8(dst, row);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deblock::filter_scalar;

    /// The tier of this process against the scalar filters, with samples at the limits and
    /// around the thresholds, on edges that fill their plane and edges that do not fit in it.
    #[test]
    fn tier_equals_scalar() {
        const BS: [[u8; 4]; 8] = [
            [1, 2, 3, 0],
            [0, 0, 0, 1],
            [2, 0, 1, 0],
            [1; 4],
            [3; 4],
            [4; 4],
            [4, 0, 2, 4],
            [0, 4, 4, 1],
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut below = move |n: i32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as i32
        };
        let mut changed = 0;
        for case in 0..4000 {
            for direction in 0..4 {
                let (vertical, chroma) = (direction & 1 == 0, direction & 2 != 0);
                let lines = if chroma { 8 } else { 16 };
                // (stride, rows, x, y) and whether the whole edge lies in the plane.
                let ((stride, height, x, y), fits) = match (case % 6, vertical) {
                    (0, true) => ((8, lines, 4, 0), true),
                    (0, false) => ((lines, 8, 0, 4), true),
                    (1, true) => ((8, lines - 1, 4, 0), false),
                    (1, false) => ((lines, 7, 0, 4), false),
                    (2, true) => ((8, lines, 3, 0), false),
                    (2, false) => ((lines, 8, 0, 3), false),
                    _ => ((27, 27, 9, 5), true),
                };
                for bs in BS {
                    let alpha = [4, 5, 40, 80, 255][below(5) as usize];
                    let beta = [2, 3, 9, 18][below(4) as usize];
                    let tc0 = bs.map(|b| {
                        let tc0 = [0, 1, 13, 25][below(4) as usize];
                        (1..4).contains(&b).then_some(tc0)
                    });
                    let base = [0, 128, 255, below(256)][below(4) as usize];
                    // The step across the edge on each line, on both sides of alpha and of
                    // (alpha >> 2) + 2.
                    let steps: [i32; 32] = std::array::from_fn(|_| {
                        let most = [alpha >> 2, alpha][below(2) as usize] + 3;
                        below(2 * most + 1) - most
                    });
                    let kind = below(4);
                    let mut plane = vec![0u8; stride * height];
                    for (i, s) in plane.iter_mut().enumerate() {
                        let (col, row) = (i % stride, i / stride);
                        let (across, along, q0) = if vertical {
                            (col, row, x)
                        } else {
                            (row, col, y)
                        };
                        let step = if across >= q0 { steps[along] } else { 0 };
                        let v = match kind {
                            0 => below(256),
                            1 => [0, 1, 254, 255][below(4) as usize],
                            2 => base + step + below(beta + 2) - beta / 2,
                            _ => base + step,
                        };
                        *s = v.clamp(0, 255) as u8;
                    }
                    let edge = Filter {
                        vertical,
                        chroma,
                        bs,
                        alpha,
                        beta,
                        tc0,
                    };
                    let mut want = plane.clone();
                    filter_scalar(&mut want, stride, x, y, &edge);
                    let mut got = plane.clone();
                    let handled = filter_edge(&mut got, stride, x, y, &edge);
                    let mixed = chroma && bs != [4; 4] && bs.contains(&4);
                    assert_eq!(handled, tier() != Tier::Scalar && fits && !mixed);
                    if !handled {
                        assert_eq!(got, plane);
                        filter_scalar(&mut got, stride, x, y, &edge);
                    }
                    assert_eq!(got, want, "case {case} {vertical} {chroma} {bs:?}");
                    changed += usize::from(want != plane);
                }
            }
        }
        assert!(changed > 5000, "{changed}");
    }
}
