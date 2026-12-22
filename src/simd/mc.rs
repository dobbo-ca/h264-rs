//! Motion compensation kernels (docs/performance.md, section 4): luma quarter samples
//! (8.4.2.2.1), chroma eighth samples (8.4.2.2.2), the plain average (8-273) and weighted
//! prediction (8.4.2.3). The scalar code in mc.rs is the reference.
//!
//! Each entry point returns false, having written nothing, when this CPU's tier has no kernel
//! for the case; the caller then runs the scalar code.

use super::Tier;
use crate::mc::Win;

/// The luma prediction of a `bw` x `bh` block (`bw` 16, 8 or 4, `bh` at most 16) at fraction
/// `frac` in quarter samples, into `buf` with row stride `bw`. `win` starts 2 rows and columns
/// before the block. Whole samples are row copies and stay scalar.
pub(crate) fn luma(
    buf: &mut [u8; 256],
    win: Win<'_>,
    size: (usize, usize),
    frac: (i32, i32),
) -> bool {
    if frac == (0, 0) {
        return false;
    }
    match super::tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: the tier is Avx2 only on a CPU with AVX2.
            unsafe { x86::luma(buf, win, size, frac) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: the tier is Neon only on a CPU with NEON.
            unsafe { arm::luma(buf, win, size, frac) }
        }
        _ => false,
    }
}

/// The chroma prediction of a `bw` x `bh` block (`bw` 8, 4 or 2, `bh` at most 16) at fraction
/// `frac` in eighth samples, into `buf` with row stride `bw`; `win` starts at the block.
pub(crate) fn chroma(
    buf: &mut [u8; 256],
    win: Win<'_>,
    size: (usize, usize),
    frac: (i32, i32),
) -> bool {
    if frac == (0, 0) {
        return false;
    }
    match super::tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: the tier is Avx2 only on a CPU with AVX2.
            unsafe { x86::chroma(buf, win, size, frac) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: the tier is Neon only on a CPU with NEON.
            unsafe { arm::chroma(buf, win, size, frac) }
        }
        _ => false,
    }
}

/// Weighted prediction as one formula over the samples of both lists:
/// Clip1(((a * w[0] + b * w[1] + round) >> shift) + offset).
struct Weighting {
    w: [i16; 2],
    round: i32,
    shift: i32,
    offset: i32,
}

impl Weighting {
    /// 8-274 to 8-276 for the lists in `have`, the unused one with weight 0. None when a weight
    /// or offset is beyond the range of the syntax and of implicit mode.
    fn new(have: [bool; 2], (log_wd, w, o): (u32, [i32; 2], [i32; 2])) -> Option<Self> {
        if w.iter().chain(&o).any(|v| !(-128..=128).contains(v)) {
            return None;
        }
        let log_wd = log_wd.min(15) as i32;
        let [w0, w1] = w.map(|v| v as i16);
        let [o0, o1] = o;
        let one = |w, offset| Self {
            w,
            round: (1 << log_wd) >> 1,
            shift: log_wd,
            offset,
        };
        match have {
            [true, true] => Some(Self {
                w: [w0, w1],
                round: 1 << log_wd,
                shift: log_wd + 1,
                offset: (o0 + o1 + 1) >> 1,
            }),
            [true, false] => Some(one([w0, 0], o0)),
            [false, true] => Some(one([0, w1], o1)),
            [false, false] => None,
        }
    }
}

/// Combines the `bw` x `bh` predictions `a` and `b` (row stride `bw`, `bw` 16, 8, 4 or 2) of
/// the lists in `have` into `out`, rows `stride` apart: the plain average, or weighted
/// prediction with the `(logWD, [w0, w1], [o0, o1])` of `wt`. A row that does not fit in `out`
/// is skipped. One list without weights is a copy and stays scalar.
pub(crate) fn combine(
    (out, stride): (&mut [u8], usize),
    bufs: [&[u8; 256]; 2],
    size: (usize, usize),
    have: [bool; 2],
    wt: Option<(u32, [i32; 2], [i32; 2])>,
) -> bool {
    let weighting = match wt {
        // Weights 32/32 with logWD 5 and offsets 0 (8-276) are the plain average.
        None | Some((5, [32, 32], [0, 0])) if have == [true, true] => None,
        Some(wt) => match Weighting::new(have, wt) {
            Some(w) => Some(w),
            None => return false,
        },
        None => return false,
    };
    match super::tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: the tier is Avx2 only on a CPU with AVX2.
            unsafe { x86::combine((out, stride), bufs, size, weighting.as_ref()) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: the tier is Neon only on a CPU with NEON.
            unsafe { arm::combine((out, stride), bufs, size, weighting.as_ref()) }
        }
        _ => false,
    }
}

/// The first `M` samples of `a`, zeros after its last.
#[inline]
fn resize<const N: usize, const M: usize>(a: &[u8; N]) -> [u8; M] {
    let mut out = [0; M];
    for (o, &v) in out.iter_mut().zip(a) {
        *o = v;
    }
    out
}

/// The luma kernel over the i16 vector `V` of the invoking module, which provides `splat`,
/// `add`, `sub`, `mul` (low half), `avg` (rounded up), `shr`, `clip`, `load` (samples widened),
/// `store` (saturated to samples) and `centre`.
macro_rules! luma_kernel {
    ($feature:tt) => {
        /// The 6-tap filter of 8.4.2.2.1 (8-241, 8-242); -2550..=10710, every step in i16.
        #[inline]
        #[target_feature(enable = $feature)]
        fn tap([a, b, c, d, e, f]: [V; 6]) -> V {
            let near = mul(add(c, d), splat(20));
            let far = mul(add(b, e), splat(5));
            add(sub(add(a, f), far), near)
        }

        /// b, h, s, m from their intermediate values (8-243, 8-244, 8-248, 8-249).
        #[inline]
        #[target_feature(enable = $feature)]
        fn half(v1: V) -> V {
            clip(shr::<5>(add(v1, splat(16))))
        }

        /// b1 of the `N` samples of window row `y` from block column `x`.
        #[inline]
        #[target_feature(enable = $feature)]
        fn across<const N: usize>(win: Win<'_>, x: usize, y: usize) -> V {
            let mut v = [splat(0); 6];
            for (k, v) in v.iter_mut().enumerate() {
                *v = load(&win.row::<N>(x + k, y));
            }
            tap(v)
        }

        /// `mc::luma` in columns of `N`, `frac` not (0, 0).
        #[target_feature(enable = $feature)]
        #[allow(clippy::indexing_slicing)] // j < bh <= 16, so j + 5 <= 20
        pub(super) fn luma_block<const W: usize, const N: usize>(
            buf: &mut [u8; 256],
            win: Win<'_>,
            bh: usize,
            (fx, fy): (i32, i32),
        ) {
            let bh = bh.min(16);
            // Quarter positions 3 average with the sample or half sample to the right or below.
            let (right, below) = (usize::from(fx == 3), usize::from(fy == 3));
            let need_vertical = fx != 2 && fy != 0;
            let need_centre = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
            for x in (0..W).step_by(N) {
                // The column h (or m) is filtered from.
                let mut col = [splat(0); 21];
                if need_vertical {
                    for (y, v) in col.iter_mut().take(bh + 5).enumerate() {
                        *v = load(&win.row::<N>(x + 2 + right, y));
                    }
                }
                // b1 of every window row, for j.
                let mut mid = [splat(0); 21];
                if need_centre {
                    for (y, v) in mid.iter_mut().take(bh + 5).enumerate() {
                        *v = across::<N>(win, x, y);
                    }
                }
                for j in 0..bh {
                    let full = |dx: usize, dy: usize| load(&win.row::<N>(x + 2 + dx, j + 2 + dy));
                    let vertical = || {
                        let c = &col[j..j + 6];
                        half(tap([c[0], c[1], c[2], c[3], c[4], c[5]]))
                    };
                    // j (8-246, 8-247).
                    let centred = || {
                        let m = &mid[j..j + 6];
                        let (outer, inner) = (add(m[0], m[5]), add(m[1], m[4]));
                        clip(centre(outer, inner, add(m[2], m[3])))
                    };
                    let v = match (fx, fy) {
                        (2, 0) => half(across::<N>(win, x, j + 2)),
                        (_, 0) => avg(half(across::<N>(win, x, j + 2)), full(right, 0)),
                        (0, 2) => vertical(),
                        (0, _) => avg(vertical(), full(0, below)),
                        (2, 2) => centred(),
                        (2, _) => avg(centred(), half(mid[j + 2 + below])),
                        (_, 2) => avg(centred(), vertical()),
                        _ => avg(half(across::<N>(win, x, j + 2 + below)), vertical()),
                    };
                    let out = buf.get_mut(j * W + x..);
                    if let Some(out) = out.and_then(<[u8]>::first_chunk_mut::<N>) {
                        *out = store(v);
                    }
                }
            }
        }
    };
}

/// Chroma and the combine kernels, on top of what `luma_kernel` needs: `average16` and
/// `weigh8`.
macro_rules! narrow_kernels {
    ($feature:tt) => {
        /// `mc::chroma` of a block `N` wide.
        #[target_feature(enable = $feature)]
        fn chroma_block<const N: usize>(
            buf: &mut [u8; 256],
            win: Win<'_>,
            bh: usize,
            (fx, fy): (i32, i32),
        ) {
            let weights = [(8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy];
            let [wa, wb, wc, wd] = weights.map(|v| v as i16);
            let (wa, wb, wc, wd) = (splat(wa), splat(wb), splat(wc), splat(wd));
            let mut a = load(&win.row::<N>(0, 0));
            let mut b = load(&win.row::<N>(1, 0));
            let (out, _) = buf.as_chunks_mut::<N>();
            for (j, o) in out.iter_mut().take(bh).enumerate() {
                let c = load(&win.row::<N>(0, j + 1));
                let d = load(&win.row::<N>(1, j + 1));
                let top = add(mul(a, wa), mul(b, wb));
                let bottom = add(mul(c, wc), mul(d, wd));
                // At most 16352.
                *o = store(shr::<6>(add(add(top, bottom), splat(32))));
                (a, b) = (c, d);
            }
        }

        #[target_feature(enable = $feature)]
        pub(in crate::simd) fn chroma(
            buf: &mut [u8; 256],
            win: Win<'_>,
            (bw, bh): (usize, usize),
            frac: (i32, i32),
        ) -> bool {
            match bw {
                8 => chroma_block::<8>(buf, win, bh, frac),
                4 => chroma_block::<4>(buf, win, bh, frac),
                2 => chroma_block::<2>(buf, win, bh, frac),
                _ => return false,
            }
            true
        }

        /// A block `W` wide, weighted in steps of `N`.
        #[target_feature(enable = $feature)]
        fn blend<const W: usize, const N: usize>(
            (out, stride): (&mut [u8], usize),
            [a, b]: [&[u8; 256]; 2],
            bh: usize,
            weighting: Option<&Weighting>,
        ) {
            let rows = a.as_chunks::<W>().0.iter().zip(b.as_chunks::<W>().0);
            for (j, (a, b)) in rows.take(bh).enumerate() {
                let tail = out.get_mut(j * stride..);
                let Some(row) = tail.and_then(<[u8]>::first_chunk_mut::<W>) else {
                    continue;
                };
                let Some(weighting) = weighting else {
                    *row = resize(&average16(&resize(a), &resize(b)));
                    continue;
                };
                let parts = a.as_chunks::<N>().0.iter().zip(b.as_chunks::<N>().0);
                for (o, (a, b)) in row.as_chunks_mut::<N>().0.iter_mut().zip(parts) {
                    *o = resize(&weigh8(&resize(a), &resize(b), weighting));
                }
            }
        }

        #[target_feature(enable = $feature)]
        pub(in crate::simd) fn combine(
            out: (&mut [u8], usize),
            bufs: [&[u8; 256]; 2],
            (bw, bh): (usize, usize),
            weighting: Option<&Weighting>,
        ) -> bool {
            match bw {
                16 => blend::<16, 8>(out, bufs, bh, weighting),
                8 => blend::<8, 8>(out, bufs, bh, weighting),
                4 => blend::<4, 4>(out, bufs, bh, weighting),
                2 => blend::<2, 2>(out, bufs, bh, weighting),
                _ => return false,
            }
            true
        }
    };
}

/// AVX2: luma 16 wide in 256-bit vectors, everything narrower in 128-bit ones.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::mc::Win;

    pub(super) use narrow::{chroma, combine};

    mod narrow {
        use super::super::{Weighting, resize};
        use crate::mc::Win;
        use std::arch::x86_64::*;

        use std::arch::x86_64::{
            __m128i as V, _mm_add_epi16 as add, _mm_avg_epu16 as avg, _mm_mullo_epi16 as mul,
            _mm_set1_epi16 as splat, _mm_sub_epi16 as sub,
        };

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load8(p: &[u8; 8]) -> V {
            // SAFETY: `p` is 8 readable bytes and the load has no alignment requirement.
            unsafe { _mm_loadl_epi64(p.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn load16(p: &[u8; 16]) -> V {
            // SAFETY: `p` is 16 readable bytes and the load has no alignment requirement.
            unsafe { _mm_loadu_si128(p.as_ptr().cast()) }
        }

        /// The low 8 bytes of `v`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn store8(v: V) -> [u8; 8] {
            let mut out = [0; 8];
            // SAFETY: `out` is 8 writable bytes and the store has no alignment requirement.
            unsafe { _mm_storel_epi64(out.as_mut_ptr().cast(), v) };
            out
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn store16(v: V) -> [u8; 16] {
            let mut out = [0; 16];
            // SAFETY: `out` is 16 writable bytes and the store has no alignment requirement.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
            out
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load<const N: usize>(p: &[u8; N]) -> V {
            _mm_cvtepu8_epi16(load8(&resize(p)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn store<const N: usize>(v: V) -> [u8; N] {
            resize(&store8(_mm_packus_epi16(v, v)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn shr<const S: i32>(v: V) -> V {
            _mm_srai_epi16::<S>(v)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn clip(v: V) -> V {
            _mm_min_epi16(_mm_max_epi16(v, splat(0)), splat(255))
        }

        /// (s05 - 5 * s14 + 20 * s23 + 512) >> 10 in i32.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn centre(s05: V, s14: V, s23: V) -> V {
            // Multiply-add pairs: (s05, s14) by (1, -5) and (s23, 1) by (20, 512).
            let first = _mm_set1_epi32((-5 << 16) | 1);
            let second = _mm_set1_epi32((512 << 16) | 20);
            let one = splat(1);
            let lo = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(s05, s14), first),
                _mm_madd_epi16(_mm_unpacklo_epi16(s23, one), second),
            );
            let hi = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(s05, s14), first),
                _mm_madd_epi16(_mm_unpackhi_epi16(s23, one), second),
            );
            _mm_packs_epi32(_mm_srai_epi32::<10>(lo), _mm_srai_epi32::<10>(hi))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn average16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
            store16(_mm_avg_epu8(load16(a), load16(b)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn weigh8(a: &[u8; 8], b: &[u8; 8], w: &Weighting) -> [u8; 8] {
            let [w0, w1] = w.w.map(i32::from);
            let weights = _mm256_set1_epi32((w1 << 16) | (w0 & 0xffff));
            // a0 b0 a1 b1 and so on, widened.
            let pairs = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(load8(a), load8(b)));
            let sum = _mm256_madd_epi16(pairs, weights);
            let sum = _mm256_add_epi32(sum, _mm256_set1_epi32(w.round));
            let v = _mm256_sra_epi32(sum, _mm_cvtsi32_si128(w.shift));
            let v = _mm256_add_epi32(v, _mm256_set1_epi32(w.offset));
            let lo = _mm256_castsi256_si128(v);
            let v = _mm_packs_epi32(lo, _mm256_extracti128_si256::<1>(v));
            store8(_mm_packus_epi16(v, v))
        }

        luma_kernel!("avx2");
        narrow_kernels!("avx2");
    }

    mod wide {
        use super::super::resize;
        use super::narrow::{load16, store16};
        use crate::mc::Win;
        use std::arch::x86_64::*;

        use std::arch::x86_64::{
            __m256i as V, _mm256_add_epi16 as add, _mm256_avg_epu16 as avg,
            _mm256_mullo_epi16 as mul, _mm256_set1_epi16 as splat, _mm256_sub_epi16 as sub,
        };

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load<const N: usize>(p: &[u8; N]) -> V {
            _mm256_cvtepu8_epi16(load16(&resize(p)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn store<const N: usize>(v: V) -> [u8; N] {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            resize(&store16(_mm_packus_epi16(lo, hi)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn shr<const S: i32>(v: V) -> V {
            _mm256_srai_epi16::<S>(v)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn clip(v: V) -> V {
            _mm256_min_epi16(_mm256_max_epi16(v, splat(0)), splat(255))
        }

        /// As the 128-bit `centre`; unpack and pack both work within each half.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn centre(s05: V, s14: V, s23: V) -> V {
            let first = _mm256_set1_epi32((-5 << 16) | 1);
            let second = _mm256_set1_epi32((512 << 16) | 20);
            let one = splat(1);
            let lo = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(s05, s14), first),
                _mm256_madd_epi16(_mm256_unpacklo_epi16(s23, one), second),
            );
            let hi = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(s05, s14), first),
                _mm256_madd_epi16(_mm256_unpackhi_epi16(s23, one), second),
            );
            _mm256_packs_epi32(_mm256_srai_epi32::<10>(lo), _mm256_srai_epi32::<10>(hi))
        }

        luma_kernel!("avx2");
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn luma(
        buf: &mut [u8; 256],
        win: Win<'_>,
        (bw, bh): (usize, usize),
        frac: (i32, i32),
    ) -> bool {
        match bw {
            16 => wide::luma_block::<16, 16>(buf, win, bh, frac),
            8 => narrow::luma_block::<8, 8>(buf, win, bh, frac),
            4 => narrow::luma_block::<4, 4>(buf, win, bh, frac),
            _ => return false,
        }
        true
    }
}

/// NEON: 128-bit vectors, luma 16 wide in two columns.
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Weighting, resize};
    use crate::mc::Win;
    use std::arch::aarch64::*;

    use std::arch::aarch64::{
        int16x8_t as V, vaddq_s16 as add, vdupq_n_s16 as splat, vmulq_s16 as mul,
        vrhaddq_s16 as avg, vsubq_s16 as sub,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    fn load8(p: &[u8; 8]) -> uint8x8_t {
        // SAFETY: `p` is 8 readable bytes and the load has no alignment requirement.
        unsafe { vld1_u8(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load16(p: &[u8; 16]) -> uint8x16_t {
        // SAFETY: `p` is 16 readable bytes and the load has no alignment requirement.
        unsafe { vld1q_u8(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store8(v: uint8x8_t) -> [u8; 8] {
        let mut out = [0; 8];
        // SAFETY: `out` is 8 writable bytes and the store has no alignment requirement.
        unsafe { vst1_u8(out.as_mut_ptr(), v) };
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store16(v: uint8x16_t) -> [u8; 16] {
        let mut out = [0; 16];
        // SAFETY: `out` is 16 writable bytes and the store has no alignment requirement.
        unsafe { vst1q_u8(out.as_mut_ptr(), v) };
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load<const N: usize>(p: &[u8; N]) -> V {
        vreinterpretq_s16_u16(vmovl_u8(load8(&resize(p))))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store<const N: usize>(v: V) -> [u8; N] {
        resize(&store8(vqmovun_s16(v)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn shr<const S: i32>(v: V) -> V {
        vshrq_n_s16::<S>(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clip(v: V) -> V {
        vminq_s16(vmaxq_s16(v, splat(0)), splat(255))
    }

    /// (s05 - 5 * s14 + 20 * s23 + 512) >> 10 in i32.
    #[inline]
    #[target_feature(enable = "neon")]
    fn centre(s05: V, s14: V, s23: V) -> V {
        let lo = vmovl_s16(vget_low_s16(s05));
        let lo = vmlsl_n_s16(lo, vget_low_s16(s14), 5);
        let lo = vmlal_n_s16(lo, vget_low_s16(s23), 20);
        let hi = vmovl_s16(vget_high_s16(s05));
        let hi = vmlsl_n_s16(hi, vget_high_s16(s14), 5);
        let hi = vmlal_n_s16(hi, vget_high_s16(s23), 20);
        vcombine_s16(vqrshrn_n_s32::<10>(lo), vqrshrn_n_s32::<10>(hi))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn average16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
        store16(vrhaddq_u8(load16(a), load16(b)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn weigh8(a: &[u8; 8], b: &[u8; 8], w: &Weighting) -> [u8; 8] {
        let [w0, w1] = w.w;
        let (a, b) = (load(a), load(b));
        let round = vdupq_n_s32(w.round);
        // A negative count shifts right.
        let shift = vdupq_n_s32(-w.shift);
        let offset = vdupq_n_s32(w.offset);
        let lo = vmlal_n_s16(round, vget_low_s16(a), w0);
        let lo = vmlal_n_s16(lo, vget_low_s16(b), w1);
        let lo = vaddq_s32(vshlq_s32(lo, shift), offset);
        let hi = vmlal_n_s16(round, vget_high_s16(a), w0);
        let hi = vmlal_n_s16(hi, vget_high_s16(b), w1);
        let hi = vaddq_s32(vshlq_s32(hi, shift), offset);
        store8(vqmovun_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))))
    }

    luma_kernel!("neon");
    narrow_kernels!("neon");

    #[target_feature(enable = "neon")]
    pub(super) fn luma(
        buf: &mut [u8; 256],
        win: Win<'_>,
        (bw, bh): (usize, usize),
        frac: (i32, i32),
    ) -> bool {
        match bw {
            16 => luma_block::<16, 8>(buf, win, bh, frac),
            8 => luma_block::<8, 8>(buf, win, bh, frac),
            4 => luma_block::<4, 4>(buf, win, bh, frac),
            _ => return false,
        }
        true
    }
}
