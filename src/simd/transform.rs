//! Inverse transform kernels (8.5.12.2, 8.5.13.2): one 4x4 or 8x8 block transformed and added to
//! the prediction, in i32 lanes with wrapping arithmetic. The per-sample code in
//! `crate::transform` is the reference.
//!
//! Each entry point returns false, having written nothing, when this CPU's tier has no kernel or
//! the block does not lie wholly inside the plane; the caller then runs the scalar code.

use super::{Tier, tier};

/// The samples from the first to the last of the `N` x `N` block at `(x, y)`, when all of them
/// lie in `plane`.
fn window<const N: usize>(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
) -> Option<&mut [u8]> {
    if x.checked_add(N)? > stride {
        return None;
    }
    let first = y.checked_mul(stride)?.checked_add(x)?;
    let len = stride.checked_mul(N - 1)?.checked_add(N)?;
    plane.get_mut(first..)?.get_mut(..len)
}

/// `crate::transform::idct_add` in one kernel.
pub(crate) fn add4(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 16]) -> bool {
    let Some(window) = window::<4>(plane, stride, x, y) else {
        return false;
    };
    match tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: `tier` returns Avx2 only on a CPU that has AVX2.
            unsafe { avx2::narrow::block(window, stride, d) };
            true
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: `tier` returns Neon only on a CPU that has NEON.
            unsafe { neon::add4(window, stride, d) };
            true
        }
        _ => false,
    }
}

/// `crate::transform::idct8_add` in one kernel.
pub(crate) fn add8(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 64]) -> bool {
    let Some(window) = window::<8>(plane, stride, x, y) else {
        return false;
    };
    match tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: `tier` returns Avx2 only on a CPU that has AVX2.
            unsafe { avx2::wide::block(window, stride, d) };
            true
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: `tier` returns Neon only on a CPU that has NEON.
            unsafe { neon::add8(window, stride, d) };
            true
        }
        _ => false,
    }
}

/// `idct4` of `crate::transform` in each lane. The expanding module gives the type `V` of i32
/// lanes and `add`, `sub` and `sra`.
macro_rules! idct4 {
    ($feature:tt) => {
        #[inline]
        #[target_feature(enable = $feature)]
        fn idct4([d0, d1, d2, d3]: [V; 4]) -> [V; 4] {
            let e0 = add(d0, d2);
            let e1 = sub(d0, d2);
            let e2 = sub(sra::<1>(d1), d3);
            let e3 = add(d1, sra::<1>(d3));
            [add(e0, e3), add(e1, e2), sub(e1, e2), sub(e0, e3)]
        }
    };
}

/// `idct8` of `crate::transform` in each lane, as [`idct4!`].
macro_rules! idct8 {
    ($feature:tt) => {
        #[inline]
        #[target_feature(enable = $feature)]
        fn idct8([d0, d1, d2, d3, d4, d5, d6, d7]: [V; 8]) -> [V; 8] {
            let e0 = add(d0, d4);
            let e1 = sub(sub(sub(d5, d3), d7), sra::<1>(d7));
            let e2 = sub(d0, d4);
            let e3 = sub(sub(add(d1, d7), d3), sra::<1>(d3));
            let e4 = sub(sra::<1>(d2), d6);
            let e5 = add(add(sub(d7, d1), d5), sra::<1>(d5));
            let e6 = add(d2, sra::<1>(d6));
            let e7 = add(add(add(d3, d5), d1), sra::<1>(d1));

            let f0 = add(e0, e6);
            let f1 = add(e1, sra::<2>(e7));
            let f2 = add(e2, e4);
            let f3 = add(e3, sra::<2>(e5));
            let f4 = sub(e2, e4);
            let f5 = sub(sra::<2>(e3), e5);
            let f6 = sub(e0, e6);
            let f7 = sub(e7, sra::<2>(e1));

            [
                add(f0, f7),
                add(f2, f5),
                add(f4, f3),
                add(f6, f1),
                sub(f6, f1),
                sub(f4, f3),
                sub(f2, f5),
                sub(f0, f7),
            ]
        }
    };
}

/// The AVX2 tier: 128-bit vectors for a 4x4 block, 256-bit for an 8x8 one.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    pub(super) mod narrow {
        use std::arch::x86_64::*;

        use std::arch::x86_64::{
            __m128i as V, _mm_add_epi32 as add, _mm_srai_epi32 as sra, _mm_sub_epi32 as sub,
        };

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load(p: &[i32; 4]) -> V {
            // SAFETY: `p` is 16 readable bytes and the load has no alignment requirement.
            unsafe { _mm_loadu_si128(p.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn transpose([r0, r1, r2, r3]: [V; 4]) -> [V; 4] {
            let (a, b) = (_mm_unpacklo_epi32(r0, r1), _mm_unpacklo_epi32(r2, r3));
            let (c, d) = (_mm_unpackhi_epi32(r0, r1), _mm_unpackhi_epi32(r2, r3));
            [
                _mm_unpacklo_epi64(a, b),
                _mm_unpackhi_epi64(a, b),
                _mm_unpacklo_epi64(c, d),
                _mm_unpackhi_epi64(c, d),
            ]
        }

        /// Clip1 of the samples plus (h + 32) >> 6. The saturation of the packed residual and
        /// of the sum only moves values that are clipped anyway.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn add_row(out: &mut [u8; 4], h: V) {
            let r = sra::<6>(add(h, _mm_set1_epi32(32)));
            let p = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(i32::from_le_bytes(*out)));
            let sum = _mm_adds_epi16(p, _mm_packs_epi32(r, r));
            *out = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)).to_le_bytes();
        }

        idct4!("avx2");

        /// `window` starts at the block's first sample and ends with its last.
        #[target_feature(enable = "avx2")]
        pub(in super::super) fn block(window: &mut [u8], stride: usize, d: &[i32; 16]) {
            let mut rows = [_mm_setzero_si128(); 4];
            for (v, row) in rows.iter_mut().zip(d.as_chunks::<4>().0) {
                *v = load(row);
            }
            // The row transform has the columns in its lanes, the column transform the rows.
            let h = idct4(transpose(idct4(transpose(rows))));
            for (i, h) in h.into_iter().enumerate() {
                let tail = window.get_mut(i * stride..);
                if let Some(out) = tail.and_then(<[u8]>::first_chunk_mut) {
                    add_row(out, h);
                }
            }
        }
    }

    pub(super) mod wide {
        use std::arch::x86_64::*;

        use std::arch::x86_64::{
            __m256i as V, _mm256_add_epi32 as add, _mm256_srai_epi32 as sra,
            _mm256_sub_epi32 as sub,
        };

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load(p: &[i32; 8]) -> V {
            // SAFETY: `p` is 32 readable bytes and the load has no alignment requirement.
            unsafe { _mm256_loadu_si256(p.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn transpose([r0, r1, r2, r3, r4, r5, r6, r7]: [V; 8]) -> [V; 8] {
            let (a, b) = (_mm256_unpacklo_epi32(r0, r1), _mm256_unpackhi_epi32(r0, r1));
            let (c, d) = (_mm256_unpacklo_epi32(r2, r3), _mm256_unpackhi_epi32(r2, r3));
            let (e, f) = (_mm256_unpacklo_epi32(r4, r5), _mm256_unpackhi_epi32(r4, r5));
            let (g, h) = (_mm256_unpacklo_epi32(r6, r7), _mm256_unpackhi_epi32(r6, r7));
            // Columns j and j + 4 of rows 0..4 and of rows 4..8.
            let (s0, s1) = (_mm256_unpacklo_epi64(a, c), _mm256_unpackhi_epi64(a, c));
            let (s2, s3) = (_mm256_unpacklo_epi64(b, d), _mm256_unpackhi_epi64(b, d));
            let (t0, t1) = (_mm256_unpacklo_epi64(e, g), _mm256_unpackhi_epi64(e, g));
            let (t2, t3) = (_mm256_unpacklo_epi64(f, h), _mm256_unpackhi_epi64(f, h));
            [
                _mm256_permute2x128_si256::<0x20>(s0, t0),
                _mm256_permute2x128_si256::<0x20>(s1, t1),
                _mm256_permute2x128_si256::<0x20>(s2, t2),
                _mm256_permute2x128_si256::<0x20>(s3, t3),
                _mm256_permute2x128_si256::<0x31>(s0, t0),
                _mm256_permute2x128_si256::<0x31>(s1, t1),
                _mm256_permute2x128_si256::<0x31>(s2, t2),
                _mm256_permute2x128_si256::<0x31>(s3, t3),
            ]
        }

        /// As in [`super::narrow`], eight samples.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn add_row(out: &mut [u8; 8], h: V) {
            let r = sra::<6>(add(h, _mm256_set1_epi32(32)));
            let high = _mm256_extracti128_si256::<1>(r);
            let r = _mm_packs_epi32(_mm256_castsi256_si128(r), high);
            let p = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(*out)));
            let sum = _mm_adds_epi16(p, r);
            *out = _mm_cvtsi128_si64(_mm_packus_epi16(sum, sum)).to_le_bytes();
        }

        idct8!("avx2");

        /// `window` starts at the block's first sample and ends with its last.
        #[target_feature(enable = "avx2")]
        pub(in super::super) fn block(window: &mut [u8], stride: usize, d: &[i32; 64]) {
            let mut rows = [_mm256_setzero_si256(); 8];
            for (v, row) in rows.iter_mut().zip(d.as_chunks::<8>().0) {
                *v = load(row);
            }
            let m = idct8(transpose(idct8(transpose(rows))));
            for (i, m) in m.into_iter().enumerate() {
                let tail = window.get_mut(i * stride..);
                if let Some(out) = tail.and_then(<[u8]>::first_chunk_mut) {
                    add_row(out, m);
                }
            }
        }
    }
}

/// NEON: four lanes, an 8x8 block as two halves of four columns.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use std::arch::aarch64::{
        int32x4_t as V, vaddq_s32 as add, vshrq_n_s32 as sra, vsubq_s32 as sub,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(p: &[i32; 4]) -> V {
        // SAFETY: `p` is 4 readable i32; no more than their alignment is needed.
        unsafe { vld1q_s32(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose([r0, r1, r2, r3]: [V; 4]) -> [V; 4] {
        let (a, b) = (vtrnq_s32(r0, r1), vtrnq_s32(r2, r3));
        [
            vcombine_s32(vget_low_s32(a.0), vget_low_s32(b.0)),
            vcombine_s32(vget_low_s32(a.1), vget_low_s32(b.1)),
            vcombine_s32(vget_high_s32(a.0), vget_high_s32(b.0)),
            vcombine_s32(vget_high_s32(a.1), vget_high_s32(b.1)),
        ]
    }

    /// (h + 32) >> 6, saturated: that only moves values that are clipped anyway, as does the
    /// saturation of the sum with the samples.
    #[inline]
    #[target_feature(enable = "neon")]
    fn residual(h: V) -> int16x4_t {
        vqmovn_s32(sra::<6>(add(h, vdupq_n_s32(32))))
    }

    /// Clip1 of the samples plus the residual.
    #[inline]
    #[target_feature(enable = "neon")]
    fn add_row4(out: &mut [u8; 4], h: V) {
        let p = vmovl_u8(vcreate_u8(u64::from(u32::from_le_bytes(*out))));
        let r = residual(h);
        let sum = vqaddq_s16(vreinterpretq_s16_u16(p), vcombine_s16(r, r));
        let v = vreinterpret_u32_u8(vqmovun_s16(sum));
        *out = vget_lane_u32::<0>(v).to_le_bytes();
    }

    /// As [`add_row4`], columns 0..4 from `left` and 4..8 from `right`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn add_row8(out: &mut [u8; 8], left: V, right: V) {
        let p = vmovl_u8(vcreate_u8(u64::from_le_bytes(*out)));
        let r = vcombine_s16(residual(left), residual(right));
        let sum = vqaddq_s16(vreinterpretq_s16_u16(p), r);
        let v = vreinterpret_u64_u8(vqmovun_s16(sum));
        *out = vget_lane_u64::<0>(v).to_le_bytes();
    }

    idct4!("neon");
    idct8!("neon");

    /// `window` starts at the block's first sample and ends with its last.
    #[target_feature(enable = "neon")]
    pub(super) fn add4(window: &mut [u8], stride: usize, d: &[i32; 16]) {
        let mut rows = [vdupq_n_s32(0); 4];
        for (v, row) in rows.iter_mut().zip(d.as_chunks::<4>().0) {
            *v = load(row);
        }
        // The row transform has the columns in its lanes, the column transform the rows.
        let h = idct4(transpose(idct4(transpose(rows))));
        for (i, h) in h.into_iter().enumerate() {
            let tail = window.get_mut(i * stride..);
            if let Some(out) = tail.and_then(<[u8]>::first_chunk_mut) {
                add_row4(out, h);
            }
        }
    }

    /// `window` starts at the block's first sample and ends with its last.
    #[target_feature(enable = "neon")]
    pub(super) fn add8(window: &mut [u8], stride: usize, d: &[i32; 64]) {
        // Columns 0..4 and 4..8 of every row.
        let mut halves = [[vdupq_n_s32(0); 8]; 2];
        for (c, half) in halves.iter_mut().enumerate() {
            for (v, row) in half.iter_mut().zip(d.as_chunks::<8>().0) {
                if let Some(four) = row.get(4 * c..).and_then(<[i32]>::first_chunk) {
                    *v = load(four);
                }
            }
        }
        // The row transform, four rows at a time.
        let [left, right] = &mut halves;
        let groups = left.as_chunks_mut::<4>().0.iter_mut();
        for (l, r) in groups.zip(right.as_chunks_mut::<4>().0) {
            let [c0, c1, c2, c3] = transpose(*l);
            let [c4, c5, c6, c7] = transpose(*r);
            let [f0, f1, f2, f3, f4, f5, f6, f7] = idct8([c0, c1, c2, c3, c4, c5, c6, c7]);
            *l = transpose([f0, f1, f2, f3]);
            *r = transpose([f4, f5, f6, f7]);
        }
        let columns = idct8(*left).into_iter().zip(idct8(*right));
        for (i, (l, r)) in columns.enumerate() {
            let tail = window.get_mut(i * stride..);
            if let Some(out) = tail.and_then(<[u8]>::first_chunk_mut) {
                add_row8(out, l, r);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{idct_add_ref, idct8_add_ref};

    type Kernel<const C: usize> = fn(&mut [u8], usize, usize, usize, &[i32; C]) -> bool;
    type Scalar<const C: usize> = fn(&mut [u8], usize, usize, usize, &[i32; C]);

    fn check<const N: usize, const C: usize>(kernel: Kernel<C>, scalar: Scalar<C>) {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        // The last sample of a block at (3, 2) in rows of N + 3.
        let exact = (N + 1) * (N + 3) + N + 3;
        // (stride, x, y, plane length) and whether the whole block lies in the plane.
        let places = [
            ((N, 0, 0, N * N), true),
            ((27, 9, 5, 27 * 27), true),
            ((N + 3, 3, 2, exact), true),
            ((N + 3, 3, 2, exact - 1), false),
            ((N + 3, 4, 0, 27 * 27), false),
            ((N - 1, 0, 0, 27 * 27), false),
            ((0, 0, 0, 27 * 27), false),
            ((N, usize::MAX, 0, N * N), false),
            ((N, 0, usize::MAX, N * N), false),
        ];
        const EDGE: [i32; 7] = [i32::MIN, i32::MAX, i32::MAX - 31, -1, 1, 31, 1 << 20];
        for case in 0..4000 {
            let kind = case % 6;
            let mut d = [0i32; C];
            for v in &mut d {
                *v = match kind {
                    0 => next() as i32,
                    1 => (next() % 2001) as i32 - 1000,
                    2 => EDGE[next() as usize % EDGE.len()],
                    3 => (next() % 40001) as i32 - 20000,
                    _ => 0,
                };
            }
            if kind >= 4 {
                // DC only, and one other coefficient.
                let at = if kind == 4 { 0 } else { next() as usize % C };
                d[at] = EDGE[next() as usize % EDGE.len()];
            }
            for ((stride, x, y, len), fits) in places {
                let fill = next() % 3;
                let plane: Vec<u8> = (0..len)
                    .map(|_| match fill {
                        0 => 0,
                        1 => 255,
                        _ => next() as u8,
                    })
                    .collect();
                let mut want = plane.clone();
                scalar(&mut want, stride, x, y, &d);
                let mut got = plane.clone();
                let handled = kernel(&mut got, stride, x, y, &d);
                assert_eq!(handled, tier() != Tier::Scalar && fits);
                if !handled {
                    assert_eq!(got, plane);
                    scalar(&mut got, stride, x, y, &d);
                }
                assert_eq!(got, want, "{N} case {case} {stride} {x} {y} {len}: {d:?}");
            }
        }
    }

    /// The tier of this process against the per-sample transforms, on blocks that fill their
    /// plane, sit inside one and do not fit in one.
    #[test]
    fn tier_equals_scalar() {
        check::<4, 16>(add4, idct_add_ref);
        check::<8, 64>(add8, idct8_add_ref);
    }
}
