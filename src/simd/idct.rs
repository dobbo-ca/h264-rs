//! The 4x4 and 8x8 inverse transforms (8.5.12.2, 8.5.13.2) and the add with Clip1, on AVX2 and
//! NEON: i32 lanes with the wrapping arithmetic of `crate::transform`, so hostile levels decode the
//! same on every tier. A block that is not wholly inside the plane is left to the scalar code.

use super::{Tier, tier};

/// The 4-point transform of 8-338..8-345, lane by lane across four vectors.
macro_rules! butterfly4 {
    ($d:expr, $add:ident, $sub:ident, $sra:ident) => {{
        let [d0, d1, d2, d3] = $d;
        let e0 = $add(d0, d2);
        let e1 = $sub(d0, d2);
        let e2 = $sub($sra::<1>(d1), d3);
        let e3 = $add(d1, $sra::<1>(d3));
        [$add(e0, e3), $add(e1, e2), $sub(e1, e2), $sub(e0, e3)]
    }};
}

/// The 8-point transform of 8-358..8-381, lane by lane across eight vectors.
macro_rules! butterfly8 {
    ($d:expr, $add:ident, $sub:ident, $sra:ident) => {{
        let [d0, d1, d2, d3, d4, d5, d6, d7] = $d;
        let e0 = $add(d0, d4);
        let e1 = $sub($sub($sub(d5, d3), d7), $sra::<1>(d7));
        let e2 = $sub(d0, d4);
        let e3 = $sub($sub($add(d1, d7), d3), $sra::<1>(d3));
        let e4 = $sub($sra::<1>(d2), d6);
        let e5 = $add($add($sub(d7, d1), d5), $sra::<1>(d5));
        let e6 = $add(d2, $sra::<1>(d6));
        let e7 = $add($add($add(d3, d5), d1), $sra::<1>(d1));

        let f0 = $add(e0, e6);
        let f1 = $add(e1, $sra::<2>(e7));
        let f2 = $add(e2, e4);
        let f3 = $add(e3, $sra::<2>(e5));
        let f4 = $sub(e2, e4);
        let f5 = $sub($sra::<2>(e3), e5);
        let f6 = $sub(e0, e6);
        let f7 = $sub(e7, $sra::<2>(e1));

        [
            $add(f0, f7),
            $add(f2, f5),
            $add(f4, f3),
            $add(f6, f1),
            $sub(f6, f1),
            $sub(f4, f3),
            $sub(f2, f5),
            $sub(f0, f7),
        ]
    }};
}

/// The lines of the `N` x `N` block at `(x, y)`, from its first sample to its last, when all of it
/// is inside the plane.
fn inside<const N: usize>(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
) -> Option<&mut [u8]> {
    if x.checked_add(N)? > stride {
        return None;
    }
    let start = y.checked_mul(stride)?.checked_add(x)?;
    let len = stride.checked_mul(N - 1)?.checked_add(N)?;
    plane.get_mut(start..start.checked_add(len)?)
}

/// [`crate::transform::idct_add`] on the SIMD tier. False when no kernel takes the block, which is
/// then untouched.
pub(crate) fn add4(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 16]) -> bool {
    let Some(block) = inside::<4>(plane, stride, x, y) else {
        return false;
    };
    match tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: tier() is Avx2 only on a CPU that has AVX2.
            unsafe { avx2::add4(block, stride, d) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: tier() is Neon only on a CPU that has NEON.
            unsafe { neon::add4(block, stride, d) }
        }
        _ => return false,
    }
    true
}

/// [`crate::transform::idct8_add`] on the SIMD tier, as [`add4`].
pub(crate) fn add8(plane: &mut [u8], stride: usize, x: usize, y: usize, d: &[i32; 64]) -> bool {
    let Some(block) = inside::<8>(plane, stride, x, y) else {
        return false;
    };
    match tier() {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 => {
            // SAFETY: tier() is Avx2 only on a CPU that has AVX2.
            unsafe { avx2::add8(block, stride, d) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon => {
            // SAFETY: tier() is Neon only on a CPU that has NEON.
            unsafe { neon::add8(block, stride, d) }
        }
        _ => return false,
    }
    true
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn load4(src: &[i32; 4]) -> __m128i {
        // SAFETY: `src` is 16 readable bytes and the load needs no alignment.
        unsafe { _mm_loadu_si128(src.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn load8(src: &[i32; 8]) -> __m256i {
        // SAFETY: `src` is 32 readable bytes and the load needs no alignment.
        unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn transpose4([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
        let (ab0, ab2) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
        let (cd0, cd2) = (_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
        [
            _mm_unpacklo_epi64(ab0, cd0),
            _mm_unpackhi_epi64(ab0, cd0),
            _mm_unpacklo_epi64(ab2, cd2),
            _mm_unpackhi_epi64(ab2, cd2),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn transpose8([a, b, c, d, e, f, g, h]: [__m256i; 8]) -> [__m256i; 8] {
        let (ab0, ab2) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
        let (cd0, cd2) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
        let (ef0, ef2) = (_mm256_unpacklo_epi32(e, f), _mm256_unpackhi_epi32(e, f));
        let (gh0, gh2) = (_mm256_unpacklo_epi32(g, h), _mm256_unpackhi_epi32(g, h));
        // Column j of rows a..d (then e..h) in the low half, column j + 4 in the high half.
        let ad = [
            _mm256_unpacklo_epi64(ab0, cd0),
            _mm256_unpackhi_epi64(ab0, cd0),
            _mm256_unpacklo_epi64(ab2, cd2),
            _mm256_unpackhi_epi64(ab2, cd2),
        ];
        let eh = [
            _mm256_unpacklo_epi64(ef0, gh0),
            _mm256_unpackhi_epi64(ef0, gh0),
            _mm256_unpacklo_epi64(ef2, gh2),
            _mm256_unpackhi_epi64(ef2, gh2),
        ];
        let [p, q, r, s] = ad;
        let [t, u, v, w] = eh;
        [
            _mm256_permute2x128_si256::<0x20>(p, t),
            _mm256_permute2x128_si256::<0x20>(q, u),
            _mm256_permute2x128_si256::<0x20>(r, v),
            _mm256_permute2x128_si256::<0x20>(s, w),
            _mm256_permute2x128_si256::<0x31>(p, t),
            _mm256_permute2x128_si256::<0x31>(q, u),
            _mm256_permute2x128_si256::<0x31>(r, v),
            _mm256_permute2x128_si256::<0x31>(s, w),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn idct4(d: [__m128i; 4]) -> [__m128i; 4] {
        butterfly4!(d, _mm_add_epi32, _mm_sub_epi32, _mm_srai_epi32)
    }

    #[target_feature(enable = "avx2")]
    fn idct8(d: [__m256i; 8]) -> [__m256i; 8] {
        butterfly8!(d, _mm256_add_epi32, _mm256_sub_epi32, _mm256_srai_epi32)
    }

    /// [`super::add4`] on the lines of a block inside the plane.
    #[target_feature(enable = "avx2")]
    pub(super) fn add4(block: &mut [u8], stride: usize, d: &[i32; 16]) {
        // With only d_00 non-zero both passes copy it to every h_ij.
        let mut h = [_mm_set1_epi32(d[0]); 4];
        if d.iter().skip(1).any(|&v| v != 0) {
            for (out, row) in h.iter_mut().zip(d.as_chunks::<4>().0) {
                *out = load4(row);
            }
            // Transposed, one lane-wise pass transforms the rows; again, the columns.
            h = idct4(transpose4(idct4(transpose4(h))));
        }
        for (line, h) in block.chunks_mut(stride).zip(h) {
            if let Some(p) = line.first_chunk_mut::<4>() {
                let r = _mm_srai_epi32::<6>(_mm_add_epi32(h, _mm_set1_epi32(32)));
                let s = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes(*p)));
                let v = _mm_add_epi32(s, r);
                // Two saturating packs are Clip1.
                let v = _mm_packs_epi32(v, v);
                *p = _mm_cvtsi128_si32(_mm_packus_epi16(v, v)).to_le_bytes();
            }
        }
    }

    /// [`super::add8`] on the lines of a block inside the plane.
    #[target_feature(enable = "avx2")]
    pub(super) fn add8(block: &mut [u8], stride: usize, d: &[i32; 64]) {
        let mut m = [_mm256_set1_epi32(d[0]); 8];
        if d.iter().skip(1).any(|&v| v != 0) {
            for (out, row) in m.iter_mut().zip(d.as_chunks::<8>().0) {
                *out = load8(row);
            }
            m = idct8(transpose8(idct8(transpose8(m))));
        }
        for (line, m) in block.chunks_mut(stride).zip(m) {
            if let Some(p) = line.first_chunk_mut::<8>() {
                let r = _mm256_srai_epi32::<6>(_mm256_add_epi32(m, _mm256_set1_epi32(32)));
                let s = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*p)));
                let v = _mm256_add_epi32(s, r);
                let lo = _mm256_castsi256_si128(v);
                let v = _mm_packs_epi32(lo, _mm256_extracti128_si256::<1>(v));
                *p = _mm_cvtsi128_si64(_mm_packus_epi16(v, v)).to_le_bytes();
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    fn load4(src: &[i32; 4]) -> int32x4_t {
        // SAFETY: `src` is four readable i32.
        unsafe { vld1q_s32(src.as_ptr()) }
    }

    #[target_feature(enable = "neon")]
    fn transpose4([a, b, c, d]: [int32x4_t; 4]) -> [int32x4_t; 4] {
        let ab0 = vreinterpretq_s64_s32(vtrn1q_s32(a, b));
        let ab1 = vreinterpretq_s64_s32(vtrn2q_s32(a, b));
        let cd0 = vreinterpretq_s64_s32(vtrn1q_s32(c, d));
        let cd1 = vreinterpretq_s64_s32(vtrn2q_s32(c, d));
        [
            vreinterpretq_s32_s64(vtrn1q_s64(ab0, cd0)),
            vreinterpretq_s32_s64(vtrn1q_s64(ab1, cd1)),
            vreinterpretq_s32_s64(vtrn2q_s64(ab0, cd0)),
            vreinterpretq_s32_s64(vtrn2q_s64(ab1, cd1)),
        ]
    }

    /// An 8x8 matrix as its left and right halves, each eight rows of four lanes.
    type Halves = [[int32x4_t; 8]; 2];

    #[target_feature(enable = "neon")]
    fn transpose8([left, right]: Halves) -> Halves {
        let [a, b, c, d, e, f, g, h] = left;
        let [i, j, k, l, m, n, o, p] = right;
        // The four 4x4 quadrants, each transposed; the off-diagonal two change places.
        let [q0, q1, q2, q3] = transpose4([a, b, c, d]);
        let [q4, q5, q6, q7] = transpose4([i, j, k, l]);
        let [r0, r1, r2, r3] = transpose4([e, f, g, h]);
        let [r4, r5, r6, r7] = transpose4([m, n, o, p]);
        [
            [q0, q1, q2, q3, q4, q5, q6, q7],
            [r0, r1, r2, r3, r4, r5, r6, r7],
        ]
    }

    #[target_feature(enable = "neon")]
    fn idct4(d: [int32x4_t; 4]) -> [int32x4_t; 4] {
        butterfly4!(d, vaddq_s32, vsubq_s32, vshrq_n_s32)
    }

    #[target_feature(enable = "neon")]
    fn idct8(d: [int32x4_t; 8]) -> [int32x4_t; 8] {
        butterfly8!(d, vaddq_s32, vsubq_s32, vshrq_n_s32)
    }

    /// The residual (h + 32) >> 6, wrapping as the scalar code (a rounding shift would not).
    #[target_feature(enable = "neon")]
    fn round(h: int32x4_t) -> int32x4_t {
        vshrq_n_s32::<6>(vaddq_s32(h, vdupq_n_s32(32)))
    }

    /// [`super::add4`] on the lines of a block inside the plane.
    #[target_feature(enable = "neon")]
    pub(super) fn add4(block: &mut [u8], stride: usize, d: &[i32; 16]) {
        // With only d_00 non-zero both passes copy it to every h_ij.
        let mut h = [vdupq_n_s32(d[0]); 4];
        if d.iter().skip(1).any(|&v| v != 0) {
            for (out, row) in h.iter_mut().zip(d.as_chunks::<4>().0) {
                *out = load4(row);
            }
            // Transposed, one lane-wise pass transforms the rows; again, the columns.
            h = idct4(transpose4(idct4(transpose4(h))));
        }
        for (line, h) in block.chunks_mut(stride).zip(h) {
            if let Some(p) = line.first_chunk_mut::<4>() {
                let s = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(*p))));
                let s = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s)));
                // Two saturating narrows are Clip1.
                let v = vqmovn_s32(vaddq_s32(s, round(h)));
                let v = vqmovun_s16(vcombine_s16(v, v));
                *p = vget_lane_u32::<0>(vreinterpret_u32_u8(v)).to_le_bytes();
            }
        }
    }

    /// [`super::add8`] on the lines of a block inside the plane.
    #[target_feature(enable = "neon")]
    pub(super) fn add8(block: &mut [u8], stride: usize, d: &[i32; 64]) {
        let mut m = [[vdupq_n_s32(d[0]); 8]; 2];
        if d.iter().skip(1).any(|&v| v != 0) {
            let [left, right] = &mut m;
            let rows = d.as_chunks::<4>().0.as_chunks::<2>().0;
            for ((a, b), [l, r]) in left.iter_mut().zip(right).zip(rows) {
                (*a, *b) = (load4(l), load4(r));
            }
            for _ in 0..2 {
                let [left, right] = transpose8(m);
                m = [idct8(left), idct8(right)];
            }
        }
        let [left, right] = m;
        for (line, (l, r)) in block.chunks_mut(stride).zip(left.into_iter().zip(right)) {
            if let Some(p) = line.first_chunk_mut::<8>() {
                let s = vmovl_u8(vcreate_u8(u64::from_le_bytes(*p)));
                let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s)));
                let hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s)));
                let lo = vqmovn_s32(vaddq_s32(lo, round(l)));
                let hi = vqmovn_s32(vaddq_s32(hi, round(r)));
                let v = vqmovun_s16(vcombine_s16(lo, hi));
                *p = vget_lane_u64::<0>(vreinterpret_u64_u8(v)).to_le_bytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `crate::transform` compares the results with the scalar code; this checks that the kernels
    /// do run, and on exactly the blocks inside the plane.
    #[test]
    fn kernels_take_the_blocks_inside_the_plane() {
        let simd = tier() != Tier::Scalar;
        let mut plane = [0u8; 12 * 12];
        // (x, y, whether the 4x4 and the 8x8 block there are inside)
        for (x, y, four, eight) in [
            (0, 0, true, true),
            (4, 4, true, true),
            (8, 8, true, false),
            (9, 0, false, false),
            (0, 9, false, false),
            (usize::MAX, 0, false, false),
            (0, usize::MAX, false, false),
        ] {
            assert_eq!(add4(&mut plane, 12, x, y, &[1; 16]), simd && four);
            assert_eq!(add8(&mut plane, 12, x, y, &[1; 64]), simd && eight);
        }
    }
}
