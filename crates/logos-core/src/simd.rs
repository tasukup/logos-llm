//! Zero-dependency hardware-accelerated kernels:
//! - Apple Silicon (`aarch64`): ARMv8.2-A NEON `SDOT` (`vdotq_s32`) for 32-element `Q8_0 x Q8_0` blocks
//! - Intel Haswell+ (`x86_64`): AVX2 `VPMADDUBSW` + `VPMADDWD` for 32-element `Q8_0 x Q8_0` blocks
//! - macOS (`Accelerate.framework`): `cblas_sdot` FFI for dense `f32` dot products (KV-cache attention)

pub const QUANT_BLOCK: usize = 32;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sdot(n: i32, x: *const f32, incx: i32, y: *const f32, incy: i32) -> f32;
}

/// Fast dense `f32` dot product (uses macOS `Accelerate` `cblas_sdot` on Apple platforms).
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_os = "macos")]
    {
        if a.len() >= 32 {
            // SAFETY: `a` and `b` have equal length `n`, valid for reads of `n` f32s with stride 1.
            return unsafe { cblas_sdot(a.len() as i32, a.as_ptr(), 1, b.as_ptr(), 1) };
        }
    }
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
        if a.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA detected at runtime; slice lengths match.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (a4, a_rem) = a.as_chunks::<4>();
    let (b4, b_rem) = b.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4.iter()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

/// Quantizes a dense `f32` activation vector `x` into padded 32-element `Q8_0` blocks.
pub fn quantize_x_q8(x: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let cols = x.len();
    let blocks = cols.div_ceil(QUANT_BLOCK);
    let mut scales = vec![0.0f32; blocks];
    let mut quants = vec![0i8; blocks * QUANT_BLOCK];

    for (b, scale_slot) in scales.iter_mut().enumerate() {
        let c0 = b * QUANT_BLOCK;
        let c1 = (c0 + QUANT_BLOCK).min(cols);
        let mut amax = 0.0f32;
        for &v in &x[c0..c1] {
            amax = amax.max(v.abs());
        }
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        *scale_slot = scale;
        let q_base = b * QUANT_BLOCK;
        for (j, &v) in x[c0..c1].iter().enumerate() {
            quants[q_base + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    (scales, quants)
}

/// Computes the dot product of one `Q8_0` weight row with a `Q8_0`-quantized activation vector.
#[inline]
pub fn dot_q8_q8_row(
    w_scales: &[f32],
    w_quants: &[i8],
    x_scales: &[f32],
    x_quants: &[i8],
) -> f32 {
    debug_assert_eq!(w_scales.len(), x_scales.len());
    debug_assert_eq!(w_quants.len(), w_scales.len() * QUANT_BLOCK);
    debug_assert_eq!(x_quants.len(), x_scales.len() * QUANT_BLOCK);

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: `dotprod` detected at runtime; buffer lengths verified above.
            return unsafe { dot_q8_q8_neon_sdot(w_scales, w_quants, x_scales, x_quants) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` detected at runtime; buffer lengths verified above.
            return unsafe { dot_q8_q8_avx2(w_scales, w_quants, x_scales, x_quants) };
        }
    }

    dot_q8_q8_scalar(w_scales, w_quants, x_scales, x_quants)
}

#[inline]
fn dot_q8_q8_scalar(
    w_scales: &[f32],
    w_quants: &[i8],
    x_scales: &[f32],
    x_quants: &[i8],
) -> f32 {
    let mut total = 0.0f32;
    for b in 0..w_scales.len() {
        let base = b * QUANT_BLOCK;
        let mut acc = 0i32;
        for j in 0..QUANT_BLOCK {
            acc += (w_quants[base + j] as i32) * (x_quants[base + j] as i32);
        }
        total += (acc as f32) * (w_scales[b] * x_scales[b]);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_q8_neon_sdot(
    w_scales: &[f32],
    w_quants: &[i8],
    x_scales: &[f32],
    x_quants: &[i8],
) -> f32 {
    use std::arch::aarch64::*;
    let n_blocks = w_scales.len();
    let wp = w_quants.as_ptr();
    let xp = x_quants.as_ptr();
    let mut total = 0.0f32;

    for b in 0..n_blocks {
        let off = b * QUANT_BLOCK;
        let w0 = vld1q_s8(wp.add(off));
        let x0 = vld1q_s8(xp.add(off));
        let w1 = vld1q_s8(wp.add(off + 16));
        let x1 = vld1q_s8(xp.add(off + 16));

        let acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
        let acc = vdotq_s32(acc, w1, x1);
        let sum_i32 = vaddvq_s32(acc);
        total += (sum_i32 as f32) * (*w_scales.get_unchecked(b) * *x_scales.get_unchecked(b));
    }

    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_q8_avx2(
    w_scales: &[f32],
    w_quants: &[i8],
    x_scales: &[f32],
    x_quants: &[i8],
) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = w_scales.len();
    let wp = w_quants.as_ptr() as *const __m256i;
    let xp = x_quants.as_ptr() as *const __m256i;
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..n_blocks {
        let wv = _mm256_loadu_si256(wp.add(b));
        let xv = _mm256_loadu_si256(xp.add(b));

        // Signed int8 x int8 via |w| * sign(x, w):
        // Safe because our Q8 quantization clamps values to [-127, 127] (never -128).
        let aw = _mm256_abs_epi8(wv);
        let sx = _mm256_sign_epi8(xv, wv);
        let prod16 = _mm256_maddubs_epi16(aw, sx);
        let prod32 = _mm256_madd_epi16(prod16, ones);

        let hi = _mm256_extracti128_si256(prod32, 1);
        let lo = _mm256_castsi256_si128(prod32);
        let sum4 = _mm_add_epi32(lo, hi);
        let shuf = _mm_shuffle_epi32(sum4, 0b01_00_11_10);
        let sum2 = _mm_add_epi32(sum4, shuf);
        let shuf2 = _mm_shuffle_epi32(sum2, 0b00_00_00_01);
        let sum_i32 = _mm_cvtsi128_si32(_mm_add_epi32(sum2, shuf2));

        total += (sum_i32 as f32) * (*w_scales.get_unchecked(b) * *x_scales.get_unchecked(b));
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_q8_dot_matches_scalar_exactly() {
        let blocks = 8;
        let len = blocks * QUANT_BLOCK;
        let w_scales: Vec<f32> = (0..blocks).map(|b| 0.01 * (b as f32 + 1.0)).collect();
        let x_scales: Vec<f32> = (0..blocks).map(|b| 0.02 * (b as f32 + 1.0)).collect();
        let w_quants: Vec<i8> = (0..len).map(|i| ((i as i32 * 17) % 253 - 126) as i8).collect();
        let x_quants: Vec<i8> = (0..len).map(|i| ((i as i32 * 31) % 253 - 126) as i8).collect();

        let simd_val = dot_q8_q8_row(&w_scales, &w_quants, &x_scales, &x_quants);
        let scalar_val = dot_q8_q8_scalar(&w_scales, &w_quants, &x_scales, &x_quants);
        assert!(
            (simd_val - scalar_val).abs() < 1e-4,
            "simd={simd_val} vs scalar={scalar_val}"
        );
    }

    #[test]
    fn fast_f32_dot_matches_scalar() {
        let a: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).sin()).collect();
        let b: Vec<f32> = (0..128).map(|i| (i as f32 * 0.2).cos()).collect();
        let fast = dot_f32_fast(&a, &b);
        let scalar = dot_f32_scalar(&a, &b);
        assert!((fast - scalar).abs() < 1e-4, "fast={fast} vs scalar={scalar}");
    }
}
