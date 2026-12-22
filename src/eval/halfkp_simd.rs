//! Isolated SIMD kernels for HalfKP accumulator updates and output-layer inference.
//!
//! All `unsafe` SIMD intrinsics in the crate are strictly confined to this module
//! (see `docs/adr/0011-pure-rust-simd-unsafe-and-layer1-speedup-architecture.md` and
//! `CODING_STANDARDS.md`).
//!
//! - `x86_64` AVX2 paths are guarded by `#[cfg(target_arch = "x86_64")]` and dispatched
//!   at runtime via `std::arch::is_x86_feature_detected!("avx2")` with a portable scalar
//!   fallback for non-AVX2 and non-`x86_64` targets.
//! - Every SIMD load/store uses unaligned intrinsics (`_mm256_loadu_si256`,
//!   `_mm256_storeu_si256`, `_mm_loadu_si128`) so alignment UB is impossible regardless of
//!   caller pointer alignment.

// Crate-wide `[lints.rust] unsafe_code = "deny"` confines all `unsafe` to this SIMD module (ADR-0011).
#![allow(unsafe_code)]

use crate::eval::halfkp::{
    HALFKP_ACTIVATION_MAX, HALFKP_HIDDEN_SIZE, HALFKP_OUTPUT_DIVISOR, MAX_EVAL_CP,
};

const _: () = assert!(HALFKP_HIDDEN_SIZE == 128);
const _: () = assert!(HALFKP_ACTIVATION_MAX == 4096);

/// Applies the exact symmetric round-to-nearest division by `HALFKP_OUTPUT_DIVISOR`
/// and clamps the resulting centipawn evaluation to `[-MAX_EVAL_CP, MAX_EVAL_CP]`.
#[inline(always)]
pub(crate) fn round_and_clamp_output(output: i64) -> i32 {
    let rounded_cp = if output >= 0 {
        (output + HALFKP_OUTPUT_DIVISOR / 2) / HALFKP_OUTPUT_DIVISOR
    } else {
        -((-output + HALFKP_OUTPUT_DIVISOR / 2) / HALFKP_OUTPUT_DIVISOR)
    };
    rounded_cp.clamp(-(MAX_EVAL_CP as i64), MAX_EVAL_CP as i64) as i32
}

/// Portable scalar reference: sign-extends `biases` (`i16`) into `dst` (`i32`).
#[inline(never)]
pub fn init_from_biases_scalar(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    biases: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for (a, &b) in dst.iter_mut().zip(biases.iter()) {
        *a = b as i32;
    }
}

/// Runtime-dispatched bias initialization into an `i32` accumulator.
#[inline]
pub fn init_from_biases(dst: &mut [i32; HALFKP_HIDDEN_SIZE], biases: &[i16; HALFKP_HIDDEN_SIZE]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection above confirmed AVX2 support on this x86_64 host.
        unsafe { init_from_biases_avx2(dst, biases) };
        return;
    }
    init_from_biases_scalar(dst, biases);
}

/// Portable scalar reference: adds a batch of `i16` feature weight rows into `acc`.
#[inline(never)]
pub fn add_weights_batch_scalar(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
) {
    for &row in rows {
        for (a, &w) in acc.iter_mut().zip(row.iter()) {
            *a = a.wrapping_add(w as i32);
        }
    }
}

/// Runtime-dispatched batch addition of feature weight rows into `acc` for full refreshes.
#[inline]
pub fn add_weights_batch(acc: &mut [i32; HALFKP_HIDDEN_SIZE], rows: &[&[i16; HALFKP_HIDDEN_SIZE]]) {
    if rows.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection above confirmed AVX2 support on this x86_64 host.
        unsafe { add_weights_batch_avx2(acc, rows) };
        return;
    }
    add_weights_batch_scalar(acc, rows);
}

/// Portable scalar reference: adds `add_rows` and subtracts `sub_rows` from `acc` in-place
/// using wrapping `i32` arithmetic.
#[inline(never)]
pub fn apply_delta_batches_scalar(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    add_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
    sub_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
) {
    for &row in add_rows {
        for (a, &w) in acc.iter_mut().zip(row.iter()) {
            *a = a.wrapping_add(w as i32);
        }
    }
    for &row in sub_rows {
        for (a, &w) in acc.iter_mut().zip(row.iter()) {
            *a = a.wrapping_sub(w as i32);
        }
    }
}

/// Runtime-dispatched single-pass register-blocked batch add/sub update for Finny Table refreshes.
#[inline]
pub fn apply_delta_batches(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    add_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
    sub_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
) {
    if add_rows.is_empty() && sub_rows.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection above confirmed AVX2 support on this x86_64 host.
        unsafe { apply_delta_batches_avx2(acc, add_rows, sub_rows) };
        return;
    }
    apply_delta_batches_scalar(acc, add_rows, sub_rows);
}

/// Portable scalar reference: `dst[i] = src[i] - sub0[i] + add0[i]`.
#[inline(never)]
pub fn fused_sub1_add1_scalar(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_add(add0[i] as i32);
    }
}

/// Runtime-dispatched single-pass fused `dst = src - sub0 + add0`.
#[inline]
pub fn fused_sub1_add1(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `dst` and `src` are disjoint
        // 128-element `i32` arrays.
        unsafe { fused_sub1_add1_ptr_avx2(dst.as_mut_ptr(), src.as_ptr(), sub0, add0) };
        return;
    }
    fused_sub1_add1_scalar(dst, src, sub0, add0);
}

/// Portable scalar reference: `dst[i] = src[i] - sub0[i] - sub1[i] + add0[i] + add1[i]`.
#[inline(never)]
pub fn fused_sub2_add2_scalar(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_sub(sub1[i] as i32)
            .wrapping_add(add0[i] as i32)
            .wrapping_add(add1[i] as i32);
    }
}

/// Runtime-dispatched single-pass fused `dst = src - sub0 - sub1 + add0 + add1`.
#[inline]
pub fn fused_sub2_add2(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `dst` and `src` are disjoint
        // 128-element `i32` arrays.
        unsafe {
            fused_sub2_add2_ptr_avx2(dst.as_mut_ptr(), src.as_ptr(), sub0, sub1, add0, add1);
        }
        return;
    }
    fused_sub2_add2_scalar(dst, src, sub0, sub1, add0, add1);
}

/// Portable scalar reference: `dst[i] = src[i] - sub0[i] - sub1[i] + add0[i]`.
#[inline(never)]
pub fn fused_sub2_add1_scalar(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_sub(sub1[i] as i32)
            .wrapping_add(add0[i] as i32);
    }
}

/// Runtime-dispatched single-pass fused `dst = src - sub0 - sub1 + add0`.
#[inline]
pub fn fused_sub2_add1(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `dst` and `src` are disjoint
        // 128-element `i32` arrays.
        unsafe { fused_sub2_add1_ptr_avx2(dst.as_mut_ptr(), src.as_ptr(), sub0, sub1, add0) };
        return;
    }
    fused_sub2_add1_scalar(dst, src, sub0, sub1, add0);
}

/// Portable scalar reference: `dst[i] = src[i] - sub0[i] + add0[i] + add1[i]`.
#[inline(never)]
pub fn fused_sub1_add2_scalar(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_add(add0[i] as i32)
            .wrapping_add(add1[i] as i32);
    }
}

/// Runtime-dispatched single-pass fused `dst = src - sub0 + add0 + add1`.
#[inline]
pub fn fused_sub1_add2(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection above confirmed AVX2 support on this x86_64 host.
        unsafe { fused_sub1_add2_avx2(dst, src, sub0, add0, add1) };
        return;
    }
    fused_sub1_add2_scalar(dst, src, sub0, add0, add1);
}

/// Portable scalar reference: in-place `acc[i] = acc[i] - sub0[i] + add0[i]`.
#[inline(never)]
pub fn fused_sub1_add1_in_place_scalar(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        acc[i] = acc[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_add(add0[i] as i32);
    }
}

/// Runtime-dispatched single-pass in-place fused `acc = acc - sub0 + add0`.
#[inline]
pub fn fused_sub1_add1_in_place(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let ptr = acc.as_mut_ptr();
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `ptr` spans 128 `i32`s with
        // identical `dst == src`, and each 8-element lane is read before storing.
        unsafe { fused_sub1_add1_ptr_avx2(ptr, ptr as *const i32, sub0, add0) };
        return;
    }
    fused_sub1_add1_in_place_scalar(acc, sub0, add0);
}

/// Portable scalar reference: in-place `acc[i] = acc[i] - sub0[i] - sub1[i] + add0[i] + add1[i]`.
#[inline(never)]
pub fn fused_sub2_add2_in_place_scalar(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        acc[i] = acc[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_sub(sub1[i] as i32)
            .wrapping_add(add0[i] as i32)
            .wrapping_add(add1[i] as i32);
    }
}

/// Runtime-dispatched single-pass in-place fused `acc = acc - sub0 - sub1 + add0 + add1`.
#[inline]
pub fn fused_sub2_add2_in_place(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let ptr = acc.as_mut_ptr();
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `ptr` spans 128 `i32`s with
        // identical `dst == src`, and each 8-element lane is read before storing.
        unsafe { fused_sub2_add2_ptr_avx2(ptr, ptr as *const i32, sub0, sub1, add0, add1) };
        return;
    }
    fused_sub2_add2_in_place_scalar(acc, sub0, sub1, add0, add1);
}

/// Portable scalar reference: in-place `acc[i] = acc[i] - sub0[i] - sub1[i] + add0[i]`.
#[inline(never)]
pub fn fused_sub2_add1_in_place_scalar(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    for i in 0..HALFKP_HIDDEN_SIZE {
        acc[i] = acc[i]
            .wrapping_sub(sub0[i] as i32)
            .wrapping_sub(sub1[i] as i32)
            .wrapping_add(add0[i] as i32);
    }
}

/// Runtime-dispatched single-pass in-place fused `acc = acc - sub0 - sub1 + add0`.
#[inline]
pub fn fused_sub2_add1_in_place(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let ptr = acc.as_mut_ptr();
        // SAFETY: Runtime CPU feature detection confirmed AVX2; `ptr` spans 128 `i32`s with
        // identical `dst == src`, and each 8-element lane is read before storing.
        unsafe { fused_sub2_add1_ptr_avx2(ptr, ptr as *const i32, sub0, sub1, add0) };
        return;
    }
    fused_sub2_add1_in_place_scalar(acc, sub0, sub1, add0);
}

/// Portable scalar reference for the ClippedReLU `[0, 4096]` output-layer dot product.
#[inline(never)]
pub fn output_dot_sum_scalar(
    mover_acc: &[i32; HALFKP_HIDDEN_SIZE],
    opp_acc: &[i32; HALFKP_HIDDEN_SIZE],
    output_weights: &[i16; HALFKP_HIDDEN_SIZE * 2],
) -> i64 {
    let mut sum = 0i64;
    for i in 0..HALFKP_HIDDEN_SIZE {
        let m_val = mover_acc[i].clamp(0, HALFKP_ACTIVATION_MAX) as i64;
        let o_val = opp_acc[i].clamp(0, HALFKP_ACTIVATION_MAX) as i64;
        sum += m_val * (output_weights[i] as i64);
        sum += o_val * (output_weights[HALFKP_HIDDEN_SIZE + i] as i64);
    }
    sum
}

/// Portable scalar reference for the full output-layer evaluation.
#[inline]
pub fn evaluate_output_layer_scalar(
    mover_acc: &[i32; HALFKP_HIDDEN_SIZE],
    opp_acc: &[i32; HALFKP_HIDDEN_SIZE],
    output_weights: &[i16; HALFKP_HIDDEN_SIZE * 2],
    output_bias: i32,
) -> i32 {
    let output = (output_bias as i64) + output_dot_sum_scalar(mover_acc, opp_acc, output_weights);
    round_and_clamp_output(output)
}

/// Runtime-dispatched output-layer dot product (AVX2 on supported `x86_64`, scalar fallback otherwise).
#[inline]
pub fn output_dot_sum(
    mover_acc: &[i32; HALFKP_HIDDEN_SIZE],
    opp_acc: &[i32; HALFKP_HIDDEN_SIZE],
    output_weights: &[i16; HALFKP_HIDDEN_SIZE * 2],
) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU feature detection above confirmed AVX2 support on this x86_64 host.
        return unsafe { output_dot_sum_avx2(mover_acc, opp_acc, output_weights) };
    }
    output_dot_sum_scalar(mover_acc, opp_acc, output_weights)
}

/// Runtime-dispatched full output-layer evaluation (ClippedReLU + dot product + symmetric rounding).
#[inline]
pub fn evaluate_output_layer(
    mover_acc: &[i32; HALFKP_HIDDEN_SIZE],
    opp_acc: &[i32; HALFKP_HIDDEN_SIZE],
    output_weights: &[i16; HALFKP_HIDDEN_SIZE * 2],
    output_bias: i32,
) -> i32 {
    let output = (output_bias as i64) + output_dot_sum(mover_acc, opp_acc, output_weights);
    round_and_clamp_output(output)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn init_from_biases_avx2(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    biases: &[i16; HALFKP_HIDDEN_SIZE],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_storeu_si256,
    };

    let dst_ptr = dst.as_mut_ptr();
    let bias_ptr = biases.as_ptr();
    for offset in (0..HALFKP_HIDDEN_SIZE).step_by(8) {
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128` and `offset` steps by 8 (`0..=120`), so
        // `bias_ptr.add(offset)` has 8 readable `i16`s (16 B) and `dst_ptr.add(offset)` has
        // 8 writable `i32`s (32 B). Unaligned load/store avoids alignment UB.
        unsafe {
            let b_128 = _mm_loadu_si128(bias_ptr.add(offset) as *const __m128i);
            let b_256 = _mm256_cvtepi16_epi32(b_128);
            _mm256_storeu_si256(dst_ptr.add(offset) as *mut __m256i, b_256);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn add_weights_batch_avx2(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256,
    };

    let acc_ptr = acc.as_mut_ptr();

    // Process 128 i32 accumulators in two 64-element halves (8 YMM registers per half) so
    // the accumulator stays in registers across all feature rows instead of reloading/storing
    // `acc` on every feature.
    for half in 0..2 {
        let base = half * 64;
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `base` is 0 or 64, so `base + 0..64` is in
        // bounds for `acc` (64 `i32`s = 256 B). Unaligned loads avoid alignment UB.
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = unsafe {
            (
                _mm256_loadu_si256(acc_ptr.add(base) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 8) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 16) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 24) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 32) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 40) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 48) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 56) as *const __m256i),
            )
        };

        for &row in rows {
            let p = row.as_ptr();
            // SAFETY: Each `row` has length `HALFKP_HIDDEN_SIZE == 128`, so `base + 0..64`
            // (64 `i16`s = 128 B) is strictly in bounds. Unaligned loads avoid alignment UB.
            unsafe {
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base) as *const __m128i)),
                );
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 8) as *const __m128i)),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 16) as *const __m128i)),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 24) as *const __m128i)),
                );
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 32) as *const __m128i)),
                );
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 40) as *const __m128i)),
                );
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 48) as *const __m128i)),
                );
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 56) as *const __m128i)),
                );
            }
        }

        // SAFETY: `base + 0..64` is in bounds for `acc` (128 `i32`s); unaligned stores avoid UB.
        unsafe {
            _mm256_storeu_si256(acc_ptr.add(base) as *mut __m256i, a0);
            _mm256_storeu_si256(acc_ptr.add(base + 8) as *mut __m256i, a1);
            _mm256_storeu_si256(acc_ptr.add(base + 16) as *mut __m256i, a2);
            _mm256_storeu_si256(acc_ptr.add(base + 24) as *mut __m256i, a3);
            _mm256_storeu_si256(acc_ptr.add(base + 32) as *mut __m256i, a4);
            _mm256_storeu_si256(acc_ptr.add(base + 40) as *mut __m256i, a5);
            _mm256_storeu_si256(acc_ptr.add(base + 48) as *mut __m256i, a6);
            _mm256_storeu_si256(acc_ptr.add(base + 56) as *mut __m256i, a7);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn apply_delta_batches_avx2(
    acc: &mut [i32; HALFKP_HIDDEN_SIZE],
    add_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
    sub_rows: &[&[i16; HALFKP_HIDDEN_SIZE]],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let acc_ptr = acc.as_mut_ptr();

    for half in 0..2 {
        let base = half * 64;
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `base` is 0 or 64, so `base + 0..64` is in
        // bounds for `acc` (64 `i32`s = 256 B). Unaligned loads avoid alignment UB.
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = unsafe {
            (
                _mm256_loadu_si256(acc_ptr.add(base) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 8) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 16) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 24) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 32) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 40) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 48) as *const __m256i),
                _mm256_loadu_si256(acc_ptr.add(base + 56) as *const __m256i),
            )
        };

        for &row in add_rows {
            let p = row.as_ptr();
            // SAFETY: Each `row` has length `HALFKP_HIDDEN_SIZE == 128`, so `base + 0..64`
            // (64 `i16`s = 128 B) is strictly in bounds. Unaligned loads avoid alignment UB.
            unsafe {
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base) as *const __m128i)),
                );
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 8) as *const __m128i)),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 16) as *const __m128i)),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 24) as *const __m128i)),
                );
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 32) as *const __m128i)),
                );
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 40) as *const __m128i)),
                );
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 48) as *const __m128i)),
                );
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 56) as *const __m128i)),
                );
            }
        }

        for &row in sub_rows {
            let p = row.as_ptr();
            // SAFETY: Each `row` has length `HALFKP_HIDDEN_SIZE == 128`, so `base + 0..64`
            // (64 `i16`s = 128 B) is strictly in bounds. Unaligned loads avoid alignment UB.
            unsafe {
                a0 = _mm256_sub_epi32(
                    a0,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base) as *const __m128i)),
                );
                a1 = _mm256_sub_epi32(
                    a1,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 8) as *const __m128i)),
                );
                a2 = _mm256_sub_epi32(
                    a2,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 16) as *const __m128i)),
                );
                a3 = _mm256_sub_epi32(
                    a3,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 24) as *const __m128i)),
                );
                a4 = _mm256_sub_epi32(
                    a4,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 32) as *const __m128i)),
                );
                a5 = _mm256_sub_epi32(
                    a5,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 40) as *const __m128i)),
                );
                a6 = _mm256_sub_epi32(
                    a6,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 48) as *const __m128i)),
                );
                a7 = _mm256_sub_epi32(
                    a7,
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(base + 56) as *const __m128i)),
                );
            }
        }

        // SAFETY: `base + 0..64` is in bounds for `acc` (128 `i32`s); unaligned stores avoid UB.
        unsafe {
            _mm256_storeu_si256(acc_ptr.add(base) as *mut __m256i, a0);
            _mm256_storeu_si256(acc_ptr.add(base + 8) as *mut __m256i, a1);
            _mm256_storeu_si256(acc_ptr.add(base + 16) as *mut __m256i, a2);
            _mm256_storeu_si256(acc_ptr.add(base + 24) as *mut __m256i, a3);
            _mm256_storeu_si256(acc_ptr.add(base + 32) as *mut __m256i, a4);
            _mm256_storeu_si256(acc_ptr.add(base + 40) as *mut __m256i, a5);
            _mm256_storeu_si256(acc_ptr.add(base + 48) as *mut __m256i, a6);
            _mm256_storeu_si256(acc_ptr.add(base + 56) as *mut __m256i, a7);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn fused_sub1_add1_ptr_avx2(
    dst: *mut i32,
    src: *const i32,
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let s0_ptr = sub0.as_ptr();
    let a0_ptr = add0.as_ptr();
    for offset in (0..HALFKP_HIDDEN_SIZE).step_by(8) {
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `offset` steps by 8 (`0..=120`), caller guarantees
        // `src` and `dst` each span 128 `i32`s and are either disjoint or identical (`dst == src`),
        // and each 8-element lane is read before storing. Unaligned load/store avoids UB.
        unsafe {
            let v = _mm256_loadu_si256(src.add(offset) as *const __m256i);
            let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s0_ptr.add(offset) as *const __m128i));
            let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a0_ptr.add(offset) as *const __m128i));
            let res = _mm256_add_epi32(_mm256_sub_epi32(v, s0), a0);
            _mm256_storeu_si256(dst.add(offset) as *mut __m256i, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn fused_sub2_add2_ptr_avx2(
    dst: *mut i32,
    src: *const i32,
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let s0_ptr = sub0.as_ptr();
    let s1_ptr = sub1.as_ptr();
    let a0_ptr = add0.as_ptr();
    let a1_ptr = add1.as_ptr();
    for offset in (0..HALFKP_HIDDEN_SIZE).step_by(8) {
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `offset` steps by 8 (`0..=120`), caller guarantees
        // `src` and `dst` each span 128 `i32`s and are either disjoint or identical (`dst == src`),
        // and each 8-element lane is read before storing. Unaligned load/store avoids UB.
        unsafe {
            let v = _mm256_loadu_si256(src.add(offset) as *const __m256i);
            let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s0_ptr.add(offset) as *const __m128i));
            let s1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s1_ptr.add(offset) as *const __m128i));
            let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a0_ptr.add(offset) as *const __m128i));
            let a1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a1_ptr.add(offset) as *const __m128i));
            let res = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_sub_epi32(_mm256_sub_epi32(v, s0), s1), a0),
                a1,
            );
            _mm256_storeu_si256(dst.add(offset) as *mut __m256i, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn fused_sub2_add1_ptr_avx2(
    dst: *mut i32,
    src: *const i32,
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    sub1: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let s0_ptr = sub0.as_ptr();
    let s1_ptr = sub1.as_ptr();
    let a0_ptr = add0.as_ptr();
    for offset in (0..HALFKP_HIDDEN_SIZE).step_by(8) {
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `offset` steps by 8 (`0..=120`), caller guarantees
        // `src` and `dst` each span 128 `i32`s and are either disjoint or identical (`dst == src`),
        // and each 8-element lane is read before storing. Unaligned load/store avoids UB.
        unsafe {
            let v = _mm256_loadu_si256(src.add(offset) as *const __m256i);
            let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s0_ptr.add(offset) as *const __m128i));
            let s1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s1_ptr.add(offset) as *const __m128i));
            let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a0_ptr.add(offset) as *const __m128i));
            let res = _mm256_add_epi32(_mm256_sub_epi32(_mm256_sub_epi32(v, s0), s1), a0);
            _mm256_storeu_si256(dst.add(offset) as *mut __m256i, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn fused_sub1_add2_avx2(
    dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    src: &[i32; HALFKP_HIDDEN_SIZE],
    sub0: &[i16; HALFKP_HIDDEN_SIZE],
    add0: &[i16; HALFKP_HIDDEN_SIZE],
    add1: &[i16; HALFKP_HIDDEN_SIZE],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi16_epi32,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let s0_ptr = sub0.as_ptr();
    let a0_ptr = add0.as_ptr();
    let a1_ptr = add1.as_ptr();
    for offset in (0..HALFKP_HIDDEN_SIZE).step_by(8) {
        // SAFETY: `HALFKP_HIDDEN_SIZE == 128` and `offset` steps by 8 (`0..=120`), so every
        // 8-element access is strictly in bounds. Unaligned load/store avoids alignment UB.
        unsafe {
            let v = _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i);
            let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s0_ptr.add(offset) as *const __m128i));
            let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a0_ptr.add(offset) as *const __m128i));
            let a1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a1_ptr.add(offset) as *const __m128i));
            let res = _mm256_add_epi32(_mm256_add_epi32(_mm256_sub_epi32(v, s0), a0), a1);
            _mm256_storeu_si256(dst_ptr.add(offset) as *mut __m256i, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accumulate_half_dot_avx2(
    acc: &[i32; HALFKP_HIDDEN_SIZE],
    weights: *const i16,
    mut acc64: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi32_epi64,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16,
        _mm256_setzero_si256,
    };

    let zero = _mm256_setzero_si256();
    let max_act = _mm256_set1_epi16(HALFKP_ACTIVATION_MAX as i16);
    let acc_ptr = acc.as_ptr();

    // 128 elements = 2 blocks * 4 iterations * 16 elements.
    // Each `_mm256_madd_epi16` lane sums two products in [-2^28, 2^28), so 4 iterations stay
    // strictly within [-2^30, 2^30) (2x headroom below i32::MAX / above i32::MIN) before
    // widening to i64.
    for block in 0..2 {
        let mut acc32 = _mm256_setzero_si256();
        let block_base = block * 64;
        for step in 0..4 {
            let offset = block_base + step * 16;
            // SAFETY: `HALFKP_HIDDEN_SIZE == 128`, `offset` is in `{0, 16, ..., 112}`, so
            // `acc_ptr.add(offset)` has 16 readable `i32`s (64 bytes) and `weights.add(offset)`
            // has 16 readable `i16`s (32 bytes) guaranteed by the caller's 128-element slice.
            // Unaligned loads avoid alignment UB regardless of caller alignment.
            let (lo, hi, w_vec) = unsafe {
                let lo = _mm256_loadu_si256(acc_ptr.add(offset) as *const __m256i);
                let hi = _mm256_loadu_si256(acc_ptr.add(offset + 8) as *const __m256i);
                let w_vec = _mm256_loadu_si256(weights.add(offset) as *const __m256i);
                (lo, hi, w_vec)
            };

            // Signed saturation to i16 preserves exact clamp semantics for every i32 value
            // because values < 0 remain <= 0 (-> 0) and values > 4096 remain >= 4097 (-> 4096).
            // Permute 0xD8 restores sequential [0..16] order after in-lane `_mm256_packs_epi32`.
            let packed = _mm256_packs_epi32(lo, hi);
            let clamped = _mm256_min_epi16(_mm256_max_epi16(packed, zero), max_act);
            let ordered = _mm256_permute4x64_epi64::<0xD8>(clamped);
            let prod = _mm256_madd_epi16(ordered, w_vec);
            acc32 = _mm256_add_epi32(acc32, prod);
        }

        let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc32));
        let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc32));
        acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo64, hi64));
    }

    acc64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn output_dot_sum_avx2(
    mover_acc: &[i32; HALFKP_HIDDEN_SIZE],
    opp_acc: &[i32; HALFKP_HIDDEN_SIZE],
    output_weights: &[i16; HALFKP_HIDDEN_SIZE * 2],
) -> i64 {
    use std::arch::x86_64::{
        _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_setzero_si256,
    };

    let mut acc64 = _mm256_setzero_si256();
    // SAFETY: `output_weights` has `HALFKP_HIDDEN_SIZE * 2 == 256` elements, so both
    // `[0..128]` and `[128..256]` are valid 128-element slices, and AVX2 is active.
    unsafe {
        acc64 = accumulate_half_dot_avx2(mover_acc, output_weights.as_ptr(), acc64);
        acc64 = accumulate_half_dot_avx2(
            opp_acc,
            output_weights.as_ptr().add(HALFKP_HIDDEN_SIZE),
            acc64,
        );
    }

    let hi128 = _mm256_extracti128_si256::<1>(acc64);
    let lo128 = _mm256_castsi256_si128(acc64);
    let sum128 = _mm_add_epi64(lo128, hi128);
    let sum_hi = _mm_unpackhi_epi64(sum128, sum128);
    _mm_cvtsi128_si64(_mm_add_epi64(sum128, sum_hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }
        fn next_i16(&mut self) -> i16 {
            (self.next_u64() >> 48) as i16
        }
        fn next_i32_range(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (hi as i64 - lo as i64 + 1) as u64;
            (lo as i64 + (self.next_u64() % span) as i64) as i32
        }
    }

    #[test]
    fn output_dot_product_matches_scalar_on_random_and_extreme_boundary_weights() {
        let mut rng = Lcg(0xDEAD_BEEF_CAFE_BABE);

        // 1. Random accumulators spanning negative, linear [0, 4096], and upper-saturated regions
        for _ in 0..200 {
            let mut mover = [0i32; HALFKP_HIDDEN_SIZE];
            let mut opp = [0i32; HALFKP_HIDDEN_SIZE];
            let mut weights = [0i16; HALFKP_HIDDEN_SIZE * 2];
            for i in 0..HALFKP_HIDDEN_SIZE {
                mover[i] = rng.next_i32_range(-100_000, 100_000);
                opp[i] = rng.next_i32_range(-100_000, 100_000);
                weights[i] = rng.next_i16();
                weights[HALFKP_HIDDEN_SIZE + i] = rng.next_i16();
            }
            let bias = rng.next_i32_range(-10_000_000, 10_000_000);
            assert_eq!(
                output_dot_sum(&mover, &opp, &weights),
                output_dot_sum_scalar(&mover, &opp, &weights)
            );
            assert_eq!(
                evaluate_output_layer(&mover, &opp, &weights, bias),
                evaluate_output_layer_scalar(&mover, &opp, &weights, bias)
            );
        }

        // 2. Extreme overflow-stress cases: all saturated at 4096 with ±32767 and i16::MIN (-32768)
        for &w in &[i16::MAX, -i16::MAX, i16::MIN, 0, 1, -1] {
            let mover = [i32::MAX; HALFKP_HIDDEN_SIZE];
            let opp = [HALFKP_ACTIVATION_MAX; HALFKP_HIDDEN_SIZE];
            let weights = [w; HALFKP_HIDDEN_SIZE * 2];
            let expected_dot = output_dot_sum_scalar(&mover, &opp, &weights);
            assert_eq!(output_dot_sum(&mover, &opp, &weights), expected_dot);
            assert_eq!(
                evaluate_output_layer(&mover, &opp, &weights, i32::MAX),
                evaluate_output_layer_scalar(&mover, &opp, &weights, i32::MAX)
            );
            assert_eq!(
                evaluate_output_layer(&mover, &opp, &weights, i32::MIN),
                evaluate_output_layer_scalar(&mover, &opp, &weights, i32::MIN)
            );
        }

        // 3. Clamping & i16-saturation boundary values across every lane position
        let edge_vals = [
            i32::MIN,
            -1_000_000,
            -32_769,
            -32_768,
            -32_767,
            -1,
            0,
            1,
            4095,
            4096,
            4097,
            32_767,
            32_768,
            1_000_000,
            i32::MAX,
        ];
        for shift in 0..16 {
            let mut mover = [0i32; HALFKP_HIDDEN_SIZE];
            let mut opp = [0i32; HALFKP_HIDDEN_SIZE];
            let mut weights = [0i16; HALFKP_HIDDEN_SIZE * 2];
            for i in 0..HALFKP_HIDDEN_SIZE {
                mover[i] = edge_vals[(i + shift) % edge_vals.len()];
                opp[i] = edge_vals[(i * 3 + shift) % edge_vals.len()];
                weights[i] = if (i + shift) % 2 == 0 {
                    i16::MAX
                } else {
                    -i16::MAX
                };
                weights[HALFKP_HIDDEN_SIZE + i] = if (i + shift) % 3 == 0 {
                    i16::MIN
                } else {
                    (i as i16) * 197 - 12_345
                };
            }
            assert_eq!(
                output_dot_sum(&mover, &opp, &weights),
                output_dot_sum_scalar(&mover, &opp, &weights)
            );
        }

        // 4. Exact positive & negative half-tie symmetric rounding boundaries
        let half = (HALFKP_OUTPUT_DIVISOR / 2) as i32; // 2_097_152
        let zero_acc = [0i32; HALFKP_HIDDEN_SIZE];
        let zero_w = [0i16; HALFKP_HIDDEN_SIZE * 2];
        assert_eq!(
            evaluate_output_layer(&zero_acc, &zero_acc, &zero_w, half),
            1
        );
        assert_eq!(
            evaluate_output_layer(&zero_acc, &zero_acc, &zero_w, half - 1),
            0
        );
        assert_eq!(
            evaluate_output_layer(&zero_acc, &zero_acc, &zero_w, -half),
            -1
        );
        assert_eq!(
            evaluate_output_layer(&zero_acc, &zero_acc, &zero_w, -(half - 1)),
            0
        );
        // Same half-tie triggered via actual dot-product lanes (4096 * (-512) = -2_097_152)
        let mut tie_mover = [0i32; HALFKP_HIDDEN_SIZE];
        let mut tie_w = [0i16; HALFKP_HIDDEN_SIZE * 2];
        for lane in [0, 3, 4, 7, 8, 11, 15, 63, 64, 127] {
            tie_mover.fill(0);
            tie_w.fill(0);
            tie_mover[lane] = 4096;
            tie_w[lane] = -512;
            assert_eq!(evaluate_output_layer(&tie_mover, &zero_acc, &tie_w, 0), -1);
            assert_eq!(evaluate_output_layer(&tie_mover, &zero_acc, &tie_w, 1), 0);
            tie_w[lane] = 512;
            assert_eq!(evaluate_output_layer(&tie_mover, &zero_acc, &tie_w, 0), 1);
            assert_eq!(evaluate_output_layer(&tie_mover, &zero_acc, &tie_w, -1), 0);
        }
    }

    #[test]
    fn full_refresh_kernels_match_scalar_on_random_and_boundary_weights() {
        let mut rng = Lcg(0x1357_9BDF_2468_ACE0);

        // 1. init_from_biases parity (including extreme i16::MIN / i16::MAX)
        let mut biases = [0i16; HALFKP_HIDDEN_SIZE];
        for (i, b) in biases.iter_mut().enumerate() {
            *b = match i % 5 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -i16::MAX,
                3 => 0,
                _ => rng.next_i16(),
            };
        }
        let mut simd_acc = [999i32; HALFKP_HIDDEN_SIZE];
        let mut scalar_acc = [999i32; HALFKP_HIDDEN_SIZE];
        init_from_biases(&mut simd_acc, &biases);
        init_from_biases_scalar(&mut scalar_acc, &biases);
        assert_eq!(simd_acc, scalar_acc);

        // 2. Batch add_weights_batch parity (empty, single, 7, 40-piece Shogi count, 45)
        let mut rows_storage = vec![[0i16; HALFKP_HIDDEN_SIZE]; 45];
        for (r_idx, row) in rows_storage.iter_mut().enumerate() {
            for (i, w) in row.iter_mut().enumerate() {
                *w = if r_idx == 0 {
                    i16::MAX
                } else if r_idx == 1 {
                    i16::MIN
                } else if r_idx == 2 {
                    -i16::MAX
                } else {
                    rng.next_i16().wrapping_add(i as i16)
                };
            }
        }
        for &count in &[0usize, 1, 7, 40, 45] {
            let mut b_simd = [0i32; HALFKP_HIDDEN_SIZE];
            let mut b_scalar = [0i32; HALFKP_HIDDEN_SIZE];
            init_from_biases(&mut b_simd, &biases);
            init_from_biases_scalar(&mut b_scalar, &biases);
            let refs: Vec<&[i16; HALFKP_HIDDEN_SIZE]> = rows_storage[..count].iter().collect();
            add_weights_batch(&mut b_simd, &refs);
            add_weights_batch_scalar(&mut b_scalar, &refs);
            assert_eq!(b_simd, b_scalar, "batch mismatch for count={count}");
        }

        // 3. Intentionally unaligned (+1 element offset) pointers for full refresh & dot product
        let mut unaligned_acc_simd = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut unaligned_acc_scalar = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut unaligned_opp = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut unaligned_bias = [0i16; HALFKP_HIDDEN_SIZE + 1];
        let mut unaligned_row = [0i16; HALFKP_HIDDEN_SIZE + 1];
        let mut unaligned_out_w = [0i16; HALFKP_HIDDEN_SIZE * 2 + 1];
        for i in 0..=HALFKP_HIDDEN_SIZE {
            unaligned_opp[i] = rng.next_i32_range(-20_000, 20_000);
            unaligned_bias[i] = rng.next_i16();
            unaligned_row[i] = rng.next_i16();
        }
        for w in &mut unaligned_out_w {
            *w = rng.next_i16();
        }
        let dst_simd: &mut [i32; HALFKP_HIDDEN_SIZE] =
            (&mut unaligned_acc_simd[1..]).try_into().unwrap();
        let dst_scalar: &mut [i32; HALFKP_HIDDEN_SIZE] =
            (&mut unaligned_acc_scalar[1..]).try_into().unwrap();
        let bias_ref: &[i16; HALFKP_HIDDEN_SIZE] = (&unaligned_bias[1..]).try_into().unwrap();
        let row_ref: &[i16; HALFKP_HIDDEN_SIZE] = (&unaligned_row[1..]).try_into().unwrap();
        let opp_ref: &[i32; HALFKP_HIDDEN_SIZE] = (&unaligned_opp[1..]).try_into().unwrap();
        let out_w_ref: &[i16; HALFKP_HIDDEN_SIZE * 2] = (&unaligned_out_w[1..]).try_into().unwrap();

        init_from_biases(dst_simd, bias_ref);
        init_from_biases_scalar(dst_scalar, bias_ref);
        assert_eq!(dst_simd, dst_scalar);

        let batch = [row_ref, bias_ref, row_ref];
        add_weights_batch(dst_simd, &batch);
        add_weights_batch_scalar(dst_scalar, &batch);
        assert_eq!(dst_simd, dst_scalar);

        assert_eq!(
            output_dot_sum(dst_simd, opp_ref, out_w_ref),
            output_dot_sum_scalar(dst_scalar, opp_ref, out_w_ref)
        );
        assert_eq!(
            evaluate_output_layer(dst_simd, opp_ref, out_w_ref, -123_456),
            evaluate_output_layer_scalar(dst_scalar, opp_ref, out_w_ref, -123_456)
        );
    }

    #[test]
    fn fused_delta_kernels_match_scalar_including_unaligned_and_extreme_values() {
        let mut rng = Lcg(0xCAFE_0123_4567_89AB);

        let mut src_buf = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut dst_simd_buf = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut dst_scalar_buf = [0i32; HALFKP_HIDDEN_SIZE + 1];
        let mut sub0_buf = [0i16; HALFKP_HIDDEN_SIZE + 1];
        let mut sub1_buf = [0i16; HALFKP_HIDDEN_SIZE + 1];
        let mut add0_buf = [0i16; HALFKP_HIDDEN_SIZE + 1];
        let mut add1_buf = [0i16; HALFKP_HIDDEN_SIZE + 1];

        for iter in 0..32 {
            for i in 0..=HALFKP_HIDDEN_SIZE {
                src_buf[i] = if iter == 0 {
                    match i % 4 {
                        0 => i32::MAX,
                        1 => i32::MIN,
                        2 => 0,
                        _ => -4096,
                    }
                } else {
                    rng.next_i32_range(-500_000, 500_000)
                };
                sub0_buf[i] = if iter == 0 { i16::MAX } else { rng.next_i16() };
                sub1_buf[i] = if iter == 0 { i16::MIN } else { rng.next_i16() };
                add0_buf[i] = if iter == 0 { -i16::MAX } else { rng.next_i16() };
                add1_buf[i] = if iter == 0 { i16::MIN } else { rng.next_i16() };
            }

            // Offset by 1 element on odd iterations to exercise intentionally unaligned pointers
            let off = iter % 2;
            let src: &[i32; HALFKP_HIDDEN_SIZE] =
                src_buf[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap();
            let sub0: &[i16; HALFKP_HIDDEN_SIZE] =
                sub0_buf[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap();
            let sub1: &[i16; HALFKP_HIDDEN_SIZE] =
                sub1_buf[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap();
            let add0: &[i16; HALFKP_HIDDEN_SIZE] =
                add0_buf[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap();
            let add1: &[i16; HALFKP_HIDDEN_SIZE] =
                add1_buf[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap();

            let dst_simd: &mut [i32; HALFKP_HIDDEN_SIZE] = (&mut dst_simd_buf
                [off..off + HALFKP_HIDDEN_SIZE])
                .try_into()
                .unwrap();
            let dst_scalar: &mut [i32; HALFKP_HIDDEN_SIZE] = (&mut dst_scalar_buf
                [off..off + HALFKP_HIDDEN_SIZE])
                .try_into()
                .unwrap();

            fused_sub1_add1(dst_simd, src, sub0, add0);
            fused_sub1_add1_scalar(dst_scalar, src, sub0, add0);
            assert_eq!(dst_simd, dst_scalar, "fused_sub1_add1 iter={iter}");

            fused_sub2_add2(dst_simd, src, sub0, sub1, add0, add1);
            fused_sub2_add2_scalar(dst_scalar, src, sub0, sub1, add0, add1);
            assert_eq!(dst_simd, dst_scalar, "fused_sub2_add2 iter={iter}");

            fused_sub2_add1(dst_simd, src, sub0, sub1, add0);
            fused_sub2_add1_scalar(dst_scalar, src, sub0, sub1, add0);
            assert_eq!(dst_simd, dst_scalar, "fused_sub2_add1 iter={iter}");

            fused_sub1_add2(dst_simd, src, sub0, add0, add1);
            fused_sub1_add2_scalar(dst_scalar, src, sub0, add0, add1);
            assert_eq!(dst_simd, dst_scalar, "fused_sub1_add2 iter={iter}");

            // In-place variants
            *dst_simd = *src;
            *dst_scalar = *src;
            fused_sub1_add1_in_place(dst_simd, sub0, add0);
            fused_sub1_add1_in_place_scalar(dst_scalar, sub0, add0);
            assert_eq!(dst_simd, dst_scalar, "fused_sub1_add1_in_place iter={iter}");

            *dst_simd = *src;
            *dst_scalar = *src;
            fused_sub2_add2_in_place(dst_simd, sub0, sub1, add0, add1);
            fused_sub2_add2_in_place_scalar(dst_scalar, sub0, sub1, add0, add1);
            assert_eq!(dst_simd, dst_scalar, "fused_sub2_add2_in_place iter={iter}");

            *dst_simd = *src;
            *dst_scalar = *src;
            fused_sub2_add1_in_place(dst_simd, sub0, sub1, add0);
            fused_sub2_add1_in_place_scalar(dst_scalar, sub0, sub1, add0);
            assert_eq!(dst_simd, dst_scalar, "fused_sub2_add1_in_place iter={iter}");
        }
    }

    #[test]
    fn apply_delta_batches_matches_scalar_on_mixed_empty_unaligned_and_extreme_values() {
        let mut rng = Lcg(0xF1AA_7AB1_E012_3456);
        let mut add_storage = vec![[0i16; HALFKP_HIDDEN_SIZE + 1]; 40];
        let mut sub_storage = vec![[0i16; HALFKP_HIDDEN_SIZE + 1]; 40];
        for (r_idx, row) in add_storage.iter_mut().enumerate() {
            for (i, w) in row.iter_mut().enumerate() {
                *w = match r_idx {
                    0 => i16::MAX,
                    1 => i16::MIN,
                    2 => -i16::MAX,
                    _ => rng.next_i16().wrapping_add(i as i16),
                };
            }
        }
        for (r_idx, row) in sub_storage.iter_mut().enumerate() {
            for (i, w) in row.iter_mut().enumerate() {
                *w = match r_idx {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -i16::MAX,
                    _ => rng.next_i16().wrapping_sub(i as i16),
                };
            }
        }

        let cases = [
            (0usize, 0usize, 0usize),
            (1, 0, 0),
            (0, 1, 1),
            (1, 1, 0),
            (5, 3, 1),
            (3, 7, 0),
            (16, 16, 1),
            (40, 40, 0),
            (39, 40, 1),
        ];

        let mut base_buf = [0i32; HALFKP_HIDDEN_SIZE + 1];
        for (case_idx, &(add_n, sub_n, off)) in cases.iter().enumerate() {
            for (i, v) in base_buf.iter_mut().enumerate() {
                *v = if case_idx % 2 == 0 {
                    match i % 4 {
                        0 => i32::MAX,
                        1 => i32::MIN,
                        2 => 0,
                        _ => -4096,
                    }
                } else {
                    rng.next_i32_range(-500_000, 500_000)
                };
            }

            let mut simd_buf = base_buf;
            let mut scalar_buf = base_buf;
            let add_refs: Vec<&[i16; HALFKP_HIDDEN_SIZE]> = add_storage[..add_n]
                .iter()
                .map(|r| r[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap())
                .collect();
            let sub_refs: Vec<&[i16; HALFKP_HIDDEN_SIZE]> = sub_storage[..sub_n]
                .iter()
                .map(|r| r[off..off + HALFKP_HIDDEN_SIZE].try_into().unwrap())
                .collect();
            let acc_simd: &mut [i32; HALFKP_HIDDEN_SIZE] = (&mut simd_buf
                [off..off + HALFKP_HIDDEN_SIZE])
                .try_into()
                .unwrap();
            let acc_scalar: &mut [i32; HALFKP_HIDDEN_SIZE] = (&mut scalar_buf
                [off..off + HALFKP_HIDDEN_SIZE])
                .try_into()
                .unwrap();

            apply_delta_batches(acc_simd, &add_refs, &sub_refs);
            apply_delta_batches_scalar(acc_scalar, &add_refs, &sub_refs);
            assert_eq!(
                acc_simd, acc_scalar,
                "apply_delta_batches mismatch for add_n={add_n}, sub_n={sub_n}, off={off}"
            );
        }
    }
}
