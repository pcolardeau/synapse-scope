//! The whole-number dot products with WebAssembly SIMD. The only `unsafe` code in the project.
//!
//! Every load reads 16 bytes from an array that is at least that long at the given offset, and
//! WebAssembly loads need no alignment. The sums cannot overflow: 32 products of at most
//! 128 * 128 fit easily in an `i32`.

use std::arch::wasm32::*;

use super::BLOCK;

#[inline]
#[target_feature(enable = "simd128")]
fn load(bytes: &[u8; 16]) -> v128 {
    // SAFETY: the reference covers exactly the 16 bytes that are read.
    unsafe { v128_load(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "simd128")]
fn halves(bytes: &[i8; BLOCK]) -> (v128, v128) {
    // SAFETY: the reference covers 32 bytes, and these read bytes 0 to 15 and 16 to 31.
    unsafe {
        let start = bytes.as_ptr();
        (v128_load(start.cast()), v128_load(start.add(16).cast()))
    }
}

/// Four partial sums of the products of 16 pairs of `i8`.
#[inline]
#[target_feature(enable = "simd128")]
fn products(a: v128, b: v128) -> v128 {
    i32x4_add(
        i32x4_dot_i16x8(i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(b)),
        i32x4_dot_i16x8(i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(b)),
    )
}

#[inline]
#[target_feature(enable = "simd128")]
fn total(x: v128) -> i32 {
    i32x4_extract_lane::<0>(x)
        + i32x4_extract_lane::<1>(x)
        + i32x4_extract_lane::<2>(x)
        + i32x4_extract_lane::<3>(x)
}

#[inline]
#[target_feature(enable = "simd128")]
pub(super) fn dot_4_bit(packed: &[u8; 16], x: &[i8; BLOCK]) -> i32 {
    let packed = load(packed);
    let (first, second) = halves(x);
    let low = v128_and(packed, u8x16_splat(15));
    let high = u8x16_shr(packed, 4);
    total(i32x4_add(products(low, first), products(high, second)))
}

#[inline]
#[target_feature(enable = "simd128")]
pub(super) fn dot_8_bit(weights: &[i8; BLOCK], x: &[i8; BLOCK]) -> i32 {
    let (a, b) = halves(weights);
    let (first, second) = halves(x);
    total(i32x4_add(products(a, first), products(b, second)))
}
