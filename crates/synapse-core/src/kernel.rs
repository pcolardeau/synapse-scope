//! Matrix multiply on the file's compressed weights.
//!
//! The input vector is rounded to `i8` in blocks of 32 first, so the inner loop is whole numbers.

#[cfg(target_arch = "wasm32")]
mod simd;

#[cfg(target_arch = "wasm32")]
use simd::{dot_4_bit, dot_8_bit};
#[cfg(not(target_arch = "wasm32"))]
use {scalar_dot_4_bit as dot_4_bit, scalar_dot_8_bit as dot_8_bit};

/// Values in every compressed block.
pub(crate) const BLOCK: usize = 32;
/// `f16` scale, `f16` minimum, 32 values of 4 bits. The low halves hold values 0 to 15.
pub(crate) const Q4_1_BYTES: usize = 20;
/// `f16` scale, 32 `i8`.
pub(crate) const Q8_0_BYTES: usize = 34;

/// Every `f16` as an `f32`, looked up by its bits.
#[derive(Debug)]
pub(crate) struct HalfTable(Vec<f32>);

impl HalfTable {
    pub fn new() -> Self {
        Self((0..=u16::MAX).map(half_to_f32).collect())
    }

    fn read(&self, bytes: [u8; 2]) -> f32 {
        self.0[usize::from(u16::from_le_bytes(bytes))]
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023) / 1024.0;
    sign * match exponent {
        0 => fraction * 2f32.powi(-14),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction) * 2f32.powi(exponent - 15),
    }
}

/// A vector rounded to `i8`, with a scale for each block.
#[derive(Debug, Default)]
pub(crate) struct Rounded {
    values: Vec<[i8; BLOCK]>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}

impl Rounded {
    /// Replaces the contents. The length of `x` must be a multiple of 32.
    pub fn set(&mut self, x: &[f32]) {
        let (blocks, rest) = x.as_chunks::<BLOCK>();
        debug_assert!(rest.is_empty());
        self.values.clear();
        self.scales.clear();
        self.sums.clear();
        for block in blocks {
            let largest = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = largest / 127.0;
            let values = if scale > 0.0 {
                block.map(|v| (v / scale).round_ties_even() as i8)
            } else {
                [0; BLOCK]
            };
            self.sums.push(values.iter().map(|&v| i32::from(v)).sum());
            self.values.push(values);
            self.scales.push(scale);
        }
    }
}

/// Native code uses the scalar versions, which the compiler vectorizes. The SIMD versions must
/// return exactly the same numbers.
#[cfg(any(test, not(target_arch = "wasm32")))]
fn scalar_dot_4_bit(packed: &[u8; 16], x: &[i8; BLOCK]) -> i32 {
    let (low, high) = x.split_at(16);
    let mut sum = 0;
    for i in 0..16 {
        sum += i32::from(packed[i] & 15) * i32::from(low[i]);
        sum += i32::from(packed[i] >> 4) * i32::from(high[i]);
    }
    sum
}

#[cfg(any(test, not(target_arch = "wasm32")))]
fn scalar_dot_8_bit(weights: &[i8; BLOCK], x: &[i8; BLOCK]) -> i32 {
    weights
        .iter()
        .zip(x)
        .map(|(&w, &x)| i32::from(w) * i32::from(x))
        .sum()
}

/// `out = matrix * x`, for a matrix of Q4_1 rows.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
pub(crate) fn multiply_q4_1(out: &mut [f32], matrix: &[u8], x: &Rounded, half: &HalfTable) {
    let (blocks, _) = matrix.as_chunks::<Q4_1_BYTES>();
    debug_assert_eq!(blocks.len(), out.len() * x.values.len());
    for (y, row) in out.iter_mut().zip(blocks.chunks_exact(x.values.len())) {
        *y = 0.0;
        for (((block, values), scale), &sum) in
            row.iter().zip(&x.values).zip(&x.scales).zip(&x.sums)
        {
            let [d0, d1, m0, m1, packed @ ..] = block;
            let (step, minimum) = (half.read([*d0, *d1]), half.read([*m0, *m1]));
            *y += scale * (step * dot_4_bit(packed, values) as f32 + minimum * sum as f32);
        }
    }
}

/// `out = matrix * x`, for a matrix of Q8_0 rows.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
pub(crate) fn multiply_q8_0(out: &mut [f32], matrix: &[u8], x: &Rounded, half: &HalfTable) {
    let (blocks, _) = matrix.as_chunks::<Q8_0_BYTES>();
    debug_assert_eq!(blocks.len(), out.len() * x.values.len());
    for (y, row) in out.iter_mut().zip(blocks.chunks_exact(x.values.len())) {
        *y = 0.0;
        for ((block, values), scale) in row.iter().zip(&x.values).zip(&x.scales) {
            let [d0, d1, weights @ ..] = block;
            *y += scale
                * half.read([*d0, *d1])
                * dot_8_bit(&weights.map(u8::cast_signed), values) as f32;
        }
    }
}

/// For each `u`, `out = transposed matrix * u`, for a matrix of Q4_1 rows. Exact weights are used
/// here, with no rounding of `u`.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
pub(crate) fn multiply_back_q4_1<const N: usize, const ROWS: usize, const COLUMNS: usize>(
    out: &mut [[f32; COLUMNS]; N],
    matrix: &[u8],
    u: &[[f32; ROWS]; N],
    half: &HalfTable,
) {
    let (blocks, _) = matrix.as_chunks::<Q4_1_BYTES>();
    debug_assert_eq!(blocks.len(), ROWS * COLUMNS / BLOCK);
    *out = [[0.0; COLUMNS]; N];
    for (row, blocks) in blocks.chunks_exact(COLUMNS / BLOCK).enumerate() {
        for (column, block) in blocks.iter().enumerate() {
            let [d0, d1, m0, m1, packed @ ..] = block;
            let (step, minimum) = (half.read([*d0, *d1]), half.read([*m0, *m1]));
            let mut weights = [0f32; BLOCK];
            let (low, high) = weights.split_at_mut(16);
            for i in 0..16 {
                low[i] = f32::from(packed[i] & 15) * step + minimum;
                high[i] = f32::from(packed[i] >> 4) * step + minimum;
            }
            for (out, u) in out.iter_mut().zip(u) {
                let out = &mut out.as_chunks_mut::<BLOCK>().0[column];
                for (y, w) in out.iter_mut().zip(&weights) {
                    *y += u[row] * w;
                }
            }
        }
    }
}

/// Unpacks one Q8_0 row.
pub(crate) fn unpack_q8_0(out: &mut [f32], row: &[u8], half: &HalfTable) {
    let (blocks, _) = row.as_chunks::<Q8_0_BYTES>();
    for (out, block) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks) {
        let [d0, d1, weights @ ..] = block;
        let scale = half.read([*d0, *d1]);
        for (y, w) in out.iter_mut().zip(weights) {
            *y = scale * f32::from(w.cast_signed());
        }
    }
}

/// One value from a Q4_1 row.
pub(crate) fn value_q4_1(row: &[u8], column: usize, half: &HalfTable) -> f32 {
    let (blocks, _) = row.as_chunks::<Q4_1_BYTES>();
    let [d0, d1, m0, m1, packed @ ..] = &blocks[column / BLOCK];
    let at = column % BLOCK;
    let byte = packed[at % 16];
    let level = if at < 16 { byte & 15 } else { byte >> 4 };
    half.read([*d0, *d1]) * f32::from(level) + half.read([*m0, *m1])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// A repeatable stream of numbers.
    fn random(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    /// In a browser this compares SIMD with scalar. Natively both sides are the same code.
    #[test]
    fn whole_number_products_are_identical() {
        let mut next = random(11);
        for case in 0..20_000 {
            // The first cases are the extremes, where an overflow would show.
            let mut byte = || match case {
                0 => 0x80,
                1 => 0x7F,
                2 => 0xFF,
                _ => next() as u8,
            };
            let packed = std::array::from_fn(|_| byte());
            let weights = std::array::from_fn(|_| byte().cast_signed());
            let x = std::array::from_fn(|_| byte().cast_signed());
            assert_eq!(dot_4_bit(&packed, &x), scalar_dot_4_bit(&packed, &x));
            assert_eq!(dot_8_bit(&weights, &x), scalar_dot_8_bit(&weights, &x));
        }
    }

    #[test]
    fn half_floats_unpack() {
        for (bits, value) in [
            (0x0000, 0.0),
            (0x3C00, 1.0),
            (0xC000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7BFF, 65504.0),
            (0x0001, 2f32.powi(-24)),
            (0x03FF, 1023.0 * 2f32.powi(-24)),
        ] {
            assert_eq!(half_to_f32(bits), value, "{bits:#06x}");
        }
        assert!(half_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn rounding_is_to_even_and_zero_stays_zero() {
        let mut x = [0f32; 64];
        x[0] = 127.0;
        x[1] = 2.5;
        x[2] = 3.5;
        x[3] = -2.5;
        let mut rounded = Rounded::default();
        rounded.set(&x);
        assert_eq!(rounded.scales, [1.0, 0.0]);
        assert_eq!(rounded.values[0][..4], [127, 2, 4, -2]);
        assert_eq!(rounded.sums, [131, 0]);
    }

    #[test]
    fn four_bit_values_are_in_the_right_order() {
        // Scale 1, minimum 0. Low halves count 0 to 15, high halves are all 1.
        let mut block = vec![0x00, 0x3C, 0, 0];
        block.extend((0..16).map(|i| i | 0x10));
        let half = HalfTable::new();
        let values: Vec<f32> = (0..32).map(|i| value_q4_1(&block, i, &half)).collect();
        let expected: Vec<f32> = (0..16u8).map(f32::from).chain([1.0; 16]).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn multiplying_back_agrees_with_unpacked_weights() {
        const ROWS: usize = 4;
        const COLUMNS: usize = 64;
        let half = HalfTable::new();
        let mut next = random(5);
        let mut matrix = Vec::new();
        for _ in 0..ROWS * COLUMNS / BLOCK {
            matrix.extend([0x00, 0x2E, 0x00, 0xB8]);
            matrix.extend((0..16).map(|_| next() as u8));
        }
        let u = [[1.0, -2.0, 0.5, 0.0], [0.0, 0.0, 0.0, 3.0]];
        let mut out = [[0f32; COLUMNS]; 2];
        multiply_back_q4_1(&mut out, &matrix, &u, &half);
        let rows: Vec<&[u8]> = matrix.chunks(matrix.len() / ROWS).collect();
        for (out, u) in out.iter().zip(&u) {
            for (column, y) in out.iter().enumerate() {
                let terms = rows.iter().zip(u);
                let direct: f32 = terms.map(|(r, u)| value_q4_1(r, column, &half) * u).sum();
                assert!((y - direct).abs() < 1e-5, "{y} {direct}");
            }
        }
    }

    #[test]
    fn multiply_agrees_with_unpacked_weights() {
        let half = HalfTable::new();
        let mut next = random(7);
        let (rows, columns) = (5, 96);
        for case in 0..50 {
            let mut q4 = Vec::new();
            let mut q8 = Vec::new();
            for _ in 0..rows * columns / BLOCK {
                q4.extend([0x00, 0x2E, 0x00, 0xB8]); // about 0.09 and -0.5
                q4.extend((0..16).map(|_| next() as u8));
                q8.extend([0x00, 0x1C]);
                q8.extend((0..32).map(|_| next() as u8));
            }
            // Whole numbers with a largest value of 127, so rounding the input loses nothing.
            let x: Vec<f32> = (0..columns)
                .map(|i| {
                    if i % 32 == 0 {
                        127.0
                    } else {
                        (next() % 255) as f32 - 127.0
                    }
                })
                .collect();
            let mut rounded = Rounded::default();
            rounded.set(&x);
            let mut out = vec![0.0; rows];
            multiply_q4_1(&mut out, &q4, &rounded, &half);
            for (r, y) in out.iter().enumerate() {
                let row = &q4[r * columns / 32 * Q4_1_BYTES..][..columns / 32 * Q4_1_BYTES];
                let direct: f32 = (0..columns).map(|c| value_q4_1(row, c, &half) * x[c]).sum();
                assert!((y - direct).abs() < 0.05, "case {case}: {y} {direct}");
            }
            multiply_q8_0(&mut out, &q8, &rounded, &half);
            for (r, y) in out.iter().enumerate() {
                let row = &q8[r * columns / 32 * Q8_0_BYTES..][..columns / 32 * Q8_0_BYTES];
                let mut weights = vec![0.0; columns];
                unpack_q8_0(&mut weights, row, &half);
                let direct: f32 = weights.iter().zip(&x).map(|(w, x)| w * x).sum();
                assert!((y - direct).abs() < 0.05, "case {case}: {y} {direct}");
            }
        }
    }
}
