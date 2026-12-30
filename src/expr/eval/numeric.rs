/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numerical operations shared by atom families.

use super::{Array, affine::arr_to_dense};

pub(crate) fn eval_elementwise(a: Array, f: impl Fn(f64) -> f64) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(f(v)),
        Array::Dense(m) => Array::Dense(m.map(f)),
        a @ Array::Sparse(_) => Array::Dense(arr_to_dense(a).map(f)),
    }
}

pub(crate) fn stored_values(a: &Array) -> &[f64] {
    match a {
        Array::Scalar(v) => std::slice::from_ref(v),
        Array::Dense(m) => m.as_slice(),
        Array::Sparse(m) => m.values(),
    }
}

pub(crate) fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut largest = 0.0_f64;
    for value in values {
        // f64::max would silently discard a NaN entry.
        if value.is_nan() {
            return f64::NAN;
        }
        largest = largest.max(value.abs());
    }
    largest
}

// The sum of squares is (sum + residual) * scale^2. Keep the low bits
// separate for division to avoid rounding the numerator twice.
pub(crate) struct ScaledSquares {
    pub(crate) sum: f64,
    pub(crate) residual: f64,
    pub(crate) scale: f64,
}

// Return the rounded sum and its lost low bits (FastTwoSum).
fn add_with_error(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let error = if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    };
    (sum, error)
}

pub(crate) fn scaled_squares(a: &Array) -> ScaledSquares {
    let largest = max_abs(stored_values(a).iter().copied());
    if largest == 0.0 || !largest.is_finite() {
        return ScaledSquares {
            sum: largest,
            residual: 0.0,
            scale: 1.0,
        };
    }

    // Keep only the exponent to scale by an exact power of two.
    let exponent = largest.to_bits() & f64::INFINITY.to_bits();
    let scale = f64::from_bits(exponent).max(f64::MIN_POSITIVE);
    let mut sum = 0.0;
    // Keep product errors separate from the larger addition errors.
    let mut addition_error = 0.0;
    let mut product_error = 0.0;
    for &value in stored_values(a) {
        let x = value / scale;
        let square = x * x;
        let (next, error) = add_with_error(sum, square);
        addition_error += error;
        product_error += x.mul_add(x, -square);
        sum = next;
    }
    // Keep the low bits of the correction until after rounding the sum.
    // They can decide which side of a midpoint the quotient lies on.
    let (sum, remainder) = add_with_error(sum, addition_error);
    let (correction, tail) = add_with_error(remainder, product_error);
    let (sum, residual) = add_with_error(sum, correction);
    ScaledSquares {
        sum,
        residual: residual + tail,
        scale,
    }
}
