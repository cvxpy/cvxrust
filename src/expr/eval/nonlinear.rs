/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numerical evaluation of nonlinear atoms.

use super::numeric::{ScaledSquares, scaled_squares};
use super::{Array, arr_to_dense};

pub(super) fn eval_sum_squares(a: &Array) -> f64 {
    let squares = scaled_squares(a);
    squares.sum * squares.scale * squares.scale
}

pub(super) fn eval_quad_form(x: Array, p: Array) -> crate::Result<Array> {
    let x_shape = x.shape();
    let p_shape = p.shape();
    if x_shape.cols() != 1 || p_shape.rows() != p_shape.cols() || x_shape.rows() != p_shape.rows() {
        return Err(crate::CvxError::InvalidProblem(
            "Shape mismatch in quad_form".into(),
        ));
    }
    // x^T P x
    let xm = arr_to_dense(x);
    let pm = arr_to_dense(p);
    let result = (xm.transpose() * &pm * &xm)[(0, 0)];
    Ok(Array::Scalar(result))
}

pub(super) fn eval_quad_over_lin(x: Array, y: Array) -> crate::Result<Array> {
    let y_val = y.scalar_entry().ok_or_else(|| {
        crate::CvxError::InvalidProblem("quad_over_lin: denominator must be scalar".into())
    })?;
    let ScaledSquares {
        sum,
        scale,
        residual,
    } = scaled_squares(&x);
    // Apply the low bits and the division remainder in the same units.
    let denominator = y_val / scale / scale;
    if residual != 0.0 && denominator.is_normal() {
        let quotient = sum / denominator;
        if quotient.is_normal() {
            let remainder = (-quotient).mul_add(denominator, sum) + residual;
            return Ok(Array::Scalar(quotient + remainder / denominator));
        }
    }
    // Divide directly whenever the numerator is representable normally.
    // Otherwise distribute the scale to avoid overflow or underflow.
    let numerator = sum * scale * scale;
    let quotient = if numerator.is_normal() {
        numerator / y_val
    } else {
        (sum / (y_val / scale)) * scale
    };
    Ok(Array::Scalar(quotient))
}
