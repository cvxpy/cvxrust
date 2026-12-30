/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sums, cumulative sums, and traces.

use nalgebra::DMatrix;

use super::{Array, arr_to_dense};

pub(super) fn eval_sum(a: Array, axis: Option<usize>) -> crate::Result<Array> {
    match axis {
        None => {
            let total: f64 = match &a {
                Array::Scalar(v) => *v,
                Array::Dense(m) => m.sum(),
                Array::Sparse(m) => m.values().iter().sum(),
            };
            Ok(Array::Scalar(total))
        }
        Some(0) => {
            // Summing rows produces a column vector of size ncols.
            let m = arr_to_dense(a);
            let result = DMatrix::from_fn(m.ncols(), 1, |j, _| m.column(j).iter().sum::<f64>());
            Ok(Array::Dense(result))
        }
        Some(1) => {
            // Summing columns produces a column vector of size nrows.
            let m = arr_to_dense(a);
            let result = DMatrix::from_fn(m.nrows(), 1, |i, _| m.row(i).iter().sum::<f64>());
            Ok(Array::Dense(result))
        }
        Some(ax) => Err(crate::CvxError::InvalidProblem(format!(
            "Invalid axis {} for sum",
            ax
        ))),
    }
}

pub(super) fn eval_trace(a: Array) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(v),
        a => {
            let m = arr_to_dense(a);
            Array::Scalar((0..m.nrows().min(m.ncols())).map(|i| m[(i, i)]).sum())
        }
    }
}

pub(super) fn eval_cumsum(a: Array, axis: Option<usize>) -> crate::Result<Array> {
    let mut m = arr_to_dense(a);
    match axis {
        None | Some(0) => {
            // Cumsum along rows
            for i in 1..m.nrows() {
                for j in 0..m.ncols() {
                    m[(i, j)] += m[(i - 1, j)];
                }
            }
        }
        Some(1) => {
            // Cumsum along columns
            for j in 1..m.ncols() {
                for i in 0..m.nrows() {
                    m[(i, j)] += m[(i, j - 1)];
                }
            }
        }
        Some(ax) => {
            return Err(crate::CvxError::InvalidProblem(format!(
                "Invalid axis {} for cumsum",
                ax
            )));
        }
    }
    Ok(Array::Dense(m))
}
