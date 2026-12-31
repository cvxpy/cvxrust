/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Stacking linear expressions and their coefficient matrices.

use std::collections::{HashMap, HashSet};

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use super::LinExpr;
use crate::expr::Shape;
use crate::sparse::csc_vstack;

impl LinExpr {
    /// Stack rows, interleaving coefficient rows one matrix column at a time.
    pub(crate) fn vstack(&self, other: &Self) -> Self {
        let constant = stack_vertical(&self.constant, &other.constant);
        self.stack(other, constant, |a, b| {
            stack_csc_vertical_for_shapes(a, b, &self.shape, &other.shape)
        })
    }

    /// Stacking columns concatenates coefficient rows in column-major order.
    pub(crate) fn hstack(&self, other: &Self) -> Self {
        let constant = stack_horizontal(&self.constant, &other.constant);
        self.stack(other, constant, csc_vstack)
    }

    fn stack(
        &self,
        other: &Self,
        constant: DMatrix<f64>,
        stack_coeffs: impl Fn(&CscMatrix<f64>, &CscMatrix<f64>) -> CscMatrix<f64>,
    ) -> Self {
        // If a variable occurs on just one side, pad the other side with zeros.
        let mut coeffs = HashMap::new();
        let all_vars: HashSet<_> = self
            .coeffs
            .keys()
            .chain(other.coeffs.keys())
            .copied()
            .collect();
        for id in all_vars {
            let stacked = match (self.coeffs.get(&id), other.coeffs.get(&id)) {
                (Some(a), Some(b)) => stack_coeffs(a, b),
                (Some(a), None) => stack_coeffs(a, &CscMatrix::zeros(other.size(), a.ncols())),
                (None, Some(b)) => stack_coeffs(&CscMatrix::zeros(self.size(), b.ncols()), b),
                (None, None) => unreachable!(),
            };
            coeffs.insert(id, stacked);
        }

        Self {
            coeffs,
            shape: Shape::matrix(constant.nrows(), constant.ncols()),
            constant,
            may_cancel: self.may_cancel || other.may_cancel,
            rounded_coeffs: self.rounded_coeffs || other.rounded_coeffs,
            rounded_offset: self.rounded_offset || other.rounded_offset,
        }
    }
}

fn stack_vertical(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    assert_eq!(
        a.ncols(),
        b.ncols(),
        "vstack requires matching column counts"
    );
    let mut result = DMatrix::zeros(a.nrows() + b.nrows(), a.ncols());
    result.view_mut((0, 0), (a.nrows(), a.ncols())).copy_from(a);
    result
        .view_mut((a.nrows(), 0), (b.nrows(), b.ncols()))
        .copy_from(b);
    result
}

fn stack_horizontal(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    assert_eq!(a.nrows(), b.nrows(), "hstack requires matching row counts");
    let mut result = DMatrix::zeros(a.nrows(), a.ncols() + b.ncols());
    result.view_mut((0, 0), (a.nrows(), a.ncols())).copy_from(a);
    result
        .view_mut((0, a.ncols()), (b.nrows(), b.ncols()))
        .copy_from(b);
    result
}

fn stack_csc_vertical_for_shapes(
    a: &CscMatrix<f64>,
    b: &CscMatrix<f64>,
    a_shape: &Shape,
    b_shape: &Shape,
) -> CscMatrix<f64> {
    debug_assert_eq!(
        a_shape.cols(),
        b_shape.cols(),
        "vstack requires matching column counts"
    );
    debug_assert_eq!(a.ncols(), b.ncols());

    let a_rows = a_shape.rows();
    let b_rows = b_shape.rows();
    let cols = a_shape.cols();
    let out_rows = a_rows + b_rows;

    let mut rows = Vec::new();
    let mut col_indices = Vec::new();
    let mut vals = Vec::new();

    for (r, c, v) in a.triplet_iter() {
        let matrix_col = r / a_rows;
        let matrix_row = r % a_rows;
        debug_assert!(matrix_col < cols);
        rows.push(matrix_row + matrix_col * out_rows);
        col_indices.push(c);
        vals.push(*v);
    }
    for (r, c, v) in b.triplet_iter() {
        let matrix_col = r / b_rows;
        let matrix_row = r % b_rows;
        debug_assert!(matrix_col < cols);
        rows.push(a_rows + matrix_row + matrix_col * out_rows);
        col_indices.push(c);
        vals.push(*v);
    }

    crate::sparse::triplets_to_csc(
        a_shape.size() + b_shape.size(),
        a.ncols(),
        &rows,
        &col_indices,
        &vals,
    )
}
