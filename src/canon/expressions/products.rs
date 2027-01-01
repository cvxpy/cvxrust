/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Products of linear expressions with constant matrices.

use std::collections::HashMap;

use nalgebra::DMatrix;

use super::LinExpr;
use crate::expr::Shape;
use crate::sparse::{csc_to_dense, dense_to_csc};

impl LinExpr {
    /// A DCP constant such as 0 * x may still have variable columns.
    /// Drop them after lowering the operand and enforcing its domains.
    pub(crate) fn into_coefficient(mut self) -> Self {
        for block in self.coeffs.values() {
            for (row, _, value) in block.triplet_iter() {
                // Keep overflow visible in each affected entry until
                // indexing and final validation of the conic data.
                if !value.is_finite() {
                    self.constant[row] = *value;
                }
            }
        }
        self.coeffs.clear();
        self
    }

    // Multiplication preserves an exact zero offset.
    pub(in crate::canon) fn product_rounds_offset(&self, other: &Self) -> bool {
        (self.rounded_offset || self.has_offset()) && (other.rounded_offset || other.has_offset())
    }

    /// Multiply elementwise by a constant after broadcasting.
    pub(crate) fn mul_elementwise(&self, factor: &Self) -> Self {
        // Each entry of c scales one row of every coefficient matrix.
        let c_flat: Vec<f64> = factor.constant.iter().copied().collect();
        let size = self.size();
        assert_eq!(
            c_flat.len(),
            size,
            "elementwise multiplication requires matching sizes after broadcasting"
        );

        let mut coeffs = HashMap::new();
        for (var_id, coeff) in &self.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            assert_eq!(
                coeff_dense.nrows(),
                size,
                "linear coefficient rows must match expression size"
            );
            let mut new_coeff = DMatrix::zeros(size, coeff_dense.ncols());
            for i in 0..size {
                for j in 0..coeff_dense.ncols() {
                    new_coeff[(i, j)] = c_flat[i] * coeff_dense[(i, j)];
                }
            }
            coeffs.insert(*var_id, dense_to_csc(&new_coeff));
        }

        let c_shaped = DMatrix::from_vec(self.shape.rows(), self.shape.cols(), c_flat);
        Self {
            coeffs,
            constant: c_shaped.component_mul(&self.constant),
            shape: self.shape.clone(),
            may_cancel: self.may_cancel || factor.may_cancel,
            rounded_coeffs: true,
            rounded_offset: self.product_rounds_offset(factor),
        }
    }

    /// Compute `A E` for constant `A` and linear expression `E`.
    pub(crate) fn left_multiply(&self, a: &DMatrix<f64>, shape: Shape) -> Self {
        // vec(A E) = kron(I_n, A) vec(E) for an m by n expression E.
        let m = self.shape.rows();
        let n = self.shape.cols();
        let mut coeffs = HashMap::new();
        for (var_id, coeff) in &self.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let mut data = DMatrix::zeros(a.nrows() * n, var_size);
            for j in 0..var_size {
                // Reshape each column, multiply on the left, and flatten in column-major order.
                let mat = DMatrix::from_column_slice(m, n, coeff_dense.column(j).as_slice());
                let result = a * mat;
                data.column_mut(j)
                    .as_mut_slice()
                    .copy_from_slice(result.as_slice());
            }
            coeffs.insert(*var_id, dense_to_csc(&data));
        }

        Self {
            coeffs,
            constant: (a * &self.constant)
                .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols())),
            shape,
            ..*self
        }
    }

    /// Compute `E B` for linear expression `E` and constant `B`.
    pub(crate) fn right_multiply(&self, b: &DMatrix<f64>, shape: Shape) -> Self {
        // vec(E B) = kron(B^T, I_m) vec(E). A vector on the left is a row.
        let (m, n) = if self.shape.is_vector() {
            (1, self.size())
        } else {
            (self.shape.rows(), self.shape.cols())
        };
        let mut coeffs = HashMap::new();
        for (var_id, coeff) in &self.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let mut data = DMatrix::zeros(m * b.ncols(), var_size);
            for j in 0..var_size {
                let mat = DMatrix::from_column_slice(m, n, coeff_dense.column(j).as_slice());
                let result = mat * b;
                data.column_mut(j)
                    .as_mut_slice()
                    .copy_from_slice(result.as_slice());
            }
            coeffs.insert(*var_id, dense_to_csc(&data));
        }

        let left = self
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(m), nalgebra::Dyn(n));
        Self {
            coeffs,
            constant: (left * b)
                .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols())),
            shape,
            ..*self
        }
    }
}
