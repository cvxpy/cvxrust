/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Quadratic objectives in canonical form.

use std::collections::HashMap;

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use super::LinExpr;
use crate::expr::{ExprId, Shape};
use crate::sparse::{csc_add, csc_scale};

/// A quadratic expression: `x^T P x + q^T x + r`.
///
/// Stuffing doubles `P` for Clarabel's `(1/2) x^T P x` convention.
#[derive(Debug, Clone)]
pub struct QuadExpr {
    /// Symmetric `P`, stored as `(var_i, var_j) -> P_{ij}`.
    /// Both `(i, j)` and `(j, i)` blocks are stored.
    pub quad_coeffs: HashMap<(ExprId, ExprId), CscMatrix<f64>>,
    /// Linear term: `q^T x`.
    pub linear: LinExpr,
    /// Constant term: `r`.
    pub constant: f64,
}

impl QuadExpr {
    /// Create a quadratic expression from a linear expression.
    pub fn from_linear(linear: LinExpr) -> Self {
        let constant = if linear.constant.nrows() == 1 && linear.constant.ncols() == 1 {
            linear.constant[(0, 0)]
        } else {
            0.0
        };
        QuadExpr {
            quad_coeffs: HashMap::new(),
            linear: LinExpr {
                coeffs: linear.coeffs,
                constant: DMatrix::zeros(1, 1),
                shape: Shape::scalar(),
            },
            constant,
        }
    }

    /// Check if this is purely linear (no quadratic terms).
    #[cfg(test)]
    pub fn is_linear(&self) -> bool {
        self.quad_coeffs.is_empty()
    }

    /// Add two quadratic expressions.
    pub fn add(&self, other: &QuadExpr) -> QuadExpr {
        let mut quad_coeffs = self.quad_coeffs.clone();
        for (key, coeff) in &other.quad_coeffs {
            quad_coeffs
                .entry(*key)
                .and_modify(|c| *c = csc_add(c, coeff))
                .or_insert_with(|| coeff.clone());
        }
        QuadExpr {
            quad_coeffs,
            linear: self.linear.add(&other.linear),
            constant: self.constant + other.constant,
        }
    }

    /// Scale by a scalar.
    pub fn scale(&self, scalar: f64) -> QuadExpr {
        let quad_coeffs = self
            .quad_coeffs
            .iter()
            .map(|(k, v)| (*k, csc_scale(v, scalar)))
            .collect();
        QuadExpr {
            quad_coeffs,
            linear: self.linear.scale(scalar),
            constant: self.constant * scalar,
        }
    }
}
