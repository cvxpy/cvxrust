/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Linear and quadratic expression representations for canonicalization.
//!
//! After canonicalization, expressions are represented in standard form:
//! - Linear: `sum_i(A_i x_i) + b`
//! - Quadratic: `x^T P x + q^T x + r`

use std::collections::HashMap;

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use crate::expr::eval::arr_to_dense;
use crate::expr::{Array, ExprId, Shape};
use crate::sparse::{
    csc_add, csc_from_triplets, csc_matmul, csc_neg, csc_repeat_rows, csc_scale, dense_to_csc,
};

mod products;
mod stacking;

/// A linear expression in standard form: `sum_i(A_i x_i) + b`.
///
/// Each term is a sparse coefficient matrix multiplied by a variable.
/// The constant term `b` is stored with the output dimensions.
/// Coefficient rows follow the column-major order of its entries.
#[derive(Debug, Clone)]
pub struct LinExpr {
    /// Coefficient matrices for each variable: `var_id -> coefficient matrix`.
    /// The coefficient matrix `A_i` has shape `(output_size, var_size)`.
    pub coeffs: HashMap<ExprId, CscMatrix<f64>>,
    /// Constant term (offset).
    pub constant: DMatrix<f64>,
    /// Output shape of this expression.
    pub shape: Shape,
}

impl LinExpr {
    /// Create a zero linear expression with the given shape.
    pub fn zeros(shape: Shape) -> Self {
        let rows = shape.rows();
        let cols = shape.cols();
        LinExpr {
            coeffs: HashMap::new(),
            constant: DMatrix::zeros(rows, cols),
            shape,
        }
    }

    /// Create a linear expression for a single variable (identity coefficient).
    pub fn variable(var_id: ExprId, shape: Shape) -> Self {
        let size = shape.size();
        // Identity matrix: var maps to itself
        let identity = CscMatrix::identity(size);
        let mut coeffs = HashMap::new();
        coeffs.insert(var_id, identity);
        LinExpr {
            coeffs,
            constant: DMatrix::zeros(shape.rows(), shape.cols()),
            shape,
        }
    }

    /// Create a constant linear expression.
    pub fn constant(value: DMatrix<f64>) -> Self {
        let shape = Shape::matrix(value.nrows(), value.ncols());
        LinExpr {
            coeffs: HashMap::new(),
            constant: value,
            shape,
        }
    }

    /// Keep the declared shape because vectors and column matrices share storage.
    pub(crate) fn from_array(value: Array, shape: Shape) -> Self {
        let matrix = arr_to_dense(value)
            .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols()));
        Self {
            shape,
            ..Self::constant(matrix)
        }
    }

    /// Create a scalar constant.
    pub fn scalar(value: f64) -> Self {
        LinExpr {
            coeffs: HashMap::new(),
            constant: DMatrix::from_element(1, 1, value),
            shape: Shape::scalar(),
        }
    }

    /// Indexing or scaling can leave a variable with an all-zero coefficient.
    pub fn is_constant(&self) -> bool {
        self.coeffs
            .values()
            .all(|coefficient| coefficient.values().iter().all(|&value| value == 0.0))
    }

    /// Get the output size (flattened).
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Flatten in column-major order, which already matches the coefficient rows.
    pub(crate) fn flatten(&self) -> Self {
        let size = self.size();
        Self {
            coeffs: self.coeffs.clone(),
            constant: self
                .constant
                .clone()
                .reshape_generic(nalgebra::Dyn(size), nalgebra::Dyn(1)),
            shape: Shape::vector(size),
        }
    }

    /// Repeat a scalar expression at each entry of the target shape.
    pub(crate) fn expand_scalar(&self, shape: Shape) -> Self {
        debug_assert_eq!(self.size(), 1);
        Self {
            coeffs: self
                .coeffs
                .iter()
                .map(|(&id, coeff)| (id, csc_repeat_rows(coeff, shape.size())))
                .collect(),
            constant: DMatrix::from_element(shape.rows(), shape.cols(), self.constant[(0, 0)]),
            shape,
        }
    }

    /// Select a scalar by its column-major index.
    pub(crate) fn element(&self, index: usize) -> Self {
        let mut result = Self::scalar(self.constant[index]);
        for (&id, coeff) in &self.coeffs {
            let mut row = DMatrix::zeros(1, coeff.ncols());
            for (i, j, value) in coeff.triplet_iter() {
                if i == index {
                    row[(0, j)] = *value;
                }
            }
            result.coeffs.insert(id, dense_to_csc(&row));
        }
        result
    }

    /// Sum all entries without materializing dense coefficient matrices.
    pub(crate) fn sum(&self) -> Self {
        let mut result = Self::scalar(self.constant.sum());
        for (&id, coeff) in &self.coeffs {
            let sums = coeff.col_iter().map(|col| col.values().iter().sum::<f64>());
            let row = DMatrix::from_iterator(1, coeff.ncols(), sums);
            result.coeffs.insert(id, dense_to_csc(&row));
        }
        result
    }

    /// Apply the same summation matrix to the coefficients and the constant.
    pub(crate) fn sum_axis(&self, axis: usize) -> Self {
        let shape = self
            .shape
            .try_sum_axis(axis)
            .unwrap_or_else(|err| panic!("{err}"));
        if shape.is_scalar() {
            return self.sum();
        }

        // Each column of the selector sends one input entry to its output sum.
        let size = self.size();
        let mut rows = Vec::with_capacity(size);
        for col in 0..self.shape.cols() {
            for row in 0..self.shape.rows() {
                rows.push(if axis == 0 { col } else { row });
            }
        }
        let selector = csc_from_triplets(
            shape.size(),
            size,
            rows,
            (0..size).collect(),
            vec![1.0; size],
        );
        let flat = self
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(size), nalgebra::Dyn(1));
        Self {
            coeffs: self
                .coeffs
                .iter()
                .map(|(&id, coeff)| (id, csc_matmul(&selector, coeff)))
                .collect(),
            constant: &selector * &flat,
            shape,
        }
    }

    /// Add two linear expressions.
    pub fn add(&self, other: &LinExpr) -> LinExpr {
        let new_shape = if (self.shape.rows() == other.shape.rows()
            && self.shape.cols() == other.shape.cols())
            || self.shape.is_scalar_like()
            || other.shape.is_scalar_like()
        {
            self.shape
                .broadcast(&other.shape)
                .expect("matching dimensions and scalar operands can always broadcast")
        } else if self.shape.size() == other.shape.size() {
            Shape::vector(self.shape.size())
        } else {
            panic!(
                "cannot add linear expressions with shapes {} and {}",
                self.shape, other.shape
            )
        };
        let new_size = new_shape.size();

        // Optimization: if self has no coefficients, just clone other's
        let coeffs = if self.coeffs.is_empty() {
            other
                .coeffs
                .iter()
                .map(|(var_id, coeff)| (*var_id, coeff_for_size(coeff, other.size(), new_size)))
                .collect()
        } else if other.coeffs.is_empty() {
            self.coeffs
                .iter()
                .map(|(var_id, coeff)| (*var_id, coeff_for_size(coeff, self.size(), new_size)))
                .collect()
        } else {
            // Both have coefficients - clone the larger one and merge smaller into it
            let mut coeffs = HashMap::new();
            for (var_id, coeff) in &self.coeffs {
                coeffs.insert(*var_id, coeff_for_size(coeff, self.size(), new_size));
            }
            coeffs.reserve(other.coeffs.len());
            for (var_id, coeff) in &other.coeffs {
                let coeff = coeff_for_size(coeff, other.size(), new_size);
                coeffs
                    .entry(*var_id)
                    .and_modify(|c| *c = csc_add(c, &coeff))
                    .or_insert(coeff);
            }
            coeffs
        };

        // Handle broadcasting for constants
        let new_constant = if self.constant.nrows() == other.constant.nrows()
            && self.constant.ncols() == other.constant.ncols()
        {
            &self.constant + &other.constant
        } else if other.constant.nrows() == 1 && other.constant.ncols() == 1 {
            // Broadcast scalar other to match self's shape
            let scalar = other.constant[(0, 0)];
            self.constant.map(|v| v + scalar)
        } else if self.constant.nrows() == 1 && self.constant.ncols() == 1 {
            // Broadcast scalar self to match other's shape
            let scalar = self.constant[(0, 0)];
            other.constant.map(|v| v + scalar)
        } else if self.shape.size() == other.shape.size() {
            let self_flat = self
                .constant
                .clone()
                .reshape_generic(nalgebra::Dyn(new_size), nalgebra::Dyn(1));
            let other_flat = other
                .constant
                .clone()
                .reshape_generic(nalgebra::Dyn(new_size), nalgebra::Dyn(1));
            self_flat + other_flat
        } else {
            panic!(
                "cannot add linear expression constants with shapes {} and {}",
                self.shape, other.shape
            );
        };

        LinExpr {
            coeffs,
            constant: new_constant,
            shape: new_shape,
        }
    }

    /// Negate a linear expression.
    pub fn neg(&self) -> LinExpr {
        let coeffs = self.coeffs.iter().map(|(k, v)| (*k, csc_neg(v))).collect();
        LinExpr {
            coeffs,
            constant: -&self.constant,
            shape: self.shape.clone(),
        }
    }

    /// Scale by a scalar.
    pub fn scale(&self, scalar: f64) -> LinExpr {
        let coeffs = self
            .coeffs
            .iter()
            .map(|(k, v)| (*k, csc_scale(v, scalar)))
            .collect();
        LinExpr {
            coeffs,
            constant: &self.constant * scalar,
            shape: self.shape.clone(),
        }
    }

    /// Get all variable IDs in this expression.
    pub fn variables(&self) -> Vec<ExprId> {
        let mut vars: Vec<_> = self.coeffs.keys().copied().collect();
        vars.sort_by_key(|id| id.raw());
        vars
    }
}

fn coeff_for_size(
    coeff: &CscMatrix<f64>,
    source_size: usize,
    target_size: usize,
) -> CscMatrix<f64> {
    if coeff.nrows() == target_size {
        return coeff.clone();
    }
    if source_size == 1 {
        debug_assert_eq!(coeff.nrows(), 1);
        return csc_repeat_rows(coeff, target_size);
    }
    panic!(
        "cannot resize coefficient rows from {} to {}",
        coeff.nrows(),
        target_size
    );
}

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

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::sparse::csc_to_dense;

    #[test]
    fn test_lin_expr_zeros() {
        let e = LinExpr::zeros(Shape::vector(5));
        assert!(e.is_constant());
        assert_eq!(e.size(), 5);
    }

    #[test]
    fn test_lin_expr_variable() {
        let var_id = ExprId::new();
        let e = LinExpr::variable(var_id, Shape::vector(3));
        assert!(!e.is_constant());
        assert_eq!(e.variables(), vec![var_id]);
    }

    #[test]
    fn elements_select_matching_coefficients_and_offsets_in_column_major_order() {
        let id = ExprId::new();
        let shape = Shape::matrix(2, 3);
        let x = LinExpr::variable(id, shape.clone());
        let offset = DMatrix::from_row_slice(2, 3, &[1., 2., 3., 4., 5., 6.]);
        let b = LinExpr::from_array(Array::Sparse(dense_to_csc(&offset)), shape);
        let shifted = x.scale(2.0).add(&b);
        let flat = shifted.flatten();
        assert_eq!(flat.shape, Shape::vector(6));
        for expr in [&shifted, &flat] {
            let entry = expr.element(3);
            assert_eq!(entry.shape, Shape::scalar());
            assert_abs_diff_eq!(entry.constant[(0, 0)], 5.0, epsilon = 1e-12);
            assert_abs_diff_eq!(
                csc_to_dense(&entry.coeffs[&id]),
                DMatrix::from_row_slice(1, 6, &[0., 0., 0., 2., 0., 0.]),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn scalar_expansion_retains_rank_through_axis_sums() {
        let id = ExprId::new();
        let x = LinExpr::variable(id, Shape::scalar()).add(&LinExpr::scalar(2.0));
        for (input, output) in [
            (Shape::vector(3), Shape::scalar()),
            (Shape::matrix(3, 1), Shape::vector(1)),
        ] {
            let sum = x.expand_scalar(input).sum_axis(0);
            assert_eq!(sum.shape, output);
            assert_abs_diff_eq!(sum.constant[(0, 0)], 6.0, epsilon = 1e-12);
            assert_abs_diff_eq!(csc_to_dense(&sum.coeffs[&id])[(0, 0)], 3.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_lin_expr_add() {
        let var1 = ExprId::new();
        let var2 = ExprId::new();
        let e1 = LinExpr::variable(var1, Shape::vector(3));
        let e2 = LinExpr::variable(var2, Shape::vector(3));
        let sum = e1.add(&e2);
        assert_eq!(sum.variables().len(), 2);
    }

    #[test]
    #[should_panic(expected = "cannot add linear expressions with shapes (2,) and (3,)")]
    fn test_lin_expr_add_incompatible_shapes_panics() {
        let e1 = LinExpr::variable(ExprId::new(), Shape::vector(2));
        let e2 = LinExpr::variable(ExprId::new(), Shape::vector(3));
        let _ = e1.add(&e2);
    }

    #[test]
    fn test_quad_expr_from_linear() {
        let var_id = ExprId::new();
        let lin = LinExpr::variable(var_id, Shape::scalar());
        let quad = QuadExpr::from_linear(lin);
        assert!(quad.is_linear());
    }
}
