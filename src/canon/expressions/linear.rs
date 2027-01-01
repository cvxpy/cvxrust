/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Linear expressions and their coefficient matrices.

use std::collections::HashMap;

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use crate::expr::eval::arr_to_dense;
use crate::expr::{Array, ExprId, Shape};
use crate::sparse::{
    csc_add, csc_from_triplets, csc_matmul, csc_neg, csc_repeat_rows, csc_scale, dense_to_csc,
};

fn opposing_signs(a: &[f64], b: &[f64]) -> bool {
    (a.iter().any(|&v| v > 0.0) && b.iter().any(|&v| v < 0.0))
        || (a.iter().any(|&v| v < 0.0) && b.iter().any(|&v| v > 0.0))
}

fn has_nonzero(values: &[f64]) -> bool {
    values.iter().any(|&v| v != 0.0)
}

// Adding zero or cancelling exact opposites introduces no rounding.
fn addition_may_round(a: &[f64], b: &[f64], sum: &[f64]) -> bool {
    has_nonzero(a) && has_nonzero(b) && has_nonzero(sum)
}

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
    /// Cancellation or underflow may have changed a sign or erased a term.
    pub(in crate::canon) may_cancel: bool,
    /// Arithmetic on variable columns can affect a later subtraction.
    /// Adding a constant changes only the offset.
    pub(in crate::canon) rounded_coeffs: bool,
    /// Whether earlier arithmetic could have rounded the constant term.
    pub(in crate::canon) rounded_offset: bool,
}

impl LinExpr {
    /// Create a zero linear expression with the given shape.
    pub fn zeros(shape: Shape) -> Self {
        Self::constant_with_shape(DMatrix::zeros(shape.rows(), shape.cols()), shape)
    }

    /// Create a linear expression for a single variable (identity coefficient).
    pub fn variable(var_id: ExprId, shape: Shape) -> Self {
        let identity = CscMatrix::identity(shape.size());
        let mut result = Self::zeros(shape);
        result.coeffs.insert(var_id, identity);
        result
    }

    /// Create a constant linear expression.
    #[cfg(test)]
    pub fn constant(value: DMatrix<f64>) -> Self {
        let shape = Shape::matrix(value.nrows(), value.ncols());
        Self::constant_with_shape(value, shape)
    }

    fn constant_with_shape(constant: DMatrix<f64>, shape: Shape) -> Self {
        Self {
            coeffs: HashMap::new(),
            constant,
            shape,
            may_cancel: false,
            rounded_coeffs: false,
            rounded_offset: false,
        }
    }

    /// Keep the declared shape because vectors and column matrices share storage.
    pub(crate) fn from_array(value: Array, shape: Shape) -> Self {
        let matrix = arr_to_dense(value)
            .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols()));
        Self::constant_with_shape(matrix, shape)
    }

    /// Create a scalar constant.
    pub fn scalar(value: f64) -> Self {
        Self::constant_with_shape(DMatrix::from_element(1, 1, value), Shape::scalar())
    }

    /// Indexing or scaling can leave a variable with an all-zero coefficient.
    pub fn is_constant(&self) -> bool {
        !self.coeffs.values().any(|a| has_nonzero(a.values()))
    }

    pub(in crate::canon) fn has_offset(&self) -> bool {
        has_nonzero(self.constant.as_slice())
    }

    /// Domain checks also need a reliable offset after the columns cancel.
    pub(in crate::canon) fn is_reliable_constant(&self) -> bool {
        !self.may_cancel && self.is_constant()
    }

    /// Rounding can erase a nonzero term or leave a residual after cancellation.
    pub(in crate::canon) fn has_reliable_entries(&self) -> bool {
        !self.may_cancel && !self.rounded_offset && !self.rounded_coeffs && self.is_finite()
    }

    /// A fixed nonzero offset in a row with no variable terms prevents the
    /// whole vector from vanishing, even when other rows have unknown signs.
    pub(in crate::canon) fn has_fixed_nonzero_entry(&self) -> bool {
        if self.size() <= 1 || !self.has_reliable_entries() {
            return false;
        }
        let mut fixed: Vec<_> = self.constant.iter().map(|&v| v != 0.0).collect();
        for block in self.coeffs.values() {
            for (&row, &value) in block.row_indices().iter().zip(block.values()) {
                if value != 0.0 {
                    fixed[row] = false;
                }
            }
        }
        fixed.contains(&true)
    }

    /// Sums can cancel within the offset or within a variable's block.
    pub(in crate::canon) fn sum_may_cancel(&self) -> bool {
        let mixed = |values: &[f64]| opposing_signs(values, values);
        self.may_cancel
            || mixed(self.constant.as_slice())
            || self.coeffs.values().any(|a| mixed(a.values()))
    }

    /// With at most one entry per column, a sum only copies coefficients.
    pub(in crate::canon) fn sum_rounds_coeffs(&self) -> bool {
        self.rounded_coeffs
            || self
                .coeffs
                .values()
                .any(|a| a.col_offsets().windows(2).any(|p| p[1] - p[0] > 1))
    }

    fn entries(&self) -> impl Iterator<Item = f64> + '_ {
        self.constant
            .iter()
            .chain(self.coeffs.values().flat_map(|a| a.values()))
            .copied()
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.entries().all(f64::is_finite)
    }

    /// Get the output size (flattened).
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Flatten in column-major order, which already matches the coefficient rows.
    pub(crate) fn flatten(self) -> Self {
        let size = self.size();
        Self {
            constant: self
                .constant
                .reshape_generic(nalgebra::Dyn(size), nalgebra::Dyn(1)),
            shape: Shape::vector(size),
            ..self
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
            ..*self
        }
    }

    /// Broadcast a lowered operand without rebuilding the expression tree.
    pub(crate) fn broadcast_to(mut self, shape: &Shape) -> Self {
        if self.shape.rows() == shape.rows() && self.shape.cols() == shape.cols() {
            self.shape = shape.clone();
            self
        } else if self.shape.is_scalar_like() {
            self.expand_scalar(shape.clone())
        } else if self.shape.rows() == 1 {
            self.left_multiply(&DMatrix::from_element(shape.rows(), 1, 1.0), shape.clone())
        } else {
            self.right_multiply(&DMatrix::from_element(1, shape.cols(), 1.0), shape.clone())
        }
    }

    pub(crate) fn broadcast_pair(self, other: Self) -> (Self, Self) {
        let shape = self
            .shape
            .try_broadcast(&other.shape)
            .unwrap_or_else(|e| panic!("{e}"));
        (self.broadcast_to(&shape), other.broadcast_to(&shape))
    }

    /// Select a scalar by its column-major index.
    pub(crate) fn element(&self, index: usize) -> Self {
        let mut result = Self::scalar(self.constant[index]);
        result.may_cancel = self.may_cancel;
        result.rounded_coeffs = self.rounded_coeffs;
        result.rounded_offset = self.rounded_offset;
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
        result.may_cancel = self.sum_may_cancel();
        result.rounded_coeffs = self.sum_rounds_coeffs();
        result.rounded_offset = self.rounded_offset || self.has_offset();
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
            may_cancel: self.sum_may_cancel(),
            rounded_coeffs: self.sum_rounds_coeffs(),
            rounded_offset: self.rounded_offset || self.has_offset(),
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
        // Only previously rounded operands can leave a spurious residual.
        // Track the offset separately from the variable columns.
        let rounded_offsets = self.rounded_offset || other.rounded_offset;
        let mut may_cancel = self.may_cancel
            || other.may_cancel
            || (rounded_offsets
                && opposing_signs(self.constant.as_slice(), other.constant.as_slice()));
        let rounded_inputs = self.rounded_coeffs || other.rounded_coeffs;
        let mut rounded_coeffs = rounded_inputs;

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
                    .and_modify(|c| {
                        may_cancel |= rounded_inputs && opposing_signs(c.values(), coeff.values());
                        let sum = csc_add(c, &coeff);
                        // Doubling identical finite coefficients is exact unless it overflows.
                        rounded_coeffs = rounded_coeffs
                            || (*c != coeff
                                && addition_may_round(c.values(), coeff.values(), sum.values()));
                        *c = sum;
                    })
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

        let rounded_offset = rounded_offsets
            || addition_may_round(
                self.constant.as_slice(),
                other.constant.as_slice(),
                new_constant.as_slice(),
            );
        LinExpr {
            coeffs,
            constant: new_constant,
            shape: new_shape,
            may_cancel,
            rounded_coeffs,
            rounded_offset,
        }
    }

    /// Negate a linear expression.
    pub fn neg(&self) -> LinExpr {
        let coeffs = self.coeffs.iter().map(|(k, v)| (*k, csc_neg(v))).collect();
        LinExpr {
            coeffs,
            constant: -&self.constant,
            shape: self.shape.clone(),
            ..*self
        }
    }

    fn min_nonzero_abs(&self) -> f64 {
        self.entries()
            .filter(|&v| v != 0.0)
            .map(f64::abs)
            .fold(f64::INFINITY, f64::min)
    }

    // If even the smallest magnitudes give a nonzero product, no term can vanish.
    pub(in crate::canon) fn product_may_underflow(&self, other: &Self) -> bool {
        self.min_nonzero_abs() * other.min_nonzero_abs() == 0.0
    }

    /// Scale by a scalar.
    pub fn scale(&self, scalar: f64) -> LinExpr {
        // Scaling an identity or selection matrix simply copies the factor.
        let rounded_coeffs = match scalar {
            0.0 => false,
            1.0 | -1.0 => self.rounded_coeffs,
            _ => {
                self.rounded_coeffs
                    || self
                        .coeffs
                        .values()
                        .any(|a| a.values().iter().any(|&v| v != 0.0 && v.abs() != 1.0))
            }
        };
        let coeffs = self
            .coeffs
            .iter()
            .map(|(k, v)| (*k, csc_scale(v, scalar)))
            .collect();
        LinExpr {
            coeffs,
            constant: &self.constant * scalar,
            shape: self.shape.clone(),
            may_cancel: scalar != 0.0
                && (self.may_cancel
                    || (scalar.abs() < 1.0 && scalar * self.min_nonzero_abs() == 0.0)),
            rounded_coeffs,
            rounded_offset: scalar != 0.0
                && (self.rounded_offset || (scalar.abs() != 1.0 && self.has_offset())),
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
