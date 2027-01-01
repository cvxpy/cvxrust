/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Vector and matrix norms.

use super::Atom;
use crate::dcp::{
    Request, Sign, composition::Composition, monotonicity::Monotonicity, sign::SignRule,
};
use crate::expr::eval::numeric::scaled_squares;
use crate::expr::{Array, Expr, Shape};

/// Euclidean norm of a vector, row or column. The norm of a scalar is its
/// absolute value.
///
/// Like all supported norms, this is convex for an affine, nonnegative
/// convex, or nonpositive concave argument.
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(2);
/// let problem = Problem::minimize(norm2(&exp(&x))).subject_to([x.ge(0.0)]);
/// assert!(problem.is_dcp());
/// ```
///
/// # Panics
///
/// Panics for matrices with multiple rows and columns. Their spectral norm
/// is unsupported. Use [`norm_fro`] for the Euclidean norm of all entries.
pub fn norm2(x: &Expr) -> Expr {
    // Defer malformed operands to the usual evaluation and validation checks.
    if let Ok(shape) = x.try_shape() {
        assert!(
            !shape.is_matrix() || shape.rows() <= 1 || shape.cols() <= 1,
            "matrix spectral norm is unsupported"
        );
    }
    norm_fro(x)
}

/// Frobenius norm `||X||_F`, the Euclidean norm of all entries.
///
/// This also accepts vectors and scalars. An empty input has norm zero.
pub fn norm_fro(x: &Expr) -> Expr {
    Expr::atom(Norm2(x.clone()))
}

pub(crate) struct Norm2(pub(crate) Expr);

impl Atom for Norm2 {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }
    fn name(&self) -> &'static str {
        "norm2"
    }
    fn shape(&self) -> Shape {
        Shape::scalar()
    }
    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }
    fn curvature(&self) -> Composition {
        Composition::Convex
    }
    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }
    fn sparse_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }
    fn numeric(
        &self,
        value: &mut dyn FnMut(&Expr) -> crate::Result<Array>,
    ) -> crate::Result<Array> {
        Ok(Array::Scalar(eval_norm2(&value(&self.0)?)))
    }
}

fn eval_norm2(a: &Array) -> f64 {
    if let Some(value) = a.scalar_entry() {
        return value.abs();
    }
    let squares = scaled_squares(a);
    squares.scale * squares.sum.sqrt()
}
