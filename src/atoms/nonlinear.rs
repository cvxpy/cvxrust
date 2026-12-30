/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms for convex optimization.
//!
//! These atoms have specific curvature properties (convex or concave)
//! and require DCP composition rules to be applied correctly.

use crate::expr::{Expr, ExprKind};

// Quadratic atoms

/// Quadratic form `x^T P x`.
///
/// `x` must be affine and scalar, a vector, or a column matrix. `P` must be a
/// matching constant symmetric matrix; scalar `P` denotes a `1 x 1` matrix.
/// Convex and nonnegative for PSD `P`; concave and nonpositive for NSD `P`.
///
/// Scalar, dense, and sparse matrices are supported, including singular matrices.
/// Sparse matrices are converted to dense.
///
/// Eigenvalue signs allow roundoff `tau = 16 * n * f64::EPSILON * rho`, where
/// `rho` is the largest absolute eigenvalue. Accepted wrong-sign eigenvalues are
/// set to zero for solving; evaluation uses the original `P`. This correction
/// changes values by at most `tau * ||x||_2^2`, apart from floating-point error.
pub fn quad_form(x: &Expr, p: &Expr) -> Expr {
    Expr::new(ExprKind::QuadForm(x.clone(), p.clone()))
}

/// Sum of squares of all entries.
///
/// For vectors, this is `x^T x = ||x||_2^2`; for matrices, it is `||x||_F^2`.
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing for `x >= 0`, decreasing for `x <= 0`
///
/// For affine vectors, this is equivalent to `quad_form(x, I)` with identity `I`.
pub fn sum_squares(x: &Expr) -> Expr {
    Expr::new(ExprKind::SumSquares(x.clone()))
}

/// Sum of squares of all entries of `x`, divided by scalar `y`.
///
/// Properties:
/// - Curvature: Convex (when x is affine and y is concave and positive)
/// - Sign: Non-negative
/// - Domain: `y > 0`
///
/// This is a perspective function and is jointly convex in (x, y).
pub fn quad_over_lin(x: &Expr, y: &Expr) -> Expr {
    Expr::new(ExprKind::QuadOverLin(x.clone(), y.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcp::Curvature;
    use crate::expr::{constant, variable};
    use nalgebra::DMatrix;

    #[test]
    fn test_sum_squares_convex() {
        let x = variable(5);
        let s = sum_squares(&x);
        assert_eq!(s.curvature(), Curvature::Convex);
        assert!(s.is_nonneg());
    }

    #[test]
    fn test_quad_form_psd() {
        let x = variable(2);
        // Identity matrix is PSD
        let p = constant(DMatrix::identity(2, 2));
        let q = quad_form(&x, &p);
        assert_eq!(q.curvature(), Curvature::Convex);
    }
}
