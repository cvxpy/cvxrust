/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms for convex optimization.
//!
//! These atoms have specific curvature properties (convex or concave)
//! and require DCP composition rules to be applied correctly.

use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::expr::{Expr, ExprKind};

/// Positive part: `max(x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing
pub fn pos(x: &Expr) -> Expr {
    Expr::new(ExprKind::Pos(x.clone()))
}

/// Negative part: `max(-x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Decreasing
pub fn neg_part(x: &Expr) -> Expr {
    Expr::new(ExprKind::NegPart(x.clone()))
}

// Maximum and minimum

/// Elementwise maximum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn maximum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(
        !exprs.is_empty(),
        "maximum requires at least one expression"
    );
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::new(ExprKind::Maximum(exprs))
}

/// Elementwise minimum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn minimum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(
        !exprs.is_empty(),
        "minimum requires at least one expression"
    );
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::new(ExprKind::Minimum(exprs))
}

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

/// Exponential function (elementwise): `exp(x)`.
///
/// Convex when x is affine.
pub fn exp(x: &Expr) -> Expr {
    Expr::new(ExprKind::Exp(x.clone()))
}

/// Natural logarithm (elementwise): `log(x)`.
///
/// Concave when x is concave (and positive).
pub fn log(x: &Expr) -> Expr {
    Expr::new(ExprKind::Log(x.clone()))
}

/// Entropy (elementwise): `-x * log(x)`.
///
/// Concave when x is affine (and positive).
/// Note: v1.0 implementation is simplified for scalar/small vectors.
pub fn entropy(x: &Expr) -> Expr {
    Expr::new(ExprKind::Entropy(x.clone()))
}

/// Power function (elementwise): `x^p`.
///
/// Requires finite `p`. Uses native power cones and enforces domains elementwise.
///
/// - `p = 0`: Elementwise ones for a DCP input; child domains are retained.
/// - `p = 1`: Identity, preserving child curvature and domains.
/// - Positive even integer: Convex for affine, nonnegative convex, or nonpositive
///   concave `x`; negative inputs are allowed.
/// - Other `p > 1`: Convex for affine or nonnegative convex `x`, with `x >= 0`.
/// - `0 < p < 1`: Concave for concave `x`, with `x >= 0`.
/// - `p < 0`: Convex for concave `x`, with `x > 0`.
///
/// ```
/// use cvxrust::prelude::*;
/// let x = variable(());
/// assert_eq!(power(&abs(&x), 3.0).curvature(), Curvature::Convex);
/// assert_eq!(sqrt(&log(&x)).curvature(), Curvature::Concave);
/// ```
pub fn power(x: &Expr, p: f64) -> Expr {
    Expr::new(ExprKind::Power(x.clone(), p))
}

/// Square root: `sqrt(x) = x^(0.5)`.
///
/// Concave for concave `x`, with domain `x >= 0`; see [`power`].
pub fn sqrt(x: &Expr) -> Expr {
    power(x, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcp::Curvature;
    use crate::expr::{Shape, constant, variable};
    use nalgebra::DMatrix;

    #[test]
    fn test_pos_convex() {
        let x = variable(5);
        let p = pos(&x);
        assert_eq!(p.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_maximum_convex() {
        let x = variable(5);
        let y = variable(5);
        let m = maximum([x, y]);
        assert_eq!(m.curvature(), Curvature::Convex);
    }

    #[test]
    #[should_panic(expected = "maximum requires at least one expression")]
    fn test_maximum_empty_panics() {
        let _ = maximum(Vec::new());
    }

    #[test]
    fn test_maximum_single_expression_is_identity() {
        let x = variable(5);
        let m = maximum(vec![x.clone()]);
        assert_eq!(m.id(), x.id());
        assert_eq!(m.shape(), x.shape());
        assert_eq!(m.variables(), x.variables());
    }

    #[test]
    fn test_maximum_broadcasts_scalar_to_vector() {
        let x = variable(5);
        let y = variable(());
        let m = maximum(vec![x, y]);
        assert_eq!(m.shape(), Shape::vector(5));
    }

    #[test]
    fn test_maximum_three_args_stays_flat() {
        let x = variable(5);
        let y = variable(5);
        let z = variable(());
        let m = maximum(vec![x, y, z]);

        match m.kind() {
            ExprKind::Maximum(args) => {
                assert_eq!(args.len(), 3);
                assert!(args.iter().all(|arg| arg.shape() == Shape::vector(5)));
                assert!(!matches!(args[0].kind(), ExprKind::Maximum(_)));
            }
            _ => panic!("expected maximum expression"),
        }
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
    fn test_maximum_incompatible_shapes_panic() {
        let x = variable(2);
        let y = variable(3);
        let _ = maximum(vec![x, y]);
    }

    #[test]
    fn test_minimum_concave() {
        let m = minimum((0..2).map(|_| variable(5)));
        assert_eq!(m.curvature(), Curvature::Concave);
    }

    #[test]
    #[should_panic(expected = "minimum requires at least one expression")]
    fn test_minimum_empty_panics() {
        let _ = minimum(Vec::new());
    }

    #[test]
    fn test_minimum_single_expression_is_identity() {
        let x = variable(5);
        let m = minimum(vec![x.clone()]);
        assert_eq!(m.id(), x.id());
        assert_eq!(m.shape(), x.shape());
        assert_eq!(m.variables(), x.variables());
    }

    #[test]
    fn test_minimum_broadcasts_scalar_to_vector() {
        let x = variable(5);
        let y = variable(());
        let m = minimum(vec![x, y]);
        assert_eq!(m.shape(), Shape::vector(5));
    }

    #[test]
    fn test_minimum_three_args_stays_flat() {
        let x = variable(5);
        let y = variable(5);
        let z = variable(());
        let m = minimum(vec![x, y, z]);

        match m.kind() {
            ExprKind::Minimum(args) => {
                assert_eq!(args.len(), 3);
                assert!(args.iter().all(|arg| arg.shape() == Shape::vector(5)));
                assert!(!matches!(args[0].kind(), ExprKind::Minimum(_)));
            }
            _ => panic!("expected minimum expression"),
        }
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
    fn test_minimum_incompatible_shapes_panic() {
        let x = variable(2);
        let y = variable(3);
        let _ = minimum(vec![x, y]);
    }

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
