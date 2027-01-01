/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Quadratic forms, sums of squares, and quadratic ratios.

use super::{Atom, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::arr_to_dense;
use crate::expr::eval::numeric::{ScaledSquares, scaled_squares};
use crate::expr::eval::{Operand, Values};
use crate::expr::semidefinite::{self, Definiteness};
use crate::expr::{Array, Expr};

pub(crate) struct QuadForm(pub(crate) [Expr; 2]);

impl Atom for QuadForm {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "quad_form"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(quad_form_sign(&self.0[1]))
    }

    fn curvature(&self) -> Curvature {
        quad_form_curvature(&self.0[0], &self.0[1])
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::NEITHER
    }
    // The matrix must be a literal. Its curvature is irrelevant.
    fn decisive(&self, _: Curvature) -> bool {
        true
    }

    fn requires_affine(&self, _: usize) -> bool {
        true
    }

    fn prepare_fold(&self, values: &mut [Array]) -> Option<()> {
        let matrix = corrected_matrix(&self.0[0], &self.0[1])?;
        if let Some(p) = values.get_mut(1) {
            *p = matrix;
        }
        Some(())
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        eval_quad_form(value(&self.0[0])?.value, value(&self.0[1])?.value).map(Into::into)
    }
}

pub(crate) struct SumSquares(pub(crate) Expr);

impl Atom for SumSquares {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "sum_squares"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_sum_squares(&value(&self.0)?.value)).into())
    }
}

pub(crate) struct QuadOverLin(pub(crate) [Expr; 2]);

impl Atom for QuadOverLin {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "quad_over_lin"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, index: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        if index == 0 {
            Monotonicity::signed(sign(&self.0[0]))
        } else {
            Monotonicity::DECREASING
        }
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0[0])
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        let y = values[1].scalar_entry()?;
        Some(y > 0.0 || at_ratio_origin(&values[0], y))
    }

    fn validate(&self) -> crate::Result<()> {
        crate::problem::validate_scalar(&self.0[1], "quad_over_lin denominator")?;
        // A nonpositive denominator requires a zero numerator. Report invalid
        // input data before a domain failure can hide the nonfinite literal.
        if self.0[0]
            .constant_value()
            .is_some_and(|x| !crate::expr::eval::all_entries(x, f64::is_finite))
            && self.0[1].is_nonpos()
        {
            return Err(crate::CvxError::InvalidProblem(
                "quad_over_lin numerator contains a nonfinite value".into(),
            ));
        }
        Ok(())
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        eval_quad_over_lin(value(&self.0[0])?.value, value(&self.0[1])?.value).map(Into::into)
    }
}

fn quad_form_sign(p: &Expr) -> Sign {
    match p
        .constant_value()
        .and_then(semidefinite::analyze)
        .map(|a| a.kind)
    {
        Some(Definiteness::Zero) => Sign::Zero,
        Some(Definiteness::Psd) => Sign::Nonnegative,
        Some(Definiteness::Nsd) => Sign::Nonpositive,
        _ => Sign::Unknown,
    }
}

fn quad_form_curvature(x: &Expr, p: &Expr) -> Curvature {
    let Some(p) = p.constant_value() else {
        return Curvature::Unknown;
    };
    let Ok(x_shape) = x.try_shape() else {
        return Curvature::Unknown;
    };
    let p_shape = p.shape();
    if x_shape.ndim() > 2
        || x_shape.cols() != 1
        || x_shape.rows() != p_shape.rows()
        || p_shape.rows() != p_shape.cols()
    {
        return Curvature::Unknown;
    }
    match semidefinite::analyze(p).map(|a| a.kind) {
        Some(Definiteness::Zero) => Curvature::Constant,
        Some(Definiteness::Psd) => Curvature::Convex,
        Some(Definiteness::Nsd) => Curvature::Concave,
        _ => Curvature::Unknown,
    }
}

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
    Expr::atom(QuadForm([x.clone(), p.clone()]))
}

/// Sum of squares of all entries.
///
/// For vectors this is `x^T x = ||x||_2^2`. For matrices it is `||x||_F^2`.
/// The result is nonnegative and convex when `x` is affine, nonnegative
/// and convex, or nonpositive and concave.
pub fn sum_squares(x: &Expr) -> Expr {
    Expr::atom(SumSquares(x.clone()))
}

/// Closed perspective of [`sum_squares`].
///
/// For `y > 0`, the value is `sum_squares(x) / y`. At `y = 0`, the value
/// is zero if every entry of `x` is zero. All other inputs are outside
/// the domain and evaluate to positive infinity. If even one entry of `x`
/// cannot be zero, for example a fixed nonzero entry or a scalar exponential,
/// then `y > 0` is required.
///
/// The function is jointly convex and nonincreasing in `y`. The first
/// argument follows the composition rules for [`sum_squares`]. The scalar
/// denominator must be concave or affine.
///
/// [`Expr::value`] uses the supplied values exactly. Near the origin, a
/// solver iterate slightly outside the domain can give positive infinity.
/// To obtain the epigraph value, minimize `t` subject to
/// `quad_over_lin(&x, &y).le(&t)`.
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(2);
/// let y = variable(());
/// let loss = quad_over_lin(&exp(&x), &y);
/// let problem = Problem::minimize(loss).subject_to([x.ge(0.0), y.le(2.0)]);
/// assert!(problem.is_dcp());
/// ```
pub fn quad_over_lin(x: &Expr, y: &Expr) -> Expr {
    Expr::atom(QuadOverLin([x.clone(), y.clone()]))
}

/// Use the same semidefinite correction for constant folding and solving.
fn corrected_matrix(x: &Expr, p: &Expr) -> Option<Array> {
    let analysis = semidefinite::analyze(p.constant_value()?)?;
    let shape = x.try_shape().ok()?;
    if analysis.kind == Definiteness::Indefinite
        || shape.cols() != 1
        || shape.rows() != analysis.matrix.nrows()
    {
        return None;
    }
    Some(Array::Dense(analysis.matrix))
}

fn at_ratio_origin(x: &Array, y: f64) -> bool {
    // Test the entries directly because a nonzero square can underflow.
    y == 0.0 && crate::expr::eval::all_entries(x, |v| v == 0.0)
}

fn eval_sum_squares(a: &Array) -> f64 {
    let squares = scaled_squares(a);
    squares.sum * squares.scale * squares.scale
}

fn eval_quad_form(x: Array, p: Array) -> crate::Result<Array> {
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

fn eval_quad_over_lin(x: Array, y: Array) -> crate::Result<Array> {
    let y_val = y.scalar_entry().ok_or_else(|| {
        crate::CvxError::InvalidProblem("quad_over_lin: denominator must be scalar".into())
    })?;
    if at_ratio_origin(&x, y_val) {
        return Ok(Array::Scalar(0.0));
    }
    if y_val <= 0.0 {
        return Ok(Array::Scalar(f64::INFINITY));
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Result;
    use crate::dcp::Curvature;
    use crate::expr::eval::tests::{TestCtx, make_var_vec};
    use crate::expr::eval::{ConstantEvaluation, evaluate_constant};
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

    #[test]
    fn test_eval_sum_squares() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
        let expr = sum_squares(&x);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 14.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn quadratic_ratio_evaluates_the_closed_perspective() -> Result<()> {
        let ctx = TestCtx::default();
        let zero = constant(vec![0.0, -0.0]);
        let origin = quad_over_lin(&zero, &constant(-0.0));
        assert!(origin.value(&ctx)?.as_scalar()?.abs() < 1e-12);

        for (x, y) in [
            (zero, -f64::MIN_POSITIVE),
            (constant(f64::MIN_POSITIVE), 0.0),
            (constant(1.0), -1.0),
        ] {
            let ratio = quad_over_lin(&x, &constant(y));
            assert_eq!(ratio.value(&ctx)?.as_scalar()?, f64::INFINITY);
        }
        Ok(())
    }

    #[test]
    fn evaluation_uses_the_original_matrix_and_folding_uses_the_correction() -> Result<()> {
        let x = constant(vec![1.0, 1e8]);
        let p = constant(DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![
            1.0, -1e-16,
        ])));
        let expr = quad_form(&x, &p);
        assert!(expr.value(&TestCtx::default())?.as_scalar()?.abs() < 1e-12);
        let Some(ConstantEvaluation::Value(folded)) = evaluate_constant(&expr) else {
            panic!("expected a corrected quadratic value");
        };
        assert!((folded.as_scalar()? - 1.0).abs() < 1e-12);
        Ok(())
    }
}
