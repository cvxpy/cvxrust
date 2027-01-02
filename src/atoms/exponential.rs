/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Exponential and logarithmic functions.

use super::{Atom, ShapeRule};
use crate::dcp::sign::{SignRule, add_sign};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity};
use crate::expr::eval::numeric::{eval_elementwise, stored_values};
use crate::expr::eval::{Operand, Values};
use crate::expr::{Array, Expr};

pub(crate) struct Exp(pub(crate) Expr);

impl Atom for Exp {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "exp"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_exp(value(&self.0)?.value).into())
    }
}

pub(crate) struct LogSumExp(Expr);

impl Atom for LogSumExp {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "log_sum_exp"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        // For nonnegative inputs the sum of exponentials is at least one.
        Request::Operands(SignRule::Reduce {
            result: Sign::Nonnegative,
            combine: add_sign,
            decisive: Sign::Unknown,
        })
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn validate(&self) -> crate::Result<()> {
        if self.0.try_shape()?.dims().contains(&0) {
            return Err(crate::CvxError::InvalidProblem(
                "log_sum_exp requires a nonempty input".into(),
            ));
        }
        Ok(())
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_log_sum_exp(&value(&self.0)?.value)).into())
    }
}

pub(crate) struct Logistic(Expr);

impl Atom for Logistic {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "logistic"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_elementwise(value(&self.0)?.value, |x| {
            x.max(0.0) + (-x.abs()).exp().ln_1p()
        })
        .into())
    }
}

pub(crate) struct Log(pub(crate) Expr);

impl Atom for Log {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "log"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Unknown)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Concave
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        Some(crate::expr::eval::all_entries(&values[0], in_log_domain))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_log(value(&self.0)?.value).into())
    }
}

pub(crate) struct Log1p(Expr);

impl Atom for Log1p {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "log1p"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::Preserve)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Concave
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        Some(crate::expr::eval::all_entries(&values[0], |x| x > -1.0))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_elementwise(value(&self.0)?.value, f64::ln_1p).into())
    }
}

pub(crate) struct Entropy(pub(crate) Expr);

impl Atom for Entropy {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "entropy"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Unknown)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Concave
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::NEITHER
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        Some(crate::expr::eval::all_entries(
            &values[0],
            in_entropy_domain,
        ))
    }

    fn requires_affine(&self, _: usize) -> bool {
        true
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_entropy(value(&self.0)?.value).into())
    }
}

/// Elementwise exponential `exp(x)`.
///
/// Convex and increasing, so `x` may be any convex expression.
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(());
/// assert!(exp(&exp(&x)).is_convex());
/// assert!(!exp(&sqrt(&x)).is_convex());
/// ```
pub fn exp(x: &Expr) -> Expr {
    Expr::atom(Exp(x.clone()))
}

/// Scalar `log(sum_i exp(x_i))` over all entries of `x`.
///
/// Convex and increasing. For an empty input, [`Expr::value`] returns
/// negative infinity and [`crate::Problem::compile`] returns an error.
pub fn log_sum_exp(x: &Expr) -> Expr {
    Expr::atom(LogSumExp(x.clone()))
}

/// Elementwise logistic loss `log(1 + exp(x))`.
///
/// Convex and increasing. For labels `y_i` in `{-1, 1}` and scores `s_i`,
/// the loss per observation is `logistic(-y_i s_i)`.
///
/// ```
/// use cvxrust::prelude::*;
/// # fn main() -> Result<()> {
/// let labels = constant(vec![1.0, 1.0, -1.0]);
/// let theta = variable(());
/// let loss = sum(&logistic(&(-labels * &theta)));
/// let solution = Problem::minimize(loss).solve()?;
/// assert_eq!(solution.status, SolveStatus::Optimal);
/// # Ok(())
/// # }
/// ```
pub fn logistic(x: &Expr) -> Expr {
    Expr::atom(Logistic(x.clone()))
}

/// Elementwise natural logarithm `log(x)`.
///
/// Concave for concave `x`, with domain `x > 0`.
pub fn log(x: &Expr) -> Expr {
    Expr::atom(Log(x.clone()))
}

/// Elementwise natural logarithm `log(1 + x)`, evaluated accurately near zero.
///
/// Concave and increasing for `x > -1`. Preserves the sign of `x`.
pub fn log1p(x: &Expr) -> Expr {
    Expr::atom(Log1p(x.clone()))
}

/// Elementwise entropy `-x * log(x)`.
///
/// Concave for affine `x`, with domain `x >= 0`. By continuity, `entropy(0) = 0`.
/// [`Expr::value`] returns negative infinity for negative entries.
pub fn entropy(x: &Expr) -> Expr {
    Expr::atom(Entropy(x.clone()))
}

fn in_log_domain(x: f64) -> bool {
    x > 0.0
}

fn in_entropy_domain(x: f64) -> bool {
    x >= 0.0
}

fn eval_exp(x: Array) -> Array {
    eval_elementwise(x, f64::exp)
}

fn eval_log_sum_exp(x: &Array) -> f64 {
    // Each implicit sparse zero contributes exp(0) = 1.
    let zeros = match x {
        Array::Sparse(m) => m.nrows() as f64 * m.ncols() as f64 - m.nnz() as f64,
        _ => 0.0,
    };
    let entries = stored_values(x)
        .iter()
        .map(|&v| (v, 1.0))
        .chain((zeros > 0.0).then_some((0.0, zeros)));
    let mut max = f64::NEG_INFINITY;
    for (v, _) in entries.clone() {
        if v.is_nan() {
            return v;
        }
        max = max.max(v);
    }
    if !max.is_finite() {
        return max;
    }

    // Leave one maximum out of the sum so ln_1p retains small terms.
    let mut maxima = 0.0;
    let mut tail = 0.0;
    for (v, count) in entries {
        if v == max {
            maxima += count;
        } else {
            tail += count * (v - max).exp();
        }
    }
    max + ((maxima - 1.0) + tail).ln_1p()
}

fn eval_log(x: Array) -> Array {
    eval_elementwise(x, f64::ln)
}

fn eval_entropy(x: Array) -> Array {
    eval_elementwise(x, |x| {
        if x < 0.0 {
            f64::NEG_INFINITY
        } else if x == 0.0 {
            0.0
        } else {
            -x * x.ln()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::constant;
    use crate::expr::eval::tests::{TestCtx, make_var_scalar, make_var_vec};
    use crate::expr::eval::{ConstantEvaluation, evaluate_constant};
    use crate::{CvxError, Problem, Result, slice, sum};
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use nalgebra::DMatrix;
    use std::f64::consts::LN_2;

    #[test]
    fn test_eval_exp_log() -> Result<()> {
        let (x, ctx) = make_var_scalar(1.0);
        let e = exp(&x);
        let ev = e.value(&ctx)?.as_scalar()?;
        assert!((ev - std::f64::consts::E).abs() < 1e-10);
        let l = log(&x);
        let lv = l.value(&ctx)?.as_scalar()?;
        assert!(lv.abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn log1p_evaluates_and_folds_accurately_near_zero_and_minus_one() -> Result<()> {
        let ctx = TestCtx::default();
        for (x, expected) in [
            (1e-18, 1e-18),
            (-1e-18, -1e-18),
            ((-1.0_f64).next_up(), -53.0 * LN_2),
        ] {
            let expr = log1p(&constant(x));
            let direct = expr.value(&ctx)?.as_scalar()?;
            let compiled = Problem::minimize(expr).compile()?;
            for value in [direct, compiled.objective_offset()] {
                assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn log_sum_exp_and_logistic_evaluate_and_fold_stably() -> Result<()> {
        let ctx = TestCtx::default();
        for (expr, expected) in [
            (log_sum_exp(&constant(vec![1000.0; 2])), 1000.0 + LN_2),
            (log_sum_exp(&constant(vec![-1000.0; 2])), -1000.0 + LN_2),
            (log_sum_exp(&constant(vec![-2.0])), -2.0),
            (logistic(&constant(1000.0)), 1000.0),
            (logistic(&constant(-1000.0)), 0.0),
            (logistic(&constant(0.0)), LN_2),
        ] {
            let value = expr.value(&ctx)?.as_scalar()?;
            let compiled = Problem::minimize(expr).compile()?;
            assert_abs_diff_eq!(value, expected, epsilon = 1e-12);
            assert_abs_diff_eq!(compiled.objective_offset(), expected, epsilon = 1e-12);
        }

        // Adding exp(-40) to one before taking the logarithm would give zero.
        for expr in [
            log_sum_exp(&constant(vec![0.0, -40.0])),
            logistic(&constant(-40.0)),
        ] {
            assert_relative_eq!(
                expr.value(&ctx)?.as_scalar()?,
                (-40.0_f64).exp(),
                epsilon = 0.0,
                max_relative = 1e-12
            );
        }
        Ok(())
    }

    #[test]
    fn log_sum_exp_and_logistic_include_sparse_zeros() -> Result<()> {
        let ctx = TestCtx::default();
        let matrix = DMatrix::from_row_slice(2, 3, &[0.0, -LN_2, 0.0, 0.0, 0.0, -LN_2]);
        for x in [
            constant(crate::sparse::dense_to_csc(&matrix)),
            constant(matrix),
        ] {
            let reduced = log_sum_exp(&x);
            assert_abs_diff_eq!(
                reduced.value(&ctx)?.as_scalar()?,
                5.0_f64.ln(),
                epsilon = 1e-12
            );
            let values = logistic(&x).value(&ctx)?;
            assert_abs_diff_eq!(values[(0, 0)], LN_2, epsilon = 1e-12);
            assert_abs_diff_eq!(values[(0, 1)], 1.5_f64.ln(), epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn empty_log_sum_exp_is_defined_only_for_evaluation() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![1.0, 2.0]);
        for empty in [constant(Vec::<f64>::new()), slice(&x, 1, 1)] {
            let reduced = log_sum_exp(&empty);
            assert_eq!(reduced.value(&ctx)?.as_scalar()?, f64::NEG_INFINITY);
            for problem in [
                Problem::minimize(reduced.clone()),
                Problem::minimize(sum(&x)).subject_to([reduced.le(0.0)]),
            ] {
                assert!(matches!(
                    problem.compile(),
                    Err(CvxError::InvalidProblem(_))
                ));
            }

            let loss = logistic(&empty);
            assert_eq!(loss.shape(), empty.shape());
            assert_eq!(loss.value(&ctx)?.size(), 0);
            let solution = Problem::minimize(sum(&loss)).solve()?;
            assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn entropy_evaluates_each_entry_at_the_supplied_point() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![-1.0, -0.0, 0.0, 0.5]);
        let h = entropy(&x);
        let values = h.value(&ctx)?;
        assert_eq!(values[(0, 0)], f64::NEG_INFINITY);
        assert_eq!(values[(1, 0)], 0.0);
        assert_eq!(values[(2, 0)], 0.0);
        approx::assert_abs_diff_eq!(values[(3, 0)], 0.5 * 2.0_f64.ln(), epsilon = 1e-12);
        assert_eq!(crate::sum(&h).value(&ctx)?.as_scalar()?, f64::NEG_INFINITY);

        let (x, ctx) = make_var_scalar(f64::NAN);
        assert!(entropy(&x).value(&ctx)?.as_scalar()?.is_nan());
        Ok(())
    }

    #[test]
    fn entropy_includes_zero_in_its_domain() -> Result<()> {
        let zero = constant(0.0);
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&entropy(&zero)) else {
            panic!("expected entropy to be defined at zero");
        };
        assert!(value.as_scalar()?.abs() < 1e-12);
        for invalid in [log(&zero), entropy(&constant(-1.0))] {
            assert!(matches!(
                evaluate_constant(&invalid),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
        Ok(())
    }
}
