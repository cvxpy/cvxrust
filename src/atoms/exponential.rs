/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Exponential and logarithmic functions.

use super::broadcast::broadcast_exprs;
use super::{Atom, ShapeRule};
use crate::dcp::sign::{SignRule, add_sign};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity};
use crate::expr::eval::numeric::{eval_elementwise, stored_values};
use crate::expr::eval::{Operand, Values, arr_to_dense};
use crate::expr::{Array, Expr, Shape};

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

pub(crate) enum Divergence {
    RelEntr([Expr; 2]),
    KlDiv([Expr; 2]),
}

impl Atom for Divergence {
    fn args(&self) -> &[Expr] {
        match self {
            Self::RelEntr(args) | Self::KlDiv(args) => args,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::RelEntr(_) => "rel_entr",
            Self::KlDiv(_) => "kl_div",
        }
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Broadcast(self.args())
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(match self {
            Self::RelEntr(_) => Sign::Unknown,
            Self::KlDiv(_) => Sign::Nonnegative,
        })
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, index: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        match (self, index) {
            (Self::RelEntr(_), 1) => Monotonicity::DECREASING,
            _ => Monotonicity::NEITHER,
        }
    }

    fn prepare_fold(&self, values: &mut [Array]) -> Option<()> {
        // Pair corresponding entries, including implicit zeros in either operand.
        for value in values {
            if let Array::Sparse(m) = value {
                Shape::matrix(m.nrows(), m.ncols())
                    .validate_storage()
                    .ok()?;
                *value = Array::Dense(crate::sparse::csc_to_dense(m));
            }
        }
        Some(())
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        let x = stored_values(&values[0]);
        let y = stored_values(&values[1]);
        Some(x.iter().zip(y).all(|(&x, &y)| in_divergence_domain(x, y)))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let x = value(&self.args()[0])?.value;
        let y = value(&self.args()[1])?.value;
        Ok(match (x, y) {
            (Array::Scalar(x), Array::Scalar(y)) => Array::Scalar(self.eval_entry(x, y)),
            (x, y) => {
                let mut result = arr_to_dense(x);
                result.zip_apply(&arr_to_dense(y), |x, y| *x = self.eval_entry(*x, y));
                Array::Dense(result)
            }
        }
        .into())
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

/// Elementwise relative entropy `x * log(x / y)`.
///
/// Convex for affine `x` and concave `y`. The inputs broadcast elementwise.
/// The value is finite for `x > 0, y > 0` and zero for `x = 0, y >= 0`.
/// Outside this domain, [`Expr::value`] returns positive infinity.
///
/// # Panics
///
/// Panics on incompatible shapes.
pub fn rel_entr(x: &Expr, y: &Expr) -> Expr {
    let (x, y) = broadcast_exprs(x.clone(), y.clone());
    Expr::atom(Divergence::RelEntr([x, y]))
}

/// Elementwise Kullback-Leibler divergence `x * log(x / y) - x + y`.
///
/// Nonnegative and convex for affine `x` and `y`. The inputs broadcast as in
/// [`rel_entr`] and have the same domain. For `x = 0, y >= 0`, the value is `y`.
///
/// The probability vector closest to `p` in KL divergence is `p` itself.
/// The domain of `kl_div` enforces `x >= 0`.
///
/// ```
/// use cvxrust::prelude::*;
/// # fn main() -> Result<()> {
/// let p = constant(vec![0.15, 0.35, 0.50]);
/// let x = variable(3);
/// let solution = Problem::minimize(sum(&kl_div(&x, &p)))
///     .subject_to([sum(&x).eq(1.0)])
///     .solve()?;
/// assert_eq!(solution.status, SolveStatus::Optimal);
/// assert!(solution.value.unwrap().abs() < 1e-6);
/// assert!(norm_inf(&(&x - &p)).value(&solution)?.as_scalar()? < 1e-4);
/// # Ok(())
/// # }
/// ```
///
/// # Panics
///
/// Panics on incompatible shapes.
pub fn kl_div(x: &Expr, y: &Expr) -> Expr {
    let (x, y) = broadcast_exprs(x.clone(), y.clone());
    Expr::atom(Divergence::KlDiv([x, y]))
}

fn in_log_domain(x: f64) -> bool {
    x > 0.0
}

fn in_entropy_domain(x: f64) -> bool {
    x >= 0.0
}

fn in_divergence_domain(x: f64, y: f64) -> bool {
    (x == 0.0 && y >= 0.0) || (x > 0.0 && y > 0.0)
}

impl Divergence {
    fn eval_entry(&self, x: f64, y: f64) -> f64 {
        if x.is_nan() || y.is_nan() {
            return f64::NAN;
        }
        if !in_divergence_domain(x, y) {
            return f64::INFINITY;
        }
        if x == 0.0 {
            return match self {
                Self::RelEntr(_) => 0.0,
                Self::KlDiv(_) => y,
            };
        }

        // Keep small differences near equality and avoid overflow in x / y.
        let d = x - y;
        let log_ratio = if d.abs() < 0.5 * y {
            (d / y).ln_1p()
        } else {
            x.ln() - y.ln()
        };
        match self {
            Self::RelEntr(_) => x * log_ratio,
            // Round once, then discard negative roundoff while preserving NaN.
            Self::KlDiv(_) => x.mul_add(log_ratio, -d).clamp(0.0, f64::INFINITY),
        }
    }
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
    fn rel_entr_and_kl_div_evaluate_and_fold_stably() -> Result<()> {
        let ctx = TestCtx::default();
        let x = constant(100_000_001.0);
        let y = constant(100_000_000.0);
        // High-precision references. Forming x / y first can erase the KL value.
        for (expr, expected, tolerance) in [
            (rel_entr(&x, &y), 1.000000005, 1e-14),
            (rel_entr(&y, &x), -0.999999995, 1e-14),
            (kl_div(&x, &y), 4.999999983333333e-9, 1e-6),
            (kl_div(&y, &x), 4.999999966666667e-9, 1e-6),
            (kl_div(&x, &x), 0.0, 1e-14),
            // The product x * log(x / y) alone overflows.
            (
                kl_div(&constant(1e308), &constant(1e307)),
                1.402585092994046e308,
                1e-12,
            ),
        ] {
            let direct = expr.value(&ctx)?.as_scalar()?;
            let compiled = Problem::minimize(expr).compile()?;
            for value in [direct, compiled.objective_offset()] {
                assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = tolerance);
            }
        }

        // Rounding at adjacent inputs must preserve the sign of a folded KL weight.
        let kl = kl_div(&constant(0.707_f64.next_up()), &constant(0.707));
        assert!(kl.value(&ctx)?.as_scalar()? >= 0.0);
        assert!(kl.is_nonneg());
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
