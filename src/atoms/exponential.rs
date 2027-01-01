/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise exponential, logarithm, and entropy.

use super::{Atom, ElementwiseDomain, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::numeric::eval_elementwise;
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

pub(crate) struct Log(pub(crate) Expr);

impl Log {
    pub(crate) const DOMAIN: ElementwiseDomain = ElementwiseDomain::Positive;
}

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
        Some(Self::DOMAIN.contains_all(&values[0]))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_log(value(&self.0)?.value).into())
    }
}

pub(crate) struct Entropy(pub(crate) Expr);

impl Entropy {
    pub(crate) const DOMAIN: ElementwiseDomain = ElementwiseDomain::Nonnegative;
}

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
        Some(Self::DOMAIN.contains_all(&values[0]))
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

/// Elementwise natural logarithm `log(x)`.
///
/// Concave for concave `x`, with domain `x > 0`.
pub fn log(x: &Expr) -> Expr {
    Expr::atom(Log(x.clone()))
}

/// Elementwise entropy `-x * log(x)`.
///
/// Concave for affine `x`, with domain `x >= 0`. By continuity, `entropy(0) = 0`.
/// [`Expr::value`] returns negative infinity for negative entries.
pub fn entropy(x: &Expr) -> Expr {
    Expr::atom(Entropy(x.clone()))
}

fn eval_exp(x: Array) -> Array {
    eval_elementwise(x, f64::exp)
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
    use crate::Result;
    use crate::expr::constant;
    use crate::expr::eval::tests::{make_var_scalar, make_var_vec};
    use crate::expr::eval::{ConstantEvaluation, evaluate_constant};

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
