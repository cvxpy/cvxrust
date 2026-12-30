/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise exponential, logarithm, and entropy.

use super::properties::{OutputSign, Properties, ShapeRule};
use crate::dcp::{
    Curvature, Request, Sign, composition::Composition, curvature::CurvatureRule,
    monotonicity::Monotonicity,
};
use crate::expr::eval::numeric::eval_elementwise;
use crate::expr::{Array, Expr, ExprKind};

pub(super) fn exp_properties(x: &Expr) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Same(x),
        sign: OutputSign::Known(Sign::Nonnegative),
        curvature: Request::Operands(CurvatureRule::AffineInput(Curvature::Convex)),
    }
}

pub(super) fn log_properties(x: &Expr) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Same(x),
        sign: OutputSign::Known(Sign::Unknown),
        curvature: Request::Operands(CurvatureRule::Compose(
            Composition::Concave,
            Monotonicity::INCREASING,
        )),
    }
}

pub(super) fn entropy_properties(x: &Expr) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Same(x),
        sign: OutputSign::Known(Sign::Unknown),
        curvature: Request::Operands(CurvatureRule::AffineInput(Curvature::Concave)),
    }
}

/// Elementwise exponential `exp(x)`.
///
/// Convex for affine `x`.
pub fn exp(x: &Expr) -> Expr {
    Expr::new(ExprKind::Exp(x.clone()))
}

/// Elementwise natural logarithm `log(x)`.
///
/// Concave for concave `x`, with domain `x > 0`.
pub fn log(x: &Expr) -> Expr {
    Expr::new(ExprKind::Log(x.clone()))
}

/// Elementwise entropy `-x * log(x)`.
///
/// Concave for affine `x`, with domain `x >= 0`. By continuity, `entropy(0) = 0`.
pub fn entropy(x: &Expr) -> Expr {
    Expr::new(ExprKind::Entropy(x.clone()))
}

pub(crate) fn in_log_domain(x: f64) -> bool {
    x > 0.0
}

pub(crate) fn in_entropy_domain(x: f64) -> bool {
    x >= 0.0
}

pub(crate) fn eval_exp(x: Array) -> Array {
    eval_elementwise(x, f64::exp)
}

pub(crate) fn eval_log(x: Array) -> Array {
    eval_elementwise(x, f64::ln)
}

pub(crate) fn eval_entropy(x: Array) -> Array {
    eval_elementwise(x, |x| if x <= 0.0 { 0.0 } else { -x * x.ln() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Result;
    use crate::expr::constant;
    use crate::expr::eval::tests::make_var_scalar;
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
