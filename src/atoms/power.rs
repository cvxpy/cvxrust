/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise powers and square roots.

use super::properties::{OutputSign, Properties, ShapeRule};
use crate::dcp::{
    Curvature, Request, Sign, composition::Composition, curvature::CurvatureRule,
    monotonicity::Monotonicity, sign::SignRule,
};
use crate::expr::eval::numeric::eval_elementwise;
use crate::expr::power::PowerKind;
use crate::expr::{Array, Expr, ExprKind};

pub(super) fn properties(x: &Expr, p: f64) -> Properties<'_> {
    let kind = PowerKind::classify(p);
    Properties {
        shape: ShapeRule::Same(x),
        sign: match kind {
            Some(PowerKind::Identity) => OutputSign::Operands(SignRule::Preserve),
            Some(_) => OutputSign::Known(Sign::Nonnegative),
            None => OutputSign::Known(Sign::Unknown),
        },
        curvature: match kind {
            Some(PowerKind::Zero) => Request::Operands(CurvatureRule::ZeroPower),
            Some(PowerKind::Identity) => Request::Operands(CurvatureRule::Preserve),
            Some(PowerKind::Even) => Request::Operands(CurvatureRule::SignedConvex(x)),
            Some(PowerKind::Convex) => Request::Operands(CurvatureRule::ConvexPower(x)),
            Some(PowerKind::Concave) => Request::Operands(CurvatureRule::Compose(
                Composition::Concave,
                Monotonicity::INCREASING,
            )),
            Some(PowerKind::Negative) => Request::Operands(CurvatureRule::Compose(
                Composition::Convex,
                Monotonicity::DECREASING,
            )),
            None => Request::Known(Curvature::Unknown),
        },
    }
}

// An epigraph cannot impose a lower bound on a nonlinear input.
pub(crate) fn convex_power_curvature(input: Curvature, sign: impl FnOnce() -> Sign) -> Curvature {
    if input.is_affine() || (input.is_convex() && sign().is_nonneg()) {
        Curvature::Convex
    } else {
        Curvature::Unknown
    }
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

pub(crate) fn eval_power(x: Array, p: f64) -> Array {
    eval_elementwise(x, |x| x.powf(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::eval::tests::make_var_vec;

    #[test]
    fn powers_apply_entrywise() -> crate::Result<()> {
        let (x, ctx) = make_var_vec(vec![4.0, 9.0]);
        for (expr, expected) in [
            (power(&x, 0.0), [1.0, 1.0]),
            (power(&x, 1.0), [4.0, 9.0]),
            (power(&x, 2.0), [16.0, 81.0]),
            (power(&x, 1.5), [8.0, 27.0]),
            (sqrt(&x), [2.0, 3.0]),
            (power(&x, -1.0), [0.25, 1.0 / 9.0]),
        ] {
            assert_eq!(expr.shape(), x.shape());
            let value = expr.value(&ctx)?;
            for (row, entry) in expected.into_iter().enumerate() {
                assert!((value[(row, 0)] - entry).abs() < 1e-12);
            }
        }
        Ok(())
    }
}
