/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise powers and square roots.

use super::{Atom, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::numeric::eval_elementwise;
use crate::expr::eval::{Operand, Values};
use crate::expr::power::PowerKind;
use crate::expr::{Array, Expr};

pub(crate) struct Power(pub(crate) Expr, pub(crate) f64);

impl Atom for Power {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "power"
    }

    fn debug_fields(&self, node: &mut std::fmt::DebugStruct<'_, '_>) {
        node.field("exponent", &self.1);
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        match PowerKind::classify(self.1) {
            Some(PowerKind::Identity) => Request::Operands(SignRule::Preserve),
            Some(_) => Request::Known(Sign::Nonnegative),
            None => Request::Known(Sign::Unknown),
        }
    }

    fn curvature(&self) -> Curvature {
        match PowerKind::classify(self.1) {
            Some(PowerKind::Zero) => Curvature::Constant,
            Some(PowerKind::Identity) => Curvature::Affine,
            Some(PowerKind::Concave) => Curvature::Concave,
            Some(_) => Curvature::Convex,
            None => Curvature::Unknown,
        }
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        match PowerKind::classify(self.1) {
            Some(PowerKind::Even) => Monotonicity::signed(sign(&self.0)),
            Some(PowerKind::Negative) => Monotonicity::DECREASING,
            // A nonlinear epigraph cannot impose the lower bound x >= 0.
            Some(PowerKind::Convex) if !sign(&self.0).is_nonneg() => Monotonicity::NEITHER,
            Some(PowerKind::Zero) => Monotonicity::signed(Sign::Zero),
            _ => Monotonicity::INCREASING,
        }
    }

    fn valid_parameters(&self) -> bool {
        PowerKind::classify(self.1).is_some()
    }

    fn in_domain(&self, values: &[Array]) -> Option<bool> {
        let kind = PowerKind::classify(self.1)?;
        Some(crate::expr::eval::all_entries(&values[0], |x| {
            kind.contains(x)
        }))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_power(value(&self.0)?.value, self.1).into())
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
    Expr::atom(Power(x.clone(), p))
}

/// Square root: `sqrt(x) = x^(0.5)`.
///
/// Concave for concave `x`, with domain `x >= 0`; see [`power`].
pub fn sqrt(x: &Expr) -> Expr {
    power(x, 0.5)
}

/// Elementwise reciprocal `1 / x` on the domain `x > 0`.
///
/// Convex and decreasing. Equivalent to [`power(x, -1.0)`](power).
///
/// Split a budget of two between two links with rates `log(1 + x_i)`.
/// Sending one unit on each link takes the least total time at `x = [1, 1]`.
/// The reciprocal requires each rate to be positive.
///
/// ```
/// use cvxrust::prelude::*;
/// # fn main() -> Result<()> {
/// let x = variable(2);
/// let time = sum(&inv_pos(&log1p(&x)));
/// let solution = Problem::minimize(time)
///     .subject_to([sum(&x).le(2.0)])
///     .solve()?;
/// assert_eq!(solution.status, SolveStatus::Optimal);
/// assert!((solution.value.unwrap() - 2.0 / std::f64::consts::LN_2).abs() < 1e-6);
/// # let allocation = x.value(&solution)?;
/// # for i in 0..2 {
/// #     assert!((allocation[(i, 0)] - 1.0).abs() < 1e-4);
/// # }
/// # Ok(())
/// # }
/// ```
pub fn inv_pos(x: &Expr) -> Expr {
    power(x, -1.0)
}

fn eval_power(x: Array, p: f64) -> Array {
    eval_elementwise(x, |x| x.powf(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constant;
    use crate::expr::eval::arr_to_dense;
    use crate::expr::eval::tests::{TestCtx, make_var_vec};
    use nalgebra::DMatrix;

    #[test]
    fn inv_pos_matches_power_minus_one() -> crate::Result<()> {
        let ctx = TestCtx::default();
        let matrix = DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        for x in [constant(2.0), constant(vec![0.5, 3.0]), constant(matrix)] {
            let reciprocal = inv_pos(&x);
            assert_eq!(reciprocal.shape(), x.shape());
            approx::assert_abs_diff_eq!(
                arr_to_dense(reciprocal.value(&ctx)?),
                arr_to_dense(power(&x, -1.0).value(&ctx)?),
                epsilon = 1e-12
            );
        }
        Ok(())
    }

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
