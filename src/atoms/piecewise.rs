/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Positive and negative parts and elementwise extrema.

use super::{Atom, ShapeRule};
use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::numeric::eval_elementwise;
use crate::expr::eval::{Operand, Values};
use crate::expr::eval::{arr_to_dense, broadcast_arrays};
use crate::expr::{Array, Expr, Shape};

pub(crate) struct Pos(pub(crate) Expr);

impl Atom for Pos {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "pos"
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
        Ok(eval_pos(value(&self.0)?.value).into())
    }
}

pub(crate) struct NegPart(pub(crate) Expr);

impl Atom for NegPart {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "neg_part"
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
        Monotonicity::DECREASING
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_neg_part(value(&self.0)?.value).into())
    }
}

// One nonnegative argument suffices for a nonnegative maximum. All
// arguments must be nonpositive to prove the other direction.
fn maximum_sign(a: Sign, b: Sign) -> Sign {
    match (
        a.is_nonneg() || b.is_nonneg(),
        a.is_nonpos() && b.is_nonpos(),
    ) {
        (true, true) => Sign::Zero,
        (true, false) => Sign::Nonnegative,
        (false, true) => Sign::Nonpositive,
        (false, false) => Sign::Unknown,
    }
}

pub(crate) struct Maximum(pub(crate) Vec<Expr>);

impl Atom for Maximum {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "maximum"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Broadcast(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::Reduce {
            result: Sign::Nonpositive,
            combine: maximum_sign,
            decisive: Sign::Nonnegative,
        })
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn decisive(&self, input: Curvature) -> bool {
        !input.is_convex()
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let args = self
            .0
            .iter()
            .map(|arg| Ok((value(arg)?.value, arg.try_shape()?)))
            .collect::<crate::Result<_>>()?;
        eval_maximum(args).map(Into::into)
    }
}

pub(crate) struct Minimum(pub(crate) Vec<Expr>);

impl Atom for Minimum {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "minimum"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Broadcast(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::Reduce {
            result: Sign::Nonnegative,
            combine: |a, b| maximum_sign(a.negate(), b.negate()).negate(),
            decisive: Sign::Nonpositive,
        })
    }

    fn curvature(&self) -> Curvature {
        Curvature::Concave
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn decisive(&self, input: Curvature) -> bool {
        !input.is_concave()
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let args = self
            .0
            .iter()
            .map(|arg| Ok((value(arg)?.value, arg.try_shape()?)))
            .collect::<crate::Result<_>>()?;
        eval_minimum(args).map(Into::into)
    }
}

/// Positive part: `max(x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing
pub fn pos(x: &Expr) -> Expr {
    Expr::atom(Pos(x.clone()))
}

/// Negative part: `max(-x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Decreasing
pub fn neg_part(x: &Expr) -> Expr {
    Expr::atom(NegPart(x.clone()))
}

/// Elementwise maximum of expressions, with broadcasting.
///
/// Convex for convex arguments. The result is nonnegative if any argument
/// is nonnegative and nonpositive if all arguments are nonpositive.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn maximum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    extremum(exprs, "maximum", Maximum)
}

/// Elementwise minimum of expressions, with broadcasting.
///
/// Concave for concave arguments. The result is nonpositive if any argument
/// is nonpositive and nonnegative if all arguments are nonnegative.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn minimum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    extremum(exprs, "minimum", Minimum)
}

fn extremum<A: Atom + 'static>(
    exprs: impl IntoIterator<Item = Expr>,
    name: &str,
    build: impl FnOnce(Vec<Expr>) -> A,
) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(!exprs.is_empty(), "{name} requires at least one expression");
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::atom(build(exprs))
}

fn eval_pos(x: Array) -> Array {
    eval_elementwise(x, |x| x.max(0.0))
}

fn eval_neg_part(x: Array) -> Array {
    eval_elementwise(x, |x| (-x).max(0.0))
}

fn eval_maximum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
    eval_extremum(arrays, "maximum", f64::max)
}

fn eval_minimum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
    eval_extremum(arrays, "minimum", f64::min)
}

fn eval_extremum(
    arrays: Vec<(Array, Shape)>,
    name: &str,
    combine: impl Fn(f64, f64) -> f64 + Copy,
) -> crate::Result<Array> {
    let mut operands = broadcast_arrays(arrays)?.into_iter().map(arr_to_dense);
    let Some(first) = operands.next() else {
        return Err(crate::CvxError::InvalidProblem(format!(
            "{name} of empty list"
        )));
    };
    let result = operands.try_fold(first, |acc, m| {
        if acc.shape() != m.shape() {
            return Err(crate::CvxError::InvalidProblem(format!(
                "Shape mismatch in {name}"
            )));
        }
        Ok(acc.zip_map(&m, combine))
    })?;
    Ok(Array::Dense(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcp::Curvature;
    use crate::expr::eval::tests::{TestCtx, make_var_vec};
    use crate::expr::{constant, variable};
    use nalgebra::DMatrix;

    #[test]
    fn parts_preserve_shape_and_split_mixed_signs() -> crate::Result<()> {
        let (x, ctx) = make_var_vec(vec![-2.0, 0.0, 3.0]);
        for (expr, expected) in [(pos(&x), [0.0, 0.0, 3.0]), (neg_part(&x), [2.0, 0.0, 0.0])] {
            assert_eq!(expr.shape(), x.shape());
            assert!(expr.is_nonneg());
            assert_eq!(expr.curvature(), Curvature::Convex);
            let value = expr.value(&ctx)?;
            for (row, entry) in expected.into_iter().enumerate() {
                assert!((value[(row, 0)] - entry).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_direct_extrema_broadcast_multiple_and_nested_arguments() {
        let ctx = TestCtx::default();
        let scalar = constant(3.0);
        let row = constant(nalgebra::DMatrix::from_vec(1, 3, vec![1.0, 3.0, 5.0]));
        let col = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
        let args = vec![scalar.clone(), row.clone(), col.clone()];
        for (direct, nested, expected) in [
            (
                Expr::atom(Maximum(args.clone())),
                Expr::atom(Maximum(vec![
                    Expr::atom(Maximum(vec![scalar.clone(), row.clone()])),
                    col.clone(),
                ])),
                vec![3.0, 4.0, 3.0, 4.0, 5.0, 5.0],
            ),
            (
                Expr::atom(Minimum(args)),
                Expr::atom(Minimum(vec![Expr::atom(Minimum(vec![scalar, row])), col])),
                vec![1.0, 1.0, 2.0, 3.0, 2.0, 3.0],
            ),
        ] {
            let expected = DMatrix::from_vec(2, 3, expected);
            for expression in [direct, nested] {
                assert_eq!(expression.shape(), Shape::matrix(2, 3));
                let actual = arr_to_dense(expression.value(&ctx).unwrap());
                assert_eq!(actual.shape(), expected.shape());
                assert!((actual - &expected).norm() < 1e-12);
            }
        }
    }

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

        let crate::expr::ExprKind::Atom(atom) = m.kind() else {
            panic!("expected an extremum")
        };
        assert_eq!(atom.args().len(), 3);
        assert!(
            atom.args()
                .iter()
                .all(|arg| arg.shape() == Shape::vector(5))
        );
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

        let crate::expr::ExprKind::Atom(atom) = m.kind() else {
            panic!("expected an extremum")
        };
        assert_eq!(atom.args().len(), 3);
        assert!(
            atom.args()
                .iter()
                .all(|arg| arg.shape() == Shape::vector(5))
        );
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
    fn test_minimum_incompatible_shapes_panic() {
        let x = variable(2);
        let y = variable(3);
        let _ = minimum(vec![x, y]);
    }
}
