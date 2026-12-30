/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Positive and negative parts and elementwise extrema.

use super::properties::{OutputSign, Properties, ShapeRule};
use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::dcp::{
    Request, Sign, composition::Composition, curvature::CurvatureRule, monotonicity::Monotonicity,
    sign::SignRule,
};
use crate::expr::eval::numeric::eval_elementwise;
use crate::expr::eval::{arr_to_dense, broadcast_arrays};
use crate::expr::{Array, Expr, ExprKind, Shape};

pub(super) fn pos_properties(x: &Expr) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Same(x),
        sign: OutputSign::Known(Sign::Nonnegative),
        curvature: Request::Operands(CurvatureRule::Compose(
            Composition::Convex,
            Monotonicity::INCREASING,
        )),
    }
}

pub(super) fn neg_part_properties(x: &Expr) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Same(x),
        sign: OutputSign::Known(Sign::Nonnegative),
        curvature: Request::Operands(CurvatureRule::Compose(
            Composition::Convex,
            Monotonicity::DECREASING,
        )),
    }
}

pub(super) fn maximum_properties(xs: &[Expr]) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Elementwise(xs),
        sign: OutputSign::Operands(SignRule::Maximum),
        curvature: Request::Operands(CurvatureRule::Compose(
            Composition::Convex,
            Monotonicity::INCREASING,
        )),
    }
}

pub(super) fn minimum_properties(xs: &[Expr]) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Elementwise(xs),
        sign: OutputSign::Operands(SignRule::Minimum),
        curvature: Request::Operands(CurvatureRule::Compose(
            Composition::Concave,
            Monotonicity::INCREASING,
        )),
    }
}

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

/// Elementwise maximum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn maximum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    extremum(exprs, "maximum", ExprKind::Maximum)
}

/// Elementwise minimum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn minimum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    extremum(exprs, "minimum", ExprKind::Minimum)
}

fn extremum(
    exprs: impl IntoIterator<Item = Expr>,
    name: &str,
    build: impl FnOnce(Vec<Expr>) -> ExprKind,
) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(!exprs.is_empty(), "{name} requires at least one expression");
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::new(build(exprs))
}

pub(crate) fn eval_pos(x: Array) -> Array {
    eval_elementwise(x, |x| x.max(0.0))
}

pub(crate) fn eval_neg_part(x: Array) -> Array {
    eval_elementwise(x, |x| (-x).max(0.0))
}

pub(crate) fn eval_maximum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
    eval_extremum(arrays, "maximum", f64::max)
}

pub(crate) fn eval_minimum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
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
                Expr::new(ExprKind::Maximum(args.clone())),
                Expr::new(ExprKind::Maximum(vec![
                    Expr::new(ExprKind::Maximum(vec![scalar.clone(), row.clone()])),
                    col.clone(),
                ])),
                vec![3.0, 4.0, 3.0, 4.0, 5.0, 5.0],
            ),
            (
                Expr::new(ExprKind::Minimum(args)),
                Expr::new(ExprKind::Minimum(vec![
                    Expr::new(ExprKind::Minimum(vec![scalar, row])),
                    col,
                ])),
                vec![1.0, 1.0, 2.0, 3.0, 2.0, 3.0],
            ),
        ] {
            let expected = DMatrix::from_vec(2, 3, expected);
            for expression in [direct, nested] {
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
}
