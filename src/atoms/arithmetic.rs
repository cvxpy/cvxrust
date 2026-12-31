/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Arithmetic, matrix products, and scalar promotion.

use nalgebra::DMatrix;

use super::broadcast::broadcast_exprs;
use super::structural::transpose;
use super::{Atom, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::{Operand, Values};
use crate::expr::eval::{arr_to_dense, broadcast_pair, check_shape};
use crate::expr::{Array, Expr, Shape};

pub(crate) struct Add(pub(crate) [Expr; 2]);

impl Atom for Add {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "add"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Broadcast(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::ADD)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Affine
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn is_arithmetic_or_structural(&self) -> bool {
        true
    }

    fn compose(&self, inputs: &[Curvature], _: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        inputs
            .iter()
            .copied()
            .fold(Curvature::Constant, crate::dcp::curvature::add_curvature)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let [a, b] = &self.0;
        let (left, ls) = value(a)?.with_shape(a)?;
        let (right, rs) = value(b)?.with_shape(b)?;
        let result = eval_add(left, &ls, right, &rs)?;
        Ok(Operand {
            value: result,
            shape: Some(ls.try_broadcast(&rs)?),
        })
    }
}

pub(crate) struct Neg(pub(crate) Expr);

impl Atom for Neg {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "neg"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::Negate)
    }

    fn nonzero_entries(&self) -> Request<bool, &Expr> {
        Request::Operands(&self.0)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Affine
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::DECREASING
    }

    fn is_arithmetic_or_structural(&self) -> bool {
        true
    }

    fn compose(&self, inputs: &[Curvature], _: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        inputs[0].negate()
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let mut x = value(&self.0)?;
        x.value = eval_neg(x.value);
        Ok(x)
    }
}

pub(crate) struct Mul(pub(crate) [Expr; 2]);

impl Atom for Mul {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "mul"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Broadcast(&self.0)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::MULTIPLY)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Affine
    }

    fn monotonicity(&self, index: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0[1 - index]))
    }

    fn is_arithmetic_or_structural(&self) -> bool {
        true
    }

    fn compose(&self, inputs: &[Curvature], sign: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        mul_curvature(&self.0[0], &self.0[1], inputs, sign)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let [a, b] = &self.0;
        let (left, ls) = value(a)?.with_shape(a)?;
        let (right, rs) = value(b)?.with_shape(b)?;
        let result = eval_mul(left, &ls, right, &rs)?;
        Ok(Operand {
            value: result,
            shape: Some(ls.try_broadcast(&rs)?),
        })
    }
}

pub(crate) struct MatMul(pub(crate) [Expr; 2]);

impl Atom for MatMul {
    fn args(&self) -> &[Expr] {
        &self.0
    }

    fn name(&self) -> &'static str {
        "matmul"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::MatMul(&self.0[0], &self.0[1])
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::MULTIPLY)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Affine
    }

    fn monotonicity(&self, index: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0[1 - index]))
    }

    fn is_arithmetic_or_structural(&self) -> bool {
        true
    }

    fn compose(&self, inputs: &[Curvature], sign: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        mul_curvature(&self.0[0], &self.0[1], inputs, sign)
    }

    fn validate(&self) -> crate::Result<()> {
        let left = self.0[0].try_shape()?;
        let right = self.0[1].try_shape()?;
        let shape = left.matmul(&right).ok_or_else(|| {
            crate::CvxError::NotDcp(format!("cannot matrix-multiply shapes {left} and {right}"))
        })?;
        shape.validate_storage()
    }

    fn validate_storage(&self, expr: &Expr) -> crate::Result<()> {
        expr.try_evaluation_shape().map(drop)
    }

    fn valid_curvature_input(&self, expr: &Expr) -> bool {
        self.validate_storage(expr).is_ok()
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        let [a, b] = &self.0;
        let (left, ls) = value(a)?.with_shape(a)?;
        let (right, rs) = value(b)?.with_shape(b)?;
        let result = eval_matmul(left, &ls, right, &rs)?;
        Ok(result.into())
    }
}

pub(crate) struct Promote(pub(crate) Expr, pub(crate) Shape);

impl Atom for Promote {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "promote"
    }

    fn debug_fields(&self, node: &mut std::fmt::DebugStruct<'_, '_>) {
        node.field("shape", &self.1);
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Fixed(&self.1)
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Operands(SignRule::Preserve)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Affine
    }

    fn monotonicity(&self, _: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::INCREASING
    }

    fn is_arithmetic_or_structural(&self) -> bool {
        true
    }

    fn validate(&self) -> crate::Result<()> {
        self.1.validate_storage()
    }

    fn promoted_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        eval_promote(value(&self.0)?.value, &self.1).map(Into::into)
    }
}

fn mul_curvature(
    a: &Expr,
    b: &Expr,
    inputs: &[Curvature],
    sign: impl FnOnce(&Expr) -> Sign,
) -> Curvature {
    // A zero coefficient cannot make an invalid operand DCP.
    if inputs.contains(&Curvature::Unknown) {
        return Curvature::Unknown;
    }
    let (coefficient, other) = match (inputs[0], inputs[1]) {
        (Curvature::Constant, Curvature::Constant) => return Curvature::Constant,
        (Curvature::Constant, other) => (a, other),
        (other, Curvature::Constant) => (b, other),
        _ => return Curvature::Unknown,
    };
    match sign(coefficient) {
        Sign::Zero => Curvature::Constant,
        Sign::Nonnegative => other,
        Sign::Nonpositive => other.negate(),
        Sign::Unknown if other.is_affine() => Curvature::Affine,
        Sign::Unknown => Curvature::Unknown,
    }
}

pub(crate) fn add_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::atom(Add([lhs, rhs]))
}

pub(crate) fn sub_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::atom(Add([lhs, -rhs]))
}

pub(crate) fn mul_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::atom(Mul([lhs, rhs]))
}

/// Promote a scalar-like expression to a target shape.
pub fn promote(expr: &Expr, shape: impl Into<Shape>) -> Expr {
    let target_shape = shape.into();
    let expr_shape = expr.shape();

    if expr_shape == target_shape {
        return expr.clone();
    }

    assert!(
        expr_shape.is_scalar_like(),
        "only scalar expressions can be promoted"
    );

    Expr::atom(Promote(expr.clone(), target_shape))
}

/// Matrix-vector or matrix-matrix multiplication.
pub fn matmul(a: &Expr, b: &Expr) -> Expr {
    Expr::atom(MatMul([a.clone(), b.clone()]))
}

/// Inner product of two vectors, returning a scalar.
///
/// With matrix operands, compute `a^T b` using the shape rules of [`matmul`].
pub fn dot(a: &Expr, b: &Expr) -> Expr {
    if a.try_shape().is_ok_and(|s| s.is_vector()) && b.try_shape().is_ok_and(|s| s.is_vector()) {
        matmul(a, b)
    } else {
        matmul(&transpose(a), b)
    }
}

fn eval_add(a: Array, a_shape: &Shape, b: Array, b_shape: &Shape) -> crate::Result<Array> {
    let (a, b) = broadcast_pair(a, a_shape, b, b_shape)?;
    match (a, b) {
        (Array::Scalar(x), Array::Scalar(y)) => Ok(Array::Scalar(x + y)),
        (Array::Scalar(s), b) => Ok(Array::Dense(arr_to_dense(b).map(|x| x + s))),
        (a, Array::Scalar(s)) => Ok(Array::Dense(arr_to_dense(a).map(|x| x + s))),
        (a, b) => {
            let am = arr_to_dense(a);
            let bm = arr_to_dense(b);
            if am.nrows() != bm.nrows() || am.ncols() != bm.ncols() {
                return Err(crate::CvxError::InvalidProblem(
                    "Shape mismatch in addition".into(),
                ));
            }
            Ok(Array::Dense(am + bm))
        }
    }
}

fn eval_neg(a: Array) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(-v),
        Array::Dense(m) => Array::Dense(-m),
        a @ Array::Sparse(_) => Array::Dense(-arr_to_dense(a)),
    }
}

fn eval_mul(a: Array, a_shape: &Shape, b: Array, b_shape: &Shape) -> crate::Result<Array> {
    let (a, b) = broadcast_pair(a, a_shape, b, b_shape)?;
    match (a, b) {
        (Array::Scalar(x), Array::Scalar(y)) => Ok(Array::Scalar(x * y)),
        (Array::Scalar(s), b) => Ok(Array::Dense(arr_to_dense(b) * s)),
        (a, Array::Scalar(s)) => Ok(Array::Dense(arr_to_dense(a) * s)),
        (a, b) => {
            let am = arr_to_dense(a);
            let bm = arr_to_dense(b);
            if am.nrows() != bm.nrows() || am.ncols() != bm.ncols() {
                return Err(crate::CvxError::InvalidProblem(
                    "Shape mismatch in element-wise multiply".into(),
                ));
            }
            Ok(Array::Dense(am.component_mul(&bm)))
        }
    }
}

fn eval_matmul(a: Array, a_shape: &Shape, b: Array, b_shape: &Shape) -> crate::Result<Array> {
    let shape = a_shape.try_dense_matmul(b_shape)?;
    check_shape(&a, a_shape)?;
    check_shape(&b, b_shape)?;
    let mut am = arr_to_dense(a);
    let bm = arr_to_dense(b);
    if a_shape.is_vector() {
        am = am.transpose();
    }
    if am.ncols() != bm.nrows() {
        return Err(crate::CvxError::InvalidProblem(
            "Shape mismatch in matrix multiply".into(),
        ));
    }
    let result = am * bm;
    if shape.is_scalar() {
        Ok(Array::Scalar(result[(0, 0)]))
    } else {
        Ok(Array::Dense(result.reshape_generic(
            nalgebra::Dyn(shape.rows()),
            nalgebra::Dyn(shape.cols()),
        )))
    }
}

fn eval_promote(a: Array, shape: &Shape) -> crate::Result<Array> {
    shape.validate_storage()?;
    let scalar = a.scalar_entry().ok_or_else(|| {
        crate::CvxError::InvalidProblem("Only scalar expressions can be promoted".into())
    })?;
    Ok(Array::Dense(DMatrix::from_element(
        shape.rows(),
        shape.cols(),
        scalar,
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::expr::eval::tests::{TestCtx, make_var_scalar};
    use crate::prelude::*;

    #[test]
    fn test_promote_shape_and_metadata() {
        let x = VariableBuilder::new(()).nonneg().build();
        let p = promote(&x, (2, 3));

        assert_eq!(p.shape(), Shape::matrix(2, 3));
        assert_eq!(p.variables(), x.variables());
        assert!(p.curvature().is_affine());
        assert!(p.sign().is_nonneg());
    }

    #[test]
    fn test_promote_accepts_scalar_like_shapes() {
        let row_scalar = constant(vec![2.0]);
        let matrix_scalar = constant(nalgebra::DMatrix::from_vec(1, 1, vec![3.0]));

        assert_eq!(promote(&row_scalar, (2, 2)).shape(), Shape::matrix(2, 2));
        assert_eq!(promote(&matrix_scalar, (2, 2)).shape(), Shape::matrix(2, 2));
    }

    #[test]
    fn test_promote_same_shape_is_noop() {
        let x = variable(3);
        assert_eq!(promote(&x, 3).shape(), Shape::vector(3));
    }

    #[test]
    #[should_panic(expected = "only scalar expressions can be promoted")]
    fn test_promote_rejects_non_scalar_like_shape() {
        let x = variable(2);
        let _ = promote(&x, (2, 2));
    }

    #[test]
    fn test_matmul() {
        let a = variable((3, 4));
        let x = variable(4);
        let b = matmul(&a, &x);
        assert_eq!(b.shape(), Shape::vector(3));
    }

    #[test]
    #[should_panic(expected = "cannot matrix-multiply shapes (3, 4) and (3,)")]
    fn test_invalid_matmul_shape_panics() {
        let a = variable((3, 4));
        let x = variable(3);
        let _ = matmul(&a, &x).shape();
    }

    #[test]
    fn test_affine_is_affine() {
        let x = variable(5);
        let y = variable(5);

        // x + y is affine
        let z = &x + &y;
        assert!(z.is_affine());

        // 2*x is affine
        let z = 2.0 * &x;
        assert!(z.is_affine());

        // sum(x) is affine
        let s = sum(&x);
        assert!(s.is_affine());
    }

    #[test]
    fn test_eval_matmul_preserves_declared_shapes() -> Result<()> {
        for (a_shape, a_values, b_shape, b_values, expected_values) in [
            (
                Shape::vector(3),
                vec![1.0, 2.0, 3.0],
                Shape::vector(3),
                vec![4.0, 5.0, 6.0],
                vec![32.0],
            ),
            (
                Shape::vector(2),
                vec![2.0, 3.0],
                Shape::matrix(2, 3),
                vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                vec![14.0, 19.0, 24.0],
            ),
            (
                Shape::vector(1),
                vec![2.0],
                Shape::matrix(1, 2),
                vec![2.0, 3.0],
                vec![4.0, 6.0],
            ),
            (
                Shape::matrix(2, 3),
                vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                Shape::vector(3),
                vec![1.0, 2.0, 3.0],
                vec![14.0, 32.0],
            ),
            (
                Shape::matrix(2, 3),
                vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                Shape::matrix(3, 2),
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                vec![14.0, 32.0, 32.0, 77.0],
            ),
            (
                Shape::matrix(2, 1),
                vec![2.0, 3.0],
                Shape::scalar(),
                vec![4.0],
                vec![8.0, 12.0],
            ),
        ] {
            let a = variable(a_shape.clone());
            let b = variable(b_shape.clone());
            let expression = matmul(&a, &b);
            let shape = expression.shape();
            let expected = DMatrix::from_vec(shape.rows(), shape.cols(), expected_values);
            for sparse in [false, true] {
                let values = |shape: &Shape, values: Vec<f64>| {
                    let matrix = DMatrix::from_vec(shape.rows(), shape.cols(), values);
                    if sparse {
                        Array::Sparse(crate::sparse::dense_to_csc(&matrix))
                    } else if shape.is_scalar() {
                        Array::Scalar(matrix[(0, 0)])
                    } else {
                        Array::Dense(matrix)
                    }
                };
                let ctx = TestCtx(HashMap::from([
                    (a.id(), values(&a_shape, a_values.clone())),
                    (b.id(), values(&b_shape, b_values.clone())),
                ]));
                let actual = expression.value(&ctx)?;
                if shape.is_scalar() {
                    assert!(matches!(actual, Array::Scalar(_)));
                }
                let actual = arr_to_dense(actual);
                assert_eq!(actual.shape(), expected.shape());
                assert!((actual - &expected).norm() < 1e-12);
                if shape.is_vector() {
                    let reduced = sum_axis(&expression, 0).value(&ctx)?;
                    assert!((reduced.as_scalar()? - expected.sum()).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_matmul_rejects_incompatible_shapes() {
        for (a_shape, b_shape) in [
            (Shape::vector(2), Shape::vector(3)),
            (Shape::matrix(2, 2), Shape::vector(3)),
            (Shape::scalar(), Shape::matrix(1, 1)),
        ] {
            let a = variable(a_shape.clone());
            let b = variable(b_shape.clone());
            let ctx = TestCtx(HashMap::from([
                (
                    a.id(),
                    Array::Dense(DMatrix::zeros(a_shape.rows(), a_shape.cols())),
                ),
                (
                    b.id(),
                    Array::Dense(DMatrix::zeros(b_shape.rows(), b_shape.cols())),
                ),
            ]));
            assert!(matches!(
                matmul(&a, &b).value(&ctx),
                Err(CvxError::InvalidProblem(_))
            ));
        }

        let a = variable(2);
        let b = variable(2);
        for (rows_a, cols_a, rows_b, cols_b) in [(1, 2, 2, 1), (2, 1, 1, 2)] {
            let ctx = TestCtx(HashMap::from([
                (a.id(), Array::Dense(DMatrix::zeros(rows_a, cols_a))),
                (b.id(), Array::Dense(DMatrix::zeros(rows_b, cols_b))),
            ]));
            assert!(matches!(
                matmul(&a, &b).value(&ctx),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn test_eval_matmul_rejects_mismatched_outer_dimensions() {
        let ctx = TestCtx::default();
        // Supply a 1 x 1 value for a nonscalar variable. The inner dimensions still agree.
        for expr in [
            matmul(&variable((3, 1)), &ones((1, 2))),
            matmul(&ones((2, 1)), &variable((1, 3))),
        ] {
            let result = expr.eval_with(|child| match child.kind() {
                crate::expr::ExprKind::Variable(_) => Ok(Array::Scalar(1.0)),
                _ => child.value(&ctx),
            });
            assert!(matches!(result, Err(CvxError::InvalidProblem(_))));
        }
    }

    #[test]
    fn test_eval_add_scalars() -> Result<()> {
        let (x, ctx) = make_var_scalar(3.0);
        let expr = x.clone() + constant(2.0);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 5.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_neg() -> Result<()> {
        let (x, ctx) = make_var_scalar(3.0);
        let expr = -&x;
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v + 3.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_mul_scalar() -> Result<()> {
        let (x, ctx) = make_var_scalar(4.0);
        let expr = &x * 2.5;
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 10.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_promote_scalar_to_matrix() {
        let (x, ctx) = make_var_scalar(2.0);
        let value = promote(&x, (2, 3)).value(&ctx).unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 2);
            assert_eq!(m.ncols(), 3);
            assert!(m.iter().all(|v| (*v - 2.0).abs() < 1e-10));
        } else {
            panic!("expected dense promoted value");
        }
    }

    #[test]
    fn test_eval_scalar_like_broadcast_add_sub_mul() -> Result<()> {
        let matrix = constant(DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]));
        let row_scalar = constant(vec![10.0]);
        let matrix_scalar = constant(DMatrix::from_row_slice(1, 1, &[2.0]));
        let ctx = TestCtx::default();

        let add_value = (&row_scalar + &matrix).value(&ctx)?;
        let sub_value = (&matrix - &row_scalar).value(&ctx)?;
        let mul_value = (&matrix_scalar * &matrix).value(&ctx)?;

        if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
            (add_value, sub_value, mul_value)
        {
            assert_abs_diff_eq!(add[(0, 0)], 11.0, epsilon = 1e-12);
            assert_abs_diff_eq!(add[(1, 1)], 14.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(0, 0)], -9.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(1, 1)], -6.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(0, 0)], 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(1, 1)], 8.0, epsilon = 1e-12);
        } else {
            panic!("expected dense broadcast values");
        }
        Ok(())
    }

    #[test]
    fn test_eval_row_broadcast_add_sub_mul() -> Result<()> {
        let matrix = constant(DMatrix::from_row_slice(
            2,
            3,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ));
        let row = constant(DMatrix::from_row_slice(1, 3, &[10.0, 20.0, 30.0]));
        let ctx = TestCtx::default();

        let add_value = (&row + &matrix).value(&ctx)?;
        let sub_value = (&matrix - &row).value(&ctx)?;
        let mul_value = (&row * &matrix).value(&ctx)?;

        if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
            (add_value, sub_value, mul_value)
        {
            assert_abs_diff_eq!(add[(0, 0)], 11.0, epsilon = 1e-12);
            assert_abs_diff_eq!(add[(1, 0)], 14.0, epsilon = 1e-12);
            assert_abs_diff_eq!(add[(0, 2)], 33.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(0, 1)], -18.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(1, 2)], -24.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(0, 0)], 10.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(1, 1)], 100.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(0, 2)], 90.0, epsilon = 1e-12);
        } else {
            panic!("expected dense row broadcast values");
        }
        Ok(())
    }

    #[test]
    fn test_eval_column_broadcast_add_sub_mul() -> Result<()> {
        let matrix = constant(DMatrix::from_row_slice(
            2,
            3,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ));
        let col = constant(DMatrix::from_row_slice(2, 1, &[10.0, 20.0]));
        let ctx = TestCtx::default();

        let add_value = (&matrix + &col).value(&ctx)?;
        let sub_value = (&matrix - &col).value(&ctx)?;
        let mul_value = (&col * &matrix).value(&ctx)?;

        if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
            (add_value, sub_value, mul_value)
        {
            assert_abs_diff_eq!(add[(0, 0)], 11.0, epsilon = 1e-12);
            assert_abs_diff_eq!(add[(1, 0)], 24.0, epsilon = 1e-12);
            assert_abs_diff_eq!(add[(0, 2)], 13.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(0, 1)], -8.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sub[(1, 2)], -14.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(0, 0)], 10.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(1, 1)], 100.0, epsilon = 1e-12);
            assert_abs_diff_eq!(mul[(1, 2)], 120.0, epsilon = 1e-12);
        } else {
            panic!("expected dense column broadcast values");
        }
        Ok(())
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2, 3) and (3, 2)")]
    fn test_eval_incompatible_broadcast_panics_at_construction() {
        let a = constant(DMatrix::zeros(2, 3));
        let b = constant(DMatrix::zeros(3, 2));

        let _ = &a + &b;
    }
}
