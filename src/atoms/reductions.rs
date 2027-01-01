/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sums, cumulative sums, and traces.

use nalgebra::DMatrix;

use super::{Atom, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::arr_to_dense;
use crate::expr::eval::{Operand, Values};
use crate::expr::{Array, Expr};

pub(crate) struct Sum(pub(crate) Expr, pub(crate) Option<usize>);

impl Atom for Sum {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "sum"
    }

    fn debug_fields(&self, node: &mut std::fmt::DebugStruct<'_, '_>) {
        node.field("axis", &self.1);
    }

    fn shape(&self) -> ShapeRule<'_> {
        match self.1 {
            None => ShapeRule::Scalar,
            Some(axis) => ShapeRule::Sum(&self.0, axis),
        }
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

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        self.1.is_none().then_some(&self.0)
    }

    fn validate_storage(&self, expr: &Expr) -> crate::Result<()> {
        if self.1.is_some() {
            expr.try_evaluation_shape()?.validate_storage()?;
        }
        Ok(())
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        eval_sum(value(&self.0)?.value, self.1).map(Into::into)
    }
}

pub(crate) struct Cumsum(pub(crate) Expr, pub(crate) Option<usize>);

impl Atom for Cumsum {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "cumsum"
    }

    fn debug_fields(&self, node: &mut std::fmt::DebugStruct<'_, '_>) {
        node.field("axis", &self.1);
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Same(&self.0)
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

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        eval_cumsum(value(&self.0)?.value, self.1).map(Into::into)
    }
}

pub(crate) struct Trace(pub(crate) Expr);

impl Atom for Trace {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "trace"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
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

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_trace(value(&self.0)?.value).into())
    }
}

/// Sum of all elements. The sum of an empty expression is zero.
pub fn sum(expr: &Expr) -> Expr {
    Expr::atom(Sum(expr.clone(), None))
}

/// Sum along a specific axis. Empty sums are zero.
pub fn sum_axis(expr: &Expr, axis: usize) -> Expr {
    let shape = expr.shape();
    assert!(
        axis < shape.ndim().max(1),
        "axis {} out of bounds for shape {}",
        axis,
        shape
    );
    Expr::atom(Sum(expr.clone(), Some(axis)))
}

/// Matrix trace.
pub fn trace(expr: &Expr) -> Expr {
    Expr::atom(Trace(expr.clone()))
}

/// Cumulative sum along axis 0, preserving the expression shape.
///
/// Returns `cumsum([x_1, x_2, x_3]) = [x_1, x_1 + x_2, x_1 + x_2 + x_3]`.
/// For matrices, accumulation proceeds independently down each column.
/// Scalars are unchanged. Use [`cumsum_axis`] to choose a matrix axis.
pub fn cumsum(expr: &Expr) -> Expr {
    Expr::atom(Cumsum(expr.clone(), None))
}

/// Cumulative sum along a specific axis, preserving the expression shape.
///
/// Axis 0 accumulates down each matrix column. Axis 1 accumulates across each
/// row. Scalar and vector expressions support axis 0. A scalar is unchanged.
/// Valid axes are determined by the expression shape, as with [`sum_axis`].
///
/// # Panics
///
/// Panics if `axis` is out of bounds for the expression shape.
///
/// # Example
///
/// ```
/// use cvxrust::prelude::*;
/// # fn main() -> Result<()> {
///
/// let x = variable((2, 2));
/// // Column-major data for [[1, 3], [2, 4]].
/// let values = constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
/// let solution = Problem::minimize(sum(&x))
///     .subject_to([x.eq(values)])
///     .solve()?;
///
/// assert_eq!(solution.status, SolveStatus::Optimal);
/// let down_columns = cumsum(&x).value(&solution)?;        // [[1, 3], [3, 7]]
/// let across_rows = cumsum_axis(&x, 1).value(&solution)?; // [[1, 4], [2, 6]]
/// # Ok(())
/// # }
/// ```
pub fn cumsum_axis(expr: &Expr, axis: usize) -> Expr {
    let shape = expr.shape();
    assert!(
        axis < shape.ndim().max(1),
        "axis {} out of bounds for shape {}",
        axis,
        shape
    );
    Expr::atom(Cumsum(expr.clone(), Some(axis)))
}

fn eval_sum(a: Array, axis: Option<usize>) -> crate::Result<Array> {
    match axis {
        None => {
            let total: f64 = match &a {
                Array::Scalar(v) => *v,
                Array::Dense(m) => m.sum(),
                Array::Sparse(m) => m.values().iter().sum(),
            };
            Ok(Array::Scalar(total))
        }
        Some(0) => {
            // Summing rows produces a column vector of size ncols.
            let m = arr_to_dense(a);
            let result = DMatrix::from_fn(m.ncols(), 1, |j, _| m.column(j).iter().sum::<f64>());
            Ok(Array::Dense(result))
        }
        Some(1) => {
            // Summing columns produces a column vector of size nrows.
            let m = arr_to_dense(a);
            let result = DMatrix::from_fn(m.nrows(), 1, |i, _| m.row(i).iter().sum::<f64>());
            Ok(Array::Dense(result))
        }
        Some(ax) => Err(crate::CvxError::InvalidProblem(format!(
            "Invalid axis {} for sum",
            ax
        ))),
    }
}

fn eval_trace(a: Array) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(v),
        a => {
            let m = arr_to_dense(a);
            Array::Scalar((0..m.nrows().min(m.ncols())).map(|i| m[(i, i)]).sum())
        }
    }
}

fn eval_cumsum(a: Array, axis: Option<usize>) -> crate::Result<Array> {
    let mut m = arr_to_dense(a);
    match axis {
        None | Some(0) => {
            // Cumsum along rows
            for i in 1..m.nrows() {
                for j in 0..m.ncols() {
                    m[(i, j)] += m[(i - 1, j)];
                }
            }
        }
        Some(1) => {
            // Cumsum along columns
            for j in 1..m.ncols() {
                for i in 0..m.nrows() {
                    m[(i, j)] += m[(i, j - 1)];
                }
            }
        }
        Some(ax) => {
            return Err(crate::CvxError::InvalidProblem(format!(
                "Invalid axis {} for cumsum",
                ax
            )));
        }
    }
    Ok(Array::Dense(m))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::expr::eval::tests::{TestCtx, make_var_vec};
    use crate::prelude::*;

    #[test]
    fn test_sum() {
        let x = variable((3, 4));
        let s = sum(&x);
        assert_eq!(s.shape(), Shape::scalar());
    }

    #[test]
    fn test_sum_axis_vector_shape() {
        let x = variable(3);
        let s = sum_axis(&x, 0);
        assert_eq!(s.shape(), Shape::scalar());
    }

    #[test]
    #[should_panic(expected = "axis 1 out of bounds for shape (3,)")]
    fn test_sum_axis_invalid_axis_panics() {
        let x = variable(3);
        let _ = sum_axis(&x, 1);
    }

    #[test]
    fn test_cumsum_shape_and_metadata() {
        for shape in [Shape::scalar(), Shape::vector(3), Shape::matrix(2, 3)] {
            let x = VariableBuilder::new(shape.clone()).nonneg().build();
            let mut expressions = vec![cumsum(&x)];
            for axis in 0..shape.ndim().max(1) {
                expressions.push(cumsum_axis(&x, axis));
            }
            for expression in expressions {
                assert_eq!(expression.shape(), shape);
                assert_eq!(expression.variables(), x.variables());
                assert_eq!(expression.curvature(), x.curvature());
                assert_eq!(expression.sign(), x.sign());
            }
        }
    }

    #[test]
    #[should_panic]
    fn test_cumsum_axis_rejects_scalar_axis_one() {
        let _ = cumsum_axis(&variable(()), 1);
    }

    #[test]
    #[should_panic]
    fn test_cumsum_axis_rejects_vector_axis_one() {
        let _ = cumsum_axis(&variable(3), 1);
    }

    #[test]
    #[should_panic]
    fn test_cumsum_axis_rejects_matrix_axis_two() {
        let _ = cumsum_axis(&variable((2, 3)), 2);
    }

    #[test]
    fn test_eval_trace_rectangular_matrices() -> Result<()> {
        let ctx = TestCtx::default();
        for (rows, cols, expected) in [
            (1, 1, 2.0),
            (2, 1, 2.0),
            (1, 2, 2.0),
            (2, 3, 4.0),
            (3, 2, 4.0),
        ] {
            let matrix = DMatrix::from_element(rows, cols, 2.0);
            for expression in [
                constant(crate::sparse::dense_to_csc(&matrix)),
                constant(matrix),
            ] {
                let actual = trace(&expression).value(&ctx)?.as_scalar()?;
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_sum() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
        let expr = sum(&x);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 6.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_cumsum_matrix_axes() {
        let values = DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = variable((2, 3));
        let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
        for input in [
            x,
            constant(values.clone()),
            constant(crate::sparse::dense_to_csc(&values)),
        ] {
            for (expression, entries) in [
                (cumsum(&input), vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0]),
                (cumsum_axis(&input, 0), vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0]),
                (cumsum_axis(&input, 1), vec![1.0, 2.0, 4.0, 6.0, 9.0, 12.0]),
            ] {
                assert_eq!(expression.shape(), input.shape());
                let actual = arr_to_dense(expression.value(&ctx).unwrap());
                assert_eq!(actual.shape(), (2, 3));
                let expected = DMatrix::from_vec(2, 3, entries);
                assert!((actual - expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn test_eval_rejects_invalid_sum_axis_before_indexing() {
        let ctx = TestCtx::default();
        let sum = Expr::atom(Sum(reshape(&ones(2), 2), Some(1)));
        let indexed = Expr::atom(crate::atoms::Index(
            sum.clone(),
            crate::expr::IndexSpec::all(),
        ));
        for expr in [sum, indexed] {
            assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        }
    }

    #[test]
    fn test_eval_cumsum_rejects_invalid_direct_axis() {
        let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
        for input in [x, constant(vec![1.0, 2.0, 3.0])] {
            let expression = Expr::atom(Cumsum(input, Some(2)));
            assert!(matches!(
                expression.value(&ctx),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn test_eval_empty_matrix_axis_sums() {
        let x = variable((3, 2));
        let values = DMatrix::from_element(3, 2, 2.0);
        let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
        for input in [x, constant(values)] {
            for empty in [
                slice(&input, 1, 1),
                slice_cols(&input, 2, 2),
                select(&input, AxisIndex::Slice(1, 1), AxisIndex::Slice(2, 2)),
            ] {
                for (axis, length) in [(0, empty.shape().cols()), (1, empty.shape().rows())] {
                    let reduced = sum_axis(&empty, axis);
                    assert_eq!(reduced.shape(), Shape::vector(length));
                    let values = arr_to_dense(reduced.value(&ctx).unwrap());
                    assert_eq!(values.shape(), (length, 1));
                    assert!(values.iter().all(|value| value.abs() < 1e-12));
                }
            }
        }
    }
}
