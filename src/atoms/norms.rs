/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Absolute value and vector and matrix norms.

use super::{Atom, ShapeRule};
use crate::dcp::{Curvature, Request, Sign, monotonicity::Monotonicity, sign::SignRule};
use crate::expr::eval::numeric::{eval_elementwise, max_abs, scaled_squares, stored_values};
use crate::expr::eval::{Operand, Values};
use crate::expr::{Array, Expr, InducedNorm};

pub(crate) struct Norm1(pub(crate) Expr);

impl Atom for Norm1 {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "norm1"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_norm1(&value(&self.0)?.value)).into())
    }
}

pub(crate) struct Norm2(pub(crate) Expr);

impl Atom for Norm2 {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "norm2"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_norm2(&value(&self.0)?.value)).into())
    }
}

pub(crate) struct NormInf(pub(crate) Expr);

impl Atom for NormInf {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "norm_inf"
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_norm_inf(&value(&self.0)?.value)).into())
    }
}

pub(crate) struct MatrixNorm(pub(crate) Expr, pub(crate) InducedNorm);

impl Atom for MatrixNorm {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "induced_norm"
    }

    fn debug_fields(&self, node: &mut std::fmt::DebugStruct<'_, '_>) {
        node.field("order", &self.1);
    }

    fn shape(&self) -> ShapeRule<'_> {
        ShapeRule::Scalar
    }

    fn sign(&self) -> Request<Sign, SignRule> {
        Request::Known(Sign::Nonnegative)
    }

    fn curvature(&self) -> Curvature {
        Curvature::Convex
    }

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn sparse_reduction_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(Array::Scalar(eval_induced_norm(&value(&self.0)?.value, self.1)).into())
    }
}

pub(crate) struct Abs(pub(crate) Expr);

impl Atom for Abs {
    fn args(&self) -> &[Expr] {
        std::slice::from_ref(&self.0)
    }

    fn name(&self) -> &'static str {
        "abs"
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

    fn monotonicity(&self, _: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
        Monotonicity::signed(sign(&self.0))
    }

    fn numeric(&self, value: &mut Values<'_>) -> crate::Result<Operand> {
        Ok(eval_abs(value(&self.0)?.value).into())
    }
}

/// Sum of absolute entries, including for a matrix.
///
/// For the maximum absolute column sum, use [`norm`] with `p = 1.0`.
pub fn norm1(x: &Expr) -> Expr {
    Expr::atom(Norm1(x.clone()))
}

/// Euclidean norm of a vector, row or column. The norm of a scalar is its
/// absolute value.
///
/// Like all supported norms, this is convex for an affine, nonnegative
/// convex, or nonpositive concave argument.
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(2);
/// let problem = Problem::minimize(norm2(&exp(&x))).subject_to([x.ge(0.0)]);
/// assert!(problem.is_dcp());
/// ```
///
/// # Panics
///
/// Panics for matrices with multiple rows and columns. Their spectral norm
/// is unsupported. Use [`norm_fro`] for the Euclidean norm of all entries.
pub fn norm2(x: &Expr) -> Expr {
    // Defer malformed operands to the usual evaluation and validation checks.
    if let Ok(shape) = x.try_shape() {
        assert!(
            !shape.is_matrix() || shape.rows() <= 1 || shape.cols() <= 1,
            "matrix spectral norm is unsupported"
        );
    }
    norm_fro(x)
}

/// Frobenius norm `||X||_F`, the Euclidean norm of all entries.
///
/// This also accepts vectors and scalars. An empty input has norm zero.
pub fn norm_fro(x: &Expr) -> Expr {
    Expr::atom(Norm2(x.clone()))
}

/// Largest absolute entry, including for a matrix.
///
/// For the maximum absolute row sum, use [`norm`] with `p = f64::INFINITY`.
pub fn norm_inf(x: &Expr) -> Expr {
    Expr::atom(NormInf(x.clone()))
}

/// Vector p-norm or induced matrix norm.
///
/// | `p` | Vector | Matrix |
/// | --- | --- | --- |
/// | `1.0` | Sum of absolute entries | Maximum absolute column sum |
/// | `2.0` | Euclidean norm | Spectral norm for a single row or column |
/// | `f64::INFINITY` | Largest absolute entry | Maximum absolute row sum |
///
/// The norm of a scalar is its absolute value. Empty inputs have norm zero.
/// Use [`norm_fro`] for the Euclidean norm of all matrix entries.
///
/// # Panics
///
/// Panics if `p` is unsupported, or if `p = 2.0` and the matrix has multiple
/// rows and columns.
///
/// # Example
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(5);
/// let length = norm(&x, 2.0);
/// let a = variable((3, 4));
/// let max_column_sum = norm(&a, 1.0);
/// let frobenius = norm_fro(&a);
/// ```
pub fn norm(x: &Expr, p: f64) -> Expr {
    if p == 2.0 {
        return norm2(x);
    }
    // Columns use the vector norms. For a single row the two orders swap.
    // Reduce empty inputs directly to keep the domains of their operands.
    let matrix = x
        .try_shape()
        .ok()
        .filter(|s| s.is_matrix() && s.rows() > 0 && s.cols() > 1);
    match (p, matrix) {
        (1.0, Some(s)) if s.rows() == 1 => norm_inf(x),
        (1.0, Some(_)) => Expr::atom(MatrixNorm(x.clone(), InducedNorm::One)),
        (1.0, None) => norm1(x),
        (f64::INFINITY, Some(s)) if s.rows() == 1 => norm1(x),
        (f64::INFINITY, Some(_)) => Expr::atom(MatrixNorm(x.clone(), InducedNorm::Infinity)),
        (f64::INFINITY, None) => norm_inf(x),
        _ => panic!("unsupported norm order {p}, expected 1, 2 or positive infinity"),
    }
}

/// Absolute value: `|x|` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Nondecreasing for `x >= 0`, nonincreasing for `x <= 0`
///
/// The same DCP rule applies as for [`norm2`].
pub fn abs(x: &Expr) -> Expr {
    Expr::atom(Abs(x.clone()))
}

fn eval_norm1(a: &Array) -> f64 {
    stored_values(a).iter().map(|x| x.abs()).sum()
}

fn eval_norm_inf(a: &Array) -> f64 {
    max_abs(stored_values(a).iter().copied())
}

fn eval_norm2(a: &Array) -> f64 {
    if let Some(value) = a.scalar_entry() {
        return value.abs();
    }
    let squares = scaled_squares(a);
    squares.scale * squares.sum.sqrt()
}

fn eval_induced_norm(a: &Array, order: InducedNorm) -> f64 {
    match (a, order) {
        (Array::Scalar(v), _) => v.abs(),
        (Array::Dense(m), InducedNorm::One) => {
            max_abs(m.column_iter().map(|col| col.iter().map(|x| x.abs()).sum()))
        }
        (Array::Dense(m), InducedNorm::Infinity) => {
            max_abs(m.row_iter().map(|row| row.iter().map(|x| x.abs()).sum()))
        }
        (Array::Sparse(m), InducedNorm::One) => max_abs(
            m.col_iter()
                .map(|col| col.values().iter().map(|x| x.abs()).sum()),
        ),
        (Array::Sparse(m), InducedNorm::Infinity) => {
            // A CSC matrix may have many more rows than stored entries.
            let mut rows = std::collections::HashMap::new();
            for (row, _, value) in m.triplet_iter() {
                *rows.entry(row).or_insert(0.0) += value.abs();
            }
            max_abs(rows.into_values())
        }
    }
}

fn eval_abs(x: Array) -> Array {
    eval_elementwise(x, f64::abs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{log, power, promote, reshape, select, slice, transpose};
    use crate::dcp::Curvature;
    use crate::expr::eval::tests::{TestCtx, make_var_scalar, make_var_vec};
    use crate::expr::{AxisIndex, Shape, constant, variable};
    use crate::sparse::dense_to_csc;
    use crate::{Problem, Result, SolveStatus};
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use nalgebra::DMatrix;

    // Maximizing t with ||t X|| <= ||X|| must give t = 1 for every nonzero X.
    fn check_norm(t: &Expr, expr: Expr, expected: f64) -> Result<()> {
        assert!(expr.shape().is_scalar());
        assert!(expr.is_nonneg());
        assert_eq!(expr.curvature(), Curvature::Convex);
        let solution = Problem::maximize(t.clone())
            .subject_to([expr.le(expected)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(
            expr.value(&solution)?.as_scalar()?,
            expected,
            epsilon = 1e-6
        );
        Ok(())
    }

    #[test]
    fn matrix_norms_distinguish_rows_columns_and_entries() -> Result<()> {
        let t = variable(());
        let entries = vec![1.0, -4.0, -2.0, 5.0, 3.0, -6.0];
        let x = &t * constant(DMatrix::from_vec(2, 3, entries));
        let xt = transpose(&x);
        // Absolute column sums are 5, 7, 9. Absolute row sums are 6, 15.
        for (expr, expected) in [
            (norm(&x, 1.0), 9.0),
            (norm(&x, f64::INFINITY), 15.0),
            (norm(&xt, 1.0), 15.0),
            (norm(&xt, f64::INFINITY), 9.0),
            (norm1(&x), 21.0),
            (norm_inf(&x), 6.0),
            (norm_fro(&x), 91.0_f64.sqrt()),
        ] {
            check_norm(&t, expr, expected)?;
        }
        Ok(())
    }

    #[test]
    fn vector_and_single_axis_norms() -> Result<()> {
        let col = DMatrix::from_vec(2, 1, vec![-3.0, 4.0]);
        for (values, one, two, inf) in [
            (constant(-3.0), 3.0, 3.0, 3.0),
            (constant(vec![-3.0, 4.0]), 7.0, 5.0, 4.0),
            (constant(col.transpose()), 4.0, 5.0, 7.0),
            (constant(col), 7.0, 5.0, 4.0),
            (constant(DMatrix::from_element(1, 1, -3.0)), 3.0, 3.0, 3.0),
        ] {
            let t = variable(());
            let x = &t * values;
            check_norm(&t, norm(&x, 1.0), one)?;
            check_norm(&t, norm(&x, 2.0), two)?;
            check_norm(&t, norm(&x, f64::INFINITY), inf)?;
        }
        Ok(())
    }

    #[test]
    fn empty_norms_preserve_their_variables() -> Result<()> {
        for shape in [
            Shape::vector(0),
            Shape::matrix(0, 0),
            Shape::matrix(0, 3),
            Shape::matrix(3, 0),
        ] {
            let x = variable(shape);
            for expr in [
                norm(&x, 1.0),
                norm(&x, 2.0),
                norm(&x, f64::INFINITY),
                norm_fro(&x),
            ] {
                assert_eq!(expr.variables(), x.variables());
                let solution = Problem::minimize(expr.clone()).solve()?;
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-6);
                assert_abs_diff_eq!(expr.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn matrix_norms_retain_infeasible_domains() -> Result<()> {
        let invalid = power(&log(&constant(-1.0)), 0.0);
        for shape in [(2, 3), (0, 3), (3, 0)] {
            let x = promote(&invalid, shape);
            for expr in [norm(&x, 1.0), norm(&x, f64::INFINITY), norm_fro(&x)] {
                let solution = Problem::minimize(expr).solve()?;
                assert_eq!(solution.status, SolveStatus::Infeasible);
            }
        }
        Ok(())
    }

    #[test]
    fn frobenius_norm_handles_extreme_scales() -> Result<()> {
        let solution = Problem::minimize(constant(0.0)).solve()?;
        for scale in [1e-200, 1e200] {
            let matrix = DMatrix::from_vec(2, 2, vec![3.0 * scale, 0.0, 0.0, -4.0 * scale]);
            for x in [constant(dense_to_csc(&matrix)), constant(matrix)] {
                let value = norm_fro(&x).value(&solution)?.as_scalar()?;
                assert_relative_eq!(value, 5.0 * scale, epsilon = 0.0, max_relative = 1e-14);
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_norm_orders_panic() {
        let x = variable(3);
        for p in [0.0, -1.0, 3.0, f64::NEG_INFINITY, f64::NAN] {
            assert!(std::panic::catch_unwind(|| norm(&x, p)).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "matrix spectral norm is unsupported")]
    fn norm2_rejects_matrix_spectral_norm() {
        norm2(&variable((2, 3)));
    }

    #[test]
    #[should_panic(expected = "matrix spectral norm is unsupported")]
    fn norm_rejects_matrix_spectral_norm() {
        norm(&variable((2, 3)), 2.0);
    }

    #[test]
    fn test_norm2_convex() {
        let x = variable(5);
        let n = norm2(&x);
        assert_eq!(n.curvature(), Curvature::Convex);
        assert!(n.is_nonneg());
    }

    #[test]
    fn test_norm1_convex() {
        let x = variable(5);
        let n = norm1(&x);
        assert_eq!(n.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_abs_convex() {
        let x = variable(5);
        let a = abs(&x);
        assert_eq!(a.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_eval_norm2() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![3.0, 4.0]);
        let expr = norm2(&x);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 5.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_singleton_norm2_preserves_extreme_magnitudes() -> Result<()> {
        for value in [-1e200, 1e-200] {
            let (x, ctx) = make_var_vec(vec![value, 0.0]);
            for input in [x, reshape(&constant(vec![value, 0.0]), 2)] {
                for singleton in [
                    slice(&input, 0, 1),
                    select(
                        &reshape(&input, (2, 1)),
                        AxisIndex::Slice(0, 1),
                        AxisIndex::All,
                    ),
                ] {
                    let norm = norm2(&singleton).value(&ctx)?.as_scalar()?;
                    assert!((norm / value.abs() - 1.0).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_singleton_norm_inf_preserves_nan() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![f64::NAN]);
        for input in [
            x,
            reshape(&constant(vec![f64::NAN]), 1),
            log(&reshape(&constant(vec![-1.0]), 1)),
        ] {
            for singleton in [slice(&input, 0, 1), slice(&reshape(&input, (1, 1)), 0, 1)] {
                assert!(norm_inf(&singleton).value(&ctx)?.as_scalar()?.is_nan());
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_matrix_norms_preserve_nonfinite_entries() -> Result<()> {
        let ctx = TestCtx::default();
        for (first, last) in [
            (f64::NAN, 3.0),
            (f64::INFINITY, f64::NAN),
            (1.0, f64::NEG_INFINITY),
        ] {
            let matrix = DMatrix::from_vec(2, 2, vec![first, 0.0, 2.0, last]);
            for x in [
                constant(matrix.clone()),
                constant(crate::sparse::dense_to_csc(&matrix)),
            ] {
                for expr in [norm_inf(&x), norm(&x, 1.0), norm(&x, f64::INFINITY)] {
                    let value = expr.value(&ctx)?.as_scalar()?;
                    if first.is_nan() || last.is_nan() {
                        assert!(value.is_nan());
                    } else {
                        assert_eq!(value, f64::INFINITY);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_eval_norm1() -> Result<()> {
        let (x, ctx) = make_var_vec(vec![-1.0, 2.0, -3.0]);
        let expr = norm1(&x);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 6.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_eval_abs() -> Result<()> {
        let (x, ctx) = make_var_scalar(-5.0);
        let expr = abs(&x);
        let v = expr.value(&ctx)?.as_scalar()?;
        assert!((v - 5.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_norm_of_affine_is_convex() {
        let x = variable(5);
        let y = variable(5);
        // x + y is affine
        let z = &x + &y;
        let n = norm2(&z);
        // norm2 of affine is convex
        assert_eq!(n.curvature(), Curvature::Convex);
    }

    #[test]
    fn norm_of_nonnegative_convex_input_is_convex() {
        let x = variable(5);
        let inner = norm2(&x);
        assert_eq!(norm2(&inner).curvature(), Curvature::Convex);
        assert_eq!(
            norm2(&(inner - constant(1.0))).curvature(),
            Curvature::Unknown
        );
    }
}
