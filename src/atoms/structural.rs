/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Shape transformations, indexing, and stacking.

use nalgebra::DMatrix;

use super::properties::{OutputSign, Properties, ShapeRule};
use crate::dcp::{Request, curvature::CurvatureRule, sign::SignRule};
use crate::expr::eval::{arr_to_dense, check_shape};
use crate::expr::{Array, AxisIndex, Expr, ExprKind, IndexSpec, Shape};

pub(super) fn reshape_properties(shape: &Shape) -> Properties<'_> {
    Properties::preserving(ShapeRule::Fixed(shape))
}

pub(super) fn index_properties<'a>(x: &'a Expr, spec: &'a IndexSpec) -> Properties<'a> {
    Properties::preserving(ShapeRule::Index(x, spec))
}

pub(super) fn transpose_properties(x: &Expr) -> Properties<'_> {
    Properties::preserving(ShapeRule::Transform(x, Shape::transpose))
}

pub(super) fn diag_properties(x: &Expr) -> Properties<'_> {
    Properties::preserving(ShapeRule::Transform(x, |shape| {
        if shape.is_vector() {
            Shape::matrix(shape.rows(), shape.rows())
        } else {
            Shape::vector(shape.rows().min(shape.cols()))
        }
    }))
}

pub(super) fn vstack_properties(xs: &[Expr]) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Stack(xs, Shape::try_vstack),
        sign: OutputSign::Operands(SignRule::Add),
        curvature: Request::Operands(CurvatureRule::Add),
    }
}

pub(super) fn hstack_properties(xs: &[Expr]) -> Properties<'_> {
    Properties {
        shape: ShapeRule::Stack(xs, Shape::try_hstack),
        ..vstack_properties(xs)
    }
}

/// Reshape an expression in column-major order.
pub fn reshape(expr: &Expr, shape: impl Into<Shape>) -> Expr {
    let shape = shape.into();
    assert_eq!(
        expr.shape().size(),
        shape.size(),
        "cannot reshape size {} into shape {}",
        expr.shape().size(),
        shape
    );
    Expr::new(ExprKind::Reshape(expr.clone(), shape))
}

/// Flatten an expression to a vector in column-major order.
pub fn flatten(expr: &Expr) -> Expr {
    let size = expr.shape().size();
    Expr::new(ExprKind::Reshape(expr.clone(), Shape::vector(size)))
}

/// Transpose an expression.
pub fn transpose(expr: &Expr) -> Expr {
    Expr::new(ExprKind::Transpose(expr.clone()))
}

/// Vertical stack (row-wise concatenation).
pub fn vstack(exprs: Vec<Expr>) -> Expr {
    if let Some(first) = exprs.first() {
        let cols = first.shape().cols();
        for expr in &exprs[1..] {
            assert_eq!(
                expr.shape().cols(),
                cols,
                "vstack requires matching column counts"
            );
        }
    }
    Expr::new(ExprKind::VStack(exprs))
}

/// Horizontal stack (column-wise concatenation).
pub fn hstack(exprs: Vec<Expr>) -> Expr {
    if let Some(first) = exprs.first() {
        let rows = first.shape().rows();
        for expr in &exprs[1..] {
            assert_eq!(
                expr.shape().rows(),
                rows,
                "hstack requires matching row counts"
            );
        }
    }
    Expr::new(ExprKind::HStack(exprs))
}

/// Index into an expression.
pub fn index(expr: &Expr, idx: usize) -> Expr {
    select(expr, AxisIndex::Index(idx), AxisIndex::All)
}

/// Slice a range from an expression. Equal endpoints produce an empty slice.
pub fn slice(expr: &Expr, start: usize, stop: usize) -> Expr {
    select(expr, AxisIndex::Slice(start, stop), AxisIndex::All)
}

/// Index a matrix column.
pub fn index_col(expr: &Expr, idx: usize) -> Expr {
    select(expr, AxisIndex::All, AxisIndex::Index(idx))
}

/// Slice a range of matrix columns. Equal endpoints produce an empty slice.
pub fn slice_cols(expr: &Expr, start: usize, stop: usize) -> Expr {
    select(expr, AxisIndex::All, AxisIndex::Slice(start, stop))
}

/// Select rows and columns from an expression.
/// Integer indices drop axes. Slices preserve them, including axes of length 1.
pub fn select(expr: &Expr, rows: AxisIndex, cols: AxisIndex) -> Expr {
    let shape = expr.shape();
    assert!(!shape.is_scalar(), "cannot select from a scalar expression");

    let spec = if shape.is_vector() {
        assert!(
            cols == AxisIndex::All,
            "vector selection only supports AxisIndex::All for columns"
        );
        IndexSpec {
            ranges: vec![axis_index_to_range(rows, shape.rows(), "first")],
            drop_axes: vec![axis_index_drops_axis(rows)],
        }
    } else if shape.is_matrix() {
        IndexSpec {
            ranges: vec![
                axis_index_to_range(rows, shape.rows(), "row"),
                axis_index_to_range(cols, shape.cols(), "column"),
            ],
            drop_axes: vec![axis_index_drops_axis(rows), axis_index_drops_axis(cols)],
        }
    } else {
        panic!("select only supports vector and matrix expressions");
    };
    Expr::new(ExprKind::Index(expr.clone(), spec))
}

fn axis_index_to_range(
    selector: AxisIndex,
    axis_len: usize,
    axis_name: &str,
) -> Option<(usize, usize, usize)> {
    match selector {
        AxisIndex::Index(idx) => {
            assert!(
                idx < axis_len,
                "{} index {} out of bounds for axis with length {}",
                axis_name,
                idx,
                axis_len
            );
            Some((idx, idx + 1, 1))
        }
        AxisIndex::Slice(start, stop) => {
            assert!(
                start <= stop,
                "{} slice start {} must be less than or equal to stop {}",
                axis_name,
                start,
                stop
            );
            assert!(
                stop <= axis_len,
                "{} slice stop {} out of bounds for axis with length {}",
                axis_name,
                stop,
                axis_len
            );
            Some((start, stop, 1))
        }
        AxisIndex::All => None,
    }
}

fn axis_index_drops_axis(selector: AxisIndex) -> bool {
    matches!(selector, AxisIndex::Index(_))
}

/// Form a diagonal matrix from a vector or extract a matrix diagonal as a vector.
pub fn diag(expr: &Expr) -> Expr {
    Expr::new(ExprKind::Diag(expr.clone()))
}

pub(crate) fn eval_reshape(a: Array, shape: &Shape) -> crate::Result<Array> {
    shape.validate_storage()?;
    let flat: Vec<f64> = match a {
        Array::Scalar(v) => vec![v],
        Array::Dense(m) => m.iter().cloned().collect(),
        Array::Sparse(m) => {
            let mut v = vec![0.0; m.nrows() * m.ncols()];
            for (r, c, val) in m.triplet_iter() {
                v[c * m.nrows() + r] = *val;
            }
            v
        }
    };
    let (rows, cols) = (shape.rows(), shape.cols());
    if flat.len() != rows * cols {
        return Err(crate::CvxError::InvalidProblem(
            "Reshape size mismatch".into(),
        ));
    }
    if shape.is_scalar() {
        Ok(Array::Scalar(flat[0]))
    } else {
        Ok(Array::Dense(DMatrix::from_vec(rows, cols, flat)))
    }
}

pub(crate) fn eval_index(a: Array, shape: &Shape, spec: &IndexSpec) -> crate::Result<Array> {
    check_shape(&a, shape)?;
    spec.validate_for(shape)?;
    let m = arr_to_dense(a);
    let nrows = m.nrows();
    let ncols = m.ncols();

    match spec.ranges.as_slice() {
        [Some((start, stop, step))] => {
            if spec.drop_axes[0] {
                Ok(Array::Scalar(m[(*start, 0)]))
            } else {
                let data: Vec<_> = (*start..*stop).step_by(*step).map(|i| m[(i, 0)]).collect();
                Ok(Array::Dense(DMatrix::from_vec(data.len(), 1, data)))
            }
        }
        [None] => Ok(Array::Dense(m)),
        [row_spec, col_spec] => {
            let row_range: Vec<usize> = match row_spec {
                Some((s, e, step)) => (*s..*e).step_by(*step).collect(),
                None => (0..nrows).collect(),
            };
            let col_range: Vec<usize> = match col_spec {
                Some((s, e, step)) => (*s..*e).step_by(*step).collect(),
                None => (0..ncols).collect(),
            };
            let row_drop = spec.drop_axes[0];
            let col_drop = spec.drop_axes[1];
            if row_drop && !col_drop {
                let data: Vec<f64> = col_range.iter().map(|&j| m[(row_range[0], j)]).collect();
                return Ok(Array::Dense(DMatrix::from_vec(data.len(), 1, data)));
            }
            if !row_drop && col_drop {
                let data: Vec<f64> = row_range.iter().map(|&i| m[(i, col_range[0])]).collect();
                return Ok(Array::Dense(DMatrix::from_vec(data.len(), 1, data)));
            }
            let result = DMatrix::from_fn(row_range.len(), col_range.len(), |i, j| {
                m[(row_range[i], col_range[j])]
            });
            if row_drop && col_drop && result.nrows() == 1 && result.ncols() == 1 {
                Ok(Array::Scalar(result[(0, 0)]))
            } else {
                Ok(Array::Dense(result))
            }
        }
        _ => Err(crate::CvxError::InvalidProblem(
            "Unsupported index spec during evaluation".into(),
        )),
    }
}

pub(crate) fn eval_vstack(arrays: Vec<Array>) -> crate::Result<Array> {
    if arrays.is_empty() {
        return Ok(Array::Scalar(0.0));
    }
    let shape = arrays[1..]
        .iter()
        .try_fold(arrays[0].shape(), |shape, a| shape.try_vstack(&a.shape()))?;
    let mut result = DMatrix::zeros(shape.rows(), shape.cols());
    let mut row_offset = 0;
    for m in arrays.into_iter().map(arr_to_dense) {
        let nrows = m.nrows();
        result.rows_mut(row_offset, nrows).copy_from(&m);
        row_offset += nrows;
    }
    Ok(Array::Dense(result))
}

pub(crate) fn eval_hstack(arrays: Vec<Array>) -> crate::Result<Array> {
    if arrays.is_empty() {
        return Ok(Array::Scalar(0.0));
    }
    let shape = arrays[1..]
        .iter()
        .try_fold(arrays[0].shape(), |shape, a| shape.try_hstack(&a.shape()))?;
    let mut result = DMatrix::zeros(shape.rows(), shape.cols());
    let mut col_offset = 0;
    for m in arrays.into_iter().map(arr_to_dense) {
        let ncols = m.ncols();
        result.columns_mut(col_offset, ncols).copy_from(&m);
        col_offset += ncols;
    }
    Ok(Array::Dense(result))
}

pub(crate) fn eval_transpose(a: Array) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(v),
        Array::Dense(m) => Array::Dense(m.transpose()),
        a @ Array::Sparse(_) => Array::Dense(arr_to_dense(a).transpose()),
    }
}

pub(crate) fn eval_diag(a: Array, shape: &Shape) -> crate::Result<Array> {
    check_shape(&a, shape)?;
    let m = arr_to_dense(a);
    if shape.is_vector() {
        Ok(Array::Dense(DMatrix::from_diagonal(&m.column(0))))
    } else {
        // Matrix to diagonal vector
        let n = m.nrows().min(m.ncols());
        let data: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
        Ok(Array::Dense(DMatrix::from_vec(n, 1, data)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::expr::eval::tests::TestCtx;
    use crate::prelude::*;

    #[test]
    fn structural_operations_preserve_signed_compositions() {
        let x = variable(3);
        let y = exp(&x);
        let column = index_col(&hstack(vec![y.clone(), y.clone()]), 1);
        let diagonal = diag(&column);
        assert_eq!(diagonal.shape(), Shape::matrix(3, 3));
        for expr in [
            transpose(&diagonal),
            flatten(&diagonal),
            diag(&diagonal),
            slice(&column, 1, 3),
        ] {
            assert_eq!(expr.sign(), Sign::Nonnegative);
            assert_eq!(expr.curvature(), Curvature::Convex);
            assert!(norm2(&flatten(&expr)).is_convex());
        }
        let mixed = vstack(vec![y.clone(), -y]);
        assert_eq!(mixed.sign(), Sign::Unknown);
        assert_eq!(mixed.curvature(), Curvature::Unknown);
    }

    #[test]
    #[should_panic(expected = "cannot reshape size 3 into shape (2, 2)")]
    fn test_reshape_size_mismatch_panics() {
        let x = variable(3);
        let _ = reshape(&x, (2, 2));
    }

    #[test]
    fn test_transpose() {
        let x = variable((3, 4));
        let t = transpose(&x);
        assert_eq!(t.shape(), Shape::matrix(4, 3));
    }

    #[test]
    fn test_index_and_slice_shapes() {
        let x = variable(10);
        assert_eq!(index(&x, 1).shape(), Shape::scalar());
        assert_eq!(slice(&x, 0, 5).shape(), Shape::vector(5));
        assert_eq!(
            select(&x, AxisIndex::Slice(1, 3), AxisIndex::All).shape(),
            Shape::vector(2)
        );

        let x = variable((10, 10));
        assert_eq!(index(&x, 1).shape(), Shape::vector(10));
        assert_eq!(slice(&x, 0, 5).shape(), Shape::matrix(5, 10));
        assert_eq!(slice(&x, 1, 2).shape(), Shape::matrix(1, 10));
        assert_eq!(
            select(&x, AxisIndex::All, AxisIndex::Index(2)).shape(),
            Shape::vector(10)
        );
        assert_eq!(index_col(&x, 2).shape(), Shape::vector(10));
        assert_eq!(slice_cols(&x, 1, 3).shape(), Shape::matrix(10, 2));
        assert_eq!(
            select(&x, AxisIndex::Index(1), AxisIndex::Index(2)).shape(),
            Shape::scalar()
        );
        assert_eq!(
            select(&x, AxisIndex::Slice(0, 5), AxisIndex::Slice(1, 3)).shape(),
            Shape::matrix(5, 2)
        );
    }

    #[test]
    #[should_panic(expected = "row index 10 out of bounds")]
    fn test_matrix_index_out_of_bounds_panics() {
        let x = variable((10, 10));
        let _ = index(&x, 10);
    }

    #[test]
    #[should_panic(expected = "row slice stop 11 out of bounds")]
    fn test_matrix_slice_stop_out_of_bounds_panics() {
        let x = variable((10, 10));
        let _ = slice(&x, 0, 11);
    }

    #[test]
    #[should_panic(expected = "row slice start 5 must be less than or equal to stop 3")]
    fn test_slice_start_after_stop_panics() {
        let x = variable((10, 10));
        let _ = slice(&x, 5, 3);
    }

    #[test]
    #[should_panic(expected = "cannot select from a scalar expression")]
    fn test_scalar_index_panics() {
        let x = variable(());
        let _ = index(&x, 0);
    }

    #[test]
    #[should_panic(expected = "vector selection only supports AxisIndex::All for columns")]
    fn test_vector_column_select_panics() {
        let x = variable(10);
        let _ = select(&x, AxisIndex::All, AxisIndex::Index(0));
    }

    #[test]
    #[should_panic(expected = "column index 10 out of bounds")]
    fn test_matrix_column_index_out_of_bounds_panics() {
        let x = variable((10, 10));
        let _ = select(&x, AxisIndex::All, AxisIndex::Index(10));
    }

    #[test]
    #[should_panic(expected = "column slice stop 11 out of bounds")]
    fn test_matrix_column_slice_stop_out_of_bounds_panics() {
        let x = variable((10, 10));
        let _ = select(&x, AxisIndex::All, AxisIndex::Slice(0, 11));
    }

    #[test]
    fn test_vstack() {
        let x = variable((2, 3));
        let y = variable((3, 3));
        let z = vstack(vec![x, y]);
        assert_eq!(z.shape(), Shape::matrix(5, 3));
    }

    #[test]
    #[should_panic(expected = "vstack requires matching column counts")]
    fn test_vstack_mismatched_columns_panics() {
        let x = variable((2, 3));
        let y = variable((3, 2));
        let _ = vstack(vec![x, y]);
    }

    #[test]
    #[should_panic(expected = "hstack requires matching row counts")]
    fn test_hstack_mismatched_rows_panics() {
        let x = variable((2, 3));
        let y = variable((3, 3));
        let _ = hstack(vec![x, y]);
    }

    #[test]
    fn test_eval_diag_preserves_input_shape() {
        for (shape, entries, expected) in [
            (Shape::scalar(), vec![2.0], DMatrix::from_element(1, 1, 2.0)),
            (Shape::vector(0), vec![], DMatrix::zeros(0, 0)),
            (
                Shape::vector(2),
                vec![2.0, 3.0],
                DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![2.0, 3.0])),
            ),
            (
                Shape::matrix(2, 1),
                vec![2.0, 3.0],
                DMatrix::from_element(1, 1, 2.0),
            ),
            (
                Shape::matrix(1, 2),
                vec![2.0, 3.0],
                DMatrix::from_element(1, 1, 2.0),
            ),
            (
                Shape::matrix(2, 2),
                vec![2.0, 3.0, 4.0, 5.0],
                DMatrix::from_vec(2, 1, vec![2.0, 5.0]),
            ),
        ] {
            let matrix = DMatrix::from_vec(shape.rows(), shape.cols(), entries);
            let x = variable(shape.clone());
            let mut values = vec![
                Array::Sparse(crate::sparse::dense_to_csc(&matrix)),
                Array::Dense(matrix),
            ];
            if shape.is_scalar() {
                values.push(Array::Scalar(2.0));
            }
            for value in values {
                let ctx = TestCtx(HashMap::from([(x.id(), value)]));
                let Array::Dense(actual) = diag(&x).value(&ctx).unwrap() else {
                    panic!("diag should return a dense array");
                };
                assert_eq!(actual.shape(), expected.shape());
                assert!((actual - &expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn test_eval_singleton_selections_preserve_axes() {
        for shape in [Shape::vector(4), Shape::matrix(2, 2)] {
            let x = variable(shape.clone());
            let values = DMatrix::from_vec(shape.rows(), shape.cols(), vec![2.0, 0.0, 5.0, 7.0]);
            for sparse in [false, true] {
                let (value, constant) = if sparse {
                    let values = crate::sparse::dense_to_csc(&values);
                    (Array::Sparse(values.clone()), constant(values))
                } else {
                    (Array::Dense(values.clone()), constant(values.clone()))
                };
                let ctx = TestCtx(HashMap::from([(x.id(), value)]));
                for input in [x.clone(), reshape(&constant, shape.clone())] {
                    let mut cases = Vec::new();
                    if shape.is_vector() {
                        for (i, expected) in [(1, 0.0), (2, 5.0)] {
                            cases.push((slice(&input, i, i + 1), Shape::vector(1), expected));
                            cases.push((index(&input, i), Shape::scalar(), expected));
                        }
                    } else {
                        for (i, j, expected) in [(1, 0, 0.0), (0, 1, 5.0)] {
                            for (row, col, result_shape) in [
                                (AxisIndex::Index(i), AxisIndex::Index(j), Shape::scalar()),
                                (
                                    AxisIndex::Index(i),
                                    AxisIndex::Slice(j, j + 1),
                                    Shape::vector(1),
                                ),
                                (
                                    AxisIndex::Slice(i, i + 1),
                                    AxisIndex::Index(j),
                                    Shape::vector(1),
                                ),
                                (
                                    AxisIndex::Slice(i, i + 1),
                                    AxisIndex::Slice(j, j + 1),
                                    Shape::matrix(1, 1),
                                ),
                            ] {
                                cases.push((select(&input, row, col), result_shape, expected));
                            }
                        }
                    }
                    for (selection, expected_shape, expected_value) in cases {
                        let mut expressions = vec![(selection.clone(), expected_shape.clone())];
                        if !expected_shape.is_scalar() {
                            expressions.extend([
                                (
                                    select(&selection, AxisIndex::All, AxisIndex::All),
                                    expected_shape.clone(),
                                ),
                                (slice(&selection, 0, 1), expected_shape.clone()),
                            ]);
                            let indexed_shape = if expected_shape.is_vector() {
                                Shape::scalar()
                            } else {
                                Shape::vector(1)
                            };
                            expressions.push((index(&selection, 0), indexed_shape));
                        }
                        for (expression, expected_shape) in expressions {
                            assert_eq!(expression.shape(), expected_shape);
                            let value = expression.value(&ctx).unwrap();
                            if expected_shape.is_scalar() {
                                assert!(matches!(value, Array::Scalar(_)));
                            } else {
                                let Array::Dense(matrix) = &value else {
                                    panic!("expected a dense singleton for {expected_shape}");
                                };
                                assert_eq!(matrix.shape(), (1, 1));
                            }
                            assert!((value[(0, 0)] - expected_value).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_eval_empty_slices_and_affine_transforms() -> Result<()> {
        for shape in [Shape::vector(3), Shape::matrix(3, 2)] {
            let x = variable(shape.clone());
            let values = DMatrix::from_element(shape.rows(), shape.cols(), 2.0);
            let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
            let constant_input = reshape(&constant(values), shape.clone());
            for input in [x, constant_input] {
                let slice_shape = if shape.is_vector() {
                    Shape::vector(0)
                } else {
                    Shape::matrix(0, 2)
                };
                let mut cases: Vec<_> = [0, 1, 3]
                    .into_iter()
                    .map(|endpoint| (slice(&input, endpoint, endpoint), slice_shape.clone()))
                    .collect();
                if shape.is_matrix() {
                    cases.extend([
                        (slice_cols(&input, 2, 2), Shape::matrix(3, 0)),
                        (
                            select(&input, AxisIndex::Slice(1, 1), AxisIndex::Slice(2, 2)),
                            Shape::matrix(0, 0),
                        ),
                        (
                            select(&input, AxisIndex::Index(1), AxisIndex::Slice(2, 2)),
                            Shape::vector(0),
                        ),
                        (
                            select(&input, AxisIndex::Slice(1, 1), AxisIndex::Index(1)),
                            Shape::vector(0),
                        ),
                    ]);
                }
                for (empty, expected) in cases {
                    assert_eq!(empty.shape(), expected);
                    assert_eq!(empty.shape().size(), 0);
                    for expr in [
                        empty.clone(),
                        &empty + constant(2.0),
                        2.0 * &empty,
                        flatten(&empty),
                        reshape(&empty, (0, 2)),
                    ] {
                        let value = arr_to_dense(expr.value(&ctx)?);
                        assert_eq!(value.shape(), (expr.shape().rows(), expr.shape().cols()));
                        assert_eq!(value.len(), 0);
                        assert!(sum(&expr).value(&ctx)?.as_scalar()?.abs() < 1e-12);
                    }
                }
            }
        }
        Ok(())
    }

    fn selection_matrix() -> Expr {
        constant(DMatrix::from_row_slice(
            3,
            4,
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        ))
    }

    #[test]
    fn test_eval_matrix_first_axis_slice() {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = slice(&x, 0, 2).value(&ctx).unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 2);
            assert_eq!(m.ncols(), 4);
            assert_abs_diff_eq!(m[(0, 0)], 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 0)], 5.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(0, 3)], 4.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 3)], 8.0, epsilon = 1e-12);
        } else {
            panic!("expected dense matrix");
        }
    }

    #[test]
    fn test_eval_matrix_first_axis_index() {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = index(&x, 1).value(&ctx).unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 4);
            assert_eq!(m.ncols(), 1);
            assert_abs_diff_eq!(m[(0, 0)], 5.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 0)], 6.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(2, 0)], 7.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(3, 0)], 8.0, epsilon = 1e-12);
        } else {
            panic!("expected dense vector");
        }
    }

    #[test]
    fn test_eval_matrix_column_index() {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = index_col(&x, 2).value(&ctx).unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 3);
            assert_eq!(m.ncols(), 1);
            assert_abs_diff_eq!(m[(0, 0)], 3.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 0)], 7.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(2, 0)], 11.0, epsilon = 1e-12);
        } else {
            panic!("expected dense vector");
        }
    }

    #[test]
    fn test_eval_matrix_scalar_select() -> Result<()> {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = select(&x, AxisIndex::Index(1), AxisIndex::Index(2)).value(&ctx)?;

        assert!(matches!(value, Array::Scalar(_)));
        assert_abs_diff_eq!(value.as_scalar()?, 7.0, epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn test_eval_matrix_rectangular_select() {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = select(&x, AxisIndex::Slice(0, 2), AxisIndex::Slice(1, 3))
            .value(&ctx)
            .unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 2);
            assert_eq!(m.ncols(), 2);
            assert_abs_diff_eq!(m[(0, 0)], 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 0)], 6.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(0, 1)], 3.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 1)], 7.0, epsilon = 1e-12);
        } else {
            panic!("expected dense matrix");
        }
    }

    #[test]
    fn test_eval_matrix_column_slice() {
        let x = selection_matrix();
        let ctx = TestCtx::default();
        let value = slice_cols(&x, 1, 3).value(&ctx).unwrap();

        if let Array::Dense(m) = value {
            assert_eq!(m.nrows(), 3);
            assert_eq!(m.ncols(), 2);
            assert_abs_diff_eq!(m[(0, 0)], 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 0)], 6.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(2, 0)], 10.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(0, 1)], 3.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(1, 1)], 7.0, epsilon = 1e-12);
            assert_abs_diff_eq!(m[(2, 1)], 11.0, epsilon = 1e-12);
        } else {
            panic!("expected dense matrix");
        }
    }
}
