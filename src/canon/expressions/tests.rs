/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use nalgebra::DMatrix;

use super::{LinExpr, QuadExpr};
use crate::expr::{Array, ExprId, Shape};
use crate::sparse::{csc_to_dense, dense_to_csc};

#[test]
fn test_lin_expr_zeros() {
    let e = LinExpr::zeros(Shape::vector(5));
    assert!(e.is_constant());
    assert_eq!(e.size(), 5);
}

#[test]
fn test_lin_expr_variable() {
    let var_id = ExprId::new();
    let e = LinExpr::variable(var_id, Shape::vector(3));
    assert!(!e.is_constant());
    assert_eq!(e.variables(), vec![var_id]);
}

#[test]
fn elements_select_matching_coefficients_and_offsets_in_column_major_order() {
    let id = ExprId::new();
    let shape = Shape::matrix(2, 3);
    let x = LinExpr::variable(id, shape.clone());
    let offset = DMatrix::from_row_slice(2, 3, &[1., 2., 3., 4., 5., 6.]);
    let b = LinExpr::from_array(Array::Sparse(dense_to_csc(&offset)), shape);
    let shifted = x.scale(2.0).add(&b);
    let flat = shifted.clone().flatten();
    assert_eq!(flat.shape, Shape::vector(6));
    for expr in [&shifted, &flat] {
        let entry = expr.element(3);
        assert_eq!(entry.shape, Shape::scalar());
        assert_abs_diff_eq!(entry.constant[(0, 0)], 5.0, epsilon = 1e-12);
        assert_abs_diff_eq!(
            csc_to_dense(&entry.coeffs[&id]),
            DMatrix::from_row_slice(1, 6, &[0., 0., 0., 2., 0., 0.]),
            epsilon = 1e-12
        );
    }
}

#[test]
fn scalar_expansion_retains_rank_through_axis_sums() {
    let id = ExprId::new();
    let x = LinExpr::variable(id, Shape::scalar()).add(&LinExpr::scalar(2.0));
    for (input, output) in [
        (Shape::vector(3), Shape::scalar()),
        (Shape::matrix(3, 1), Shape::vector(1)),
    ] {
        let sum = x.expand_scalar(input).sum_axis(0);
        assert_eq!(sum.shape, output);
        assert_abs_diff_eq!(sum.constant[(0, 0)], 6.0, epsilon = 1e-12);
        assert_abs_diff_eq!(csc_to_dense(&sum.coeffs[&id])[(0, 0)], 3.0, epsilon = 1e-12);
    }
}

#[test]
fn test_lin_expr_add() {
    let var1 = ExprId::new();
    let var2 = ExprId::new();
    let e1 = LinExpr::variable(var1, Shape::vector(3));
    let e2 = LinExpr::variable(var2, Shape::vector(3));
    let sum = e1.add(&e2);
    assert_eq!(sum.variables().len(), 2);
}

#[test]
#[should_panic(expected = "cannot add linear expressions with shapes (2,) and (3,)")]
fn test_lin_expr_add_incompatible_shapes_panics() {
    let e1 = LinExpr::variable(ExprId::new(), Shape::vector(2));
    let e2 = LinExpr::variable(ExprId::new(), Shape::vector(3));
    let _ = e1.add(&e2);
}

#[test]
fn test_quad_expr_from_linear() {
    let var_id = ExprId::new();
    let lin = LinExpr::variable(var_id, Shape::scalar());
    let quad = QuadExpr::from_linear(lin);
    assert!(quad.is_linear());
}
