/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use std::sync::Arc;

use approx::assert_abs_diff_eq;

use super::*;
use crate::atoms::{
    matmul, power, promote, quad_form, reshape, select, slice, slicec, sum, sum_axis, sum_squares,
};
use crate::expr::{
    AxisIndex, VariableExt, constant, constant_dmatrix, constant_matrix, constant_sparse,
    constant_vec, variable,
};
use crate::solver::stuff_problem;

fn sign_attribute_domain_contains(result: &CanonResult, id: ExprId, value: f64) -> bool {
    result.constraints.iter().all(|constraint| {
        let ConeConstraint::NonNeg { a } = constraint else {
            panic!("expected a variable bound");
        };
        let coeff = &a.coeffs[&id];
        let point = DMatrix::from_element(coeff.ncols(), 1, value);
        let offset = a
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(a.size()), nalgebra::Dyn(1));
        (csc_to_dense(coeff) * point + offset)
            .iter()
            .all(|&entry| entry >= 0.0)
    })
}

#[test]
fn test_sign_attribute_fresh_domains() {
    for shape in [Shape::scalar(), Shape::vector(3), Shape::matrix(2, 3)] {
        let raw = variable(shape);
        let id = raw.variable_id().unwrap();
        let positive = raw.clone().nonneg();
        let negative = raw.clone().nonpos();
        for (expr, accepts_negative, accepts_positive, bounds) in [
            (raw, true, true, 0),
            (positive.clone(), false, true, 1),
            (negative.clone(), true, false, 1),
            (&positive + &positive, false, true, 1),
            (&positive + &negative, false, false, 2),
            (&negative + &positive, false, false, 2),
        ] {
            // Fresh state must return the complete domain on each call.
            for _ in 0..2 {
                let result = canonicalize(&expr, false, &mut VariableDomains::default());
                assert!(result.aux_vars.is_empty());
                assert_eq!(result.constraints.len(), bounds);
                assert!(sign_attribute_domain_contains(&result, id, 0.0));
                assert_eq!(
                    sign_attribute_domain_contains(&result, id, -1.0),
                    accepts_negative
                );
                assert_eq!(
                    sign_attribute_domain_contains(&result, id, 1.0),
                    accepts_positive
                );
            }
        }
    }
}

#[test]
fn test_sign_attribute_shared_domains_preserve_later_bounds() {
    let raw = variable(());
    let positive = raw.clone().nonneg();
    let negative = raw.nonpos();
    let mut domains = VariableDomains::default();

    let first = canonicalize(&positive, false, &mut domains);
    let repeated = canonicalize(&positive, false, &mut domains);
    let opposite = canonicalize(&negative, false, &mut domains);

    assert_eq!(first.constraints.len(), 1);
    assert!(repeated.constraints.is_empty());
    assert_eq!(opposite.constraints.len(), 1);
    assert!(!sign_attribute_domain_contains(
        &opposite,
        negative.variable_id().unwrap(),
        1.0
    ));
}

#[test]
fn test_canonicalize_variable() {
    let x = variable(5);
    let result = canonicalize(&x, false, &mut VariableDomains::default());
    assert!(result.constraints.is_empty());
    assert!(matches!(result.expr, CanonExpr::Linear(_)));
}

#[test]
fn test_canonicalize_cumsum_raw_axis_one_scalar_and_vector() {
    for shape in [Shape::scalar(), Shape::vector(3)] {
        let x = variable(shape.clone());
        let x_id = x.variable_id().unwrap();
        let expr = Expr::Cumsum(Arc::new(x), Some(1));
        let result = canonicalize(&expr, false, &mut VariableDomains::default());
        assert_eq!(result.expr.as_linear().shape, shape);
        assert_eq!(result.aux_vars.len(), 1);
        assert_eq!(result.constraints.len(), shape.size());

        // With one column, accumulation along axis 1 leaves every value unchanged.
        let values = DMatrix::from_fn(shape.size(), 1, |i, _| i as f64 + 1.0);
        let y_id = result.aux_vars[0].0;
        for constraint in &result.constraints {
            let ConeConstraint::Zero { a } = constraint else {
                panic!("expected a cumulative sum equality");
            };
            let residual = csc_to_dense(&a.coeffs[&x_id]) * &values
                + csc_to_dense(&a.coeffs[&y_id]) * &values
                + &a.constant;
            assert_abs_diff_eq!(residual[(0, 0)], 0.0, epsilon = 1e-10);
        }
    }
}

#[test]
#[should_panic]
fn test_canonicalize_cumsum_invalid_axis_constant() {
    let expr = Expr::Cumsum(Arc::new(constant(1.0)), Some(2));
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic]
fn test_canonicalize_cumsum_invalid_axis_variable() {
    let expr = Expr::Cumsum(Arc::new(variable((2, 3))), Some(2));
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
fn test_canonicalize_norm2() {
    let x = variable(5);
    let n = Expr::Norm2(Arc::new(x));
    let result = canonicalize(&n, false, &mut VariableDomains::default());
    // Should have 1 SOC constraint + 1 NonNeg (t >= 0), and 1 aux variable
    assert_eq!(result.constraints.len(), 2);
    assert_eq!(result.aux_vars.len(), 1);
}

#[test]
fn test_canonicalize_sum_squares_objective() {
    let x = variable(5);
    let s = Expr::SumSquares(Arc::new(x));
    let result = canonicalize(&s, true, &mut VariableDomains::default());
    assert!(matches!(result.expr, CanonExpr::Quadratic(_)));
    assert!(result.constraints.is_empty());
    assert!(result.aux_vars.is_empty());
}

#[test]
fn test_canonicalize_quad_form_affine_variable_blocks_and_stuffing() {
    let u = variable(2);
    let v = variable(());
    let u_id = u.variable_id().unwrap();
    let v_id = v.variable_id().unwrap();
    let a = constant_matrix(vec![2.0, 1.0, 1.0, 3.0], 2, 2);
    let b = constant_matrix(vec![-1.0, 2.0], 2, 1);
    let offset = constant_vec(vec![1.0, -2.0]);
    let p = constant_matrix(vec![2.0, 1.0, 1.0, 2.0], 2, 2);
    let x = matmul(&a, &u) + matmul(&b, &v) + offset;

    let result = canonicalize(&quad_form(&x, &p), true, &mut VariableDomains::default());
    assert!(result.constraints.is_empty());
    assert!(result.aux_vars.is_empty());
    let CanonExpr::Quadratic(q) = result.expr else {
        panic!("an affine quadratic objective must use the native QP representation");
    };

    // x^T P x = 14 u_1^2 + 34 u_1 u_2 + 26 u_2^2 + 6 u_1 v + 18 u_2 v + 6 v^2
    //           - 6 u_1 - 18 u_2 - 12 v + 6.
    assert_abs_diff_eq!(
        csc_to_dense(&q.quad_coeffs[&(u_id, u_id)]),
        DMatrix::from_row_slice(2, 2, &[14.0, 17.0, 17.0, 26.0]),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        csc_to_dense(&q.quad_coeffs[&(u_id, v_id)]),
        DMatrix::from_column_slice(2, 1, &[3.0, 9.0]),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        csc_to_dense(&q.quad_coeffs[&(v_id, u_id)]),
        DMatrix::from_row_slice(1, 2, &[3.0, 9.0]),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        csc_to_dense(&q.quad_coeffs[&(v_id, v_id)]),
        DMatrix::from_element(1, 1, 6.0),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        csc_to_dense(&q.linear.coeffs[&u_id]),
        DMatrix::from_row_slice(1, 2, &[-6.0, -18.0]),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        csc_to_dense(&q.linear.coeffs[&v_id]),
        DMatrix::from_element(1, 1, -12.0),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(q.constant, 6.0, epsilon = 1e-10);
    assert_abs_diff_eq!(q.linear.constant[(0, 0)], 0.0, epsilon = 1e-10);

    for (variables, expected_p, expected_q) in [
        (
            vec![(u_id, u.shape()), (v_id, v.shape())],
            [28.0, 34.0, 6.0, 0.0, 52.0, 18.0, 0.0, 0.0, 12.0],
            [-6.0, -18.0, -12.0],
        ),
        (
            vec![(v_id, v.shape()), (u_id, u.shape())],
            [12.0, 6.0, 18.0, 0.0, 28.0, 34.0, 0.0, 0.0, 52.0],
            [-12.0, -6.0, -18.0],
        ),
    ] {
        let stuffed = stuff_problem(&q, &[], &variables);
        // Clarabel uses (1/2) x^T P x and stores the upper triangle.
        assert_abs_diff_eq!(
            csc_to_dense(&stuffed.p),
            DMatrix::from_row_slice(3, 3, &expected_p),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(stuffed.q.as_slice(), &expected_q[..], epsilon = 1e-10);
        assert_abs_diff_eq!(stuffed.objective_offset, 6.0, epsilon = 1e-10);
    }
}

#[test]
fn test_canonicalize_quad_form_rectangular_map_with_and_without_offset() {
    let x = variable(3);
    let id = x.variable_id().unwrap();
    let a = constant_matrix(vec![1.0, 0.0, 2.0, -1.0, 0.0, 3.0], 2, 3);
    let p = constant_matrix(vec![2.0, 1.0, 1.0, 2.0], 2, 2);
    let mapped = matmul(&a, &x);
    for (argument, expected_linear, expected_constant) in [
        (mapped.clone(), [0.0, 0.0, 0.0], 0.0),
        (
            mapped + constant_vec(vec![1.0, -2.0]),
            [0.0, 6.0, -18.0],
            6.0,
        ),
    ] {
        let result = canonicalize(
            &quad_form(&argument, &p),
            true,
            &mut VariableDomains::default(),
        );
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        let CanonExpr::Quadratic(q) = result.expr else {
            panic!("a rectangular affine map must retain the native quadratic objective");
        };
        assert_abs_diff_eq!(
            csc_to_dense(&q.quad_coeffs[&(id, id)]),
            DMatrix::from_row_slice(3, 3, &[2.0, 3.0, 3.0, 3.0, 6.0, 0.0, 3.0, 0.0, 18.0]),
            epsilon = 1e-10
        );
        let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
        assert_abs_diff_eq!(stuffed.q.as_slice(), &expected_linear[..], epsilon = 1e-10);
        assert_abs_diff_eq!(q.constant, expected_constant, epsilon = 1e-10);
    }
}

#[test]
fn test_canonicalize_quad_form_objective_composition_stays_native() {
    let x = variable(());
    let id = x.variable_id().unwrap();
    let convex = quad_form(&x, &constant(3.0));
    let concave = quad_form(&x, &constant(-2.0));

    for (objective, quadratic, linear, offset) in [
        (&convex + 2.0 * &x + constant(7.0), 3.0, 2.0, 7.0),
        (2.0 * &x + &convex, 3.0, 2.0, 0.0),
        (&convex - &concave, 5.0, 0.0, 0.0),
        (-(&concave + 2.0 * &x), 2.0, -2.0, 0.0),
        (-2.0 * (&concave - 3.0 * &x) + &convex, 7.0, 6.0, 0.0),
    ] {
        let result = canonicalize(&objective, true, &mut VariableDomains::default());
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        let CanonExpr::Quadratic(q) = result.expr else {
            panic!("addition, negation, and scalar multiplication must retain a QP");
        };
        let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
        assert_abs_diff_eq!(
            csc_to_dense(&stuffed.p)[(0, 0)],
            2.0 * quadratic,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(stuffed.q[0], linear, epsilon = 1e-10);
        assert_abs_diff_eq!(stuffed.objective_offset, offset, epsilon = 1e-10);
    }
}

#[test]
fn test_canonicalize_quad_form_constant_objective() {
    let x = constant_vec(vec![1.0, -2.0]);
    for (argument, p, expected) in [
        (
            x.clone(),
            constant_matrix(vec![2.0, 1.0, 1.0, 2.0], 2, 2),
            6.0,
        ),
        (x, constant_matrix(vec![-2.0, -1.0, -1.0, -2.0], 2, 2), -6.0),
        (constant(2.0), constant(3.0), 12.0),
    ] {
        let result = canonicalize(
            &quad_form(&argument, &p),
            true,
            &mut VariableDomains::default(),
        );
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        let q = result.expr.into_quadratic();
        assert!(q.quad_coeffs.is_empty());
        assert!(q.linear.coeffs.is_empty());
        assert_abs_diff_eq!(q.constant, expected, epsilon = 1e-10);
    }
}

#[test]
fn test_canonicalize_quad_form_zero_preserves_variable_domains() {
    for n in [1, 2] {
        let x = variable(n).nonneg();
        let id = x.variable_id().unwrap();
        let zero = DMatrix::zeros(n, n);
        let mut matrices = vec![
            constant_dmatrix(zero.clone()),
            constant_sparse(dense_to_csc(&zero)),
        ];
        if n == 1 {
            matrices.push(constant(0.0));
        }
        for p in matrices {
            let objective = quad_form(&(&x + constant(2.0)), &p);
            for for_objective in [false, true] {
                let result =
                    canonicalize(&objective, for_objective, &mut VariableDomains::default());
                assert!(result.aux_vars.is_empty());
                assert_eq!(result.constraints.len(), 1);
                assert!(!sign_attribute_domain_contains(&result, id, -1.0));
                assert!(sign_attribute_domain_contains(&result, id, 0.0));
                assert!(sign_attribute_domain_contains(&result, id, 1.0));
                let q = result.expr.into_quadratic();
                let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
                assert!(stuffed.p.values().iter().all(|v| v.abs() < 1e-10));
                assert!(stuffed.q.iter().all(|v| v.abs() < 1e-10));
                assert_abs_diff_eq!(stuffed.objective_offset, 0.0, epsilon = 1e-10);
            }
        }
    }
}

#[test]
fn test_canonicalize_semidefinite_native_and_cone_agree() {
    for matrix in [
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0]),
        DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![1.0, -1e-15])),
    ] {
        for sign in [1.0, -1.0] {
            let matrix = &matrix * sign;
            for p in [
                constant_dmatrix(matrix.clone()),
                constant_sparse(dense_to_csc(&matrix)),
            ] {
                let x = variable(2);
                let id = x.variable_id().unwrap();
                let expression = quad_form(&x, &p);
                let native = canonicalize(&expression, true, &mut VariableDomains::default());
                assert!(native.aux_vars.is_empty());
                assert!(native.constraints.is_empty());
                let q = native.expr.into_quadratic();
                let native_matrix = csc_to_dense(&q.quad_coeffs[&(id, id)]);

                let cone = canonicalize(&expression, false, &mut VariableDomains::default());
                let soc_x = cone
                    .constraints
                    .iter()
                    .find_map(|constraint| match constraint {
                        ConeConstraint::SOC { x, .. } => Some(x),
                        _ => None,
                    })
                    .unwrap();
                // The SOC vector is [t - 1; 2 R x].
                let coefficients = csc_to_dense(&soc_x.coeffs[&id]);
                let factor = coefficients.rows(1, coefficients.nrows() - 1) * 0.5;
                assert_abs_diff_eq!(
                    native_matrix,
                    factor.transpose() * factor * sign,
                    epsilon = 1e-14
                );
                let auxiliary = cone.aux_vars[0].0;
                assert_abs_diff_eq!(
                    csc_to_dense(&cone.expr.as_linear().coeffs[&auxiliary])[(0, 0)],
                    sign,
                    epsilon = 1e-14
                );
            }
        }
    }
}

#[test]
fn test_canonicalize_sum_squares_composed_objectives_stay_native() {
    let x = variable(2);
    let id = x.variable_id().unwrap();
    let residual = &x - constant_vec(vec![1.0, -2.0]);
    for (objective, quadratic, linear, offset) in [
        (
            2.0 * sum_squares(&residual) + sum_squares(&x) - sum(&x) + constant(4.0),
            3.0,
            [-5.0, 7.0],
            14.0,
        ),
        (-(-sum_squares(&residual) + sum(&x)), 1.0, [-3.0, 3.0], 5.0),
    ] {
        let result = canonicalize(&objective, true, &mut VariableDomains::default());
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        let CanonExpr::Quadratic(q) = result.expr else {
            panic!("composed sum_squares objectives must retain the native QP representation");
        };
        let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
        assert_abs_diff_eq!(
            csc_to_dense(&stuffed.p),
            DMatrix::identity(2, 2) * (2.0 * quadratic),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(stuffed.q.as_slice(), &linear[..], epsilon = 1e-10);
        assert_abs_diff_eq!(stuffed.objective_offset, offset, epsilon = 1e-10);
    }
}

#[test]
fn test_canonicalize_power_identity_preserves_native_quadratic_objective() {
    let x = variable(2);
    let id = x.variable_id().unwrap();
    let objective = power(&sum_squares(&(&x - constant_vec(vec![1.0, -2.0]))), 1.0);
    let result = canonicalize(&objective, true, &mut VariableDomains::default());

    assert!(result.constraints.is_empty());
    assert!(result.aux_vars.is_empty());
    let CanonExpr::Quadratic(q) = result.expr else {
        panic!("the identity power must preserve a quadratic objective");
    };
    let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
    assert_abs_diff_eq!(csc_to_dense(&stuffed.p), DMatrix::identity(2, 2) * 2.0);
    assert_abs_diff_eq!(stuffed.q.as_slice(), &[-2.0, 4.0][..]);
    assert_abs_diff_eq!(stuffed.objective_offset, 5.0);
}

#[test]
fn test_canonicalize_power_input_domains_preserve_shape_and_offsets() {
    for shape in [Shape::scalar(), Shape::vector(3), Shape::matrix(2, 3)] {
        let x = variable(shape.clone());
        let id = x.variable_id().unwrap();
        let input = &x - constant(2.0);
        for (p, needs_bound) in [
            (0.0, false),
            (1.0, false),
            (1.5, true),
            (2.0, false),
            (3.0, true),
            (4.0, false),
            (6.0, false),
        ] {
            let result = canonicalize(&power(&input, p), false, &mut VariableDomains::default());
            assert_eq!(result.expr.as_linear().shape, shape);
            let bounds: Vec<_> = result
                .constraints
                .iter()
                .filter_map(|constraint| match constraint {
                    ConeConstraint::NonNeg { a } if a.coeffs.contains_key(&id) => Some(a),
                    _ => None,
                })
                .collect();
            assert_eq!(bounds.len(), usize::from(needs_bound), "p = {p}");
            for bound in bounds {
                assert_eq!(bound.shape, shape);
                let coefficients = csc_to_dense(&bound.coeffs[&id]);
                let offset = bound
                    .constant
                    .clone()
                    .reshape_generic(nalgebra::Dyn(shape.size()), nalgebra::Dyn(1));
                let boundary = DMatrix::from_element(shape.size(), 1, 2.0);
                assert_abs_diff_eq!(
                    &coefficients * &boundary + &offset,
                    DMatrix::zeros(shape.size(), 1)
                );
                for entry in 0..shape.size() {
                    let mut outside = boundary.clone();
                    outside[(entry, 0)] = 1.0;
                    let residual = &coefficients * outside + &offset;
                    assert!(residual[(entry, 0)] < 0.0);
                }
            }
        }
    }
}

#[test]
fn test_canonicalize_power_zero_preserves_operand_domains() {
    let x = variable(3);
    let id = x.variable_id().unwrap();
    let expression = power(&power(&x, 3.0), 0.0);
    let result = canonicalize(&expression, false, &mut VariableDomains::default());

    let linear = result.expr.as_linear();
    assert_eq!(linear.shape, x.shape());
    assert!(linear.coeffs.is_empty());
    assert_abs_diff_eq!(linear.constant, DMatrix::from_element(3, 1, 1.0));
    assert!(result.constraints.iter().any(|constraint| {
        matches!(constraint, ConeConstraint::NonNeg { a } if a.coeffs.contains_key(&id))
    }));
}

#[test]
fn test_canonicalize_power_cone_parameters_remain_strictly_inside_unit_interval() {
    let x = variable(());
    for p in [
        -f64::MAX,
        -2.0,
        -1.0,
        -0.5,
        -1e-12,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-12,
        f64::from_bits(1.0_f64.to_bits() - 1),
        f64::from_bits(1.0_f64.to_bits() + 1),
        2.0,
        f64::MAX,
    ] {
        let result = canonicalize(&power(&x, p), false, &mut VariableDomains::default());
        let parameters: Vec<_> = result
            .constraints
            .iter()
            .filter_map(|constraint| match constraint {
                ConeConstraint::PowerCone { alpha, .. } => Some(*alpha),
                _ => None,
            })
            .collect();
        assert_eq!(parameters.len(), 1, "p = {p}");
        let alpha = parameters[0];
        assert!(alpha.is_finite() && alpha > 0.0 && alpha < 1.0, "p = {p}");
    }
}

#[test]
fn test_canonicalize_empty_slices_and_sums() {
    for x in [variable(3), variable((3, 2))] {
        let id = x.variable_id().unwrap();
        let input = &x + constant(2.0);
        let mut slices = vec![slice(&input, 1, 1), slice(&input, 3, 3)];
        if x.shape().is_matrix() {
            slices.extend([
                slicec(&input, 2, 2),
                select(&input, AxisIndex::Slice(1, 1), AxisIndex::Slice(2, 2)),
            ]);
        }
        for empty in slices {
            let mut expressions = vec![empty.clone(), sum(&empty)];
            for axis in 0..empty.shape().ndim() {
                expressions.push(sum_axis(&empty, axis));
            }
            for expr in expressions {
                let expected = expr.shape();
                let result = canonicalize(&expr, false, &mut VariableDomains::default());
                let linear = result.expr.as_linear();
                assert_eq!(linear.shape, expected);
                assert_eq!(linear.constant.shape(), (expected.rows(), expected.cols()));
                assert!(linear.constant.iter().all(|value| value.abs() < 1e-12));
                let coefficient = &linear.coeffs[&id];
                assert_eq!(coefficient.nrows(), expected.size());
                assert_eq!(coefficient.ncols(), x.shape().size());
                assert!(coefficient.values().iter().all(|value| value.abs() < 1e-12));
                assert!(result.constraints.is_empty());
                assert!(result.aux_vars.is_empty());
            }
        }
    }
}

#[test]
fn test_canonicalize_direct_add_preserves_empty_broadcast_axes() {
    for (source_shape, target_shape) in [
        (Shape::matrix(0, 1), Shape::matrix(0, 2)),
        (Shape::matrix(1, 0), Shape::matrix(2, 0)),
    ] {
        let x = Arc::new(variable(source_shape));
        let id = x.variable_id().unwrap();
        let empty = Arc::new(constant_matrix(
            Vec::new(),
            target_shape.rows(),
            target_shape.cols(),
        ));
        for expression in [
            Expr::Add(x.clone(), empty.clone()),
            Expr::Add(empty.clone(), x.clone()),
        ] {
            let reductions = [
                (expression.clone(), target_shape.clone()),
                (sum_axis(&expression, 0), Shape::vector(target_shape.cols())),
                (sum_axis(&expression, 1), Shape::vector(target_shape.rows())),
            ];
            for (expression, expected) in reductions {
                let result = canonicalize(&expression, false, &mut VariableDomains::default());
                let linear = result.expr.as_linear();
                assert_eq!(linear.shape, expected);
                assert_eq!(linear.constant.shape(), (expected.rows(), expected.cols()));
                assert!(linear.constant.iter().all(|value| value.abs() < 1e-12));
                assert_eq!(linear.coeffs[&id].nrows(), expected.size());
                assert_eq!(linear.coeffs[&id].ncols(), 0);
            }
        }
    }
}

#[test]
fn test_canonicalize_sum_axis_vector_returns_scalar() {
    let x = variable(3);
    let result = canonicalize(&sum_axis(&x, 0), false, &mut VariableDomains::default());

    assert_eq!(result.expr.as_linear().shape, Shape::scalar());
}

#[test]
#[should_panic(expected = "axis 2 out of bounds for shape (2, 3)")]
fn test_canonicalize_sum_axis_invalid_direct_expr_panics() {
    let x = variable((2, 3));
    let _ = canonicalize(
        &Expr::Sum(Arc::new(x), Some(2)),
        false,
        &mut VariableDomains::default(),
    );
}

#[test]
#[should_panic(expected = "cannot reshape size 3 into shape (2, 2)")]
fn test_canonicalize_reshape_size_mismatch_direct_expr_panics() {
    let x = variable(3);
    let expr = Expr::Reshape(Arc::new(x), Shape::matrix(2, 2));
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "vstack requires matching column counts")]
fn test_canonicalize_vstack_mismatched_columns_direct_expr_panics() {
    let x = variable((2, 3));
    let y = variable((3, 2));
    let expr = Expr::VStack(vec![Arc::new(x), Arc::new(y)]);
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "hstack requires matching row counts")]
fn test_canonicalize_hstack_mismatched_rows_direct_expr_panics() {
    let x = variable((2, 3));
    let y = variable((3, 3));
    let expr = Expr::HStack(vec![Arc::new(x), Arc::new(y)]);
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "maximum requires at least one expression")]
fn test_canonicalize_maximum_empty_direct_expr_panics() {
    let _ = canonicalize(
        &Expr::Maximum(Vec::new()),
        false,
        &mut VariableDomains::default(),
    );
}

#[test]
fn test_canonicalize_maximum_direct_expr_broadcasts_scalar_to_vector() {
    let x = variable(3);
    let y = variable(());
    let expr = Expr::Maximum(vec![Arc::new(x), Arc::new(y)]);
    let result = canonicalize(&expr, false, &mut VariableDomains::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(3));
}

#[test]
#[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
fn test_canonicalize_maximum_direct_expr_incompatible_shapes_panics() {
    let x = variable(2);
    let y = variable(3);
    let expr = Expr::Maximum(vec![Arc::new(x), Arc::new(y)]);
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "minimum requires at least one expression")]
fn test_canonicalize_minimum_empty_direct_expr_panics() {
    let _ = canonicalize(
        &Expr::Minimum(Vec::new()),
        false,
        &mut VariableDomains::default(),
    );
}

#[test]
fn test_canonicalize_minimum_direct_expr_broadcasts_scalar_to_vector() {
    let x = variable(3);
    let y = variable(());
    let expr = Expr::Minimum(vec![Arc::new(x), Arc::new(y)]);
    let result = canonicalize(&expr, false, &mut VariableDomains::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(3));
}

#[test]
#[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
fn test_canonicalize_minimum_direct_expr_incompatible_shapes_panics() {
    let x = variable(2);
    let y = variable(3);
    let expr = Expr::Minimum(vec![Arc::new(x), Arc::new(y)]);
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
fn test_canonicalize_matmul_preserves_vector_result_shape() {
    let a = constant_matrix(vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0], 2, 3);
    let x = variable(3);
    let result = canonicalize(&matmul(&a, &x), false, &mut VariableDomains::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(2));
}

#[test]
fn test_canonicalize_matmul_preserves_column_matrix_result_shape() {
    let a = constant_matrix(vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0], 2, 3);
    let x = variable((3, 1));
    let result = canonicalize(&matmul(&a, &x), false, &mut VariableDomains::default());

    assert_eq!(result.expr.as_linear().shape, Shape::matrix(2, 1));
}

#[test]
fn test_canonicalize_constant_matmul_preserves_shapes_and_values() {
    let vector = reshape(&constant_vec(vec![1.0, 2.0]), 2);
    for (a, b, shape, values) in [
        (
            vector.clone(),
            reshape(&constant_vec(vec![3.0, 4.0]), 2),
            Shape::scalar(),
            vec![11.0],
        ),
        (
            vector,
            constant_matrix(vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 2, 3),
            Shape::vector(3),
            vec![11.0, 17.0, 23.0],
        ),
        (
            constant_matrix(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2),
            reshape(&constant_vec(vec![3.0, 4.0]), 2),
            Shape::vector(3),
            vec![19.0, 26.0, 33.0],
        ),
        (
            constant_matrix(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            constant_matrix(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2),
            Shape::matrix(2, 2),
            vec![76.0, 100.0, 103.0, 136.0],
        ),
    ] {
        let product = matmul(&a, &b);
        let result = canonicalize(&product, false, &mut VariableDomains::default());
        let lin = result.expr.as_linear();
        assert_eq!(product.shape(), shape);
        assert_eq!(lin.shape, shape);
        assert!(lin.coeffs.is_empty());
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        assert_abs_diff_eq!(
            lin.constant,
            DMatrix::from_vec(shape.rows(), shape.cols(), values),
            epsilon = 1e-12
        );
    }
}

#[test]
fn test_canonicalize_mul_sees_promoted_scalar_constant_privately() {
    let x = variable((2, 2));
    let x_id = x.variable_id().unwrap();
    let promoted = promote(&constant(3.0), (2, 2));
    assert!(promoted.constant_value().is_none());

    let result = canonicalize(&(promoted * x), false, &mut VariableDomains::default());
    let lin = result.expr.as_linear();
    let coeff = csc_to_dense(&lin.coeffs[&x_id]);

    assert_eq!(lin.shape, Shape::matrix(2, 2));
    assert_eq!(coeff, DMatrix::identity(4, 4) * 3.0);
    assert!(lin.constant.iter().all(|v| v.abs() < 1e-10));
}

#[test]
fn test_canonicalize_mul_scalar_coefficients_preserve_native_quadratic() {
    let x = variable(2);
    let id = x.variable_id().unwrap();
    let quadratic = sum_squares(&x);
    for coefficient in [
        constant(3.0),
        constant_vec(vec![3.0]),
        constant_matrix(vec![3.0], 1, 1),
        constant_sparse(crate::sparse::dense_to_csc(&DMatrix::from_element(
            1, 1, 3.0,
        ))),
        promote(&constant(3.0), 1),
        constant(1.0) + constant(2.0),
        matmul(
            &reshape(&constant_vec(vec![1.0, 1.0]), 2),
            &reshape(&constant_vec(vec![1.0, 2.0]), 2),
        ),
    ] {
        for expression in [
            &coefficient * &quadratic,
            &quadratic * &coefficient,
            Expr::Mul(Arc::new(coefficient.clone()), Arc::new(quadratic.clone())),
            Expr::Mul(Arc::new(quadratic.clone()), Arc::new(coefficient)),
        ] {
            let result = canonicalize(&expression, true, &mut VariableDomains::default());
            assert!(result.aux_vars.is_empty());
            assert!(result.constraints.is_empty());
            let CanonExpr::Quadratic(q) = result.expr else {
                panic!("scalar weighting must retain the native quadratic objective");
            };
            let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
            assert_abs_diff_eq!(
                csc_to_dense(&stuffed.p),
                DMatrix::identity(2, 2) * 6.0,
                epsilon = 1e-12
            );
            assert!(stuffed.q.iter().all(|entry| entry.abs() < 1e-12));
            assert_abs_diff_eq!(stuffed.objective_offset, 0.0, epsilon = 1e-12);
        }
    }
}

#[test]
fn test_canonicalize_division_preserves_native_quadratic() {
    let x = variable(2);
    let id = x.variable_id().unwrap();
    for divisor in [
        constant(3.0),
        constant_vec(vec![3.0]),
        constant_sparse(crate::sparse::dense_to_csc(&DMatrix::from_element(
            1, 1, 3.0,
        ))),
        crate::atoms::reshape(&constant_vec(vec![3.0]), 1),
        crate::atoms::cumsum(&constant(3.0)),
        constant(1.0) + constant(2.0),
    ] {
        let objective = sum_squares(&x) / divisor;
        let result = canonicalize(&objective, true, &mut VariableDomains::default());
        assert!(result.aux_vars.is_empty());
        assert!(result.constraints.is_empty());
        let CanonExpr::Quadratic(q) = result.expr else {
            panic!("scalar division must retain the native quadratic objective");
        };
        let stuffed = stuff_problem(&q, &[], &[(id, x.shape())]);
        assert_abs_diff_eq!(
            csc_to_dense(&stuffed.p),
            DMatrix::identity(2, 2) * (2.0 / 3.0),
            epsilon = 1e-12
        );
        assert!(stuffed.q.iter().all(|entry| entry.abs() < 1e-12));
        assert_abs_diff_eq!(stuffed.objective_offset, 0.0, epsilon = 1e-12);
    }
}

#[test]
fn test_canonicalize_mul_direct_constant_broadcast() {
    let row = constant_matrix(vec![2.0, -3.0, 0.0], 1, 3);
    let column = constant_matrix(vec![4.0, -1.0], 2, 1);
    let expected = DMatrix::from_vec(2, 3, vec![8.0, -2.0, -12.0, 3.0, 0.0, 0.0]);
    for (a, b) in [(&row, &column), (&column, &row)] {
        let expr = Expr::Mul(Arc::new(a.clone()), Arc::new(b.clone()));
        let result = canonicalize(&expr, false, &mut VariableDomains::default());
        let lin = result.expr.as_linear();
        assert_eq!(lin.shape, expr.shape());
        assert!(lin.coeffs.is_empty());
        assert!(result.constraints.is_empty());
        assert!(result.aux_vars.is_empty());
        assert_abs_diff_eq!(lin.constant, expected, epsilon = 1e-12);
    }
}

#[test]
#[should_panic]
fn test_canonicalize_mul_direct_incompatible_shapes() {
    let expr = Expr::Mul(
        Arc::new(constant_matrix(vec![1.0; 6], 2, 3)),
        Arc::new(variable((3, 2))),
    );
    let _ = canonicalize(&expr, false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "cannot canonicalize product of two non-constant expressions")]
fn test_canonicalize_variable_product_panics() {
    let x = variable(2);
    let y = variable(2);
    let _ = canonicalize(&(&x * &y), false, &mut VariableDomains::default());
}

#[test]
#[should_panic(expected = "cannot matrix-multiply shapes (2, 3) and (2,)")]
fn test_canonicalize_invalid_matmul_shape_panics() {
    let a = constant_matrix(vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0], 2, 3);
    let x = variable(2);
    let _ = canonicalize(
        &Expr::MatMul(Arc::new(a), Arc::new(x)),
        false,
        &mut VariableDomains::default(),
    );
}

#[test]
#[should_panic(expected = "cannot canonicalize matrix product of two non-constant expressions")]
fn test_canonicalize_variable_matmul_panics() {
    let x = variable((2, 2));
    let y = variable((2, 2));
    let _ = canonicalize(&matmul(&x, &y), false, &mut VariableDomains::default());
}
