/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use nalgebra::DMatrix;

use super::*;
use crate::atoms::{
    exp, index, log, matmul, power, promote, quad_form, reshape, select, slice, slice_cols, sqrt,
    sum, sum_axis, sum_squares, vstack,
};
use crate::expr::{AxisIndex, VariableBuilder, constant, variable};
use crate::solver::{Cone, stuff_problem};
use crate::sparse::{csc_to_dense, dense_to_csc};

fn sign_attribute_domain_contains(result: &CanonResult, id: ExprId, value: f64) -> bool {
    result.constraints.iter().all(|constraint| {
        let ConeConstraint::Nonnegative { a } = constraint else {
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
        let id = raw.id();
        let positive = raw.with_variable_data(|v| v.nonneg = true);
        let negative = raw.with_variable_data(|v| v.nonpos = true);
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
                let result = canonicalize(&expr, false, &mut CanonState::default());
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
    let positive = raw.with_variable_data(|v| v.nonneg = true);
    let negative = raw.with_variable_data(|v| v.nonpos = true);
    let mut state = CanonState::default();

    let first = canonicalize(&positive, false, &mut state);
    let repeated = canonicalize(&positive, false, &mut state);
    let opposite = canonicalize(&negative, false, &mut state);

    assert_eq!(first.constraints.len(), 1);
    assert!(repeated.constraints.is_empty());
    assert_eq!(opposite.constraints.len(), 1);
    assert!(!sign_attribute_domain_contains(
        &opposite,
        negative.id(),
        1.0
    ));
}

#[test]
fn sum_exp_keeps_linear_sparse_storage() {
    for n in [64, 128, 256, 512] {
        let x = variable(n);
        let result = canonicalize(&sum(&exp(&x)), true, &mut CanonState::default());
        let [
            ConeConstraint::Nonnegative { a },
            ConeConstraint::Exponential { x: input, y, z },
        ] = result.constraints.as_slice()
        else {
            panic!("expected one bound and one exponential batch");
        };
        // A separate sparse row per entry would repeat n + 1 offsets per row.
        let offsets: usize = [a, input, y, z]
            .iter()
            .flat_map(|expr| expr.coeffs.values())
            .map(|block| block.col_offsets().len())
            .sum();
        assert_eq!(offsets, 3 * (n + 1));

        let mut vars = vec![(x.id(), x.shape())];
        vars.extend(result.aux_vars);
        let data = stuff_problem(&result.expr.into_quadratic(), &result.constraints, &vars);
        assert_eq!(data.a.nrows(), 4 * n);
        assert_eq!(data.a.ncols(), 2 * n);
        assert_eq!(data.a.nnz(), 3 * n);
        assert_eq!(data.cones[0], Cone::Nonnegative(n));
        assert_eq!(data.cones[1..], vec![Cone::Exponential; n]);
    }
}

#[test]
fn discarded_square_root_keeps_its_exponential_input() {
    let x = variable(());
    let root = sqrt(&(-exp(&x)));
    for expr in [0.0 * &root, power(&root, 0.0)] {
        let result = canonicalize(&expr, true, &mut CanonState::default());
        let [
            ConeConstraint::Nonnegative { .. },
            ConeConstraint::Exponential { z: exp_bound, .. },
            ConeConstraint::Nonnegative { .. },
            ConeConstraint::Power {
                x: input,
                y,
                z,
                alpha,
            },
        ] = result.constraints.as_slice()
        else {
            panic!("expected the exponential and square root cones");
        };
        // The root still requires -exp(x) >= 0 even if its value is unused.
        assert!(!exp_bound.is_constant() && !z.is_constant());
        assert_eq!(input.coeffs, exp_bound.neg().coeffs);
        assert_abs_diff_eq!(input.constant[0], 0.0);
        assert_abs_diff_eq!(y.constant[0], 1.0);
        assert_abs_diff_eq!(*alpha, 0.5);
    }
}

#[test]
fn discarded_entries_retain_their_domain_cones() {
    let x = variable(());
    let exact = vstack(vec![x.clone(), constant(0.0)]);
    let shifted = x + constant(1.0) + constant(0.1);
    let column = vstack(vec![shifted.clone(), constant(0.0)]);
    let row = crate::hstack(vec![shifted, constant(0.0)]);
    let masked = constant(vec![1.0, 0.0]) * variable(2);
    let discard = |e: &Expr| {
        [
            index(&crate::flatten(e), 0),
            0.0 * sum(e),
            sum(&power(e, 0.0)),
        ]
    };

    // At the zero entry, solver tolerances can obscure infeasibility.
    let check = |input: &LinExpr, ones: &LinExpr, bound: &LinExpr| {
        assert_eq!(input.size(), 2);
        assert!(!input.is_constant());
        for block in input.coeffs.values() {
            assert!(
                block
                    .triplet_iter()
                    .all(|(row, _, v)| row == 0 || *v == 0.0)
            );
        }
        assert_abs_diff_eq!(input.constant[1], 0.0);
        assert!(ones.is_constant());
        assert_abs_diff_eq!(ones.constant.as_slice(), &[1.0, 1.0][..]);
        let coeff = bound.coeffs.values().next().unwrap();
        assert_abs_diff_eq!(csc_to_dense(coeff), DMatrix::identity(2, 2));
    };
    for input in [exact, column, row, masked] {
        for expr in discard(&log(&input)) {
            let result = canonicalize(&expr, true, &mut CanonState::default());
            let [ConeConstraint::Exponential { x, y, z }] = result.constraints.as_slice() else {
                panic!("expected a batch of exponential cones");
            };
            check(z, y, x);
        }

        for expr in discard(&power(&input, -1.0)) {
            let result = canonicalize(&expr, true, &mut CanonState::default());
            let [.., ConeConstraint::Power { x, y, z, alpha }] = result.constraints.as_slice()
            else {
                panic!("expected a batch of power cones");
            };
            check(x, z, y);
            assert_abs_diff_eq!(*alpha, 0.5);
        }
    }
}

#[test]
fn zero_exclusion_allows_cancellation_and_ignores_zero_coefficients() {
    let mut state = CanonState::default();
    let mut ctx = CanonContext::new(&mut state);
    let x = variable(());
    let y = variable(());
    let z = VariableBuilder::new(()).nonneg().build();
    let a = exp(&x);
    let b = exp(&y);
    for (expr, excludes_zero) in [
        (&a + &b, true),
        (&a - &b, false),
        (&a - constant(1.0), false),
        (&a + &y, false),
        (&a + &z, true),
        (&a - &z, false),
        (&z + constant(1.0), true),
        (z, false),
        (&a + 0.0 * &y, true),
        (0.0 * &a, false),
    ] {
        let lin = ctx.canonicalize_expr(&expr, false).into_linear();
        assert_eq!(ctx.excludes_zero(&lin), excludes_zero, "{expr:?}");
    }
}

#[test]
fn test_canonicalize_variable() {
    let x = variable(5);
    let result = canonicalize(&x, false, &mut CanonState::default());
    assert!(result.constraints.is_empty());
    assert!(matches!(result.expr, CanonExpr::Linear(_)));
}

#[test]
fn cumsum_uses_one_sparse_difference_block() {
    let x = variable((2, 3));
    let offset = DMatrix::from_row_slice(2, 3, &[1., 2., 3., 4., 5., 6.]);
    let input = 2.0 * &x + constant(dense_to_csc(&offset));
    let flat = crate::flatten(&input);
    assert_eq!(flat.shape(), Shape::vector(6));
    for (expr, nnz, differences) in [
        (crate::cumsum_axis(&input, 0), 9, [1., 1., 3., 1., 5., 1.]),
        (crate::cumsum_axis(&input, 1), 10, [1., 2., 2., 2., 2., 2.]),
        (crate::cumsum(&flat), 11, [1., 1., 1., 1., 1., 1.]),
    ] {
        let result = canonicalize(&expr, false, &mut CanonState::default());
        let [ConeConstraint::Zero { a }] = result.constraints.as_slice() else {
            panic!("expected one first-difference equality");
        };
        let [(y, _)] = result.aux_vars.as_slice() else {
            panic!("expected one cumulative sum variable");
        };
        // D y - 2 x = offset, with y = [1, 2, 3, 4, 5, 6] in column-major order.
        let d = &a.coeffs[y];
        assert_eq!(d.nnz(), nnz);
        let values = DMatrix::from_column_slice(6, 1, &[1., 2., 3., 4., 5., 6.]);
        assert_abs_diff_eq!((d * values).as_slice(), differences.as_slice());
        assert_abs_diff_eq!(
            csc_to_dense(&a.coeffs[&x.id()]),
            DMatrix::identity(6, 6) * -2.0
        );
        assert_abs_diff_eq!((-&a.constant).as_slice(), offset.as_slice());
    }
}

#[test]
fn cumsum_along_a_singleton_axis_is_the_identity() {
    for (shape, axis) in [
        (Shape::scalar(), 0),
        (Shape::scalar(), 1),
        (Shape::vector(3), 1),
        (Shape::matrix(1, 3), 0),
        (Shape::matrix(3, 1), 1),
    ] {
        let x = variable(shape.clone());
        let x_id = x.id();
        let expr = Expr::atom(crate::atoms::Cumsum(x, Some(axis)));
        let result = canonicalize(&expr, false, &mut CanonState::default());
        assert!(result.aux_vars.is_empty());
        assert!(result.constraints.is_empty());
        let lin = result.expr.as_linear();
        assert_eq!(lin.shape, shape);
        assert!(!lin.has_offset());
        assert_abs_diff_eq!(
            csc_to_dense(&lin.coeffs[&x_id]),
            DMatrix::identity(shape.size(), shape.size()),
            epsilon = 1e-12
        );
    }
}

#[test]
#[should_panic]
fn test_canonicalize_cumsum_invalid_axis_constant() {
    let expr = Expr::atom(crate::atoms::Cumsum(constant(1.0), Some(2)));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic]
fn test_canonicalize_cumsum_invalid_axis_variable() {
    let expr = Expr::atom(crate::atoms::Cumsum(variable((2, 3)), Some(2)));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
fn test_canonicalize_norm2() {
    let x = variable(5);
    let n = crate::norm2(&x);
    let result = canonicalize(&n, false, &mut CanonState::default());
    // The auxiliary variable t satisfies t >= 0 and ||x||_2 <= t.
    assert_eq!(result.constraints.len(), 2);
    assert_eq!(result.aux_vars.len(), 1);
}

#[test]
fn test_canonicalize_sum_squares_objective() {
    let x = variable(5);
    let s = Expr::atom(crate::atoms::SumSquares(x));
    let result = canonicalize(&s, true, &mut CanonState::default());
    assert!(matches!(result.expr, CanonExpr::Quadratic(_)));
    assert!(result.constraints.is_empty());
    assert!(result.aux_vars.is_empty());
}

#[test]
fn test_canonicalize_quad_form_affine_variable_blocks_and_stuffing() {
    let u = variable(2);
    let v = variable(());
    let u_id = u.id();
    let v_id = v.id();
    let a = constant(nalgebra::DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]));
    let b = constant(nalgebra::DMatrix::from_vec(2, 1, vec![-1.0, 2.0]));
    let offset = constant(vec![1.0, -2.0]);
    let p = constant(nalgebra::DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 2.0]));
    let x = matmul(&a, &u) + matmul(&b, &v) + offset;

    let result = canonicalize(&quad_form(&x, &p), true, &mut CanonState::default());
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
    let id = x.id();
    let a = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 0.0, 2.0, -1.0, 0.0, 3.0],
    ));
    let p = constant(nalgebra::DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 2.0]));
    let mapped = matmul(&a, &x);
    for (argument, expected_linear, expected_constant) in [
        (mapped.clone(), [0.0, 0.0, 0.0], 0.0),
        (mapped + constant(vec![1.0, -2.0]), [0.0, 6.0, -18.0], 6.0),
    ] {
        let result = canonicalize(&quad_form(&argument, &p), true, &mut CanonState::default());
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
    let id = x.id();
    let convex = quad_form(&x, &constant(3.0));
    let concave = quad_form(&x, &constant(-2.0));

    for (objective, quadratic, linear, offset) in [
        (&convex + 2.0 * &x + constant(7.0), 3.0, 2.0, 7.0),
        (2.0 * &x + &convex, 3.0, 2.0, 0.0),
        (&convex - &concave, 5.0, 0.0, 0.0),
        (-(&concave + 2.0 * &x), 2.0, -2.0, 0.0),
        (-2.0 * (&concave - 3.0 * &x) + &convex, 7.0, 6.0, 0.0),
    ] {
        let result = canonicalize(&objective, true, &mut CanonState::default());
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
    let x = constant(vec![1.0, -2.0]);
    for (argument, p, expected) in [
        (
            x.clone(),
            constant(nalgebra::DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 2.0])),
            6.0,
        ),
        (
            x,
            constant(nalgebra::DMatrix::from_vec(
                2,
                2,
                vec![-2.0, -1.0, -1.0, -2.0],
            )),
            -6.0,
        ),
        (constant(2.0), constant(3.0), 12.0),
    ] {
        let result = canonicalize(&quad_form(&argument, &p), true, &mut CanonState::default());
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
        let x = VariableBuilder::new(n).nonneg().build();
        let id = x.id();
        let zero = DMatrix::zeros(n, n);
        let mut matrices = vec![constant(zero.clone()), constant(dense_to_csc(&zero))];
        if n == 1 {
            matrices.push(constant(0.0));
        }
        for p in matrices {
            let objective = quad_form(&(&x + constant(2.0)), &p);
            for for_objective in [false, true] {
                let result = canonicalize(&objective, for_objective, &mut CanonState::default());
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
            for p in [constant(matrix.clone()), constant(dense_to_csc(&matrix))] {
                let x = variable(2);
                let id = x.id();
                let expression = quad_form(&x, &p);
                let native = canonicalize(&expression, true, &mut CanonState::default());
                assert!(native.aux_vars.is_empty());
                assert!(native.constraints.is_empty());
                let q = native.expr.into_quadratic();
                let native_matrix = csc_to_dense(&q.quad_coeffs[&(id, id)]);

                let cone = canonicalize(&expression, false, &mut CanonState::default());
                let soc_x = cone
                    .constraints
                    .iter()
                    .find_map(|constraint| match constraint {
                        ConeConstraint::SecondOrder { x, .. } => Some(x),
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
    let id = x.id();
    let residual = &x - constant(vec![1.0, -2.0]);
    for (objective, quadratic, linear, offset) in [
        (
            2.0 * sum_squares(&residual) + sum_squares(&x) - sum(&x) + constant(4.0),
            3.0,
            [-5.0, 7.0],
            14.0,
        ),
        (-(-sum_squares(&residual) + sum(&x)), 1.0, [-3.0, 3.0], 5.0),
    ] {
        let result = canonicalize(&objective, true, &mut CanonState::default());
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
    let id = x.id();
    let objective = power(&sum_squares(&(&x - constant(vec![1.0, -2.0]))), 1.0);
    let result = canonicalize(&objective, true, &mut CanonState::default());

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
        let id = x.id();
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
            let result = canonicalize(&power(&input, p), false, &mut CanonState::default());
            assert_eq!(result.expr.as_linear().shape, shape);
            let bounds: Vec<_> = result
                .constraints
                .iter()
                .filter_map(|constraint| match constraint {
                    ConeConstraint::Nonnegative { a } if a.coeffs.contains_key(&id) => Some(a),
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
    let id = x.id();
    let expression = power(&power(&x, 3.0), 0.0);
    let result = canonicalize(&expression, false, &mut CanonState::default());

    let linear = result.expr.as_linear();
    assert_eq!(linear.shape, x.shape());
    assert!(linear.coeffs.is_empty());
    assert_abs_diff_eq!(linear.constant, DMatrix::from_element(3, 1, 1.0));
    assert!(result.constraints.iter().any(|constraint| {
        matches!(constraint, ConeConstraint::Nonnegative { a } if a.coeffs.contains_key(&id))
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
        let result = canonicalize(&power(&x, p), false, &mut CanonState::default());
        let parameters: Vec<_> = result
            .constraints
            .iter()
            .filter_map(|constraint| match constraint {
                ConeConstraint::Power { alpha, .. } => Some(*alpha),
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
        let id = x.id();
        let input = &x + constant(2.0);
        let mut slices = vec![slice(&input, 1, 1), slice(&input, 3, 3)];
        if x.shape().is_matrix() {
            slices.extend([
                slice_cols(&input, 2, 2),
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
                let result = canonicalize(&expr, false, &mut CanonState::default());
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
        let x = variable(source_shape);
        let id = x.id();
        let empty = constant(nalgebra::DMatrix::from_vec(
            target_shape.rows(),
            target_shape.cols(),
            Vec::new(),
        ));
        for expression in [
            Expr::atom(crate::atoms::Add([x.clone(), empty.clone()])),
            Expr::atom(crate::atoms::Add([empty.clone(), x.clone()])),
        ] {
            let reductions = [
                (expression.clone(), target_shape.clone()),
                (sum_axis(&expression, 0), Shape::vector(target_shape.cols())),
                (sum_axis(&expression, 1), Shape::vector(target_shape.rows())),
            ];
            for (expression, expected) in reductions {
                let result = canonicalize(&expression, false, &mut CanonState::default());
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
    let result = canonicalize(&sum_axis(&x, 0), false, &mut CanonState::default());

    assert_eq!(result.expr.as_linear().shape, Shape::scalar());
}

#[test]
#[should_panic(expected = "axis 2 out of bounds for shape (2, 3)")]
fn test_canonicalize_sum_axis_invalid_direct_expr_panics() {
    let x = variable((2, 3));
    let _ = canonicalize(
        &Expr::atom(crate::atoms::Sum(x, Some(2))),
        false,
        &mut CanonState::default(),
    );
}

#[test]
#[should_panic(expected = "cannot reshape size 3 into shape (2, 2)")]
fn test_canonicalize_reshape_size_mismatch_direct_expr_panics() {
    let x = variable(3);
    let expr = Expr::atom(crate::atoms::Reshape(x, Shape::matrix(2, 2)));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "vstack requires matching column counts")]
fn test_canonicalize_vstack_mismatched_columns_direct_expr_panics() {
    let x = variable((2, 3));
    let y = variable((3, 2));
    let expr = Expr::atom(crate::atoms::VStack(vec![x, y]));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "hstack requires matching row counts")]
fn test_canonicalize_hstack_mismatched_rows_direct_expr_panics() {
    let x = variable((2, 3));
    let y = variable((3, 3));
    let expr = Expr::atom(crate::atoms::HStack(vec![x, y]));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "maximum requires at least one expression")]
fn test_canonicalize_maximum_empty_direct_expr_panics() {
    let _ = canonicalize(
        &Expr::atom(crate::atoms::Maximum(Vec::new())),
        false,
        &mut CanonState::default(),
    );
}

#[test]
fn test_canonicalize_maximum_direct_expr_broadcasts_scalar_to_vector() {
    let x = variable(3);
    let y = variable(());
    let expr = Expr::atom(crate::atoms::Maximum(vec![x, y]));
    let result = canonicalize(&expr, false, &mut CanonState::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(3));
}

#[test]
#[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
fn test_canonicalize_maximum_direct_expr_incompatible_shapes_panics() {
    let x = variable(2);
    let y = variable(3);
    let expr = Expr::atom(crate::atoms::Maximum(vec![x, y]));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "minimum requires at least one expression")]
fn test_canonicalize_minimum_empty_direct_expr_panics() {
    let _ = canonicalize(
        &Expr::atom(crate::atoms::Minimum(Vec::new())),
        false,
        &mut CanonState::default(),
    );
}

#[test]
fn test_canonicalize_minimum_direct_expr_broadcasts_scalar_to_vector() {
    let x = variable(3);
    let y = variable(());
    let expr = Expr::atom(crate::atoms::Minimum(vec![x, y]));
    let result = canonicalize(&expr, false, &mut CanonState::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(3));
}

#[test]
#[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
fn test_canonicalize_minimum_direct_expr_incompatible_shapes_panics() {
    let x = variable(2);
    let y = variable(3);
    let expr = Expr::atom(crate::atoms::Minimum(vec![x, y]));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
fn test_canonicalize_matmul_preserves_vector_result_shape() {
    let a = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
    ));
    let x = variable(3);
    let result = canonicalize(&matmul(&a, &x), false, &mut CanonState::default());

    assert_eq!(result.expr.as_linear().shape, Shape::vector(2));
}

#[test]
fn test_canonicalize_matmul_preserves_column_matrix_result_shape() {
    let a = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
    ));
    let x = variable((3, 1));
    let result = canonicalize(&matmul(&a, &x), false, &mut CanonState::default());

    assert_eq!(result.expr.as_linear().shape, Shape::matrix(2, 1));
}

#[test]
fn test_canonicalize_constant_matmul_preserves_shapes_and_values() {
    let vector = reshape(&constant(vec![1.0, 2.0]), 2);
    for (a, b, shape, values) in [
        (
            vector.clone(),
            reshape(&constant(vec![3.0, 4.0]), 2),
            Shape::scalar(),
            vec![11.0],
        ),
        (
            vector,
            constant(nalgebra::DMatrix::from_vec(
                2,
                3,
                vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            )),
            Shape::vector(3),
            vec![11.0, 17.0, 23.0],
        ),
        (
            constant(nalgebra::DMatrix::from_vec(
                3,
                2,
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )),
            reshape(&constant(vec![3.0, 4.0]), 2),
            Shape::vector(3),
            vec![19.0, 26.0, 33.0],
        ),
        (
            constant(nalgebra::DMatrix::from_vec(
                2,
                3,
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )),
            constant(nalgebra::DMatrix::from_vec(
                3,
                2,
                vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            )),
            Shape::matrix(2, 2),
            vec![76.0, 100.0, 103.0, 136.0],
        ),
    ] {
        let product = matmul(&a, &b);
        let result = canonicalize(&product, false, &mut CanonState::default());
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
fn products_of_zero_expressions_release_variable_columns() {
    let x = 0.0 * variable(32);
    let y = 0.0 * variable(32);
    for product in [&x * &y, matmul(&x, &y)] {
        let result = canonicalize(&product, false, &mut CanonState::default());
        let value = result.expr.as_linear();
        assert!(value.coeffs.is_empty());
        assert_eq!(value.shape, product.shape());
        assert!(value.constant.iter().all(|v| v.abs() < 1e-12));
    }
}

#[test]
fn products_preserve_overflow_in_zero_weighted_coefficients() {
    use crate::{CvxError, Problem};
    let x = variable(());
    let y = variable(());
    let large = f64::MAX * &x;
    let coefficient = 0.0 * (&large + &large);
    for product in [
        &coefficient * &y,
        &y * &coefficient,
        matmul(&promote(&coefficient, 1), &promote(&y, 1)),
    ] {
        let problem = Problem::minimize(product);
        assert!(problem.is_dcp());
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_canonicalize_mul_sees_promoted_scalar_constant_privately() {
    let x = variable((2, 2));
    let x_id = x.id();
    let promoted = promote(&constant(3.0), (2, 2));
    assert!(promoted.constant_value().is_none());

    let result = canonicalize(&(promoted * x), false, &mut CanonState::default());
    let lin = result.expr.as_linear();
    let coeff = csc_to_dense(&lin.coeffs[&x_id]);

    assert_eq!(lin.shape, Shape::matrix(2, 2));
    assert_eq!(coeff, DMatrix::identity(4, 4) * 3.0);
    assert!(lin.constant.iter().all(|v| v.abs() < 1e-10));
}

#[test]
fn test_canonicalize_mul_scalar_coefficients_preserve_native_quadratic() {
    let x = variable(2);
    let id = x.id();
    let quadratic = sum_squares(&x);
    for coefficient in [
        constant(3.0),
        constant(vec![3.0]),
        constant(nalgebra::DMatrix::from_vec(1, 1, vec![3.0])),
        constant(crate::sparse::dense_to_csc(&DMatrix::from_element(
            1, 1, 3.0,
        ))),
        promote(&constant(3.0), 1),
        constant(1.0) + constant(2.0),
        matmul(
            &reshape(&constant(vec![1.0, 1.0]), 2),
            &reshape(&constant(vec![1.0, 2.0]), 2),
        ),
    ] {
        for expression in [
            &coefficient * &quadratic,
            &quadratic * &coefficient,
            Expr::atom(crate::atoms::Mul([coefficient.clone(), quadratic.clone()])),
            Expr::atom(crate::atoms::Mul([quadratic.clone(), coefficient])),
        ] {
            let result = canonicalize(&expression, true, &mut CanonState::default());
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
    let id = x.id();
    for divisor in [
        constant(3.0),
        constant(vec![3.0]),
        constant(crate::sparse::dense_to_csc(&DMatrix::from_element(
            1, 1, 3.0,
        ))),
        crate::atoms::reshape(&constant(vec![3.0]), 1),
        crate::atoms::cumsum(&constant(3.0)),
        constant(1.0) + constant(2.0),
    ] {
        let objective = sum_squares(&x) / divisor;
        let result = canonicalize(&objective, true, &mut CanonState::default());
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
    let row = constant(nalgebra::DMatrix::from_vec(1, 3, vec![2.0, -3.0, 0.0]));
    let column = constant(nalgebra::DMatrix::from_vec(2, 1, vec![4.0, -1.0]));
    let expected = DMatrix::from_vec(2, 3, vec![8.0, -2.0, -12.0, 3.0, 0.0, 0.0]);
    for (a, b) in [(&row, &column), (&column, &row)] {
        let expr = Expr::atom(crate::atoms::Mul([a.clone(), b.clone()]));
        let result = canonicalize(&expr, false, &mut CanonState::default());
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
    let expr = Expr::atom(crate::atoms::Mul([
        constant(nalgebra::DMatrix::from_vec(2, 3, vec![1.0; 6])),
        variable((3, 2)),
    ]));
    let _ = canonicalize(&expr, false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "cannot canonicalize product of two non-constant expressions")]
fn test_canonicalize_variable_product_panics() {
    let x = variable(2);
    let y = variable(2);
    let _ = canonicalize(&(&x * &y), false, &mut CanonState::default());
}

#[test]
#[should_panic(expected = "cannot matrix-multiply shapes (2, 3) and (2,)")]
fn test_canonicalize_invalid_matmul_shape_panics() {
    let a = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
    ));
    let x = variable(2);
    let _ = canonicalize(
        &Expr::atom(crate::atoms::MatMul([a, x])),
        false,
        &mut CanonState::default(),
    );
}

#[test]
#[should_panic(expected = "cannot canonicalize matrix product of two non-constant expressions")]
fn test_canonicalize_variable_matmul_panics() {
    let x = variable((2, 2));
    let y = variable((2, 2));
    let _ = canonicalize(&matmul(&x, &y), false, &mut CanonState::default());
}
