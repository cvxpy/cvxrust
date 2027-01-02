/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Atom domains, variable signs and explicit constraint duals.

use super::{TOL, assert_infeasible};
use cvxrust::Cone;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;
use std::f64::consts::LN_2;

#[test]
fn numerical_values_and_constant_domains_are_distinct() -> Result<()> {
    let tiny = f64::MIN_POSITIVE;
    for (expr, expected) in [
        (entropy(&constant(-1.0)), f64::NEG_INFINITY),
        (entropy(&constant(-tiny)), f64::NEG_INFINITY),
        (log(&constant(0.0)), f64::NEG_INFINITY),
        (log1p(&constant(-1.0)), f64::NEG_INFINITY),
        (log1p(&constant(-2.0)), f64::NAN),
        (inv_pos(&constant(0.0)), f64::INFINITY),
        (inv_pos(&constant(-2.0)), -0.5),
        (rel_entr(&constant(-1.0), &constant(1.0)), f64::INFINITY),
        (kl_div(&constant(-1.0), &constant(1.0)), f64::INFINITY),
        (rel_entr(&constant(0.0), &constant(-1.0)), f64::INFINITY),
        (kl_div(&constant(0.0), &constant(-1.0)), f64::INFINITY),
        (rel_entr(&constant(1.0), &constant(0.0)), f64::INFINITY),
        (kl_div(&constant(1.0), &constant(0.0)), f64::INFINITY),
        (power(&constant(-2.0), 3.0), -8.0),
        (power(&constant(0.0), -1.0), f64::INFINITY),
        (
            quad_over_lin(&constant(tiny), &constant(0.0)),
            f64::INFINITY,
        ),
    ] {
        let problem = Problem::minimize(expr.clone());
        assert!(problem.is_dcp());
        let solution = problem.solve()?;
        assert_eq!(solution.status, SolveStatus::Infeasible);
        let value = expr.value(&solution)?.as_scalar()?;
        if expected.is_nan() {
            assert!(value.is_nan());
        } else {
            approx::assert_relative_eq!(value, expected, epsilon = 1e-12);
        }
        assert_infeasible(Problem::minimize(0.0 * expr));
    }
    Ok(())
}

#[test]
fn positive_inputs_near_zero_remain_in_domain() -> Result<()> {
    let tiny = f64::MIN_POSITIVE;
    let x = constant(tiny);
    for (expr, expected) in [
        (entropy(&x), -tiny * tiny.ln()),
        (log(&x), tiny.ln()),
        (power(&x, -1.0), tiny.recip()),
        (quad_over_lin(&x, &x), tiny),
    ] {
        let compiled = Problem::minimize(expr).compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        for value in [compiled.objective_offset(), solution.value.unwrap()] {
            approx::assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = 1e-12);
        }
    }
    Ok(())
}

#[test]
fn sparse_domain_checks_include_implicit_zeros() -> Result<()> {
    let x = constant(CscMatrix::identity(2));
    let solution = Problem::maximize(sum(&entropy(&x))).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!(solution.value.unwrap().abs() < TOL);
    let compiled = Problem::minimize(sum(&log1p(&x))).compile()?;
    approx::assert_abs_diff_eq!(compiled.objective_offset(), 2.0 * LN_2, epsilon = TOL);
    for (expr, at_zero, at_one) in [
        (log(&x), f64::NEG_INFINITY, 0.0),
        (inv_pos(&x), f64::INFINITY, 1.0),
    ] {
        let values = expr.value(&solution)?;
        assert_eq!(values[(0, 1)], at_zero);
        assert!((values[(1, 1)] - at_one).abs() < TOL);
        assert_infeasible(Problem::minimize(index(&flatten(&expr), 0)));
    }
    Ok(())
}

#[test]
fn rel_entr_and_kl_div_check_aligned_sparse_entries() -> Result<()> {
    let x = constant(CscMatrix::identity(2));
    let two = constant(2.0);
    for (expr, diagonal, off_diagonal) in [
        (rel_entr(&x, &x), 0.0, 0.0),
        (kl_div(&x, &x), 0.0, 0.0),
        (rel_entr(&x, &two), -LN_2, 0.0),
        (kl_div(&x, &two), 1.0 - LN_2, 2.0),
    ] {
        let compiled = Problem::minimize(sum(&expr)).compile()?;
        let expected = 2.0 * (diagonal + off_diagonal);
        approx::assert_abs_diff_eq!(compiled.objective_offset(), expected, epsilon = 1e-12);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        let values = expr.value(&solution)?;
        approx::assert_abs_diff_eq!(values[(0, 0)], diagonal, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(values[(0, 1)], off_diagonal, epsilon = 1e-12);
    }
    for f in [rel_entr, kl_div] {
        // The selected diagonal entry is valid, but the other denominators are zero.
        let invalid = index(&flatten(&f(&two, &x)), 0);
        assert_infeasible(Problem::minimize(invalid));
        assert_infeasible(Problem::minimize(0.0 * f(&two, &log(&constant(-1.0)))));
    }
    Ok(())
}

#[test]
fn unselected_entries_must_belong_to_the_atom_domain() {
    let x = variable(());
    let input = vstack(vec![x.clone(), constant(-2.0)]);
    for expr in [
        -log(&input),
        -log1p(&input),
        -entropy(&input),
        -sqrt(&input),
        inv_pos(&input),
        rel_entr(&input, &constant(1.0)),
        kl_div(&input, &constant(1.0)),
        power(&input, 3.0),
    ] {
        assert_infeasible(Problem::minimize(index(&expr, 0)).subject_to([x.eq(1.0)]));
    }
}

#[test]
fn strict_domains_survive_zero_weights_and_powers() -> Result<()> {
    let x = VariableBuilder::new(()).nonpos().build();
    for (expr, cone, boundary) in [
        (log(&x), Cone::Exponential, 0.0),
        (log1p(&x), Cone::Exponential, -1.0),
        (inv_pos(&x), Cone::Power(0.5), 0.0),
    ] {
        for unused in [0.0 * &expr, power(&expr, 0.0)] {
            let problem = Problem::minimize(unused);
            assert!(problem.compile()?.cones().contains(&cone));
            let at_boundary = problem.clone().subject_to([x.eq(boundary)]);
            assert!(at_boundary.compile()?.cones().contains(&cone));
            assert_infeasible(problem.subject_to([x.eq(-2.0)]));
        }
    }

    let v = variable(2);
    let capped = |cap| minimum([v.clone(), constant(cap)]);
    assert_infeasible(Problem::maximize(index(&log(&capped(-1.0)), 0)).subject_to([v.eq(2.0)]));
    let problem = Problem::maximize(index(&log(&capped(1.0)), 0)).subject_to([v.eq(2.0)]);
    solve_sign_attribute(&problem, 0.0);
    Ok(())
}

#[test]
fn square_root_enforces_nonnegative_inputs() -> Result<()> {
    let x = variable(());
    let negative = -exp(&x);
    for expr in [
        -sqrt(&negative),
        0.0 * sqrt(&negative),
        0.0 * log1p(&sqrt(&negative)),
        0.0 * inv_pos(&sqrt(&negative)),
        power(&sqrt(&negative), 0.0),
        -index(&sqrt(&vstack(vec![x.clone(), negative])), 0),
    ] {
        assert_infeasible(Problem::minimize(expr).subject_to([x.eq(0.0)]));
    }
    let solution = Problem::maximize(sqrt(&(-abs(&x)))).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!(x.value(&solution)?.as_scalar()?.abs() < TOL);

    let y = variable(());
    let solution = Problem::maximize(sqrt(&(&y - exp(&x))))
        .subject_to([x.eq(0.0), y.eq(2.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    approx::assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = TOL);
    Ok(())
}

#[test]
fn affine_transformations_preserve_a_nonzero_norm() {
    let x = variable(2);
    let e = exp(&x);
    for weighted in [
        &e - constant(0.0),
        &e + (constant(1.0) - constant(1.0)),
        vstack(vec![e.clone(), entropy(&constant(0.0))]),
        (constant(1.0) + constant(1.0)) * &e,
        constant(vec![1.0, 1.0]) * &e,
        constant(vec![1.0, 0.0]) * &e,
        2.0 * (3.0 * &e),
        matmul(&constant(vec![1.0, 1.0]), &e),
        matmul(&diag(&constant(vec![1.0, 1.0])), &e),
    ] {
        let n = norm2(&weighted);
        let ratio = quad_over_lin(&n, &constant(0.0));
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(constant(0.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn nonnegative_weights_preserve_a_positive_numerator() {
    let x = variable(());
    let y = VariableBuilder::new(2).nonneg().build();
    for term in [sum(&y), dot(&ones(2), &y), 2.0 * (3.0 * sum(&y))] {
        let q = quad_over_lin(&(exp(&x) + term), &constant(0.0));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([q.le(1.0)]));
    }
}

#[test]
fn coefficient_underflow_allows_a_zero_positive_part() {
    let x = variable(());
    let y = variable(());
    let tiny = f64::from_bits(1);
    let problem = |input: &Expr| Problem::maximize(sqrt(&(-norm2(&pos(input)))));
    // Both terms equal tiny at the fixed point, but 0.5 * tiny rounds to zero.
    let difference = tiny * exp(&x) - 0.5 * (tiny * &y);
    for input in [&difference * (constant(1.0) + constant(1.0)), difference] {
        solve_sign_attribute(&problem(&input).subject_to([x.eq(0.0), y.eq(2.0)]), 0.0);
    }

    // One coefficient of the same variable survives the multiplication.
    let v = VariableBuilder::new(2).nonneg().build();
    let weights = constant(vec![1.0, -0.5]);
    for difference in [
        tiny * exp(&x) + tiny * index(&v, 0) - 0.5 * (tiny * index(&v, 1)),
        tiny * exp(&x) + dot(&weights, &(tiny * &v)),
        tiny * exp(&x) + sum(&(&weights * (tiny * &v))),
    ] {
        let constraints = [x.eq(0.0), index(&v, 0).eq(1.0), index(&v, 1).eq(4.0)];
        solve_sign_attribute(&problem(&difference).subject_to(constraints), 0.0);
    }
}

#[test]
fn rounded_offsets_allow_a_zero_ratio_denominator() -> Result<()> {
    let x = variable(());
    // Both functions vanish at one. Folding 49 * 49^(-1) rounds it down.
    let one = 49.0 * power(&constant(49.0), -1.0);
    for offset in [log(&one), -entropy(&one)] {
        let residual = offset + &x - &x;
        let denominator = minimum([x.clone(), constant(0.0)]) + residual;
        let solution = Problem::minimize(quad_over_lin(&constant(0.0), &denominator))
            .subject_to([x.eq(2.0)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(denominator.value(&solution)?.as_scalar()?.abs() < TOL);
    }
    Ok(())
}

#[test]
fn indexing_can_discard_overflow_but_preserves_invalid_powers() -> Result<()> {
    let selected = |last| index(&power(&constant(vec![2.0, f64::MAX, last]), 3.0), 0);
    let solution = Problem::minimize(selected(0.0)).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!((solution.value.unwrap() - 8.0).abs() < TOL);
    assert_infeasible(Problem::minimize(selected(-1.0)));
    Ok(())
}

#[test]
fn domain_checks_preserve_nonfinite_data_errors() {
    let x = variable(());
    for invalid in [constant(f64::INFINITY), f64::MAX * (2.0 * &x)] {
        let input = vstack(vec![x.clone(), constant(0.0), invalid]);
        for expr in [-log(&input), power(&input, -1.0)] {
            assert!(matches!(
                Problem::minimize(index(&expr, 0)).compile(),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
}

fn solve_sign_attribute(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem
        .solve()
        .expect("sign-constrained problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    let reported = solution.value.unwrap();
    let evaluated = problem
        .objective()
        .expr()
        .value(&solution)
        .unwrap()
        .as_scalar()
        .unwrap();
    assert!(
        (reported - expected).abs() < TOL,
        "{reported} != {expected}"
    );
    assert!((reported - evaluated).abs() < TOL);
    solution
}

#[test]
fn sign_attribute_scalar_objectives() -> Result<()> {
    for (x, target) in [
        (VariableBuilder::new(()).nonneg().build(), -1.0),
        (VariableBuilder::new(()).nonpos().build(), 1.0),
    ] {
        let problem = Problem::minimize(sum_squares(&(&x - constant(target))));
        let solution = solve_sign_attribute(&problem, 1.0);
        assert!(x.value(&solution)?.as_scalar()?.abs() < TOL);
    }

    let x = VariableBuilder::new(()).nonneg().build();
    let y = VariableBuilder::new(()).nonpos().build();
    for (variable, problem) in [
        (x.clone(), Problem::minimize(x)),
        (y.clone(), Problem::maximize(y)),
    ] {
        let solution = solve_sign_attribute(&problem, 0.0);
        assert!(variable.value(&solution)?.as_scalar()?.abs() < TOL);
    }
    Ok(())
}

#[test]
fn sign_attribute_vector_and_matrix_projection() {
    // Matrix data are column-major: rows [1, -2, 3] and [-4, 5, -6].
    for (shape, data) in [
        (Shape::vector(3), vec![-2.0_f64, 1.0, -3.0]),
        (Shape::matrix(2, 3), vec![1.0, -4.0, -2.0, 5.0, 3.0, -6.0]),
    ] {
        for nonnegative in [true, false] {
            let x = VariableBuilder::new(shape.clone());
            let x = if nonnegative { x.nonneg() } else { x.nonpos() }.build();
            let target = constant(DMatrix::from_vec(shape.rows(), shape.cols(), data.clone()));
            let expected: Vec<_> = data
                .iter()
                .map(|&value| {
                    if nonnegative {
                        value.max(0.0)
                    } else {
                        value.min(0.0)
                    }
                })
                .collect();
            let objective_value = data
                .iter()
                .zip(&expected)
                .map(|(target, projected)| (target - projected).powi(2))
                .sum();
            let problem = Problem::minimize(sum_squares(&(&x - target)));
            let solution = solve_sign_attribute(&problem, objective_value);
            let values = x.value(&solution).unwrap();
            for (i, expected) in expected.iter().enumerate() {
                assert!((values[(i % shape.rows(), i / shape.rows())] - expected).abs() < TOL);
            }
        }
    }
}

#[test]
fn sign_attribute_constraint_only_conflicts() {
    for (x, forbidden) in [
        (VariableBuilder::new(()).nonneg().build(), -1.0),
        (VariableBuilder::new(()).nonpos().build(), 1.0),
    ] {
        let inequality = if forbidden < 0.0 {
            x.le(forbidden)
        } else {
            x.ge(forbidden)
        };
        for constraint in [x.eq(forbidden), inequality] {
            assert_infeasible(Problem::minimize(constant(0.0)).subject_to([constraint]));
        }
    }
}

#[test]
fn sign_attribute_soc_arguments() {
    let t = VariableBuilder::new(()).nonpos().build();
    let x = VariableBuilder::new(2).nonneg().build();
    for constraint in [
        Constraint::soc(t, constant(vec![1.0, 0.0])),
        Constraint::soc(constant(1.0), x + constant(vec![2.0, 0.0])),
    ] {
        assert_infeasible(Problem::minimize(constant(0.0)).subject_to([constraint]));
    }
}

#[test]
fn sign_attribute_setters_replace_previous_attribute() -> Result<()> {
    for (x, target) in [
        (VariableBuilder::new(()).nonneg().nonpos().build(), -1.0),
        (VariableBuilder::new(()).nonpos().nonneg().build(), 1.0),
    ] {
        let problem = Problem::minimize(sum_squares(&(&x - constant(target))));
        let solution = solve_sign_attribute(&problem, 0.0);
        assert!((x.value(&solution)?.as_scalar()? - target).abs() < TOL);
    }
    Ok(())
}

#[test]
fn sign_attribute_dual_ignores_implicit_scalar_bound() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(x.clone()).subject_to([x.ge(1.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // The explicit x >= 1 bound is active; the implicit x >= 0 bound is slack.
    assert!((constraints[0].dual_value(&solution)?.as_scalar()? - 1.0).abs() < TOL);
    assert!(compiled.constraint_rows(1).is_none());
    let raw_duals = compiled.raw_duals(&solution)?;
    assert_eq!(raw_duals.len(), 2);
    assert!(raw_duals[0].abs() < TOL);
    assert!((raw_duals[1] - 1.0).abs() < TOL);
    Ok(())
}

#[test]
fn sign_attribute_duals_follow_mixed_constraint_order() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let y = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(constant(2.0) * &x + constant(3.0) * &y)
        .subject_to([x.ge(1.0), y.eq(2.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // Stationarity gives multipliers 2 for x >= 1 and -3 for y - 2 == 0.
    assert!((constraints[0].dual_value(&solution)?.as_scalar()? - 2.0).abs() < TOL);
    assert!((constraints[1].dual_value(&solution)?.as_scalar()? + 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(2).is_none());
    // Raw solver rows still place equalities before inequalities.
    assert!((compiled.raw_duals(&solution)?[0] + 3.0).abs() < TOL);
    Ok(())
}

#[test]
fn sign_attribute_duals_preserve_all_vector_components() -> Result<()> {
    let x = VariableBuilder::new(2).nonneg().build();
    let y = VariableBuilder::new(()).nonpos().build();
    let objective = sum(&(constant(vec![1.0, 2.0]) * &x)) + constant(3.0) * &y;
    let problem =
        Problem::minimize(objective).subject_to([x.ge(constant(vec![1.0, 2.0])), y.ge(-1.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // The vector constraint has dual [1, 2], and the scalar constraint has dual 3.
    let dual = constraints[0].dual_value(&solution)?;
    assert_eq!(dual.size(), 2);
    assert!((dual[(0, 0)] - 1.0).abs() < TOL);
    assert!((dual[(1, 0)] - 2.0).abs() < TOL);
    assert!((constraints[1].dual_value(&solution)?.as_scalar()? - 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(2).is_none());
    Ok(())
}

#[test]
fn sign_attribute_duals_map_soc_and_constraint_only_domains() -> Result<()> {
    let t = VariableBuilder::new(()).nonneg().build();
    let x = VariableBuilder::new(2).nonneg().build();
    let y = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(constant(2.0) * &t + constant(3.0) * &y).subject_to([
        Constraint::soc(t.clone(), x.clone()),
        x.eq(constant(vec![3.0, 4.0])),
        y.ge(1.0),
    ]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // At t = ||[3, 4]|| = 5, the SOC dual is [2, -1.2, -1.6].
    // The equality dual is [-1.2, -1.6], and y >= 1 has multiplier 3.
    let soc = constraints[0].dual_value(&solution)?;
    let equality = constraints[1].dual_value(&solution)?;
    assert_eq!(soc.size(), 3);
    assert!((soc[(0, 0)] - 2.0).abs() < TOL);
    assert!((soc[(1, 0)] + 1.2).abs() < TOL);
    assert!((soc[(2, 0)] + 1.6).abs() < TOL);
    assert_eq!(equality.size(), 2);
    assert!((equality[(0, 0)] + 1.2).abs() < TOL);
    assert!((equality[(1, 0)] + 1.6).abs() < TOL);
    assert!((constraints[2].dual_value(&solution)?.as_scalar()? - 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(3).is_none());
    Ok(())
}

#[test]
fn sign_attribute_dual_absent_without_explicit_constraints() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(x);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);

    assert!(compiled.constraint_rows(0).is_none());
    assert!((compiled.raw_duals(&solution)?[0] - 1.0).abs() < TOL);
    Ok(())
}
