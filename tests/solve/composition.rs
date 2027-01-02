/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Convex compositions, their domains and bound multipliers.

use approx::{assert_abs_diff_eq, assert_relative_eq};
use cvxrust::Cone;
use cvxrust::prelude::*;
use std::f64::consts::LN_2;

use super::{TOL, assert_infeasible};

fn assert_convex_scalar(f: &Expr, sign: Sign) {
    assert_eq!(f.shape(), Shape::scalar());
    assert_eq!(f.sign(), sign);
    assert_eq!(f.curvature(), Curvature::Convex);
}

// For each f, the minimum over x >= 0 occurs at 0. The lower bound dual is
// f'(0), and the dual of the epigraph constraint is 1.
fn check_minimum(x: &Expr, f: &Expr, value: f64, slope: f64) -> Result<()> {
    assert_convex_scalar(f, Sign::Nonnegative);
    let t = variable(());
    let lower = x.ge(0.0);
    let direct = Problem::minimize(f.clone()).subject_to([lower.clone()]);
    let epigraph = Problem::minimize(t.clone()).subject_to([lower, f.le(&t)]);
    for problem in [direct, epigraph] {
        assert!(problem.is_dcp());
        let compiled = problem.compile()?;
        assert!(compiled.cones().contains(&Cone::Exponential));
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(solution.value.unwrap(), value, epsilon = 1e-6);
        assert_abs_diff_eq!(f.value(&solution)?.as_scalar()?, value, epsilon = 1e-6);

        let raw = compiled.raw_duals(&solution)?;
        for (i, constraint) in problem.constraints().iter().enumerate() {
            let dual = constraint.dual_value(&solution)?.as_scalar()?;
            let rows = &raw[compiled.constraint_rows(i).unwrap()];
            assert_eq!(rows.len(), 1);
            assert_abs_diff_eq!(dual, rows[0]);
            let expected = if i == 0 { slope } else { 1.0 };
            assert_relative_eq!(dual, expected, epsilon = TOL, max_relative = TOL);
        }
    }

    let reversed = Problem::minimize(t.clone()).subject_to([f.ge(t)]);
    assert!(!reversed.is_dcp());
    assert!(matches!(reversed.compile(), Err(CvxError::NotDcp(_))));
    Ok(())
}

#[test]
fn shifted_objectives_have_bound_duals_equal_to_their_slopes() -> Result<()> {
    let x = variable(());
    let shifted = &x + constant(1.0);
    let lower = x.ge(0.0);
    // Each function is increasing on its feasible interval, starting at x = 0.
    for (f, sign, minimum, slope) in [
        (maximum([shifted.clone(), -&x]), Sign::Unknown, 1.0, 1.0),
        (power(&shifted, 2.0), Sign::Nonnegative, 1.0, 2.0),
        (
            quad_over_lin(&shifted, &constant(2.0)),
            Sign::Nonnegative,
            0.5,
            1.0,
        ),
        (-log(&(constant(1.0) - &x)), Sign::Unknown, 0.0, 1.0),
    ] {
        assert_convex_scalar(&f, sign);
        let problem = Problem::minimize(f.clone()).subject_to([lower.clone()]);
        assert!(problem.is_dcp());
        let solution = problem.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), minimum, epsilon = 1e-6);
        assert_abs_diff_eq!(f.value(&solution)?.as_scalar()?, minimum, epsilon = 1e-6);
        assert_relative_eq!(
            lower.dual_value(&solution)?.as_scalar()?,
            slope,
            epsilon = TOL,
            max_relative = TOL
        );
    }
    Ok(())
}

#[test]
fn a_convex_objective_can_have_an_infeasible_log_domain() {
    let x = variable(());
    let f = -log(&(constant(-1.0) - &x));
    assert_convex_scalar(&f, Sign::Unknown);
    assert_infeasible(Problem::minimize(f).subject_to([x.ge(0.0)]));
}

#[test]
fn dominated_operands_preserve_broadcasting_domains_and_duals() -> Result<()> {
    let x = variable(());
    let y = variable(2);
    let e = exp(&x);
    let root = power(&y, 0.5);
    for expr in [
        maximum([constant(0.0), e.clone(), -&root]),
        -minimum([root.clone(), -&e, constant(0.0)]),
    ] {
        // The scalar exponential wins both entries, but y still has to be nonnegative.
        let f = sum(&expr);
        check_minimum(&x, &f, 2.0, 2.0)?;
        assert_infeasible(Problem::minimize(f).subject_to([y.le(-1.0)]));
    }
    Ok(())
}

#[test]
fn extrema_keep_competing_bounds_of_the_same_sign() -> Result<()> {
    let x = variable(());
    let a = exp(&x);
    let b = exp(&(-&x));
    for f in [maximum([a.clone(), b.clone()]), -minimum([-&a, -&b])] {
        // The two exponentials cross at x = 0.
        let solution = Problem::minimize(f).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn nested_exponential_has_minimum_e() -> Result<()> {
    use std::f64::consts::E;

    let x = variable(());
    check_minimum(&x, &exp(&exp(&x)), E, E)
}

#[test]
fn shared_exponential_preserves_objective_and_bound_dual() -> Result<()> {
    let x = variable(());
    let doubled = (0..3).fold(exp(&x), |f, _| &f + &f);
    check_minimum(&x, &doubled, 8.0, 8.0)
}

#[test]
fn shared_exponential_preserves_constraint_duals_across_compilations() -> Result<()> {
    let x = variable(());
    let e = exp(&x);
    let loose = e.le(2.0);
    let tight = e.le(1.0);
    // At x = 0, the active bound offsets the objective slope of -1.
    let problem = Problem::minimize(&e - 2.0 * &x).subject_to([loose.clone(), tight.clone()]);
    let first = problem.compile()?;
    let second = problem.compile()?;
    for compiled in [&first, &second] {
        let exponentials = compiled.cones().iter().filter(|c| **c == Cone::Exponential);
        assert_eq!(exponentials.count(), 1);
        assert_eq!(compiled.b().len(), 6);
        assert_eq!(compiled.q().len(), 2);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = TOL);
        let loose_dual = loose.dual_value(&solution)?.as_scalar()?;
        let tight_dual = tight.dual_value(&solution)?.as_scalar()?;
        assert_abs_diff_eq!(loose_dual, 0.0, epsilon = TOL);
        assert_abs_diff_eq!(tight_dual, 1.0, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn log1p_and_inv_pos_bounds_match_direct_evaluation() -> Result<()> {
    let x = variable(());
    let t = variable(());
    let rate = log1p(&x);
    let reciprocal = inv_pos(&x);
    let maximize = Problem::maximize(t.clone()).subject_to([t.le(&rate), x.le(-0.5)]);
    let minimize = Problem::minimize(t.clone()).subject_to([t.ge(&reciprocal), x.le(2.0)]);
    for (problem, f, point, expected) in [
        (maximize, rate, -0.5, -LN_2),
        (minimize, reciprocal, 2.0, 0.5),
    ] {
        let solution = problem.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, point, epsilon = 1e-6);
        let bound = t.value(&solution)?.as_scalar()?;
        assert_abs_diff_eq!(bound, expected, epsilon = 1e-6);
        assert_abs_diff_eq!(solution.value.unwrap(), bound, epsilon = 1e-6);
        assert_abs_diff_eq!(bound, f.value(&solution)?.as_scalar()?, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn rel_entr_accepts_a_concave_second_argument() -> Result<()> {
    let x = variable(());
    let y = variable(());
    // For fixed y, the minimum is -sqrt(y) / e at x = sqrt(y) / e.
    let solution = Problem::minimize(rel_entr(&x, &sqrt(&y)))
        .subject_to([y.le(1.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_star = 1.0 / std::f64::consts::E;
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, x_star, epsilon = TOL);
    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-6);
    assert_abs_diff_eq!(solution.value.unwrap(), -x_star, epsilon = 1e-6);
    Ok(())
}

#[test]
fn shared_rel_entr_and_kl_div_bounds_match_direct_evaluation() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let t = variable(());
    for (f, expected) in [(rel_entr(&x, &y), -LN_2), (kl_div(&x, &y), 1.0 - LN_2)] {
        let compiled = Problem::minimize(&t + &f)
            .subject_to([x.eq(1.0), y.eq(2.0), f.le(&t)])
            .compile()?;
        let exponentials = compiled.cones().iter().filter(|c| **c == Cone::Exponential);
        assert_eq!(exponentials.count(), 1);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        let bound = t.value(&solution)?.as_scalar()?;
        assert_abs_diff_eq!(bound, expected, epsilon = 1e-6);
        assert_abs_diff_eq!(bound, f.value(&solution)?.as_scalar()?, epsilon = 1e-6);
        assert_abs_diff_eq!(solution.value.unwrap(), 2.0 * expected, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn rel_entr_and_kl_div_bounds_at_zero() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let t = variable(());
    for (f, at_two) in [(rel_entr(&x, &y), 0.0), (kl_div(&x, &y), 2.0)] {
        let epigraph = Problem::minimize(t.clone()).subject_to([f.le(&t)]);
        for (point, expected) in [(0.0, 0.0), (2.0, at_two)] {
            let solution = epigraph
                .clone()
                .subject_to([x.eq(0.0), y.eq(point)])
                .solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, expected, epsilon = 1e-6);
        }
        // A finite upper bound avoids weak infeasibility at y = 0.
        assert_infeasible(epigraph.subject_to([x.eq(1.0), y.eq(0.0), t.le(1.0)]));
    }
    Ok(())
}

#[test]
fn shared_log_and_entropy_bounds_can_be_negative() -> Result<()> {
    let x = variable(());
    let t = variable(());
    for (f, point, value) in [
        (log(&x), 0.5, -LN_2),
        (log1p(&x), -0.5, -LN_2),
        (entropy(&x), 2.0, -2.0 * LN_2),
    ] {
        // At each point f < 0, so the smallest feasible t is -f.
        let compiled = Problem::maximize(&f - &t)
            .subject_to([x.eq(point), pos(&(-&f)).le(&t)])
            .compile()?;
        let exponentials = compiled.cones().iter().filter(|c| **c == Cone::Exponential);
        assert_eq!(exponentials.count(), 1);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, -value, epsilon = TOL);
        assert_abs_diff_eq!(solution.value.unwrap(), 2.0 * value, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn shared_norm_bounds_preserve_whether_zero_is_attainable() -> Result<()> {
    let x = variable(2);
    let at_zero = |f: Expr| {
        let ratio = quad_over_lin(&f, &constant(0.0));
        Problem::minimize(f).subject_to([ratio.le(1.0)])
    };
    for norm in [norm2, norm_inf] {
        let compiled = at_zero(norm(&x)).compile()?;
        // Two entries of x and one norm bound shared with the constraint.
        assert_eq!(compiled.q().len(), 3);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = TOL);
        assert_infeasible(at_zero(norm(&exp(&x))));
    }
    Ok(())
}

#[test]
fn exponential_preserves_inner_domain() {
    let x = variable(());
    assert_infeasible(Problem::minimize(exp(&power(&x, -1.0))).subject_to([x.eq(-1.0)]));
}

#[test]
fn squares_and_ratios_accept_both_exponential_signs() -> Result<()> {
    let x = variable(());
    for input in [exp(&x), -exp(&x)] {
        check_minimum(&x, &sum_squares(&input), 1.0, 2.0)?;
        check_minimum(&x, &quad_over_lin(&input, &constant(1.0)), 1.0, 2.0)?;
    }
    Ok(())
}

#[test]
fn vector_square_epigraphs_use_second_order_cones() -> Result<()> {
    let x = variable(2);
    let t = variable(());
    let input = -exp(&x);
    for (f, expected) in [
        (sum_squares(&input), 2.0),
        (quad_over_lin(&input, &constant(4.0)), 0.5),
    ] {
        let compiled = Problem::minimize(t.clone())
            .subject_to([x.ge(0.0), f.le(&t)])
            .compile()?;
        assert!(compiled.cones().contains(&Cone::SecondOrder(4)));
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, expected, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn quadratic_ratio_with_exponential_input_requires_a_positive_denominator() -> Result<()> {
    let x = variable(());
    let numerator = exp(&x);
    let denominator = constant(2.0) - power(&x, 2.0);
    // exp(2 x) / (2 - x^2) is increasing on 0 <= x < sqrt(2).
    check_minimum(&x, &quad_over_lin(&numerator, &denominator), 0.5, 1.0)?;

    for bound in [0.0, -1.0] {
        let ratio = quad_over_lin(&numerator, &constant(bound));
        assert_infeasible(Problem::minimize(ratio).subject_to([x.ge(0.0)]));
    }
    Ok(())
}

#[test]
fn quadratic_ratio_rejects_an_unattainable_origin() {
    let x = variable(());
    let y = VariableBuilder::new(()).nonpos().build();
    let zero = constant(0.0);
    let e = exp(&x);
    let vector = exp(&variable(2));
    // With x unbounded below, exp(x) approaches zero but never reaches it.
    assert_infeasible(Problem::minimize(e.clone()).subject_to([quad_over_lin(&e, &zero).le(1.0)]));
    for ratio in [
        quad_over_lin(&e, &zero),
        quad_over_lin(&(&e + &zero), &zero),
        quad_over_lin(&(1.0 * &e), &zero),
        quad_over_lin(&reshape(&e, 1), &zero),
        quad_over_lin(&power(&e, 1.0), &zero),
        quad_over_lin(&(-&vector), &y),
        quad_over_lin(&sum(&vector), &zero),
        quad_over_lin(&index(&vector, 0), &zero),
        quad_over_lin(&vstack(vec![zero.clone(), e.clone()]), &zero),
        quad_over_lin(&zero, &(-&e)),
        quad_over_lin(&zero, &(-1.0 * &e)),
    ] {
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(0.0 * &ratio));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratio_preserves_strict_positivity_through_composition() {
    let zero = constant(0.0);
    let e = exp(&variable(()));
    let vector = exp(&variable(2));
    let mixed = vstack(vec![zero.clone(), e.clone()]);
    let matrix = exp(&variable((2, 2)));
    for input in [
        abs(&e),
        abs(&(-&e)),
        pos(&e),
        power(&e, 2.0),
        power(&(-&e), 2.0),
        power(&e, 1.5),
        maximum([e.clone(), zero.clone()]),
        -minimum([-&e, zero.clone()]),
        cumsum(&e),
        index(&maximum([zero.clone(), mixed.clone()]), 1),
        index(&(-minimum([zero.clone(), -&mixed])), 1),
        index(&abs(&mixed), 1),
        index(&pos(&mixed), 1),
        norm1(&vector),
        norm2(&vector),
        norm_inf(&vector),
        norm2(&abs(&mixed)),
        sum_squares(&e),
        sum_squares(&mixed),
        quad_over_lin(&vector, &constant(1.0)),
        norm_fro(&matrix),
        norm(&matrix, 1.0),
        norm(&matrix, f64::INFINITY),
    ] {
        for ratio in [
            quad_over_lin(&input, &zero),
            quad_over_lin(&zero, &(-input)),
        ] {
            assert_infeasible(Problem::minimize(ratio.clone()));
            assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
        }
    }
}

#[test]
fn quadratic_ratio_allows_the_nullspace_of_a_singular_form() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let v = promote(&(&x + constant(1.0)), 2);
    // v^T P v = 2 (v_1 - v_2)^2 = 0, even if a numerical factor leaves a residual.
    let p = constant(nalgebra::DMatrix::from_row_slice(
        2,
        2,
        &[2.0, -2.0, -2.0, 2.0],
    ));
    let q = quad_form(&v, &p);
    let ratio = quad_over_lin(&q, &constant(0.0));
    let solution = Problem::minimize(constant(1.0))
        .subject_to([ratio.le(1.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(q.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-8);
    Ok(())
}

#[test]
fn quadratic_ratio_with_negative_powers_cannot_reach_the_origin() {
    let x = variable(());
    let zero = constant(0.0);
    // Both orientations of the power cone require a strictly positive result.
    for p in [-0.5, -2.0] {
        let value = power(&x, p);
        assert_infeasible(Problem::minimize(quad_over_lin(&value, &zero)));
        let ratio = quad_over_lin(&zero, &(-value));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratio_allows_exponential_expressions_that_can_vanish() -> Result<()> {
    let x = variable(());
    let shifted = pos(&(exp(&x) - constant(1.0)));
    let empty = exp(&variable(0));
    let mixed = vstack(vec![constant(0.0), exp(&x)]);
    let off_diagonal = index(&flatten(&diag(&exp(&variable(2)))), 1);
    for numerator in [
        index(&abs(&mixed), 0),
        index(&pos(&mixed), 0),
        index(&power(&mixed, 2.0), 0),
        index(&maximum([mixed.clone(), constant(0.0)]), 0),
        index(&(-minimum([-&mixed, constant(0.0)])), 0),
        index(&cumsum(&mixed), 0),
        norm1(&empty),
        norm2(&empty),
        norm_inf(&empty),
        norm2(&(0.0 * exp(&x))),
        sum_squares(&(0.0 * exp(&x))),
        quad_over_lin(&(0.0 * exp(&x)), &constant(1.0)),
        sum(&empty),
        empty,
        off_diagonal,
        0.0 * exp(&x),
        shifted,
    ] {
        let ratio = quad_over_lin(&numerator, &constant(0.0));
        let solution = Problem::minimize(ratio).subject_to([x.le(-1.0)]).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
    }
    Ok(())
}

#[test]
fn quadratic_ratio_accepts_equivalent_forms_of_the_origin() -> Result<()> {
    let y = variable(());
    let z = variable(());
    for (denominator, bounds) in [
        (y.clone(), vec![y.eq(0.0)]),
        (y.clone(), vec![y.le(0.0)]),
        (&y + constant(0.0), vec![y.eq(0.0)]),
        (2.0 * &y, vec![constant(0.0).eq(&y)]),
        (y.clone(), vec![y.eq(&z), z.eq(0.0)]),
        (y.clone(), vec![(&y + &z).le(0.0), (&y - &z).le(0.0)]),
    ] {
        let ratio = quad_over_lin(&constant(0.0), &denominator);
        let solution = Problem::minimize(ratio).subject_to(bounds).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        let y_value = denominator.value(&solution)?.as_scalar()?;
        assert_abs_diff_eq!(y_value, 0.0, epsilon = 1e-7);
        // The objective is evaluated at the returned iterate, which may
        // approach zero from either side.
        if y_value < 0.0 {
            assert_eq!(solution.value, Some(f64::INFINITY));
        } else {
            assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
        }
    }
    Ok(())
}

#[test]
fn quadratic_ratio_enforces_the_closed_domain_in_constraints() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let t = variable(());
    let ratio = quad_over_lin(&abs(&x), &y);
    for bounds in [[ratio.le(&t), y.le(0.0)], [y.le(0.0), ratio.le(&t)]] {
        let solution = Problem::minimize(t.clone()).subject_to(bounds).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-7);
        assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-7);
    }
    assert_infeasible(Problem::minimize(constant(0.0)).subject_to([
        ratio.le(1.0),
        y.eq(0.0),
        x.eq(1.0),
    ]));
    for bound in [y.ge(0.0), y.eq(1e-8), (-&y).ge(-1e-8)] {
        let solution = Problem::minimize(ratio.clone())
            .subject_to([x.eq(0.0), bound])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
    }
    assert_infeasible(Problem::minimize(ratio).subject_to([x.eq(0.0), (2.0 * &y).le(-1.0)]));
    Ok(())
}
