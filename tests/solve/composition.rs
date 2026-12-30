/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Convex compositions with an exponential argument.

use approx::assert_abs_diff_eq;
use cvxrust::Cone;
use cvxrust::prelude::*;

use super::assert_infeasible;

// For each f, the minimum over x >= 0 occurs at 0. The lower bound dual is
// f'(0), and the dual of the epigraph constraint is 1.
fn check_minimum(x: &Expr, f: &Expr, value: f64, slope: f64) -> Result<()> {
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
            assert_abs_diff_eq!(dual, expected, epsilon = 5e-4);
        }
    }

    let reversed = Problem::minimize(t.clone()).subject_to([f.ge(t)]);
    assert!(!reversed.is_dcp());
    assert!(matches!(reversed.compile(), Err(CvxError::NotDcp(_))));
    Ok(())
}

#[test]
fn nested_exponential_has_minimum_e() -> Result<()> {
    use std::f64::consts::E;

    let x = variable(());
    check_minimum(&x, &exp(&exp(&x)), E, E)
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
fn quadratic_ratio_enforces_a_positive_concave_denominator() -> Result<()> {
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
fn a_zero_numerator_does_not_remove_the_positive_denominator_domain() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let ratio = quad_over_lin(&abs(&x), &y);
    for bound in [
        y.eq(0.0),
        constant(0.0).eq(&y),
        y.le(0.0),
        (2.0 * &y).le(-1.0),
    ] {
        assert_infeasible(Problem::minimize(ratio.clone()).subject_to([x.eq(0.0), bound.clone()]));
        for constraints in [[bound.clone(), ratio.le(1.0)], [ratio.le(1.0), bound]] {
            assert_infeasible(Problem::minimize(constant(0.0)).subject_to(constraints));
        }
    }

    // A lower bound of zero allows positive values. An arbitrarily small
    // positive upper bound must also remain admissible.
    for bound in [y.ge(0.0), y.eq(1e-8), (-&y).ge(-1e-8)] {
        let problem = Problem::minimize(ratio.clone()).subject_to([x.eq(0.0), bound]);
        assert_eq!(problem.solve()?.status, SolveStatus::Optimal);
    }
    Ok(())
}
