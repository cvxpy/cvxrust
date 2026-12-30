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
