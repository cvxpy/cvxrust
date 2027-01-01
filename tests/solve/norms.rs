/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sign-dependent composition of absolute value and norms.

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use approx::{assert_abs_diff_eq, assert_relative_eq};
use cvxrust::prelude::*;

use super::{TOL, assert_infeasible};

const VALUE_TOL: f64 = 1e-6;

fn check_compositions(
    x: &Expr,
    outer: fn(&Expr) -> Expr,
    at_ones: f64,
    exp_dual: Option<f64>,
) -> Result<()> {
    let lower = x.ge(0.0);
    let compose = |input: &Expr| {
        let expr = outer(input);
        assert_eq!(expr.shape(), Shape::scalar());
        assert_eq!(expr.sign(), Sign::Nonnegative);
        expr
    };

    // At x = 0 the affine case attains zero and both exponentials have magnitude one.
    for (input, expected, multiplier) in [
        (x.clone(), 0.0, None),
        (exp(x), at_ones, exp_dual),
        (-exp(x), at_ones, exp_dual),
    ] {
        let expr = compose(&input);
        assert_eq!(expr.curvature(), Curvature::Convex, "{expr:?} on {input:?}");
        let problem = Problem::minimize(expr.clone()).subject_to([lower.clone()]);
        assert!(problem.is_dcp());
        let solution = problem.compile()?.solve()?;
        assert_eq!(
            solution.status,
            SolveStatus::Optimal,
            "{expr:?} on {input:?}"
        );
        assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = VALUE_TOL);
        assert_abs_diff_eq!(
            expr.value(&solution)?.as_scalar()?,
            expected,
            epsilon = VALUE_TOL
        );
        if let Some(expected_dual) = multiplier {
            let dual = lower.dual_value(&solution)?;
            let shape = x.shape();
            assert_eq!(dual.size(), shape.size());
            for col in 0..shape.cols() {
                for row in 0..shape.rows() {
                    assert_abs_diff_eq!(dual[(row, col)], expected_dual, epsilon = TOL);
                }
            }
        }
    }

    for input in [exp(x) - constant(1.0), sqrt(x), -sqrt(x)] {
        let expr = compose(&input);
        assert_eq!(
            expr.curvature(),
            Curvature::Unknown,
            "{expr:?} on {input:?}"
        );
        for problem in [
            Problem::minimize(expr.clone()),
            Problem::minimize(expr).subject_to([lower.clone()]),
        ] {
            assert!(!problem.is_dcp());
            assert!(matches!(problem.compile(), Err(CvxError::NotDcp(_))));
        }
    }
    Ok(())
}

#[test]
fn absolute_value_and_norms_use_the_argument_sign() -> Result<()> {
    // At a smooth minimum the lower bound dual is the gradient at zero.
    // Ties in a maximum can give several valid multipliers.
    check_compositions(&variable(()), abs, 1.0, Some(1.0))?;

    let x = variable(2);
    check_compositions(&x, norm1, 2.0, Some(1.0))?;
    check_compositions(&x, norm2, SQRT_2, Some(FRAC_1_SQRT_2))?;
    check_compositions(&x, norm_inf, 1.0, None)?;

    let matrix = variable((2, 3));
    let fro = 6.0_f64.sqrt();
    check_compositions(&matrix, norm_fro, fro, Some(1.0 / fro))?;
    check_compositions(&matrix, |m| norm(m, 1.0), 2.0, None)?;
    check_compositions(&matrix, |m| norm(m, f64::INFINITY), 3.0, None)
}

#[test]
fn known_signs_avoid_redundant_absolute_value_and_part_bounds() -> Result<()> {
    let x = variable(());
    let y = VariableBuilder::new(()).nonneg().build();
    let z = VariableBuilder::new(()).nonpos().build();
    // At the active bound each objective and its bound multiplier equal one.
    for (t, bound) in [
        (exp(&x), x.ge(0.0)),
        (y.clone(), y.ge(1.0)),
        (-&z, z.le(-1.0)),
    ] {
        let compile = |f| Problem::minimize(f).subject_to([bound.clone()]).compile();
        let direct = compile(t.clone())?;
        for f in [abs(&t), abs(&(-&t)), pos(&t), neg_part(&(-&t))] {
            let compiled = compile(f)?;
            assert_eq!(compiled.q().len(), direct.q().len());
            assert_eq!(compiled.b().len(), direct.b().len());
            let solution = compiled.solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = VALUE_TOL);
            let dual = bound.dual_value(&solution)?.as_scalar()?;
            assert_abs_diff_eq!(dual, 1.0, epsilon = TOL);
            let rows = &compiled.raw_duals(&solution)?[compiled.constraint_rows(0).unwrap()];
            assert_eq!(rows.len(), 1);
            assert_abs_diff_eq!(rows[0], dual);
        }
    }
    Ok(())
}

#[test]
fn zero_positive_part_retains_input_domains() -> Result<()> {
    let x = VariableBuilder::new(()).nonpos().build();
    let compile = |f| Problem::minimize(f).subject_to([x.le(-1.0)]).compile();
    let direct = compile(constant(0.0))?;
    let compiled = compile(pos(&x))?;
    assert_eq!(compiled.q().len(), direct.q().len());
    assert_eq!(compiled.b().len(), direct.b().len());
    assert_infeasible(Problem::minimize(pos(&x)).subject_to([x.ge(1.0)]));

    let y = variable(());
    let input = &x + 0.0 * power(&y, -1.0);
    assert_infeasible(Problem::minimize(pos(&input)).subject_to([y.eq(-1.0)]));
    Ok(())
}

#[test]
fn positive_part_preserves_nonfinite_input_checks() {
    let x = VariableBuilder::new(()).nonpos().build();
    let overflow = sum_squares(&constant(f64::MAX));
    let input = &x - overflow;
    assert!(matches!(
        Problem::minimize(pos(&input)).compile(),
        Err(CvxError::InvalidProblem(_))
    ));
}

#[test]
fn absolute_value_of_negative_square_and_logarithms() {
    let x = variable(());
    assert_eq!(abs(&(-power(&x, 2.0))).curvature(), Curvature::Convex);
    assert_eq!(abs(&log(&x)).curvature(), Curvature::Unknown);
    assert_eq!(abs(&(-log(&x))).curvature(), Curvature::Unknown);
}

#[test]
fn norm_epigraph_accepts_only_the_convex_inequality_direction() -> Result<()> {
    let x = variable(2);
    let t = variable(());
    let r = norm2(&(-exp(&x)));
    let solution = Problem::minimize(t.clone())
        .subject_to([x.ge(0.0), r.le(&t)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(
        t.value(&solution)?.as_scalar()?,
        SQRT_2,
        epsilon = VALUE_TOL
    );
    assert_abs_diff_eq!(
        r.value(&solution)?.as_scalar()?,
        SQRT_2,
        epsilon = VALUE_TOL
    );

    let reversed = Problem::minimize(t.clone()).subject_to([x.ge(0.0), r.ge(t)]);
    assert!(!reversed.is_dcp());
    assert!(matches!(reversed.compile(), Err(CvxError::NotDcp(_))));
    Ok(())
}

#[test]
fn norm_preserves_inner_domain() {
    let x = variable(());
    assert_infeasible(Problem::minimize(norm2(&power(&x, -1.0))).subject_to([x.eq(-1.0)]));
}

#[test]
fn norm_auxiliaries_preserve_explicit_bound_duals() -> Result<()> {
    let x = variable(2);
    let r = norm2(&exp(&x));
    let lower = x.ge(0.0);
    let upper = r.le(3.0);
    for capped in [false, true] {
        let mut problem = Problem::minimize(r.clone()).subject_to([lower.clone()]);
        if capped {
            problem = problem.subject_to([upper.clone()]);
        }
        let compiled = problem.compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        let value = r.value(&solution)?.as_scalar()?;
        assert_abs_diff_eq!(value, SQRT_2, epsilon = VALUE_TOL);

        // At x = 0, the gradient of norm2(exp(x)) gives both lower multipliers.
        let raw = compiled.raw_duals(&solution)?;
        let rows = &raw[compiled.constraint_rows(0).unwrap()];
        assert_eq!(rows.len(), 2);
        let slack = x.value(&solution)?;
        let dual = lower.dual_value(&solution)?;
        for (i, &raw_dual) in rows.iter().enumerate() {
            let xi = slack[(i, 0)];
            let lambda = dual[(i, 0)];
            assert_abs_diff_eq!(xi, 0.0, epsilon = VALUE_TOL);
            assert_abs_diff_eq!(lambda, FRAC_1_SQRT_2, epsilon = TOL);
            assert_abs_diff_eq!(lambda, raw_dual);
            assert_abs_diff_eq!(xi * lambda, 0.0, epsilon = VALUE_TOL);
        }
        if capped {
            let mu = upper.dual_value(&solution)?.as_scalar()?;
            let rows = &raw[compiled.constraint_rows(1).unwrap()];
            assert_eq!(rows.len(), 1);
            assert_abs_diff_eq!(mu, rows[0]);
            assert!(mu >= -VALUE_TOL);
            assert_abs_diff_eq!(mu, 0.0, epsilon = VALUE_TOL);
            assert_abs_diff_eq!((3.0 - value) * mu, 0.0, epsilon = VALUE_TOL);
        }
    }
    Ok(())
}

#[test]
fn matrix_norms_of_exponentials_agree_in_objectives_and_epigraphs() -> Result<()> {
    let entries = nalgebra::DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let x = variable((2, 3));
    let fixed = x.eq(entries.map(f64::ln));
    let matrix = exp(&x);
    let flat = flatten(&matrix);
    assert_eq!(flat.shape(), Shape::vector(6));

    // Column sums are 5, 7, 9. Row sums are 6, 15.
    for (expr, expected) in [
        (norm_fro(&matrix), 91.0_f64.sqrt()),
        (norm2(&flat), 91.0_f64.sqrt()),
        (norm(&matrix, 1.0), 9.0),
        (norm(&matrix, f64::INFINITY), 15.0),
        (norm1(&matrix), 21.0),
        (norm_inf(&matrix), 6.0),
    ] {
        let t = variable(());
        for problem in [
            Problem::minimize(expr.clone()).subject_to([fixed.clone()]),
            Problem::minimize(t.clone()).subject_to([fixed.clone(), expr.le(&t)]),
        ] {
            assert!(problem.is_dcp());
            let solution = problem.compile()?.solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal, "{expr:?}");
            assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = TOL);
            // The norm can accumulate solver error across several entries.
            assert_relative_eq!(
                expr.value(&solution)?.as_scalar()?,
                expected,
                epsilon = VALUE_TOL,
                max_relative = 1e-7
            );

            let values = flat.value(&solution)?;
            for (i, entry) in [1.0, 4.0, 2.0, 5.0, 3.0, 6.0].into_iter().enumerate() {
                assert_abs_diff_eq!(values[(i, 0)], entry, epsilon = VALUE_TOL);
            }
        }
    }
    Ok(())
}
