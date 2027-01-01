/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::assert_infeasible;
use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

fn assert_constant_solution(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.variables().is_empty());
    let solution = problem.solve().expect("constant problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
    assert_abs_diff_eq!(
        problem
            .objective()
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = 1e-7
    );
    assert!(solution.primal(problem.objective().expr().id()).is_none());
    solution
}

#[test]
fn long_constant_bound_folds_before_solving() -> Result<()> {
    let x = variable(());
    let bound = (0..2300).fold(constant(0.0), |total, _| total + constant(1.0));
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(bound)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 2300.0, epsilon = 1e-5);
    Ok(())
}

#[test]
fn deeply_nested_atoms_evaluate_after_constant_folding() -> Result<()> {
    let x = variable(());
    let y = (0..1000).fold(constant(-2.0), |value, _| sum(&abs(&value)));
    let ratio = quad_over_lin(&constant(2.0), &y);
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(ratio)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 2.0, epsilon = 1e-7);
    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-12);
    Ok(())
}

#[test]
fn nested_sparse_ratios_validate_without_recursion() -> Result<()> {
    let rows = isize::MAX as usize / size_of::<f64>();
    let oversized =
        CscMatrix::try_from_csc_data(rows, 2, vec![0, 1, 1], vec![0], vec![1.0]).unwrap();
    for matrix in [CscMatrix::identity(1), oversized] {
        let one = constant(matrix);
        let bound = (0..2000).fold(constant(1.0), |y, _| quad_over_lin(&one, &y));
        let x = variable(());
        let compiled = Problem::minimize(x.clone())
            .subject_to([x.ge(bound)])
            .compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-7);
    }
    Ok(())
}

#[test]
fn constant_objectives_preserve_offsets_and_sense() {
    let scalar = constant(2.0);
    let vector = constant(vec![1.0, -2.0]);
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 2.0]));
    let negative_p = constant(DMatrix::from_vec(2, 2, vec![-2.0, -1.0, -1.0, -2.0]));
    for (problem, expected) in [
        (Problem::minimize(constant(7.0)), 7.0),
        (Problem::maximize(constant(-3.0)), -3.0),
        (
            Problem::minimize(quad_form(&scalar, &constant(1.0)) + constant(1.0)),
            5.0,
        ),
        (Problem::minimize(quad_form(&scalar, &constant(3.0))), 12.0),
        (
            Problem::minimize(quad_form(&vector, &p) + constant(4.0)),
            10.0,
        ),
        (
            Problem::maximize(quad_form(&vector, &negative_p) + constant(4.0)),
            -2.0,
        ),
        (Problem::minimize(sum_squares(&scalar) + constant(1.0)), 5.0),
        (
            Problem::maximize(-sum_squares(&scalar) + constant(1.0)),
            -3.0,
        ),
        (Problem::minimize(quad_form(&scalar, &constant(0.0))), 0.0),
    ] {
        assert_constant_solution(&problem, expected);
        assert!(problem.constraints().is_empty());
        assert!(problem.compile().unwrap().constraint_rows(0).is_none());
    }
}

#[test]
fn selected_constants_retain_domain_checks_after_discarding_overflow() {
    let overflow = sum_squares(&constant(f64::MAX));
    let select = |value| index(&vstack(vec![overflow.clone(), constant(value)]), 1);
    let origin = quad_over_lin(&constant(0.0), &select(0.0));
    assert_constant_solution(&Problem::minimize(origin), 0.0);
    let ratio = quad_over_lin(&constant(1.0), &select(0.0));
    assert_infeasible(Problem::minimize(ratio.clone()));
    assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    assert_constant_solution(&Problem::maximize(norm1(&select(2.0))), 2.0);

    // Discarding an entry must still enforce its mathematical domain.
    let invalid = index(&vstack(vec![log(&constant(-1.0)), constant(2.0)]), 1);
    assert_infeasible(Problem::minimize(invalid));
}

#[test]
fn nonpositive_ratio_denominators_require_the_origin() -> Result<()> {
    let x = variable(());
    let t = variable(());
    let overflow = sum_squares(&constant(f64::MAX));
    let zero = index(&vstack(vec![-&overflow, constant(0.0)]), 1);
    let selected = index(&vstack(vec![overflow, x.clone(), constant(0.0)]), 2);
    for denominator in [
        zero,
        selected,
        0.0 * norm_inf(&abs(&x)),
        constant(0.0),
        -norm_inf(&abs(&x)),
    ] {
        let ratio = quad_over_lin(&x, &denominator);
        // Check the epigraph value because the returned iterate can lie
        // slightly outside the domain at the origin.
        let solution = Problem::minimize(t.clone())
            .subject_to([ratio.le(&t)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-7);
        assert_abs_diff_eq!(
            denominator.value(&solution)?.as_scalar()?,
            0.0,
            epsilon = 1e-7
        );
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
        assert_infeasible(Problem::minimize(ratio.clone()).subject_to([x.eq(1.0)]));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0), x.eq(1.0)]));
    }
    Ok(())
}

#[test]
fn negative_denominators_exclude_even_a_zero_numerator() {
    let x = variable(());
    for (numerator, y) in [(constant(0.0), -1.0), (x.clone(), -1.0), (x, -1e-20)] {
        let ratio = quad_over_lin(&numerator, &constant(y));
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratios_preserve_signs_of_literal_differences() {
    let x = variable(());
    let e = exp(&x);
    let one = constant(1.0);
    let zero = constant(0.0);
    let shared = exp(&one);
    let sparse =
        CscMatrix::try_from_csc_data(3, 1, vec![0, 2], vec![0, 2], vec![2.0, -1.0]).unwrap();
    let explicit_zero =
        CscMatrix::try_from_csc_data(3, 1, vec![0, 3], vec![0, 1, 2], vec![2.0, 0.0, -1.0])
            .unwrap();
    for ratio in [
        quad_over_lin(&(&e + (&one - &one)), &zero),
        quad_over_lin(&(&e + (&shared - &shared)), &zero),
        quad_over_lin(&((constant(2.0) - &one) * &e), &zero),
        quad_over_lin(&(sum(&constant(vec![2.0, -1.0])) * &e), &zero),
        quad_over_lin(&(sum(&constant(vec![2.0, 0.0, -1.0])) * &e), &zero),
        quad_over_lin(&(sum(&constant(sparse)) * &e), &zero),
        quad_over_lin(&(sum(&constant(explicit_zero)) * &e), &zero),
        quad_over_lin(&zero, &((constant(-2.0) + &one) * &e)),
        quad_over_lin(&x, &(constant(1e-20) - constant(2e-20))),
    ] {
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(one.clone()).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratios_preserve_exact_variable_cancellation() {
    let x = variable(());
    let y = variable(());
    let v = variable(3);
    let e = exp(&x);
    let zero = constant(0.0);
    let tiny = constant(1e-20);
    let scaled = 2.0 * &x;
    let m = variable((2, 2));

    // Independent copies of a linear map must cancel just like shared ones.
    for denominator in [
        2.0 * &x - 2.0 * &x,
        &x + 0.0 * &x - &x,
        &x + &y - &x - &y,
        &x + constant(1.0) - constant(1.0) - &x,
        &x + constant(1.0) - constant(1.0) + &tiny - &tiny - &x,
        &scaled + constant(1.0) - constant(1.0) - &scaled,
        sum(&v) - sum(&v),
        trace(&m) - trace(&m),
        index(&sum_axis(&m, 1), 0) - index(&sum_axis(&m, 1), 0),
    ] {
        let ratio = quad_over_lin(&e, &denominator);
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }

    // Cancelling the columns must leave the fixed nonzero offset intact.
    for numerator in [
        &scaled + &tiny - &scaled,
        &x + &tiny + 0.0 * &x - &x,
        &x + &tiny + &y - &x - &y,
        &x + constant(2e-20) - &tiny - &x,
        sum(&v) + &tiny - sum(&v),
        sum(&v) + constant(2e-20) - &tiny - sum(&v),
    ] {
        let ratio = quad_over_lin(&numerator, &zero);
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratios_check_nonzero_constants_exactly_at_zero() {
    let z = variable(());
    let scaled = 2.0 * &z;
    let total = sum(&variable(2));
    // Each occurrence of this two-entry cumsum introduces a separate auxiliary.
    let accumulated = index(&cumsum(&variable(2)), 1);
    let tiny = constant(vec![0.0, 1e-20]);
    for y in [
        constant(0.0),
        &z - &z,
        &scaled - &scaled,
        &total - &total,
        &accumulated - &accumulated,
        0.0 * &z,
        -norm2(&z),
    ] {
        let ratio = quad_over_lin(&tiny, &y);
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(0.0 * &ratio));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratios_check_fixed_vector_entries() -> Result<()> {
    let x = variable(());
    let zero = constant(0.0);
    let one = constant(1.0);
    let numerators = |v: &Expr| [sum_squares(v), quad_over_lin(v, &one)];

    // Either fixed entry keeps the squared norm at least 1e-10.
    for value in [-1e-5, 1e-5] {
        for v in [
            vstack(vec![x.clone(), constant(value)]),
            vstack(vec![constant(value), x.clone()]),
        ] {
            for a in numerators(&v) {
                let ratio = quad_over_lin(&a, &zero);
                assert_infeasible(Problem::minimize(ratio.clone()));
                assert_infeasible(Problem::minimize(one.clone()).subject_to([ratio.le(1.0)]));
            }
        }
    }

    for v in [
        vstack(vec![x.clone(), zero.clone()]),
        index(&vstack(vec![x.clone(), constant(1e-5)]), 0),
        vstack(vec![x.clone(), variable(()) + constant(1.0)]),
    ] {
        for a in numerators(&v) {
            let solution = Problem::minimize(quad_over_lin(&a, &zero))
                .subject_to([x.eq(0.0)])
                .solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
        }
    }
    Ok(())
}

#[test]
fn quadratic_ratios_enforce_both_arguments_at_a_nonpositive_denominator() {
    let x = variable(());
    let y = VariableBuilder::new(()).nonpos().build();
    let nonpositive = -norm2(&x);
    assert_infeasible(Problem::minimize(quad_over_lin(
        &constant(1.0),
        &nonpositive,
    )));
    let small = quad_over_lin(&constant(1e-5), &nonpositive);
    assert_infeasible(Problem::minimize(constant(1.0)).subject_to([small.le(1.0)]));
    let ratio = quad_over_lin(&exp(&x), &y);
    assert_infeasible(Problem::minimize(ratio).subject_to([x.ge(0.0)]));
    let zero = quad_over_lin(&constant(0.0), &y);
    assert_infeasible(Problem::minimize(zero).subject_to([y.le(-1.0)]));
}

#[test]
fn quadratic_ratios_respect_indexed_bounds_and_minima() -> Result<()> {
    let y = VariableBuilder::new(()).nonpos().build();
    let e = exp(&variable(()));
    let one = constant(1.0);
    let pair = vstack(vec![y.clone(), one.clone()]);
    let min = minimum([y.clone(), one.clone()]);
    let nested = vstack(vec![min.clone(), one.clone()]);
    for denominator in [
        index(&pair, 0),
        min,
        index(&nested, 0),
        // Since y <= 0, the selected entry min(-y, 0) is always zero.
        index(&vstack(vec![minimum([-&y, constant(0.0)]), one.clone()]), 0),
        // Neither operand dominates, but DCP still proves the minimum is nonpositive.
        minimum([y.clone(), variable(())]),
    ] {
        for numerator in [constant(1e-8), e.clone()] {
            let invalid = quad_over_lin(&numerator, &denominator);
            assert_infeasible(Problem::minimize(one.clone()).subject_to([invalid.le(1.0)]));
        }

        let origin = quad_over_lin(&constant(0.0), &denominator);
        let solution = Problem::minimize(one.clone())
            .subject_to([y.eq(0.0), origin.le(1.0)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
    }

    let negative = index(&vstack(vec![-&e, one.clone()]), 0);
    assert_infeasible(Problem::minimize(quad_over_lin(&constant(0.0), &negative)));
    let positive = index(&pair, 1);
    let solution = Problem::minimize(quad_over_lin(&one, &positive)).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-7);
    Ok(())
}

#[test]
fn quadratic_ratios_allow_affine_cancellation_at_the_origin() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let v = &x + constant(1.0);
    // At x = 9 these terms are 10, 1, -10, -1. Combining coefficients
    // first can leave a residual in both the coefficient and the offset.
    let z = &v + &v / 10.0 - &v - &v / 10.0;
    let zero = constant(0.0);
    let one = constant(1.0);
    let selected = index(&vstack(vec![-&z, one.clone()]), 0);
    let parts = vstack(vec![v.clone(), &v / 10.0, -&v, -&v / 10.0]);
    let weights = constant(DMatrix::from_row_slice(1, 4, &[1.0, 0.1, -1.0, -0.1]));
    for ratio in [
        quad_over_lin(&z, &zero),
        quad_over_lin(&norm2(&z), &zero),
        quad_over_lin(&sum_squares(&z), &zero),
        quad_over_lin(&quad_over_lin(&z, &one), &zero),
        quad_over_lin(&zero, &(-&z)),
        quad_over_lin(&zero, &selected),
        quad_over_lin(&sum(&parts), &zero),
        quad_over_lin(&matmul(&weights, &promote(&v, 4)), &zero),
    ] {
        let solution = Problem::minimize(one.clone())
            .subject_to([x.eq(9.0), ratio.le(1.0)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal, "{ratio:?}");
    }

    // A residual in z must not turn a positive denominator negative.
    let ratio = quad_over_lin(&constant(1e-10), &(constant(1e-17) - &z));
    let solution = Problem::minimize(ratio).subject_to([x.eq(9.0)]).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    Ok(())
}

#[test]
fn quadratic_ratios_check_cancelled_variable_offsets() -> Result<()> {
    let x = variable(());
    // The variable coefficients cancel exactly, but the offset may round.
    let z = &x + constant(0.1) + constant(0.2) - constant(0.1) - constant(0.2) - &x;
    let folded = constant(0.1) + constant(0.2) - constant(0.1);
    let difference = (&x + &folded) - (&x + constant(0.2));
    let grouped = (&x + (folded - constant(0.2))) - &x;
    let residual = sum(&constant(vec![0.1, 0.2, -0.1, -0.2]));
    let reduced = &x + &residual - &x;
    let wrapped = &x + abs(&residual) - &x;
    // At x = 1 the small terms cancel. Combining the variable columns
    // first rounds the coefficient 1 + 1e-20 to 1.
    let columns = &x + 1e-20 * &x - constant(1e-20) - &x;
    let zero = constant(0.0);
    for offset in [z, difference, grouped, reduced, wrapped, columns] {
        // A residual in one row cannot prove that the vector is nonzero.
        let pair = vstack(vec![variable(()), offset.clone()]);
        for ratio in [
            quad_over_lin(&offset, &zero),
            quad_over_lin(&zero, &(-&offset)),
            quad_over_lin(&sum_squares(&pair), &zero),
            quad_over_lin(&quad_over_lin(&pair, &constant(1.0)), &zero),
        ] {
            let solution = Problem::minimize(ratio).subject_to([x.eq(1.0)]).solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
        }
    }

    // Cancelling identical variable columns preserves a tiny fixed offset.
    for offset in [
        constant(1e-20),
        constant(1e-20) + &zero + &zero,
        constant(-2.0) * constant(1e-20),
        index(&constant(vec![-1.0, 1e-20]), 1),
        constant(2e-20) - constant(1e-20),
        exp(&constant(-50.0)),
        exp(&(constant(-50.0) + &zero)),
        exp(&(constant(-51.0) + constant(1.0))),
    ] {
        let nonzero = &x + offset - &x;
        assert_infeasible(Problem::minimize(quad_over_lin(&nonzero, &zero)));
    }
    Ok(())
}

#[test]
fn subtracting_a_shared_expression_preserves_domains_and_validation() {
    let x = variable(());
    let restricted = &x + log(&constant(-1.0));
    assert_infeasible(Problem::minimize(&restricted - &restricted));

    let nonfinite = f64::INFINITY * &x;
    assert!(matches!(
        Problem::minimize(&nonfinite - &nonfinite).compile(),
        Err(CvxError::InvalidProblem(_))
    ));
}

#[test]
fn discarded_ratios_preserve_domain_and_data_checks() {
    let discard = |r: &Expr| index(&vstack(vec![r.clone(), constant(1.0)]), 1);
    let invalid = quad_over_lin(&constant(1.0), &constant(-1.0));
    for expr in [discard(&invalid), power(&invalid, 0.0)] {
        assert_infeasible(Problem::minimize(expr));
    }

    let rows = isize::MAX as usize / size_of::<f64>();
    let sparse =
        CscMatrix::try_from_csc_data(rows, 2, vec![0, 1, 1], vec![0], vec![f64::NAN]).unwrap();
    for numerator in [constant(f64::INFINITY), constant(sparse)] {
        for denominator in [-1.0, 0.0] {
            let ratio = quad_over_lin(&numerator, &constant(denominator));
            for expr in [discard(&ratio), power(&ratio, 0.0)] {
                assert!(matches!(
                    Problem::minimize(expr).compile(),
                    Err(CvxError::InvalidProblem(_))
                ));
            }
        }

        let discarded = discard(&quad_over_lin(&numerator, &constant(1.0)));
        assert_constant_solution(&Problem::minimize(discarded), 1.0);
    }
    let overflow = quad_over_lin(&constant(f64::MAX), &constant(1.0));
    assert_constant_solution(&Problem::minimize(discard(&overflow)), 1.0);
}

#[test]
fn quadratic_ratios_preserve_nonfinite_data_checks() {
    let x = variable(());
    let rows = isize::MAX as usize / size_of::<f64>();
    let sparse =
        CscMatrix::try_from_csc_data(rows, 2, vec![0, 1, 1], vec![0], vec![f64::NAN]).unwrap();
    for ratio in [
        quad_over_lin(&x, &constant(f64::NEG_INFINITY)),
        quad_over_lin(&x, &(-sum_squares(&constant(f64::MAX)))),
        quad_over_lin(&(f64::INFINITY * &x), &constant(-1.0)),
        quad_over_lin(&constant(f64::INFINITY), &constant(-1.0)),
        quad_over_lin(&constant(sparse), &constant(0.0)),
    ] {
        let problem = Problem::minimize(ratio);
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn quadratic_ratios_preserve_iteration_limits() -> Result<()> {
    let x = variable(());
    // At an iteration limit the returned point can be outside the ratio's domain.
    let denominator = &x - norm_inf(&abs(&x));
    let ratio = quad_over_lin(&x, &denominator);
    let rounded = &x + constant(1e-20) - &x;
    for problem in [
        Problem::minimize(ratio.clone()),
        Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]),
        Problem::minimize(quad_over_lin(&constant(0.0), &rounded)).subject_to([x.eq(1.0)]),
    ] {
        let compiled = problem.compile()?;
        let limited = compiled.solve_with(Settings {
            max_iter: 0,
            ..Settings::default()
        })?;
        assert_eq!(limited.status, SolveStatus::MaxIterations);
    }
    Ok(())
}

#[test]
fn quadratic_ratios_allow_positive_shifts_of_nonpositive_denominators() -> Result<()> {
    let x = variable(());
    for shifted in [
        -norm_inf(&abs(&x)) + constant(1.0),
        &x - norm_inf(&abs(&x)) + constant(1e-8),
    ] {
        let solution = Problem::minimize(quad_over_lin(&x, &shifted)).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(shifted.value(&solution)?.as_scalar()? > 0.0);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
    }
    Ok(())
}

#[test]
fn exact_vector_norms_preserve_the_square_root_domain() {
    let k = 12_345.0;
    let m = 15_000_001.0;
    for (entries, norm) in [
        (vec![20.0, 99.0], 101.0),
        // Each small square loses one unit when added to the first square.
        (vec![k * k - 1.0, k, k, k, k], k * k + 1.0),
        // Each (7m)^2 rounds down, but the total (10m)^2 is exact.
        (vec![7.0 * m, 7.0 * m, m, m], 10.0 * m),
    ] {
        let x = constant(entries);
        let squared = constant(norm * norm);
        // Rounding a residual below zero makes the square root infeasible.
        for residual in [
            norm2(&x) - constant(norm),
            sum_squares(&x) - &squared,
            quad_over_lin(&x, &squared) - constant(1.0),
        ] {
            let problem = Problem::maximize(power(&residual, 0.5));
            assert_constant_solution(&problem, 0.0);
        }
    }
}

#[test]
fn identical_observations_have_zero_standard_deviation() {
    // The means are exact, but (1.2 / 0.8)^2 is just above a rounding midpoint.
    for (value, n) in [(0.79, 3), (1.2 / 0.8, 8), (1.2 / 0.8, 11)] {
        let x = constant(vec![value; n]);
        let mean = sum(&x) / n as f64;
        let variance = quad_over_lin(&x, &constant(n as f64)) - power(&mean, 2.0);
        let problem = Problem::maximize(sqrt(&variance));
        assert_constant_solution(&problem, 0.0);
    }
}

#[test]
fn quadratic_ratios_with_a_unit_numerator_stay_finite() -> Result<()> {
    let denominator = f64::MIN_POSITIVE;
    for (count, entry) in [(1, 1.0), (4, 0.5), (16, 0.25), (64, 0.125)] {
        let x = constant(vec![entry; count]);
        let quotient = quad_over_lin(&x, &constant(denominator));
        let problem = Problem::minimize(denominator * &quotient);
        let solution = assert_constant_solution(&problem, 1.0);
        approx::assert_relative_eq!(
            quotient.value(&solution)?.as_scalar()?,
            denominator.recip(),
            max_relative = 1e-14
        );
    }
    Ok(())
}

#[test]
fn squared_norms_preserve_finite_objectives_at_extreme_scales() -> Result<()> {
    let a = (f64::MAX / 2.0).sqrt();
    let x = constant(vec![a, a]);
    for input in [&x, &constant(f64::MAX.sqrt())] {
        let squared = Problem::minimize(sum_squares(input)).solve()?;
        assert_eq!(squared.status, SolveStatus::Optimal);
        approx::assert_relative_eq!(squared.value.unwrap(), f64::MAX, max_relative = 1e-14);
    }

    for (numerator, denominator, expected) in [
        (x, f64::MAX, 1.0),
        (constant(-f64::MAX), f64::MAX, f64::MAX),
        (constant(0.5), f64::MAX, 0.25 / f64::MAX),
        (
            constant(vec![0.75; 4]),
            f64::MIN_POSITIVE,
            2.25 / f64::MIN_POSITIVE,
        ),
        (constant(vec![1e-200; 2]), 1e-200, 2e-200),
        (constant(vec![1e200; 2]), 1e200, 2e200),
    ] {
        let quotient = quad_over_lin(&numerator, &constant(denominator));
        let solution = Problem::minimize(quotient.clone()).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        for value in [
            solution.value.unwrap(),
            quotient.value(&solution)?.as_scalar()?,
        ] {
            approx::assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }
    Ok(())
}

#[test]
fn singleton_slice_norm_objectives_preserve_extreme_magnitudes() {
    for magnitude in [1e-200, 1e200] {
        let x = reshape(&constant(vec![-magnitude, 0.0]), 2);
        let objective = (1.0 / magnitude) * norm2(&slice(&x, 0, 1));
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective),
        ] {
            assert_constant_solution(&problem, 1.0);
        }
    }
}

#[test]
fn feasible_constant_constraints_preserve_explicit_dual_mapping() -> Result<()> {
    let problem = Problem::minimize(constant(4.0)).subject_to([
        constant(vec![1.0, 2.0]).ge(0.0),
        constant(2.0).eq(2.0),
        Constraint::soc(constant(5.0), constant(vec![3.0, 4.0])),
    ]);
    let solution = assert_constant_solution(&problem, 4.0);
    let compiled = problem.compile()?;
    assert_eq!(problem.constraints().len(), 3);
    for (index, size) in [2, 1, 3].into_iter().enumerate() {
        assert_eq!(compiled.constraint_rows(index).unwrap().len(), size);
        let dual = problem.constraints()[index].dual_value(&solution)?;
        assert_eq!(dual.size(), size);
        for row in 0..size {
            assert!(dual[(row, 0)].is_finite());
        }
    }
    assert!(compiled.constraint_rows(3).is_none());
    Ok(())
}

#[test]
fn infeasible_constant_constraints_return_outcomes() {
    for constraint in [
        constant(1.0).eq(2.0),
        constant(vec![1.0, -1.0]).ge(0.0),
        Constraint::soc(constant(4.0), constant(vec![3.0, 4.0])),
    ] {
        let problem = Problem::minimize(constant(7.0)).subject_to([constraint]);
        assert_infeasible(problem);
    }
}
