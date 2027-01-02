/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use cvxrust::Cone;
use cvxrust::prelude::*;
use nalgebra::DMatrix;

const TOL: f64 = 1e-4;

#[test]
fn nested_norms_compile_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let x = variable(2);
            let depth = 20_000;
            let nested = (0..depth).fold(exp(&x), |e, _| norm2(&e));
            let problem = Problem::minimize(nested);
            assert!(problem.is_dcp());
            let compiled = problem.compile().unwrap();
            let norms = compiled
                .cones()
                .iter()
                .filter(|c| matches!(c, Cone::SecondOrder(_)));
            assert_eq!(norms.count(), depth);
            assert_eq!(compiled.variable_columns(x.id()), Some(0..2));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn shared_exponential_doublings_compile_like_explicit_scaling() -> Result<()> {
    let x = variable(());
    let e = exp(&x);
    for k in [0, 3, 7, 10, 14] {
        let doubled = (0..k).fold(e.clone(), |f, _| &f + &f);
        let compiled = Problem::minimize(doubled).compile()?;
        let scaled = Problem::minimize(2.0_f64.powi(k) * &e).compile()?;
        assert_eq!(compiled.cones(), scaled.cones());
        assert!(compiled.cones().contains(&Cone::Exponential));
        assert_eq!(compiled.b().len(), 4);
        assert_eq!(compiled.q().len(), 2);
        assert_abs_diff_eq!(compiled.q(), scaled.q(), epsilon = 1e-12);
    }
    Ok(())
}

#[test]
fn shared_invalid_domains_compile_like_a_single_use() -> Result<()> {
    let x = variable(());
    let zero = constant(0.0);
    for invalid in [
        -log(&zero),
        -entropy(&constant(-1.0)),
        power(&zero, -1.0),
        // A shared invalid ratio must not duplicate the inner power cone.
        quad_over_lin(&power(&exp(&x), 2.0), &zero),
    ] {
        // Keep the sum variable-dependent so each use visits the shared atom.
        let f = &x + invalid;
        let compile = |expr| Problem::minimize(expr).subject_to([x.eq(1.0)]).compile();
        let single = compile(f.clone())?;
        let doubled = (0..10).fold(f, |v, _| &v + &v);
        let repeated = compile(doubled)?;
        assert_eq!(repeated.b().len(), single.b().len());
        assert_eq!(repeated.q().len(), single.q().len());
        assert_eq!(repeated.cones(), single.cones());
        assert_eq!(repeated.solve()?.status, SolveStatus::Infeasible);
    }
    Ok(())
}

#[test]
fn shared_sums_reuse_elementwise_cones_and_input_bounds() -> Result<()> {
    let x = variable(3);
    // Only the sum holds a reference to each elementwise expression.
    for f in [sum(&exp(&abs(&x))), -sum(&log(&x)), -sum(&entropy(&x))] {
        let doubled = Problem::minimize(&f + &f).compile()?;
        let scaled = Problem::minimize(2.0 * &f).compile()?;
        assert_eq!(doubled.cones(), scaled.cones());
        assert_abs_diff_eq!(doubled.q(), scaled.q(), epsilon = 1e-12);
    }
    Ok(())
}

#[test]
fn exponential_batch_omits_zero_coefficients() -> Result<()> {
    let x = variable(3);
    let y = variable(3);
    let data = Problem::minimize(sum(&exp(&(&x + 0.0 * &y)))).compile()?;
    // Keep all three cones, but the zero weight contributes no entries to A.
    assert_eq!(data.cones()[1..], [Cone::Exponential; 3]);
    assert_eq!(data.a().nnz(), 9);
    Ok(())
}

#[test]
fn power_batches_preserve_exponents_and_coordinate_order() -> Result<()> {
    let x = variable(2);
    for (p, alpha, expected) in [
        (0.5, 0.5, [2., 1., 5., 3., 1., 7.]),
        (1.5, 2. / 3., [5., 1., 2., 7., 1., 3.]),
        (2., 0.5, [5., 1., 2., 7., 1., 3.]),
        (-0.5, 1. / 3., [2., 5., 1., 3., 7., 1.]),
        (-2., 1. / 3., [5., 2., 1., 7., 3., 1.]),
    ] {
        let objective = sum(&power(&x, p));
        let problem = if p == 0.5 {
            Problem::maximize(objective)
        } else {
            Problem::minimize(objective)
        };
        let data = problem.compile()?;
        let [.., Cone::Power(first), Cone::Power(second)] = data.cones() else {
            panic!("expected two power cones for p = {p}");
        };
        assert_abs_diff_eq!(*first, alpha);
        assert_abs_diff_eq!(*second, alpha);

        // Evaluate the final two triples at x = [2, 3], t = [5, 7].
        let primal = nalgebra::DVector::from_vec(vec![2., 3., 5., 7.]);
        let slack = nalgebra::DVector::from_column_slice(data.b()) - data.a() * primal;
        assert_abs_diff_eq!(&slack.as_slice()[slack.len() - 6..], expected.as_slice());
    }
    Ok(())
}

#[test]
fn mixed_elementwise_cones_preserve_bound_duals() -> Result<()> {
    let x = variable(3);
    let c = [0.25_f64, 0.5, 1.0];
    let lower = x.ge(c.to_vec());
    let compiled = Problem::minimize(sum(&exp(&x)) + sum(&power(&x, 1.5)))
        .subject_to([lower.clone()])
        .compile()?;
    let solution = compiled.solve_with(Settings {
        tol_gap_abs: 1e-10,
        tol_gap_rel: 1e-10,
        ..Settings::default()
    })?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let primal = x.value(&solution)?;
    let dual = lower.dual_value(&solution)?;
    let raw = &compiled.raw_duals(&solution)?[compiled.constraint_rows(0).unwrap()];
    for (i, v) in c.into_iter().enumerate() {
        let slope = v.exp() + 1.5 * v.sqrt();
        assert_abs_diff_eq!(primal[(i, 0)], v, epsilon = TOL);
        assert_abs_diff_eq!(dual[(i, 0)], slope, epsilon = TOL);
        assert_abs_diff_eq!(raw[i], slope, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn log_sum_exp_and_logistic_share_cones_and_preserve_duals() -> Result<()> {
    let x = variable(3);
    let t = variable(());
    // At the lower bound exp(x_i) = 1/4, so log_sum_exp(x) is negative.
    let lower = x.ge(-4.0_f64.ln());
    for (loss, count, value, gradient) in [
        (log_sum_exp(&x), 3, 0.75_f64.ln(), 1.0 / 3.0),
        (sum(&logistic(&x)), 6, 3.0 * 1.25_f64.ln(), 1.0 / 5.0),
    ] {
        // The epigraph variable checks the cone bound independently of loss.value().
        let compiled = Problem::minimize(0.5 * (&loss + &t))
            .subject_to([lower.clone(), loss.le(&t)])
            .compile()?;
        let exponentials = compiled.cones().iter().filter(|c| **c == Cone::Exponential);
        assert_eq!(exponentials.count(), count);

        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), value, epsilon = TOL);
        assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, value, epsilon = TOL);
        let dual = lower.dual_value(&solution)?;
        for i in 0..3 {
            assert_abs_diff_eq!(dual[(i, 0)], gradient, epsilon = TOL);
        }
    }
    Ok(())
}

#[test]
fn log_sum_exp_and_logistic_keep_inner_domains_at_zero_weight() -> Result<()> {
    let x = variable(2);
    let input = -log(&x);
    for loss in [log_sum_exp(&input), sum(&logistic(&input))] {
        let solution = Problem::minimize(0.0 * loss)
            .subject_to([x.eq(-1.0)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Infeasible);
    }
    Ok(())
}

#[test]
fn shared_norm_doublings_reuse_one_bound() -> Result<()> {
    let x = variable(3);
    let fixed = |f| {
        Problem::minimize(f)
            .subject_to([x.eq(vec![3.0, 4.0, 0.0])])
            .compile()
    };
    for (norm, value) in [(norm2(&x), 5.0), (norm_inf(&x), 4.0)] {
        let doubled = (0..10).fold(norm.clone(), |f, _| &f + &f);
        let compiled = fixed(doubled)?;
        let scaled = fixed(1024.0 * norm)?;
        assert_eq!(compiled.cones(), scaled.cones());
        assert_eq!(compiled.q().len(), 4);
        assert_abs_diff_eq!(compiled.q(), scaled.q(), epsilon = 1e-12);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1024.0 * value, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn separately_constructed_exponentials_keep_separate_cones() -> Result<()> {
    let x = variable(());
    let compiled = Problem::minimize(exp(&x) + exp(&x)).compile()?;
    let exponentials = compiled.cones().iter().filter(|c| **c == Cone::Exponential);
    assert_eq!(exponentials.count(), 2);
    Ok(())
}

#[test]
fn shared_square_uses_native_and_conic_forms_in_one_objective() -> Result<()> {
    let x = variable(());
    let q = sum_squares(&x);
    // The first occurrence contributes 2 x^2 to the objective. Inside
    // abs, the same square needs a linear epigraph and a cone.
    let compiled = Problem::minimize(2.0 * &q + abs(&q))
        .subject_to([x.ge(1.0)])
        .compile()?;
    assert_abs_diff_eq!(DMatrix::from(compiled.p())[(0, 0)], 4.0, epsilon = 1e-12);
    assert!(compiled.cones().contains(&Cone::SecondOrder(3)));
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 3.0, epsilon = TOL);
    Ok(())
}

#[test]
fn test_sum_squares_scalar_constrained() -> Result<()> {
    // At x^* = 1, the multiplier for x <= 1 is -2(x^* - 3) = 4.
    // Minimizing the unsquared norm gives the same x^* but a multiplier of 1.
    let x = variable(());
    let residual = &x - constant(3.0);
    let upper = x.le(1.0);
    let compiled = Problem::minimize(sum_squares(&residual))
        .subject_to([upper.clone()])
        .compile()?;
    let sol = compiled.solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert_eq!(
        compiled.variable_columns(x.id()),
        Some(0..compiled.a().ncols())
    );
    assert_eq!(compiled.cones(), &[Cone::Nonnegative(1)]);
    let primal = x.value(&sol)?.as_scalar()?;
    let slack = compiled.b()[0] - DMatrix::from(compiled.a())[(0, 0)] * primal;
    let dual = upper.dual_value(&sol)?.as_scalar()?;
    assert_abs_diff_eq!(primal, 1.0, epsilon = TOL);
    assert_abs_diff_eq!(slack, 1.0 - primal, epsilon = TOL);
    assert!(slack >= -TOL);
    assert_abs_diff_eq!(dual, 4.0, epsilon = TOL);
    assert_abs_diff_eq!(slack * dual, 0.0, epsilon = TOL);

    let reported = sol.value.unwrap();
    let eval_sq = sum_squares(&residual).value(&sol)?.as_scalar()?;
    let eval_norm = norm2(&residual).value(&sol)?.as_scalar()?;
    assert_abs_diff_eq!(reported, 4.0, epsilon = TOL);
    assert_abs_diff_eq!(eval_sq, 4.0, epsilon = TOL);
    assert_abs_diff_eq!(eval_norm, 2.0, epsilon = TOL);
    Ok(())
}

#[test]
fn test_sum_squares_vector_constrained() -> Result<()> {
    // minimize ||x - [3, 4]||^2  s.t.  x <= 2
    // True optimum: x^* = [2, 2],  obj^* = (2-3)^2 + (2-4)^2 = 5
    // Old bug would report: sqrt(5) ~= 2.236
    let x = variable(2);
    let residual = x.clone() - constant(vec![3.0, 4.0]);

    let sol = Problem::minimize(sum_squares(&residual))
        .subject_to([constraint!(x <= 2.0)])
        .solve()
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);

    let reported = sol.value.unwrap();
    let eval_sq = sum_squares(&residual).value(&sol)?.as_scalar()?;
    let eval_norm = norm2(&residual).value(&sol)?.as_scalar()?;

    assert!(
        (reported - 5.0).abs() < TOL,
        "objective should be 5.0, got {reported}"
    );
    assert!(
        (reported - eval_sq).abs() < TOL,
        "reported obj must equal sum_squares evaluated at solution"
    );
    assert!((eval_norm - 5f64.sqrt()).abs() < TOL);
    assert!(
        (reported - eval_norm).abs() > 0.5,
        "objective must not equal the L2 norm (old bug)"
    );
    Ok(())
}

#[test]
fn test_sum_squares_matmul_constrained() -> Result<()> {
    // minimize ||A x - b||^2  s.t.  x <= 1
    // A = [[1], [1]] (2 x 1), b = [2, 4], x scalar
    // Unconstrained LS: x^* = 3, obj^* = (3-2)^2 + (3-4)^2 = 2
    // With x <= 1: x^* = 1, residual = [-1, -3], obj^* = 1 + 9 = 10
    // Old bug would report: sqrt(10) ~= 3.162
    let a = constant(DMatrix::from_vec(2, 1, vec![1.0, 1.0]));
    let b = constant(vec![2.0, 4.0]);
    let x = variable(());
    let residual = matmul(&a, &x) - &b;

    let sol = Problem::minimize(sum_squares(&residual))
        .subject_to([constraint!(x <= 1.0)])
        .solve()
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);

    let reported = sol.value.unwrap();
    let eval_sq = sum_squares(&residual).value(&sol)?.as_scalar()?;
    let eval_norm = norm2(&residual).value(&sol)?.as_scalar()?;

    assert!(
        (reported - 10.0).abs() < TOL,
        "objective should be 10.0, got {reported}"
    );
    assert!(
        (reported - eval_sq).abs() < TOL,
        "reported obj must equal sum_squares evaluated at solution"
    );
    assert!((eval_norm - 10f64.sqrt()).abs() < TOL);
    assert!(
        (reported - eval_norm).abs() > 0.5,
        "objective must not equal the L2 norm (old bug)"
    );
    Ok(())
}

#[test]
fn test_sum_squares_constraint_uses_square_not_norm() -> Result<()> {
    let x = variable(());
    for (f, expected) in [(sum_squares(&x), 2.0), (norm2(&x), 4.0)] {
        let sol = Problem::maximize(x.clone())
            .subject_to([f.le(4.0), x.ge(0.0)])
            .solve()?;
        assert_eq!(sol.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(x.value(&sol)?.as_scalar()?, expected, epsilon = TOL);
        assert_abs_diff_eq!(sol.value.unwrap(), expected, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn test_quad_over_lin_uses_denominator() -> Result<()> {
    let x = variable(());

    let sol = Problem::maximize(x.clone())
        .subject_to([quad_over_lin(&x, &constant(0.5)).le(2.0), x.ge(0.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((x.value(&sol)?.as_scalar()? - 1.0).abs() < TOL);
    Ok(())
}

#[test]
fn test_quad_over_lin_uses_variable_denominator() -> Result<()> {
    let x = variable(());
    let y = variable(());

    let sol = Problem::maximize(x.clone())
        .subject_to([quad_over_lin(&x, &y).le(2.0), x.ge(0.0), y.eq(0.5)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((x.value(&sol)?.as_scalar()? - 1.0).abs() < TOL);
    Ok(())
}

#[test]
fn test_quad_over_lin_objective_constant_denominator() -> Result<()> {
    let x = variable(());

    let sol = Problem::minimize(quad_over_lin(&x, &constant(0.5)))
        .subject_to([x.ge(2.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 8.0).abs() < TOL);
    assert!((x.value(&sol)?.as_scalar()? - 2.0).abs() < TOL);
    Ok(())
}

#[test]
fn test_quad_over_lin_objective_variable_denominator() {
    let x = variable(());
    let y = variable(());

    let sol = Problem::minimize(quad_over_lin(&x, &y))
        .subject_to([x.eq(2.0), y.eq(2.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 2.0).abs() < TOL);
}

#[test]
fn test_power_zero_is_constant_one() {
    let x = variable(());

    let sol = Problem::minimize(power(&x, 0.0))
        .subject_to([x.ge(1.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 1.0).abs() < TOL);
}

#[test]
fn test_power_zero_vector_is_constant_one_elementwise() {
    let x = variable(3);

    let sol = Problem::minimize(sum(&power(&x, 0.0)))
        .subject_to([x.ge(1.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 3.0).abs() < TOL);
}

#[test]
fn test_power_two_is_elementwise() {
    let x = variable(2);

    let sol = Problem::maximize(sum(&x))
        .subject_to([power(&x, 2.0).le(constant(vec![1.0, 4.0])), x.ge(0.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 3.0).abs() < TOL);

    if let Array::Dense(x_vals) = x.value(&sol).unwrap() {
        assert!((x_vals[(0, 0)] - 1.0).abs() < TOL);
        assert!((x_vals[(1, 0)] - 2.0).abs() < TOL);
    } else {
        panic!("expected dense vector solution");
    }
}

#[test]
fn test_extract_element_matrix_constants_use_column_major_order() {
    let x = variable((2, 2));
    let offset = constant(DMatrix::from_row_slice(2, 2, &[0.0, 10.0, 20.0, 30.0]));
    let upper_sq = constant(DMatrix::from_row_slice(2, 2, &[1.0, 4.0, 25.0, 49.0]));

    let sol = Problem::maximize(sum(&x))
        .subject_to([power(&(&x + &offset), 2.0).le(upper_sq)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    if let Array::Dense(x_vals) = x.value(&sol).unwrap() {
        assert!((x_vals[(0, 0)] - 1.0).abs() < TOL);
        assert!((x_vals[(0, 1)] - -8.0).abs() < TOL);
        assert!((x_vals[(1, 0)] - -15.0).abs() < TOL);
        assert!((x_vals[(1, 1)] - -23.0).abs() < TOL);
    } else {
        panic!("expected dense matrix solution");
    }
}

#[test]
fn test_sum_axis_constraints_are_not_total_sum() {
    let x = variable((2, 2));

    let sol = Problem::minimize(sum(&x))
        .subject_to([x.ge(0.0), sum_axis(&x, 0).eq(constant(vec![1.0, 2.0]))])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    let vals = x.value(&sol).unwrap();
    if let Array::Dense(m) = vals {
        assert!(((m[(0, 0)] + m[(1, 0)]) - 1.0).abs() < TOL);
        assert!(((m[(0, 1)] + m[(1, 1)]) - 2.0).abs() < TOL);
    } else {
        panic!("expected dense matrix solution");
    }
}

#[test]
fn test_sum_axis_one_constraints_are_not_total_sum() {
    let x = variable((2, 2));

    let sol = Problem::minimize(sum(&x))
        .subject_to([x.ge(0.0), sum_axis(&x, 1).eq(constant(vec![1.0, 2.0]))])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    let vals = x.value(&sol).unwrap();
    if let Array::Dense(m) = vals {
        assert!(((m[(0, 0)] + m[(0, 1)]) - 1.0).abs() < TOL);
        assert!(((m[(1, 0)] + m[(1, 1)]) - 2.0).abs() < TOL);
    } else {
        panic!("expected dense matrix solution");
    }
}

#[test]
fn test_scalar_affine_broadcasts_in_vector_constraint() -> Result<()> {
    let x = variable(2);
    let y = variable(());

    let sol = Problem::maximize(sum(&x))
        .subject_to([x.le(y.clone()), y.le(1.0), x.ge(0.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 2.0).abs() < TOL);
    assert!((y.value(&sol)?.as_scalar()? - 1.0).abs() < TOL);

    if let Array::Dense(x_vals) = x.value(&sol)? {
        assert!((x_vals[(0, 0)] - 1.0).abs() < TOL);
        assert!((x_vals[(1, 0)] - 1.0).abs() < TOL);
    } else {
        panic!("expected dense vector solution");
    }
    Ok(())
}

#[test]
fn test_constant_vector_times_scalar_affine_broadcasts() {
    let y = variable(());
    let weighted = constant(vec![2.0, 3.0]) * y.clone();

    let sol = Problem::maximize(sum(&weighted))
        .subject_to([y.eq(1.0)])
        .solve()
        .expect("problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 5.0).abs() < TOL);

    if let Array::Dense(weighted_vals) = weighted.value(&sol).unwrap() {
        assert!((weighted_vals[(0, 0)] - 2.0).abs() < TOL);
        assert!((weighted_vals[(1, 0)] - 3.0).abs() < TOL);
    } else {
        panic!("expected dense vector value");
    }
}

#[test]
fn test_norm1_matrix_variable_canonicalizes_flat_aux_constraints() {
    let x = variable((2, 3));

    let sol = Problem::minimize(norm1(&x))
        .subject_to([x.ge(1.0)])
        .solve()
        .expect("matrix norm1 problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 6.0).abs() < TOL);
}

#[test]
fn test_norm_inf_matrix_variable_canonicalizes_flat_aux_constraints() {
    let x = variable((2, 3));

    let sol = Problem::minimize(norm_inf(&x))
        .subject_to([sum(&x).eq(6.0)])
        .solve()
        .expect("matrix norm_inf problem should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 1.0).abs() < TOL);
}

#[test]
fn test_sum_squares_matrix_argument_flattens_soc_stack() {
    let x = variable((2, 3));

    let sol = Problem::maximize(sum(&x))
        .subject_to([sum_squares(&x).le(1.0)])
        .solve()
        .expect("matrix sum_squares constraint should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 6.0_f64.sqrt()).abs() < TOL);
}

#[test]
fn test_quad_over_lin_matrix_argument_flattens_soc_stack() {
    let x = variable((2, 3));

    let sol = Problem::maximize(sum(&x))
        .subject_to([quad_over_lin(&x, &constant(1.0)).le(1.0)])
        .solve()
        .expect("matrix quad_over_lin constraint should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    assert!((sol.value.unwrap() - 6.0_f64.sqrt()).abs() < TOL);
}

#[test]
fn test_maximum_minimum_accept_vector_and_column_shapes() {
    let x = variable(3);
    let y = variable((3, 1));

    assert_eq!(
        maximum(vec![x.clone(), y.clone()]).shape(),
        Shape::vector(3)
    );
    assert_eq!(
        minimum(vec![x.clone(), y.clone()]).shape(),
        Shape::vector(3)
    );
    assert_eq!(maximum([x.clone(), y.clone()]).shape(), Shape::vector(3));
    assert_eq!(minimum([x.clone(), y.clone()]).shape(), Shape::vector(3));
}

#[test]
fn test_vstack_matrix_constraint_uses_column_major_interleaving() -> Result<()> {
    let x = variable((2, 2));
    let y = variable((1, 2));
    let target = constant(DMatrix::from_row_slice(
        3,
        2,
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
    ));

    let sol = Problem::minimize(sum(&x))
        .subject_to([vstack(vec![x.clone(), y.clone()]).eq(target)])
        .solve()
        .expect("matrix vstack equality should solve");
    assert_eq!(sol.status, SolveStatus::Optimal);

    if let Array::Dense(x_vals) = x.value(&sol)? {
        assert!((x_vals[(0, 0)] - 1.0).abs() < TOL);
        assert!((x_vals[(1, 0)] - 2.0).abs() < TOL);
        assert!((x_vals[(0, 1)] - 4.0).abs() < TOL);
        assert!((x_vals[(1, 1)] - 5.0).abs() < TOL);
    } else {
        panic!("expected dense matrix solution for x");
    }

    if let Array::Dense(y_vals) = y.value(&sol)? {
        assert!((y_vals[(0, 0)] - 3.0).abs() < TOL);
        assert!((y_vals[(0, 1)] - 6.0).abs() < TOL);
    } else {
        panic!("expected dense matrix solution for y");
    }
    Ok(())
}
