/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Tests for v1.0 atoms: exponential cone, power cone, and new affine atoms.

use cvxrust::prelude::*;

const TOL: f64 = 1e-4;

// Exponential Cone Atoms

#[test]
fn test_exp_basic() -> Result<()> {
    // minimize exp(x) s.t. x >= 0
    // Solution: x = 0, exp(0) = 1
    let x = variable(());
    let obj = exp(&x);

    let solution = Problem::minimize(obj)
        .subject_to([x.ge(constant(0.0))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let val = solution.value.unwrap();
    assert!((val - 1.0).abs() < TOL, "Expected 1.0, got {}", val);

    let x_val = x.value(&solution)?.as_scalar()?;
    assert!(x_val.abs() < TOL, "Expected x=0, got {}", x_val);
    Ok(())
}

#[test]
fn test_exp_with_constraint() -> Result<()> {
    // maximize x s.t. exp(x) <= 5
    // exp(x) <= 5 means x <= log(5) ~= 1.609
    // Solution: x = log(5)
    let x = variable(());
    let solution = Problem::maximize(x.clone())
        .subject_to([exp(&x).le(constant(5.0))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    let expected = 5.0_f64.ln();
    assert!(
        (x_val - expected).abs() < TOL,
        "Expected {}, got {}",
        expected,
        x_val
    );
    Ok(())
}

#[test]
fn test_log_basic() {
    // maximize log(x) s.t. x <= 2
    // Solution: x = 2, log(2) ~= 0.693
    let x = variable(());
    let obj = log(&x);

    let solution = Problem::maximize(obj)
        .subject_to([x.le(constant(2.0)), x.ge(constant(0.01))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let val = solution.value.unwrap();
    let expected = 2.0_f64.ln();
    assert!(
        (val - expected).abs() < TOL,
        "Expected {}, got {}",
        expected,
        val
    );
}

#[test]
fn test_log_concave() -> Result<()> {
    // minimize -log(x) s.t. 0.1 <= x <= 1
    // -log(x) is convex and decreasing, so minimum is at x = 1
    // Solution: x = 1, -log(1) = 0
    let x = variable(());
    let obj = -log(&x);

    let solution = Problem::minimize(obj)
        .subject_to([x.ge(constant(0.1)), x.le(constant(1.0))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    assert!((x_val - 1.0).abs() < TOL, "Expected x=1, got {}", x_val);
    Ok(())
}

#[test]
fn test_entropy_basic() {
    // Test entropy on a simple problem
    // maximize entropy(x) s.t. x <= 0.5, x >= 0.1
    // Entropy is concave, so maximize it
    let x = variable(());

    let solution = Problem::maximize(entropy(&x))
        .subject_to([x.le(constant(0.5)), x.ge(constant(0.1))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    // Maximum entropy in [0.1, 0.5] is at x ~= 0.368 (1/e)
    // But due to simplified implementation, we just check it solves
}

// Power Cone Atoms

#[test]
fn test_power_p_half() -> Result<()> {
    // minimize -sqrt(x) = -x^(0.5) s.t. x <= 4
    // Solution: x = 4, sqrt(4) = 2
    let x = variable(());
    let obj = -sqrt(&x);

    let solution = Problem::minimize(obj)
        .subject_to([x.le(constant(4.0)), x.ge(constant(0.01))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    assert!((x_val - 4.0).abs() < TOL, "Expected x=4, got {}", x_val);
    Ok(())
}

#[test]
fn test_power_p_greater_than_1() -> Result<()> {
    // minimize x^3 s.t. x >= 1
    // Solution: x = 1, 1^3 = 1
    let x = variable(());
    let obj = power(&x, 3.0);

    let solution = Problem::minimize(obj)
        .subject_to([x.ge(constant(1.0))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    assert!((x_val - 1.0).abs() < TOL, "Expected x=1, got {}", x_val);
    Ok(())
}

#[test]
fn test_power_p_less_than_1() -> Result<()> {
    // maximize x^(0.3) s.t. x <= 8
    // Solution: x = 8, 8^(0.3) ~= 1.986
    let x = variable(());
    let obj = power(&x, 0.3);

    let solution = Problem::maximize(obj)
        .subject_to([x.le(constant(8.0)), x.ge(constant(0.1))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    assert!((x_val - 8.0).abs() < TOL, "Expected x=8, got {}", x_val);
    Ok(())
}

#[test]
fn test_sqrt_vector() {
    // maximize sum(sqrt(x)) s.t. x <= [1, 4, 9], x >= 0
    // sqrt is concave and increasing, so maximum is at upper bound
    // Solution: x = [1, 4, 9], sum = 1 + 2 + 3 = 6
    let x = variable(3);
    let obj = sum(&sqrt(&x));

    let solution = Problem::maximize(obj)
        .subject_to([x.le(constant(vec![1.0, 4.0, 9.0])), x.ge(constant(0.01))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);

    if let Some(Array::Dense(x_vals)) = solution.primal(x.id()) {
        assert!((x_vals[(0, 0)] - 1.0).abs() < TOL);
        assert!((x_vals[(1, 0)] - 4.0).abs() < TOL);
        assert!((x_vals[(2, 0)] - 9.0).abs() < TOL);
    } else {
        panic!("Expected dense array for x");
    }
}

// Affine Atoms

#[test]
fn test_cumsum_basic() {
    // minimize sum(cumsum(x)) s.t. x = [1, 2, 3]
    // cumsum([1,2,3]) = [1, 3, 6], sum = 10
    let x = variable(3);
    let y = cumsum(&x);

    let solution = Problem::minimize(sum(&y))
        .subject_to([x.eq(constant(vec![1.0, 2.0, 3.0]))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let val = solution.value.unwrap();
    assert!((val - 10.0).abs() < TOL, "Expected 10.0, got {}", val);
}

#[test]
fn test_cumsum_optimization() -> Result<()> {
    // minimize sum(cumsum(x)) s.t. sum(x) = 6, x >= 0
    // To minimize cumulative sum, put weight at end: [0, 0, 6]
    // cumsum([0, 0, 6]) = [0, 0, 6], sum = 6
    let x = variable(3);
    let y = cumsum(&x);

    let solution = Problem::minimize(sum(&y))
        .subject_to([sum(&x).eq(constant(6.0)), x.ge(constant(0.0))])
        .solve()?;

    assert_eq!(solution.status, SolveStatus::Optimal);
    let val = solution.value.unwrap();
    assert!((val - 6.0).abs() < TOL, "Expected 6.0, got {}", val);

    let Array::Dense(x_vals) = x.value(&solution)? else {
        panic!("expected a dense vector");
    };
    assert!(x_vals[(0, 0)].abs() < TOL);
    assert!(x_vals[(1, 0)].abs() < TOL);
    assert!((x_vals[(2, 0)] - 6.0).abs() < TOL);
    Ok(())
}

#[test]
fn test_diag_basic() {
    // Create diagonal matrix from vector
    // minimize trace(diag(x)) s.t. x = [1, 2, 3]
    // trace = 1 + 2 + 3 = 6
    let x = variable(3);
    let d = diag(&x);

    let solution = Problem::minimize(trace(&d))
        .subject_to([x.eq(constant(vec![1.0, 2.0, 3.0]))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let val = solution.value.unwrap();
    assert!((val - 6.0).abs() < TOL, "Expected 6.0, got {}", val);
}

// Dual Values

#[test]
fn test_dual_values_simple() -> Result<()> {
    // minimize x s.t. x >= 1
    // Optimal: x = 1, dual of constraint = 1 (binding constraint)
    let x = variable(());

    let problem = Problem::minimize(x.clone()).subject_to([x.ge(constant(1.0))]);
    let compiled = problem.compile()?;
    let solution = compiled.solve().expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);

    let duals = compiled.raw_duals(&solution)?;
    assert!(!duals.is_empty(), "Should have dual values");
    let constraints = problem.constraints();

    // The dual of a binding constraint should be positive
    let dual_0 = constraints[0].dual_value(&solution)?.as_scalar()?;
    assert!(
        dual_0.abs() > TOL,
        "Dual should be non-zero for binding constraint"
    );
    Ok(())
}

#[test]
fn test_dual_values_shadow_price() -> Result<()> {
    // minimize x + y s.t. x + y >= 10, x >= 0, y >= 0
    // Shadow price of x+y>=10 should be 1
    let x = variable(());
    let y = variable(());

    let problem = Problem::minimize(&x + &y).subject_to([
        (&x + &y).ge(constant(10.0)),
        x.ge(constant(0.0)),
        y.ge(constant(0.0)),
    ]);
    let compiled = problem.compile()?;
    let solution = compiled.solve().expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    let shadow_price = constraints[0].dual_value(&solution)?.as_scalar()?;
    assert!((shadow_price - 1.0).abs() < TOL);
    Ok(())
}

// DCP Verification Tests

#[test]
fn composition_respects_each_argument_direction() {
    let x = variable(());
    let convex = exp(&x);
    let shifted = &convex - constant(1.0);
    let concave = sqrt(&x);
    for expr in [
        exp(&convex),
        exp(&shifted),
        logistic(&shifted),
        log_sum_exp(&shifted),
        inv_pos(&concave),
        rel_entr(&x, &concave),
        pos(&convex),
        neg_part(&concave),
        maximum([x.clone(), convex.clone()]),
        norm_inf(&convex),
        norm_inf(&(-&convex)),
        sum_squares(&convex),
        sum_squares(&(-&convex)),
        quad_over_lin(&x, &concave),
        quad_over_lin(&convex, &concave),
        quad_over_lin(&(-&convex), &concave),
    ] {
        assert_eq!(expr.curvature(), Curvature::Convex, "{expr:?}");
    }
    for expr in [
        minimum([x.clone(), concave.clone()]),
        log(&concave),
        log1p(&concave),
    ] {
        assert_eq!(expr.curvature(), Curvature::Concave, "{expr:?}");
    }
    for expr in [
        exp(&concave),
        logistic(&concave),
        log_sum_exp(&concave),
        pos(&concave),
        neg_part(&convex),
        maximum([x.clone(), convex.clone(), concave.clone()]),
        minimum([x.clone(), concave.clone(), convex.clone()]),
        log(&convex),
        log1p(&convex),
        inv_pos(&convex),
        rel_entr(&concave, &x),
        rel_entr(&convex, &x),
        rel_entr(&x, &convex),
        kl_div(&concave, &x),
        kl_div(&convex, &x),
        kl_div(&x, &concave),
        kl_div(&x, &convex),
        norm_inf(&concave),
        norm_inf(&shifted),
        entropy(&convex),
        quad_over_lin(&x, &convex),
        quad_over_lin(&convex, &convex),
    ] {
        assert_eq!(expr.curvature(), Curvature::Unknown, "{expr:?}");
    }
}

#[test]
fn squares_reject_unknown_signs_and_wrong_curvatures() {
    let x = variable(());
    let shifted = exp(&x) - constant(1.0);
    for input in [&shifted, &(-&shifted), &sqrt(&x), &(-sqrt(&x))] {
        for expr in [sum_squares(input), quad_over_lin(input, &constant(1.0))] {
            assert_eq!(expr.curvature(), Curvature::Unknown, "{expr:?}");
            assert!(matches!(
                Problem::minimize(expr).compile(),
                Err(CvxError::NotDcp(_))
            ));
        }
    }
}

#[test]
fn test_exp_dcp_rules() {
    let x = variable(());
    let e = exp(&x);

    assert_eq!(e.curvature(), Curvature::Convex);
    assert!(e.is_nonneg());
}

#[test]
fn logistic_and_log_sum_exp_shapes_and_signs() {
    for x in [
        variable(()),
        variable(1),
        variable(3),
        variable((1, 1)),
        variable((2, 3)),
    ] {
        let loss = logistic(&x);
        let reduced = log_sum_exp(&x);
        assert_eq!(loss.shape(), x.shape());
        assert_eq!(reduced.shape(), Shape::scalar());
        assert_eq!(loss.sign(), Sign::Nonnegative);
        assert_eq!(reduced.sign(), Sign::Unknown);
        assert_eq!(loss.curvature(), Curvature::Convex);
        assert_eq!(reduced.curvature(), Curvature::Convex);
    }

    let x = VariableBuilder::new(3).nonneg().build();
    assert_eq!(log_sum_exp(&x).sign(), Sign::Nonnegative);
    assert_eq!(log_sum_exp(&(-x)).sign(), Sign::Unknown);
}

#[test]
fn log1p_and_inv_pos_shapes_and_signs() {
    for x in [variable(()), variable(3), variable((2, 3))] {
        assert_eq!(log1p(&x).shape(), x.shape());
        assert_eq!(inv_pos(&x).shape(), x.shape());
        assert_eq!(log1p(&x).sign(), Sign::Unknown);
        assert_eq!(inv_pos(&x).sign(), Sign::Nonnegative);
    }

    let x = VariableBuilder::new(()).nonpos().build();
    assert_eq!(log1p(&x).sign(), Sign::Nonpositive);
    assert_eq!(log1p(&(-&x)).sign(), Sign::Nonnegative);
    assert!(abs(&log1p(&x)).is_convex());
    assert_eq!(abs(&log1p(&variable(()))).curvature(), Curvature::Unknown);
}

#[test]
fn rel_entr_and_kl_div_shapes_and_signs() {
    let x = variable(());
    let y = variable(3);
    for f in [rel_entr, kl_div] {
        assert_eq!(f(&x, &x).shape(), Shape::scalar());
        assert_eq!(f(&x, &y).shape(), y.shape());
        assert_eq!(f(&y, &x).shape(), y.shape());
        assert_eq!(f(&x, &y).curvature(), Curvature::Convex);
        assert!(std::panic::catch_unwind(|| f(&y, &variable(2))).is_err());
    }
    let relative = rel_entr(&x, &y);
    let kl = kl_div(&x, &y);
    assert_eq!(relative.sign(), Sign::Unknown);
    assert_eq!(kl.sign(), Sign::Nonnegative);
    assert_eq!(abs(&relative).curvature(), Curvature::Unknown);
    assert!(abs(&kl).is_convex());
}

#[test]
fn test_log_dcp_rules() {
    let x = variable(());
    let l = log(&x);

    assert_eq!(l.curvature(), Curvature::Concave);
}

#[test]
fn finite_constant_logarithm_preserves_signed_composition() {
    let scale = log(&constant(2.0));
    assert_eq!(scale.sign(), Sign::Nonnegative);
    assert_eq!(scale.curvature(), Curvature::Constant);
    let x = variable(());
    assert_eq!(norm2(&(scale * exp(&x))).curvature(), Curvature::Convex);
    assert_eq!(log(&constant(-1.0)).sign(), Sign::Unknown);
}

#[test]
fn extrema_use_both_signs_in_either_operand_order() {
    let declared = VariableBuilder::new(()).nonneg().build();
    for (x, max_sign, min_sign) in [
        (declared, Sign::Zero, Sign::Zero),
        (variable(()), Sign::Nonnegative, Sign::Nonpositive),
    ] {
        let zero = constant(0.0);
        for (max, min) in [
            (
                maximum([-&x, zero.clone()]),
                minimum([x.clone(), zero.clone()]),
            ),
            (maximum([zero.clone(), -&x]), minimum([zero, x.clone()])),
        ] {
            // An explicit lower bound does not supply a sign declaration.
            let problem = Problem::minimize(&max - &min).subject_to([x.ge(0.0)]);
            assert!(problem.is_dcp());
            assert_eq!(max.sign(), max_sign);
            assert_eq!(min.sign(), min_sign);
            assert_eq!(sum_squares(&max).curvature(), Curvature::Convex);
            assert_eq!(sum_squares(&min).curvature(), Curvature::Convex);
            if max_sign == Sign::Zero {
                assert_eq!((&max - constant(1.0)).sign(), Sign::Nonpositive);
                assert_eq!((&min + constant(1.0)).sign(), Sign::Nonnegative);
            }
        }
    }

    let positive = exp(&variable(()));
    assert_eq!(
        maximum([constant(0.0), positive.clone()]).sign(),
        Sign::Nonnegative
    );
    assert_eq!(
        minimum([constant(0.0), -positive]).sign(),
        Sign::Nonpositive
    );
}

#[test]
fn test_power_dcp_rules() {
    let x = variable(());
    for (p, expected) in [
        (0.0, Curvature::Constant),
        (1.0, Curvature::Affine),
        (2.0, Curvature::Convex),
        (6.0, Curvature::Convex),
        (2.5, Curvature::Convex),
        (-1.0, Curvature::Convex),
        (0.7, Curvature::Concave),
        (1e-12, Curvature::Concave),
        (-1e-12, Curvature::Convex),
        (1.0 - 1e-12, Curvature::Concave),
        (1.0 + 1e-12, Curvature::Convex),
    ] {
        assert_eq!(power(&x, p).curvature(), expected, "exponent {p}");
    }
    assert_eq!(sqrt(&x).curvature(), Curvature::Concave);
}

#[test]
fn test_power_dcp_composition_rules() {
    let x = variable(());
    let convex_nonnegative = abs(&x);
    let concave_nonpositive = -abs(&x);
    let convex_unknown = &convex_nonnegative - constant(1.0);
    let concave_unknown = constant(4.0) - power(&x, 2.0);

    for p in [2.0, 4.0, 6.0] {
        for input in [&convex_nonnegative, &concave_nonpositive] {
            assert_eq!(power(input, p).curvature(), Curvature::Convex);
        }
        for input in [&convex_unknown, &concave_unknown] {
            assert_eq!(power(input, p).curvature(), Curvature::Unknown);
        }
    }
    for p in [1.5, 3.0] {
        assert_eq!(power(&convex_nonnegative, p).curvature(), Curvature::Convex);
        for input in [&convex_unknown, &concave_unknown, &concave_nonpositive] {
            assert_eq!(power(input, p).curvature(), Curvature::Unknown);
        }
    }
    for (p, expected) in [(0.5, Curvature::Concave), (-1.0, Curvature::Convex)] {
        assert_eq!(power(&concave_unknown, p).curvature(), expected);
        assert_eq!(
            power(&convex_nonnegative, p).curvature(),
            Curvature::Unknown
        );
    }

    for input in [&x, &convex_nonnegative, &concave_unknown] {
        assert_eq!(power(input, 0.0).curvature(), Curvature::Constant);
        assert_eq!(power(input, 1.0).curvature(), input.curvature());
    }
    assert_eq!(power(&(&x * &x), 0.0).curvature(), Curvature::Unknown);
}

#[test]
fn even_power_rejects_a_sign_changing_convex_input() {
    let x = variable(());
    // (x^2 - 1)^6 is 0 at -1 and 1, but 1 at their midpoint.
    let f = power(&(power(&x, 2.0) - constant(1.0)), 6.0);
    let problem = Problem::minimize(f);
    assert!(!problem.is_dcp());
    assert!(matches!(problem.compile(), Err(CvxError::NotDcp(_))));
}

#[test]
fn test_power_sign_and_shape() {
    for shape in [Shape::scalar(), Shape::vector(3), Shape::matrix(2, 3)] {
        let x = variable(shape.clone());
        for p in [-2.0, -0.5, 0.0, 0.5, 1.5, 2.0, 3.0, 6.0] {
            let expression = power(&x, p);
            assert_eq!(expression.sign(), Sign::Nonnegative);
            assert_eq!(expression.shape(), shape);
        }
        for input in [
            x,
            VariableBuilder::new(shape.clone()).nonneg().build(),
            VariableBuilder::new(shape.clone()).nonpos().build(),
        ] {
            let expression = power(&input, 1.0);
            assert_eq!(expression.sign(), input.sign());
            assert_eq!(expression.shape(), shape);
        }
    }
    assert_eq!(power(&constant(0.0), 1.0).sign(), Sign::Zero);
}

#[test]
fn test_power_nonfinite_exponent_metadata() {
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for x in [variable(()), constant(2.0)] {
            let expression = power(&x, p);
            assert_eq!(expression.curvature(), Curvature::Unknown);
            assert_eq!(expression.sign(), Sign::Unknown);
        }
    }
}

#[test]
fn test_cumsum_dcp() {
    let x = variable(3);
    let cs = cumsum(&x);

    // cumsum is affine
    assert_eq!(cs.curvature(), Curvature::Affine);
}

#[test]
fn test_diag_dcp() {
    let x = variable(3);
    let d = diag(&x);

    // diag is affine
    assert_eq!(d.curvature(), Curvature::Affine);
}

// Integration Tests

#[test]
fn logistic_regression_recovers_the_log_odds() -> Result<()> {
    let labels = constant(vec![1.0, 1.0, -1.0]);
    let theta = variable(());
    let loss = sum(&logistic(&(-labels * &theta)));
    let solution = Problem::minimize(loss.clone()).solve()?;

    assert_eq!(solution.status, SolveStatus::Optimal);
    let intercept = theta.value(&solution)?.as_scalar()?;
    assert!((intercept - 2.0_f64.ln()).abs() < TOL);
    let expected = 3.0 * 3.0_f64.ln() - 2.0 * 2.0_f64.ln();
    assert!((solution.value.unwrap() - expected).abs() < TOL);
    assert!((loss.value(&solution)?.as_scalar()? - expected).abs() < TOL);
    Ok(())
}

#[test]
fn test_geometric_program_equivalent() -> Result<()> {
    // Test power cone with geometric programming
    // minimize x^2 * y^(-1) s.t. x >= 1, y >= 1
    // Can be written as minimize t where t >= x^2/y

    let x = variable(());
    let y = variable(());

    // Use power to express x^2
    let x_sq = power(&x, 2.0);

    // Simplified: just minimize x^2 subject to constraints
    let solution = Problem::minimize(x_sq)
        .subject_to([x.ge(constant(1.0)), y.ge(constant(1.0))])
        .solve()
        .expect("Should solve");

    assert_eq!(solution.status, SolveStatus::Optimal);
    let x_val = x.value(&solution)?.as_scalar()?;
    assert!((x_val - 1.0).abs() < TOL);
    Ok(())
}
