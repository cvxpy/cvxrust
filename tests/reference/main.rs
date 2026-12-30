/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Scalar minimizations with x >= 0. See generate.py to refresh the cases.

use approx::{assert_abs_diff_eq, assert_relative_eq};
use cvxrust::prelude::*;
use nalgebra::DMatrix;

fn model(name: &str) -> (Expr, Expr) {
    if let Some((outer, inner)) = name.split_once('/') {
        let (x, apply): (Expr, fn(&Expr) -> Expr) = match outer {
            "abs" => (variable(()), abs),
            "norm1" => (variable(2), norm1),
            "norm2" => (variable(2), norm2),
            "norm_inf" => (variable(2), norm_inf),
            "fro" => (variable((2, 3)), norm_fro),
            "induced1" => (variable((2, 3)), |x| norm(x, 1.0)),
            "induced_inf" => (variable((2, 3)), |x| norm(x, f64::INFINITY)),
            _ => panic!("unknown outer function {outer}"),
        };
        let arg = match inner {
            "x" => x.clone(),
            "exp" => exp(&x),
            "-exp" => -exp(&x),
            "shift" => exp(&x) - constant(1.0),
            "sqrt" => sqrt(&x),
            "-sqrt" => -sqrt(&x),
            _ => panic!("unknown argument {inner}"),
        };
        return (x, apply(&arg));
    }

    let x = variable(());
    let objective = match name {
        "nested_exp" => exp(&exp(&x)),
        "squares_exp" => sum_squares(&exp(&x)),
        "squares_neg_exp" => sum_squares(&(-exp(&x))),
        "ratio_exp" => quad_over_lin(&exp(&x), &constant(1.0)),
        "ratio_neg_exp" => quad_over_lin(&(-exp(&x)), &constant(1.0)),
        "maximum" => maximum([&x + constant(1.0), -&x]),
        "power" => power(&(&x + constant(1.0)), 2.0),
        "ratio" => quad_over_lin(&(&x + constant(1.0)), &constant(2.0)),
        "log" => -log(&(constant(1.0) - &x)),
        "domain" => -log(&(constant(-1.0) - &x)),
        "cumulative_sum" => {
            let matrix = variable((2, 3));
            let offset = DMatrix::from_row_slice(2, 3, &[1., 2., 3., 4., 5., 6.]);
            let entries = flatten(&(&matrix + constant(offset)));
            return (matrix, sum(&cumsum(&entries)));
        }
        _ => panic!("unknown model {name}"),
    };
    (x, objective)
}

#[test]
fn shared_reference_cases() -> Result<()> {
    let mut cases = include_str!("cases.txt").lines().skip(1).peekable();
    assert!(cases.peek().is_some(), "missing reference cases");
    for row in cases {
        let columns: Vec<_> = row.split_ascii_whitespace().collect();
        let &[name, sign, curvature, status, ref numbers @ ..] = columns.as_slice() else {
            panic!("invalid row {row}");
        };
        let (x, objective) = model(name);
        let bound = x.ge(0.0);
        let problem = Problem::minimize(objective.clone()).subject_to([bound.clone()]);
        assert_eq!(objective.shape(), Shape::scalar(), "{name}");
        let expected_sign = match sign {
            "UNKNOWN" => Sign::Unknown,
            "NONNEGATIVE" => Sign::Nonnegative,
            _ => panic!("invalid sign {sign}"),
        };
        let expected_curvature = match curvature {
            "AFFINE" => Curvature::Affine,
            "CONVEX" => Curvature::Convex,
            "UNKNOWN" => Curvature::Unknown,
            _ => panic!("invalid curvature {curvature}"),
        };
        assert_eq!(objective.sign(), expected_sign, "{name}");
        assert_eq!(objective.curvature(), expected_curvature, "{name}");
        assert_eq!(problem.is_dcp(), status != "rejected", "{name}");
        if status == "rejected" {
            continue;
        }
        let solution = problem.solve()?;
        if status == "infeasible" {
            assert_eq!(solution.status, SolveStatus::Infeasible, "{name}");
            continue;
        }
        assert_eq!(status, "optimal", "{name}");
        assert_eq!(solution.status, SolveStatus::Optimal, "{name}");
        let expected = numbers[0].parse::<f64>().unwrap();
        assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-6);
        assert_abs_diff_eq!(
            objective.value(&solution)?.as_scalar()?,
            expected,
            epsilon = 1e-6
        );
        if numbers.len() > 1 {
            // Bound multipliers follow column-major order.
            let dual = bound.dual_value(&solution)?;
            assert_eq!(numbers.len() - 1, dual.size(), "{name}");
            let rows = x.shape().rows();
            for (i, d) in numbers[1..].iter().enumerate() {
                let expected = d.parse::<f64>().unwrap();
                assert_relative_eq!(
                    dual[(i % rows, i / rows)],
                    expected,
                    epsilon = 1e-4,
                    max_relative = 1e-4
                );
            }
        }
    }
    Ok(())
}
