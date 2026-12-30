/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sign-dependent composition of absolute value and norms.

use cvxrust::prelude::*;

fn check_compositions(x: &Expr, outer: fn(&Expr) -> Expr) {
    for input in [x.clone(), exp(x), -exp(x)] {
        let expr = outer(&input);
        assert_eq!(expr.curvature(), Curvature::Convex, "{expr:?} on {input:?}");
        assert!(Problem::minimize(expr).is_dcp());
    }

    for input in [exp(x) - constant(1.0), sqrt(x), -sqrt(x)] {
        let expr = outer(&input);
        assert_eq!(
            expr.curvature(),
            Curvature::Unknown,
            "{expr:?} on {input:?}"
        );
        let problem = Problem::minimize(expr);
        assert!(!problem.is_dcp());
        assert!(matches!(problem.compile(), Err(CvxError::NotDcp(_))));
    }
}

#[test]
fn absolute_value_and_norms_use_the_argument_sign() {
    check_compositions(&variable(()), abs);

    let x = variable(2);
    check_compositions(&x, norm1);
    check_compositions(&x, norm2);
    check_compositions(&x, norm_inf);

    let matrix = variable((2, 3));
    check_compositions(&matrix, norm_fro);
    check_compositions(&matrix, |m| norm(m, 1.0));
    check_compositions(&matrix, |m| norm(m, f64::INFINITY));
}

#[test]
fn absolute_value_of_negative_square_and_logarithms() {
    let x = variable(());
    assert_eq!(abs(&(-power(&x, 2.0))).curvature(), Curvature::Convex);
    assert_eq!(abs(&log(&x)).curvature(), Curvature::Unknown);
    assert_eq!(abs(&(-log(&x))).curvature(), Curvature::Unknown);
}
