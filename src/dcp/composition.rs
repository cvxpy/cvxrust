/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! DCP composition after checking atom-specific input restrictions.

use super::{Curvature, monotonicity::Monotonicity};

/// Check input restrictions before computing intrinsic curvature. For a
/// quadratic form, that avoids factoring a matrix for an invalid input.
pub(crate) fn compose(
    inputs: &[Curvature],
    requires_affine: impl Fn(usize) -> bool,
    curvature: impl FnOnce() -> Curvature,
    mut direction: impl FnMut(usize) -> Monotonicity,
) -> Curvature {
    if inputs
        .iter()
        .enumerate()
        .any(|(i, c)| *c == Curvature::Unknown || (requires_affine(i) && !c.is_affine()))
    {
        return Curvature::Unknown;
    }
    let outer = curvature();
    let (increasing, decreasing) = match outer {
        Curvature::Convex => (Curvature::Convex, Curvature::Concave),
        Curvature::Concave => (Curvature::Concave, Curvature::Convex),
        // Order-preserving affine operations preserve their input curvature.
        Curvature::Affine => return inputs[0],
        _ => return outer,
    };
    for (i, &input) in inputs.iter().enumerate() {
        if input.is_affine() {
            continue;
        }
        let m = direction(i);
        if !(m.nondecreasing && input == increasing || m.nonincreasing && input == decreasing) {
            return Curvature::Unknown;
        }
    }
    outer
}

#[cfg(test)]
mod tests {
    use super::*;
    use Curvature::*;

    #[test]
    fn composition_checks_each_argument() {
        let inc = Monotonicity::INCREASING;
        let dec = Monotonicity::DECREASING;
        let check = |outer, directions: [Monotonicity; 2]| {
            compose(&[Convex, Concave], |_| false, || outer, |i| directions[i])
        };
        assert_eq!(check(Convex, [inc, dec]), Convex);
        assert_eq!(check(Concave, [inc, dec]), Unknown);
        assert_eq!(check(Concave, [dec, inc]), Concave);
        assert_eq!(check(Convex, [dec, inc]), Unknown);
    }

    #[test]
    fn invalid_inputs_skip_intrinsic_curvature_and_sign_queries() {
        for input in [Convex, Concave, Unknown] {
            assert_eq!(
                compose(&[input], |_| true, || unreachable!(), |_| unreachable!()),
                Unknown
            );
        }
        assert_eq!(
            compose(
                &[Affine, Constant],
                |_| false,
                || Convex,
                |_| unreachable!()
            ),
            Convex
        );
    }
}
