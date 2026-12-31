/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! DCP composition after checking atom-specific input restrictions.

use super::{Curvature, Sign};
use crate::atoms::Atom;
use crate::expr::Expr;

/// Check input restrictions before computing intrinsic curvature. For a
/// quadratic form, that avoids factoring a matrix for an invalid input.
pub(crate) fn compose<A: Atom + ?Sized>(
    atom: &A,
    inputs: &[Curvature],
    sign: &mut dyn FnMut(&Expr) -> Sign,
) -> Curvature {
    if inputs
        .iter()
        .enumerate()
        .any(|(i, c)| *c == Curvature::Unknown || (atom.requires_affine(i) && !c.is_affine()))
    {
        return Curvature::Unknown;
    }
    let outer = atom.curvature();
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
        let m = atom.monotonicity(i, sign);
        if !(m.nondecreasing && input == increasing || m.nonincreasing && input == decreasing) {
            return Curvature::Unknown;
        }
    }
    outer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{Norm2, ShapeRule};
    use crate::canon::canonicalizer::{CanonArgs, CanonContext, CanonExpr, Canonicalize};
    use crate::dcp::{Request, monotonicity::Monotonicity, sign::SignRule};
    use crate::expr::eval::{Operand, Values};
    use crate::expr::variable;
    use Curvature::*;

    // Omit properties that composition must never query for the given inputs.
    struct Probe<'a> {
        outer: Option<Curvature>,
        directions: &'a [Monotonicity],
        affine_input: Option<usize>,
    }

    impl Atom for Probe<'_> {
        fn requires_affine(&self, index: usize) -> bool {
            self.affine_input == Some(index)
        }

        fn curvature(&self) -> Curvature {
            self.outer.expect("unexpected intrinsic curvature query")
        }

        fn monotonicity(&self, i: usize, _: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity {
            self.directions[i]
        }

        fn args(&self) -> &[Expr] {
            unreachable!()
        }

        fn name(&self) -> &'static str {
            "probe"
        }

        fn shape(&self) -> ShapeRule<'_> {
            unreachable!()
        }

        fn sign(&self) -> Request<Sign, SignRule> {
            unreachable!()
        }

        fn numeric(&self, _: &mut Values<'_>) -> crate::Result<Operand> {
            unreachable!()
        }
    }

    impl Canonicalize for Probe<'_> {
        fn canonicalize(&self, _: &mut CanonContext<'_>, _: CanonArgs<'_>) -> CanonExpr {
            unreachable!()
        }
    }

    fn check(atom: &dyn Atom, inputs: &[Curvature]) -> Curvature {
        atom.compose(inputs, &mut |_| panic!("unexpected sign query"))
    }

    #[test]
    fn composition_checks_each_argument() {
        let inc = Monotonicity::INCREASING;
        let dec = Monotonicity::DECREASING;
        for (outer, directions, expected) in [
            (Convex, [inc, dec], Convex),
            (Concave, [inc, dec], Unknown),
            (Concave, [dec, inc], Concave),
            (Convex, [dec, inc], Unknown),
            (Convex, [inc, inc], Unknown),
            (Concave, [dec, dec], Unknown),
        ] {
            let atom = Probe {
                outer: Some(outer),
                directions: &directions,
                affine_input: None,
            };
            assert_eq!(check(&atom, &[Convex, Concave]), expected);
        }
    }

    #[test]
    fn input_restrictions_precede_intrinsic_curvature_and_monotonicity() {
        let atom = Probe {
            outer: None,
            directions: &[],
            affine_input: Some(1),
        };
        for input in [Convex, Concave, Unknown] {
            assert_eq!(check(&atom, &[Convex, input]), Unknown);
        }
        assert_eq!(check(&atom, &[Unknown, Affine]), Unknown);
    }

    #[test]
    fn affine_inputs_skip_monotonicity_and_sign_queries() {
        let atom = Probe {
            outer: Some(Convex),
            directions: &[],
            affine_input: None,
        };
        assert_eq!(check(&atom, &[Affine, Constant]), Convex);
        assert_eq!(check(&Norm2(variable(2)), &[Affine]), Convex);
    }
}
