/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! DCP composition after checking atom-specific input restrictions.

use super::{Curvature, Sign, monotonicity::Monotonicity};

#[derive(Clone, Copy)]
pub(crate) enum Composition {
    Convex,
    Concave,
}

impl Composition {
    pub fn accepts(self, input: Curvature, direction: Monotonicity) -> bool {
        if input.is_affine() {
            return true;
        }
        let (increasing, decreasing) = match self {
            Self::Convex => (Curvature::Convex, Curvature::Concave),
            Self::Concave => (Curvature::Concave, Curvature::Convex),
        };
        (direction.nondecreasing && input == increasing)
            || (direction.nonincreasing && input == decreasing)
    }

    pub fn apply(self, inputs: impl IntoIterator<Item = (Curvature, Monotonicity)>) -> Curvature {
        if !inputs.into_iter().all(|(c, m)| self.accepts(c, m)) {
            return Curvature::Unknown;
        }
        match self {
            Self::Convex => Curvature::Convex,
            Self::Concave => Curvature::Concave,
        }
    }
}

/// A convex function increasing in the absolute value of each entry.
pub(crate) fn signed_convex(input: Curvature, sign: impl FnOnce() -> Sign) -> Curvature {
    match input {
        Curvature::Constant | Curvature::Affine => Curvature::Convex,
        Curvature::Unknown => Curvature::Unknown,
        Curvature::Convex | Curvature::Concave => {
            Composition::Convex.apply([(input, Monotonicity::signed(sign()))])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composition_checks_each_argument() {
        let inc = Monotonicity::INCREASING;
        let dec = Monotonicity::DECREASING;
        let args = [(Curvature::Convex, inc), (Curvature::Concave, dec)];
        assert_eq!(Composition::Convex.apply(args), Curvature::Convex);
        assert_eq!(Composition::Concave.apply(args), Curvature::Unknown);
        let args = [(Curvature::Convex, dec), (Curvature::Concave, inc)];
        assert_eq!(Composition::Concave.apply(args), Curvature::Concave);
        assert_eq!(
            Composition::Convex.apply([args[1], args[0]]),
            Curvature::Unknown
        );
        let mixed = [(Curvature::Affine, inc), (Curvature::Unknown, dec)];
        assert_eq!(Composition::Convex.apply(mixed), Curvature::Unknown);
        assert_eq!(Composition::Concave.apply(mixed), Curvature::Unknown);
    }

    #[test]
    fn signed_composition_only_queries_sign_for_nonlinear_inputs() {
        for c in [Curvature::Constant, Curvature::Affine] {
            assert_eq!(signed_convex(c, || unreachable!()), Curvature::Convex);
        }
        assert_eq!(
            signed_convex(Curvature::Unknown, || unreachable!()),
            Curvature::Unknown
        );
    }
}
