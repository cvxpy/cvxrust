/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise monotonicity in one argument with the others held fixed.

use super::Sign;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Monotonicity {
    pub nondecreasing: bool,
    pub nonincreasing: bool,
}

impl Monotonicity {
    pub const NEITHER: Self = Self {
        nondecreasing: false,
        nonincreasing: false,
    };
    pub const INCREASING: Self = Self {
        nondecreasing: true,
        nonincreasing: false,
    };
    pub const DECREASING: Self = Self {
        nondecreasing: false,
        nonincreasing: true,
    };

    /// For functions of absolute values, zero permits both directions.
    pub fn signed(sign: Sign) -> Self {
        Self {
            nondecreasing: sign.is_nonneg(),
            nonincreasing: sign.is_nonpos(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_directions_are_independent() {
        for (sign, increasing, decreasing) in [
            (Sign::Nonnegative, true, false),
            (Sign::Nonpositive, false, true),
            (Sign::Zero, true, true),
            (Sign::Unknown, false, false),
        ] {
            let rule = Monotonicity::signed(sign);
            assert_eq!(rule.nondecreasing, increasing);
            assert_eq!(rule.nonincreasing, decreasing);
        }
    }
}
