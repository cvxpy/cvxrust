/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Exponent classes shared by power analysis and canonicalization.

use crate::atoms::ElementwiseDomain;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PowerKind {
    Zero,
    Identity,
    Even,
    Convex,
    Concave,
    Negative,
}

impl PowerKind {
    pub(crate) fn classify(p: f64) -> Option<Self> {
        if !p.is_finite() {
            None
        } else if p == 0.0 {
            Some(Self::Zero)
        } else if p == 1.0 {
            Some(Self::Identity)
        } else if p >= 2.0 && p % 2.0 == 0.0 {
            Some(Self::Even)
        } else if p > 1.0 {
            Some(Self::Convex)
        } else if p > 0.0 {
            Some(Self::Concave)
        } else {
            Some(Self::Negative)
        }
    }

    pub(crate) fn domain(self) -> ElementwiseDomain {
        match self {
            Self::Zero | Self::Identity | Self::Even => ElementwiseDomain::Real,
            Self::Convex | Self::Concave => ElementwiseDomain::Nonnegative,
            Self::Negative => ElementwiseDomain::Positive,
        }
    }
}
