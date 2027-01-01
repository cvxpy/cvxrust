/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sign tracking for DCP (Disciplined Convex Programming).
//!
//! This module tracks whether expressions are non-negative, non-positive,
//! or have unknown sign. Sign information is used in DCP composition rules.

use super::analysis::{Analysis, Request};
use crate::expr::power::PowerKind;
use crate::expr::semidefinite::{self, Definiteness};
use crate::expr::{Expr, ExprKind};

/// Sign of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sign {
    /// Expression is always `>= 0`.
    Nonnegative,
    /// Expression is always `<= 0`.
    Nonpositive,
    /// Expression is always `== 0`.
    Zero,
    /// Sign is unknown.
    Unknown,
}

impl Sign {
    /// Check if the sign is non-negative (`>= 0`).
    pub fn is_nonneg(self) -> bool {
        matches!(self, Sign::Nonnegative | Sign::Zero)
    }

    /// Check if the sign is non-positive (`<= 0`).
    pub fn is_nonpos(self) -> bool {
        matches!(self, Sign::Nonpositive | Sign::Zero)
    }

    /// Check if the sign is zero.
    pub fn is_zero(self) -> bool {
        matches!(self, Sign::Zero)
    }

    /// Negate the sign.
    pub fn negate(self) -> Self {
        match self {
            Sign::Nonnegative => Sign::Nonpositive,
            Sign::Nonpositive => Sign::Nonnegative,
            Sign::Zero => Sign::Zero,
            Sign::Unknown => Sign::Unknown,
        }
    }
}

/// Combine signs for addition: `a + b`.
pub fn add_sign(a: Sign, b: Sign) -> Sign {
    use Sign::*;
    match (a, b) {
        // Zero doesn't change sign
        (Zero, x) | (x, Zero) => x,
        // Same signs combine
        (Nonnegative, Nonnegative) => Nonnegative,
        (Nonpositive, Nonpositive) => Nonpositive,
        // Different signs -> unknown
        (Nonnegative, Nonpositive) | (Nonpositive, Nonnegative) => Unknown,
        // Unknown propagates
        (Unknown, _) | (_, Unknown) => Unknown,
    }
}

/// Combine signs for multiplication: `a * b`.
pub fn mul_sign(a: Sign, b: Sign) -> Sign {
    use Sign::*;
    match (a, b) {
        // Zero times anything is zero
        (Zero, _) | (_, Zero) => Zero,
        // Same sign -> nonnegative
        (Nonnegative, Nonnegative) | (Nonpositive, Nonpositive) => Nonnegative,
        // Different signs -> nonpositive
        (Nonnegative, Nonpositive) | (Nonpositive, Nonnegative) => Nonpositive,
        // Unknown propagates
        (Unknown, _) | (_, Unknown) => Unknown,
    }
}

impl Expr {
    /// Get the sign of this expression.
    pub fn sign(&self) -> Sign {
        Analysis::default().sign(self)
    }

    /// Check if this expression is non-negative.
    pub fn is_nonneg(&self) -> bool {
        self.sign().is_nonneg()
    }

    /// Check if this expression is non-positive.
    pub fn is_nonpos(&self) -> bool {
        self.sign().is_nonpos()
    }
}

pub(super) fn array_sign(value: &crate::expr::Array) -> Sign {
    match (value.is_nonneg(), value.is_nonpos()) {
        (true, true) => Sign::Zero,
        (true, false) => Sign::Nonnegative,
        (false, true) => Sign::Nonpositive,
        (false, false) => Sign::Unknown,
    }
}

/// How to combine operand signs when the output sign depends on them.
pub(crate) enum SignRule {
    Preserve,
    Negate,
    Add,
    Multiply,
    Maximum,
    Minimum,
}

impl SignRule {
    pub(super) fn of(kind: &ExprKind) -> Request<Sign, Self> {
        use ExprKind::*;
        use Request::{Known, Operands};
        match kind {
            Variable(v) => Known(if v.nonneg {
                Sign::Nonnegative
            } else if v.nonpos {
                Sign::Nonpositive
            } else {
                Sign::Unknown
            }),
            Constant(c) => Known(array_sign(&c.value)),
            // Stacking combines sign information just like addition.
            Add(..) | VStack(_) | HStack(_) => Operands(Self::Add),
            Neg(_) => Operands(Self::Negate),
            Mul(..) | MatMul(..) => Operands(Self::Multiply),
            Sum(..) | Promote(..) | Reshape(..) | Index(..) | Transpose(_) | Trace(_)
            | Cumsum(..) | Diag(_) => Operands(Self::Preserve),
            Atom(atom) => atom.sign(),
            Norm1(_) | NormInf(_) | InducedNorm(..) | Abs(_) | Pos(_) | NegPart(_)
            | SumSquares(_) | QuadOverLin(..) | Exp(_) => Known(Sign::Nonnegative),
            Maximum(_) => Operands(Self::Maximum),
            Minimum(_) => Operands(Self::Minimum),
            QuadForm(_, p) => Known(
                match p
                    .constant_value()
                    .and_then(semidefinite::analyze)
                    .map(|a| a.kind)
                {
                    Some(Definiteness::Zero) => Sign::Zero,
                    Some(Definiteness::Psd) => Sign::Nonnegative,
                    Some(Definiteness::Nsd) => Sign::Nonpositive,
                    _ => Sign::Unknown,
                },
            ),
            Log(_) | Entropy(_) => Known(Sign::Unknown),
            Power(_, p) => match PowerKind::classify(*p) {
                Some(PowerKind::Identity) => Operands(Self::Preserve),
                Some(_) => Known(Sign::Nonnegative),
                None => Known(Sign::Unknown),
            },
        }
    }

    pub(super) fn decisive(&self, sign: Sign) -> bool {
        match self {
            Self::Maximum => sign.is_nonneg(),
            Self::Minimum => sign.is_nonpos(),
            Self::Multiply => sign.is_zero(),
            Self::Add => sign == Sign::Unknown,
            _ => false,
        }
    }

    pub(super) fn apply(self, signs: &[Sign]) -> Sign {
        match self {
            Self::Preserve => signs[0],
            Self::Negate => signs[0].negate(),
            Self::Add => signs.iter().copied().fold(Sign::Zero, add_sign),
            Self::Multiply => signs.iter().copied().fold(Sign::Nonnegative, mul_sign),
            Self::Maximum if signs.iter().any(|s| s.is_nonneg()) => Sign::Nonnegative,
            Self::Maximum if signs.iter().all(|s| s.is_nonpos()) => Sign::Nonpositive,
            Self::Minimum if signs.iter().any(|s| s.is_nonpos()) => Sign::Nonpositive,
            Self::Minimum if signs.iter().all(|s| s.is_nonneg()) => Sign::Nonnegative,
            Self::Maximum | Self::Minimum => Sign::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::matmul;
    use crate::expr::{VariableBuilder, constant, variable};

    #[test]
    fn test_sign_basics() {
        assert!(Sign::Nonnegative.is_nonneg());
        assert!(!Sign::Nonnegative.is_nonpos());

        assert!(!Sign::Nonpositive.is_nonneg());
        assert!(Sign::Nonpositive.is_nonpos());

        assert!(Sign::Zero.is_nonneg());
        assert!(Sign::Zero.is_nonpos());
        assert!(Sign::Zero.is_zero());
    }

    #[test]
    fn test_negate_sign() {
        assert_eq!(Sign::Nonnegative.negate(), Sign::Nonpositive);
        assert_eq!(Sign::Nonpositive.negate(), Sign::Nonnegative);
        assert_eq!(Sign::Zero.negate(), Sign::Zero);
    }

    #[test]
    fn test_add_sign() {
        use Sign::*;
        assert_eq!(add_sign(Nonnegative, Nonnegative), Nonnegative);
        assert_eq!(add_sign(Nonpositive, Nonpositive), Nonpositive);
        assert_eq!(add_sign(Nonnegative, Nonpositive), Unknown);
        assert_eq!(add_sign(Zero, Nonnegative), Nonnegative);
    }

    #[test]
    fn test_mul_sign() {
        use Sign::*;
        assert_eq!(mul_sign(Nonnegative, Nonnegative), Nonnegative);
        assert_eq!(mul_sign(Nonpositive, Nonpositive), Nonnegative);
        assert_eq!(mul_sign(Nonnegative, Nonpositive), Nonpositive);
        assert_eq!(mul_sign(Zero, Unknown), Zero);
    }

    #[test]
    fn test_variable_sign() {
        let x = variable(5);
        assert_eq!(x.sign(), Sign::Unknown);

        let y = VariableBuilder::new(5).nonneg().build();
        assert_eq!(y.sign(), Sign::Nonnegative);
    }

    #[test]
    fn test_constant_sign() {
        let c = constant(5.0);
        assert_eq!(c.sign(), Sign::Nonnegative);

        let c = constant(-5.0);
        assert_eq!(c.sign(), Sign::Nonpositive);

        let c = constant(0.0);
        assert_eq!(c.sign(), Sign::Zero);
    }

    #[test]
    fn test_norm_sign() {
        let x = variable(5);
        let n = crate::norm2(&x);
        assert_eq!(n.sign(), Sign::Nonnegative);
    }

    #[test]
    fn test_matmul_sign() {
        let positive = constant(nalgebra::DMatrix::from_vec(2, 2, vec![0.0, 1.0, 2.0, 3.0]));
        let negative = -positive.clone();
        let zero = constant(nalgebra::DMatrix::from_vec(2, 2, vec![0.0; 4]));
        let unknown = constant(nalgebra::DMatrix::from_vec(
            2,
            2,
            vec![-1.0, 2.0, 3.0, -4.0],
        ));

        for (a, b, expected) in [
            (&positive, &positive, Sign::Nonnegative),
            (&negative, &negative, Sign::Nonnegative),
            (&positive, &negative, Sign::Nonpositive),
            (&positive, &unknown, Sign::Unknown),
            (&negative, &unknown, Sign::Unknown),
            (&zero, &unknown, Sign::Zero),
        ] {
            assert_eq!(matmul(a, b).sign(), expected);
            assert_eq!(matmul(b, a).sign(), expected);
        }
    }
}
