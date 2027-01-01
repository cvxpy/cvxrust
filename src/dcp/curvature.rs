/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Curvature tracking for DCP (Disciplined Convex Programming).
//!
//! This module implements the curvature rules that determine whether an
//! expression is convex, concave, affine, or unknown.

use super::analysis::{Analysis, Request};
use super::composition::{Composition, signed_convex};
use super::monotonicity::Monotonicity;
use super::sign::Sign;
#[cfg(test)]
use crate::expr::Array;
use crate::expr::power::PowerKind;
use crate::expr::semidefinite::{self, Definiteness};
use crate::expr::{Expr, ExprKind};

/// Curvature of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Curvature {
    /// Constant value (most restrictive).
    Constant,
    /// Affine function (both convex and concave).
    Affine,
    /// Convex function.
    Convex,
    /// Concave function.
    Concave,
    /// Unknown curvature (not DCP-compliant).
    Unknown,
}

impl Curvature {
    /// Check if the curvature is convex (constant, affine, or convex).
    pub fn is_convex(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Convex
        )
    }

    /// Check if the curvature is concave (constant, affine, or concave).
    pub fn is_concave(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Concave
        )
    }

    /// Check if the curvature is affine (constant or affine).
    pub fn is_affine(self) -> bool {
        matches!(self, Curvature::Constant | Curvature::Affine)
    }

    /// Check if this is a constant.
    pub fn is_constant(self) -> bool {
        matches!(self, Curvature::Constant)
    }

    /// Negate the curvature (convex <-> concave).
    pub fn negate(self) -> Self {
        match self {
            Curvature::Convex => Curvature::Concave,
            Curvature::Concave => Curvature::Convex,
            other => other,
        }
    }
}

/// Combine curvatures for addition: `a + b`.
pub fn add_curvature(a: Curvature, b: Curvature) -> Curvature {
    use Curvature::*;
    match (a, b) {
        // Constants don't affect curvature
        (Constant, x) | (x, Constant) => x,
        // Affine + Affine = Affine
        (Affine, Affine) => Affine,
        // Affine doesn't affect non-constant curvature
        (Affine, x) | (x, Affine) => x,
        // Convex + Convex = Convex
        (Convex, Convex) => Convex,
        // Concave + Concave = Concave
        (Concave, Concave) => Concave,
        // Convex + Concave = Unknown
        (Convex, Concave) | (Concave, Convex) => Unknown,
        // Unknown propagates
        (Unknown, _) | (_, Unknown) => Unknown,
    }
}

/// Determine if a matrix is PSD, NSD, or neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
pub(crate) enum PsdStatus {
    Psd,     // Positive semi-definite
    Nsd,     // Negative semi-definite
    Neither, // Indefinite or non-symmetric
}

#[cfg(test)]
impl PsdStatus {
    /// Determine PSD status of an array.
    pub fn of_array(arr: &Array) -> Self {
        match semidefinite::analyze(arr).map(|analysis| analysis.kind) {
            Some(Definiteness::Zero | Definiteness::Psd) => PsdStatus::Psd,
            Some(Definiteness::Nsd) => PsdStatus::Nsd,
            _ => PsdStatus::Neither,
        }
    }
}

impl Expr {
    /// Get the curvature of this expression.
    pub fn curvature(&self) -> Curvature {
        Analysis::default().curvature(self)
    }

    /// Check if this expression is convex.
    pub fn is_convex(&self) -> bool {
        self.curvature().is_convex()
    }

    /// Check if this expression is concave.
    pub fn is_concave(&self) -> bool {
        self.curvature().is_concave()
    }

    /// Check if this expression is affine.
    pub fn is_affine(&self) -> bool {
        self.curvature().is_affine()
    }
}

/// A curvature rule receives the operand curvatures in expression order.
/// Only rules that need more information retain references to the inputs.
pub(super) enum CurvatureRule<'a> {
    Atom(&'a dyn crate::atoms::Atom),
    Preserve,
    Negate,
    Add,
    Multiply(&'a Expr, &'a Expr),
    AffineInput(Curvature),
    Compose(Composition, Monotonicity),
    SignedConvex(&'a Expr),
    QuadForm(&'a Expr, &'a Expr),
    QuadOverLin,
    ZeroPower,
    ConvexPower(&'a Expr),
}

impl<'a> CurvatureRule<'a> {
    pub(super) fn of(expr: &'a Expr) -> Request<Curvature, Self> {
        use ExprKind::*;
        use Request::{Known, Operands};
        let rule = match expr.kind() {
            Variable(_) => return Known(Curvature::Affine),
            Constant(_) => return Known(Curvature::Constant),
            Add(..) | VStack(_) | HStack(_) => Self::Add,
            Neg(_) => Self::Negate,
            // A scalar reduction can hide an incompatible product's dimensions.
            MatMul(..) if expr.validate_result_storage().is_err() => {
                return Known(Curvature::Unknown);
            }
            Mul(a, b) | MatMul(a, b) => Self::Multiply(a, b),
            Sum(..) | Promote(..) | Reshape(..) | Index(..) | Transpose(_) | Trace(_)
            | Cumsum(..) | Diag(_) => Self::Preserve,
            Atom(atom) => Self::Atom(atom.as_ref()),
            NormInf(x) | Norm1(x) | Abs(x) | InducedNorm(x, _) => Self::SignedConvex(x),
            Exp(_) | SumSquares(_) => Self::AffineInput(Curvature::Convex),
            Entropy(_) => Self::AffineInput(Curvature::Concave),
            Pos(_) | Maximum(_) => Self::Compose(Composition::Convex, Monotonicity::INCREASING),
            NegPart(_) => Self::Compose(Composition::Convex, Monotonicity::DECREASING),
            Log(_) | Minimum(_) => Self::Compose(Composition::Concave, Monotonicity::INCREASING),
            QuadForm(x, p) => Self::QuadForm(x, p),
            QuadOverLin(..) => Self::QuadOverLin,
            Power(x, p) => match PowerKind::classify(*p) {
                Some(PowerKind::Zero) => Self::ZeroPower,
                Some(PowerKind::Identity) => Self::Preserve,
                Some(PowerKind::Even) => Self::SignedConvex(x),
                Some(PowerKind::Convex) => Self::ConvexPower(x),
                Some(PowerKind::Concave) => {
                    Self::Compose(Composition::Concave, Monotonicity::INCREASING)
                }
                Some(PowerKind::Negative) => {
                    Self::Compose(Composition::Convex, Monotonicity::DECREASING)
                }
                None => return Known(Curvature::Unknown),
            },
        };
        Operands(rule)
    }

    pub(super) fn decisive(&self, input: Curvature) -> bool {
        match self {
            Self::Compose(outer, direction) => !outer.accepts(input, *direction),
            // The matrix must be a literal. Its curvature is irrelevant.
            Self::QuadForm(..) => true,
            Self::QuadOverLin => !input.is_affine(),
            Self::Add | Self::Multiply(..) => input == Curvature::Unknown,
            _ => false,
        }
    }

    pub(super) fn apply(
        self,
        inputs: &[Curvature],
        mut sign: impl FnMut(&Expr) -> Sign,
    ) -> Curvature {
        match self {
            Self::Atom(atom) => atom.compose(inputs, &mut sign),
            Self::Preserve => inputs[0],
            Self::Negate => inputs[0].negate(),
            Self::Add => inputs
                .iter()
                .copied()
                .fold(Curvature::Constant, add_curvature),
            Self::Multiply(a, b) => mul_curvature(a, b, inputs, sign),
            Self::Compose(outer, direction) => outer.apply(inputs.iter().map(|&c| (c, direction))),
            Self::SignedConvex(x) => signed_convex(inputs[0], || sign(x)),
            Self::AffineInput(result) if inputs[0].is_affine() => result,
            Self::QuadForm(x, p) if inputs[0].is_affine() => quad_form_curvature(x, p),
            Self::QuadOverLin if inputs[0].is_affine() => {
                Composition::Convex.apply([(inputs[1], Monotonicity::DECREASING)])
            }
            Self::ZeroPower if inputs[0] != Curvature::Unknown => Curvature::Constant,
            // An epigraph cannot impose a lower bound on a nonlinear input.
            Self::ConvexPower(x)
                if inputs[0].is_affine() || (inputs[0].is_convex() && sign(x).is_nonneg()) =>
            {
                Curvature::Convex
            }
            _ => Curvature::Unknown,
        }
    }
}

fn mul_curvature(
    a: &Expr,
    b: &Expr,
    inputs: &[Curvature],
    sign: impl FnOnce(&Expr) -> Sign,
) -> Curvature {
    // A zero coefficient cannot make an invalid operand DCP.
    if inputs.contains(&Curvature::Unknown) {
        return Curvature::Unknown;
    }
    let (coefficient, other) = match (inputs[0], inputs[1]) {
        (Curvature::Constant, Curvature::Constant) => return Curvature::Constant,
        (Curvature::Constant, other) => (a, other),
        (other, Curvature::Constant) => (b, other),
        _ => return Curvature::Unknown,
    };
    match sign(coefficient) {
        Sign::Zero => Curvature::Constant,
        Sign::Nonnegative => other,
        Sign::Nonpositive => other.negate(),
        Sign::Unknown if other.is_affine() => Curvature::Affine,
        Sign::Unknown => Curvature::Unknown,
    }
}

fn quad_form_curvature(x: &Expr, p: &Expr) -> Curvature {
    let Some(p) = p.constant_value() else {
        return Curvature::Unknown;
    };
    let Ok(x_shape) = x.try_shape() else {
        return Curvature::Unknown;
    };
    let p_shape = p.shape();
    if x_shape.ndim() > 2
        || x_shape.cols() != 1
        || x_shape.rows() != p_shape.rows()
        || p_shape.rows() != p_shape.cols()
    {
        return Curvature::Unknown;
    }
    match semidefinite::analyze(p).map(|a| a.kind) {
        Some(Definiteness::Zero) => Curvature::Constant,
        Some(Definiteness::Psd) => Curvature::Convex,
        Some(Definiteness::Nsd) => Curvature::Concave,
        _ => Curvature::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{abs, log, matmul, promote};
    use crate::expr::{VariableBuilder, constant, variable};

    #[test]
    fn test_curvature_basics() {
        assert!(Curvature::Constant.is_convex());
        assert!(Curvature::Constant.is_concave());
        assert!(Curvature::Constant.is_affine());

        assert!(Curvature::Affine.is_convex());
        assert!(Curvature::Affine.is_concave());
        assert!(Curvature::Affine.is_affine());

        assert!(Curvature::Convex.is_convex());
        assert!(!Curvature::Convex.is_concave());
        assert!(!Curvature::Convex.is_affine());

        assert!(!Curvature::Concave.is_convex());
        assert!(Curvature::Concave.is_concave());
        assert!(!Curvature::Concave.is_affine());
    }

    #[test]
    fn test_negate_curvature() {
        assert_eq!(Curvature::Convex.negate(), Curvature::Concave);
        assert_eq!(Curvature::Concave.negate(), Curvature::Convex);
        assert_eq!(Curvature::Affine.negate(), Curvature::Affine);
        assert_eq!(Curvature::Constant.negate(), Curvature::Constant);
    }

    #[test]
    fn test_add_curvature() {
        use Curvature::*;
        assert_eq!(add_curvature(Convex, Convex), Convex);
        assert_eq!(add_curvature(Concave, Concave), Concave);
        assert_eq!(add_curvature(Affine, Affine), Affine);
        assert_eq!(add_curvature(Convex, Affine), Convex);
        assert_eq!(add_curvature(Concave, Affine), Concave);
        assert_eq!(add_curvature(Convex, Concave), Unknown);
    }

    #[test]
    fn test_variable_is_affine() {
        let x = variable(5);
        assert!(x.is_affine());
        assert!(x.is_convex());
        assert!(x.is_concave());
    }

    #[test]
    fn test_constant_is_constant() {
        let c = constant(5.0);
        assert_eq!(c.curvature(), Curvature::Constant);
    }

    #[test]
    fn test_norm_is_convex() {
        let x = variable(5);
        let n = crate::norm2(&x);
        assert_eq!(n.curvature(), Curvature::Convex);
        assert!(n.is_convex());
        assert!(!n.is_concave());
    }

    #[test]
    fn test_infinity_norm_composition() {
        let x = variable(3);
        let y = crate::abs(&x);
        assert!(crate::norm_inf(&y).is_convex());
        assert!(crate::norm_inf(&(-&y)).is_convex());
        assert_eq!(
            crate::norm_inf(&(y - constant(1.0))).curvature(),
            Curvature::Unknown
        );
    }

    #[test]
    fn test_neg_flips_curvature() {
        let x = variable(5);
        let n = crate::norm2(&x);
        let neg_n = Expr::new(ExprKind::Neg(n));
        assert_eq!(neg_n.curvature(), Curvature::Concave);
    }

    #[test]
    fn test_constant_weight_curvature() {
        use Curvature::{Affine, Concave, Constant, Convex};

        for (weight, affine, convex, concave) in [
            (2.0, Affine, Convex, Concave),
            (-2.0, Affine, Concave, Convex),
            (0.0, Constant, Constant, Constant),
        ] {
            let cases = [
                (constant(weight), variable(())),
                (constant(weight), variable(2)),
                (constant(weight), variable((2, 2))),
                (constant(vec![weight]), variable(2)),
                (constant(vec![0.0, weight]), variable(2)),
                (promote(&constant(weight), 2), variable(2)),
                (
                    constant(nalgebra::DMatrix::from_vec(
                        2,
                        2,
                        vec![0.0, weight, 2.0 * weight, 0.0],
                    )),
                    variable((2, 2)),
                ),
                (
                    constant(nalgebra::DMatrix::from_vec(1, 2, vec![0.0, weight])),
                    variable((2, 2)),
                ),
                (
                    constant(nalgebra::DMatrix::from_vec(2, 1, vec![0.0, weight])),
                    variable((2, 2)),
                ),
            ];
            for (coefficient, x) in cases {
                for (expression, expected) in
                    [(x.clone(), affine), (abs(&x), convex), (-abs(&x), concave)]
                {
                    for product in [&coefficient * &expression, &expression * &coefficient] {
                        assert_eq!(product.curvature(), expected);
                        assert_eq!(product.shape(), x.shape());
                    }
                }
            }
        }
    }

    #[test]
    fn test_mixed_sign_weights_require_affine_operand() {
        let coefficient = constant(vec![-2.0, 3.0]);
        let x = variable(2);
        for (expression, expected) in [
            (x.clone(), Curvature::Affine),
            (abs(&x), Curvature::Unknown),
            (-abs(&x), Curvature::Unknown),
            (constant(vec![4.0, -5.0]), Curvature::Constant),
        ] {
            for product in [&coefficient * &expression, &expression * &coefficient] {
                assert_eq!(product.curvature(), expected);
            }
        }
    }

    #[test]
    fn test_compound_constant_weights_preserve_sign_rules() {
        let x = variable(2);
        let coefficient = -(constant(vec![0.0, 2.0]) + constant(1.0));
        for product in [&coefficient * abs(&x), abs(&x) * &coefficient] {
            assert_eq!(product.curvature(), Curvature::Concave);
        }
    }

    #[test]
    fn test_matmul_constant_sign_curvature() {
        use Curvature::{Affine, Concave, Constant, Convex};

        let x = variable((2, 2));
        for (weight, affine, convex, concave) in [
            (2.0, Affine, Convex, Concave),
            (-2.0, Affine, Concave, Convex),
            (0.0, Constant, Constant, Constant),
        ] {
            let coefficient = constant(nalgebra::DMatrix::from_vec(
                2,
                2,
                vec![0.0, weight, 2.0 * weight, 3.0 * weight],
            ));
            for (expression, expected) in
                [(x.clone(), affine), (abs(&x), convex), (log(&x), concave)]
            {
                for product in [
                    matmul(&coefficient, &expression),
                    matmul(&expression, &coefficient),
                ] {
                    assert_eq!(product.curvature(), expected);
                }
            }
        }
    }

    #[test]
    fn test_matmul_mixed_sign_weights_require_affine_operand() {
        let coefficient = constant(nalgebra::DMatrix::from_vec(2, 2, vec![-2.0, 3.0, 0.0, 1.0]));
        let x = variable((2, 2));
        for (expression, expected) in [
            (x.clone(), Curvature::Affine),
            (abs(&x), Curvature::Unknown),
            (log(&x), Curvature::Unknown),
            (coefficient.clone(), Curvature::Constant),
        ] {
            for product in [
                matmul(&coefficient, &expression),
                matmul(&expression, &coefficient),
            ] {
                assert_eq!(product.curvature(), expected);
            }
        }
    }

    #[test]
    fn test_matmul_zero_weights_preserve_unknown_curvature() {
        let x = variable((2, 2));
        let unknown = &x * &x;
        let zero = constant(nalgebra::DMatrix::from_vec(2, 2, vec![0.0; 4]));
        for product in [matmul(&zero, &unknown), matmul(&unknown, &zero)] {
            assert_eq!(product.curvature(), Curvature::Unknown);
        }
    }

    #[test]
    fn test_sign_constrained_variables_are_not_constant_weights() {
        let x = variable(2);
        for coefficient in [
            VariableBuilder::new(2).nonneg().build(),
            VariableBuilder::new(2).nonpos().build(),
        ] {
            for expression in [x.clone(), abs(&x)] {
                for product in [&coefficient * &expression, &expression * &coefficient] {
                    assert_eq!(product.curvature(), Curvature::Unknown);
                }
            }
        }
    }

    #[test]
    fn test_zero_weight_preserves_unknown_curvature() {
        for x in [variable(()), variable(2), variable((2, 2))] {
            let unknown = &x * &x;
            for zero in [constant(0.0), promote(&constant(0.0), x.shape())] {
                for product in [&zero * &unknown, &unknown * &zero] {
                    assert_eq!(product.curvature(), Curvature::Unknown);
                    assert_eq!((constant(0.0) * &product).curvature(), Curvature::Unknown);
                    assert_eq!((&product * constant(0.0)).curvature(), Curvature::Unknown);
                }
            }
        }
    }
}
