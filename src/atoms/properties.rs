/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Local atom rules. Selecting a rule never visits children, scans a
//! constant, or factors a matrix. Each query follows only its own inputs.

use super::norms;
use crate::dcp::{
    Curvature, Request, Sign, composition::Composition, curvature::CurvatureRule,
    monotonicity::Monotonicity, sign::SignRule,
};
use crate::expr::{Array, Expr, ExprKind, IndexSpec, Shape, power::PowerKind};

pub(crate) struct Properties<'a> {
    pub shape: ShapeRule<'a>,
    pub sign: OutputSign<'a>,
    pub curvature: Request<Curvature, CurvatureRule<'a>>,
}

pub(crate) enum OutputSign<'a> {
    Known(Sign),
    Literal(&'a Array),
    QuadForm(&'a Expr),
    Operands(SignRule),
}

pub(crate) enum ShapeRule<'a> {
    Fixed(&'a Shape),
    Scalar,
    Same(&'a Expr),
    Broadcast(&'a Expr, &'a Expr),
    MatMul(&'a Expr, &'a Expr),
    Sum(&'a Expr, usize),
    Index(&'a Expr, &'a IndexSpec),
    Transpose(&'a Expr),
    Diag(&'a Expr),
    Elementwise(&'a [Expr]),
    Stack(&'a [Expr], fn(&Shape, &Shape) -> crate::Result<Shape>),
}

impl<'a> Properties<'a> {
    pub(super) fn preserving(shape: ShapeRule<'a>) -> Self {
        Self {
            shape,
            sign: OutputSign::Operands(SignRule::Preserve),
            curvature: Request::Operands(CurvatureRule::Preserve),
        }
    }
}

impl ExprKind {
    pub(crate) fn properties(&self) -> Properties<'_> {
        use ExprKind::*;
        match self {
            Variable(v) => Properties {
                shape: ShapeRule::Fixed(&v.shape),
                sign: OutputSign::Known(if v.nonneg {
                    Sign::Nonnegative
                } else if v.nonpos {
                    Sign::Nonpositive
                } else {
                    Sign::Unknown
                }),
                curvature: Request::Known(Curvature::Affine),
            },
            Constant(c) => Properties {
                shape: ShapeRule::Fixed(&c.shape),
                sign: OutputSign::Literal(&c.value),
                curvature: Request::Known(Curvature::Constant),
            },
            Norm1(x) | Norm2(x) | NormInf(x) | InducedNorm(x, _) => norms::norm_properties(x),
            Abs(x) => norms::abs_properties(x),
            Pos(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Known(Sign::Nonnegative),
                curvature: Request::Operands(CurvatureRule::Compose(
                    Composition::Convex,
                    Monotonicity::INCREASING,
                )),
            },
            NegPart(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Known(Sign::Nonnegative),
                curvature: Request::Operands(CurvatureRule::Compose(
                    Composition::Convex,
                    Monotonicity::DECREASING,
                )),
            },
            Maximum(xs) => Properties {
                shape: ShapeRule::Elementwise(xs),
                sign: OutputSign::Operands(SignRule::Maximum),
                curvature: Request::Operands(CurvatureRule::Compose(
                    Composition::Convex,
                    Monotonicity::INCREASING,
                )),
            },
            Minimum(xs) => Properties {
                shape: ShapeRule::Elementwise(xs),
                sign: OutputSign::Operands(SignRule::Minimum),
                curvature: Request::Operands(CurvatureRule::Compose(
                    Composition::Concave,
                    Monotonicity::INCREASING,
                )),
            },
            Exp(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Known(Sign::Nonnegative),
                curvature: Request::Operands(CurvatureRule::AffineInput(Curvature::Convex)),
            },
            Log(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Known(Sign::Unknown),
                curvature: Request::Operands(CurvatureRule::Compose(
                    Composition::Concave,
                    Monotonicity::INCREASING,
                )),
            },
            Entropy(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Known(Sign::Unknown),
                curvature: Request::Operands(CurvatureRule::AffineInput(Curvature::Concave)),
            },
            Power(x, p) => {
                let kind = PowerKind::classify(*p);
                Properties {
                    shape: ShapeRule::Same(x),
                    sign: match kind {
                        Some(PowerKind::Identity) => OutputSign::Operands(SignRule::Preserve),
                        Some(_) => OutputSign::Known(Sign::Nonnegative),
                        None => OutputSign::Known(Sign::Unknown),
                    },
                    curvature: match kind {
                        Some(PowerKind::Zero) => Request::Operands(CurvatureRule::ZeroPower),
                        Some(PowerKind::Identity) => Request::Operands(CurvatureRule::Preserve),
                        Some(PowerKind::Even) => Request::Operands(CurvatureRule::SignedConvex(x)),
                        Some(PowerKind::Convex) => Request::Operands(CurvatureRule::ConvexPower(x)),
                        Some(PowerKind::Concave) => Request::Operands(CurvatureRule::Compose(
                            Composition::Concave,
                            Monotonicity::INCREASING,
                        )),
                        Some(PowerKind::Negative) => Request::Operands(CurvatureRule::Compose(
                            Composition::Convex,
                            Monotonicity::DECREASING,
                        )),
                        None => Request::Known(Curvature::Unknown),
                    },
                }
            }
            QuadForm(x, p) => Properties {
                shape: ShapeRule::Scalar,
                sign: OutputSign::QuadForm(p),
                curvature: Request::Operands(CurvatureRule::QuadForm(x, p)),
            },
            QuadOverLin(..) => Properties {
                shape: ShapeRule::Scalar,
                sign: OutputSign::Known(Sign::Nonnegative),
                curvature: Request::Operands(CurvatureRule::QuadOverLin),
            },
            SumSquares(_) => Properties {
                shape: ShapeRule::Scalar,
                sign: OutputSign::Known(Sign::Nonnegative),
                curvature: Request::Operands(CurvatureRule::AffineInput(Curvature::Convex)),
            },
            Add(a, b) => Properties {
                shape: ShapeRule::Broadcast(a, b),
                sign: OutputSign::Operands(SignRule::Add),
                curvature: Request::Operands(CurvatureRule::Add),
            },
            Neg(x) => Properties {
                shape: ShapeRule::Same(x),
                sign: OutputSign::Operands(SignRule::Negate),
                curvature: Request::Operands(CurvatureRule::Negate),
            },
            Mul(a, b) => Properties {
                shape: ShapeRule::Broadcast(a, b),
                sign: OutputSign::Operands(SignRule::Multiply),
                curvature: Request::Operands(CurvatureRule::Multiply(a, b)),
            },
            MatMul(a, b) => Properties {
                shape: ShapeRule::MatMul(a, b),
                sign: OutputSign::Operands(SignRule::Multiply),
                curvature: Request::Operands(CurvatureRule::Multiply(a, b)),
            },
            Promote(_, shape) => Properties::preserving(ShapeRule::Fixed(shape)),
            Sum(_, None) | Trace(_) => Properties::preserving(ShapeRule::Scalar),
            Sum(x, Some(axis)) => Properties::preserving(ShapeRule::Sum(x, *axis)),
            Cumsum(x, _) => Properties::preserving(ShapeRule::Same(x)),
            Reshape(_, shape) => Properties::preserving(ShapeRule::Fixed(shape)),
            Index(x, spec) => Properties::preserving(ShapeRule::Index(x, spec)),
            Transpose(x) => Properties::preserving(ShapeRule::Transpose(x)),
            Diag(x) => Properties::preserving(ShapeRule::Diag(x)),
            VStack(xs) => Properties {
                shape: ShapeRule::Stack(xs, Shape::try_vstack),
                sign: OutputSign::Operands(SignRule::Add),
                curvature: Request::Operands(CurvatureRule::Add),
            },
            HStack(xs) => Properties {
                shape: ShapeRule::Stack(xs, Shape::try_hstack),
                sign: OutputSign::Operands(SignRule::Add),
                curvature: Request::Operands(CurvatureRule::Add),
            },
        }
    }
}
