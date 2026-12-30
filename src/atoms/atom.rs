/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Local rules for an operation. Traversal and memoization belong to the
//! expression drivers, so asking for one fact never evaluates a whole tree.

use std::panic::RefUnwindSafe;

use crate::Result;
use crate::canon::canonicalizer::Canonicalize;
use crate::dcp::{
    Curvature, Request, Sign, composition::Composition, monotonicity::Monotonicity, sign::SignRule,
};
use crate::expr::eval::{Operand, Values};
use crate::expr::{Array, Expr, IndexSpec, Shape};

pub(crate) trait Atom: Canonicalize + Send + Sync + RefUnwindSafe {
    /// All operand edges, in expression order, including repeated uses.
    fn args(&self) -> &[Expr];

    fn name(&self) -> &'static str;
    fn shape(&self) -> ShapeRule<'_>;
    fn sign(&self) -> Request<Sign, SignRule>;
    /// Intrinsic curvature on the domain of this atom.
    fn curvature(&self) -> Curvature;

    fn monotonicity(&self, index: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity;

    fn requires_affine(&self, _: usize) -> bool {
        false
    }

    /// A decisive input allows the analysis to skip the remaining arguments.
    fn decisive(&self, input: Curvature) -> bool {
        input == Curvature::Unknown
    }

    fn compose(&self, inputs: &[Curvature], sign: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        let outer = self.curvature();
        if inputs
            .iter()
            .enumerate()
            .any(|(i, c)| *c == Curvature::Unknown || (self.requires_affine(i) && !c.is_affine()))
        {
            return Curvature::Unknown;
        }
        let rule = match outer {
            Curvature::Affine => return inputs[0],
            Curvature::Convex => Composition::Convex,
            Curvature::Concave => Composition::Concave,
            _ => return outer,
        };
        for (i, &input) in inputs.iter().enumerate() {
            if input.is_affine() {
                continue;
            }
            if !rule.accepts(input, self.monotonicity(i, sign)) {
                return Curvature::Unknown;
            }
        }
        outer
    }

    fn valid_parameters(&self) -> bool {
        true
    }

    fn validate(&self) -> crate::Result<()> {
        Ok(())
    }

    /// Apply any correction needed to use the same data as the solver.
    fn prepare_fold(&self, _values: &mut [Array]) -> Option<()> {
        Some(())
    }

    /// Check constant operands before applying the numerical kernel.
    fn in_domain(&self, _values: &[Array]) -> Option<bool> {
        Some(true)
    }

    /// A scalar reduction can read its first input without dense storage.
    fn sparse_input(&self) -> Option<&Expr> {
        None
    }

    /// Arithmetic and structural operations may form a constant divisor.
    fn allows_division(&self) -> bool {
        false
    }
    fn allow_nonfinite(&self, parent: bool) -> bool {
        parent && self.allows_division()
    }
    fn promoted_input(&self) -> Option<&Expr> {
        None
    }
    fn validate_storage(&self, _expr: &Expr) -> Result<()> {
        Ok(())
    }
    fn valid_curvature_input(&self, _expr: &Expr) -> bool {
        true
    }
    fn numeric(&self, value: &mut Values<'_>) -> Result<Operand>;
}

/// A local shape query records only the operands needed for that result.
pub(crate) enum ShapeRule<'a> {
    Fixed(&'a Shape),
    Scalar,
    Same(&'a Expr),
    Broadcast(&'a Expr, &'a Expr),
    MatMul(&'a Expr, &'a Expr),
    Sum(&'a Expr, usize),
    Index(&'a Expr, &'a IndexSpec),
    Transform(&'a Expr, fn(&Shape) -> Shape),
    Elementwise(&'a [Expr]),
    Stack(&'a [Expr], fn(&Shape, &Shape) -> crate::Result<Shape>),
}
