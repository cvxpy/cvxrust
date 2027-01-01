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
    Curvature, Request, Sign, composition, monotonicity::Monotonicity, sign::SignRule,
};
use crate::expr::eval::{Operand, Values};
use crate::expr::{Array, Expr, IndexSpec, Shape};

/// Restrictions on each finite entry of an elementwise atom's input.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementwiseDomain {
    Real,
    Nonnegative,
    Positive,
}

impl ElementwiseDomain {
    pub(crate) fn contains(self, x: f64) -> bool {
        match self {
            Self::Real => true,
            Self::Nonnegative => x >= 0.0,
            Self::Positive => x > 0.0,
        }
    }

    pub(crate) fn contains_all(self, x: &Array) -> bool {
        self == Self::Real || crate::expr::eval::all_entries(x, |v| self.contains(v))
    }
}

pub(crate) trait Atom: Canonicalize + Send + Sync + RefUnwindSafe {
    /// All operand edges, in expression order, including repeated uses.
    fn args(&self) -> &[Expr];

    fn name(&self) -> &'static str;

    /// Append local parameters only. Expr formats operands by ID.
    fn debug_fields(&self, _node: &mut std::fmt::DebugStruct<'_, '_>) {}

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
        composition::compose(self, inputs, sign)
    }

    /// Reject unsupported parameters before requesting child facts.
    fn valid_parameters(&self) -> bool {
        true
    }

    /// Check operation-specific shapes before compiling a problem.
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

    /// Return the first input if this reduction can read it without dense storage.
    fn sparse_reduction_input(&self) -> Option<&Expr> {
        None
    }

    /// Only arithmetic and structural operations can propagate overflow
    /// through a slice and appear in a constant divisor. This is a syntactic
    /// property, even when a nonlinear operation folds to a constant.
    fn is_arithmetic_or_structural(&self) -> bool {
        false
    }

    /// Allow overflow in inputs when a later selection can discard it.
    fn allow_nonfinite_inputs(&self, parent: bool) -> bool {
        parent && self.is_arithmetic_or_structural()
    }

    /// A promoted scalar coefficient can be applied without materializing it.
    fn promoted_input(&self) -> Option<&Expr> {
        None
    }

    /// Check dense results before evaluating their operands.
    fn validate_storage(&self, _expr: &Expr) -> Result<()> {
        Ok(())
    }

    fn valid_curvature_input(&self, _expr: &Expr) -> bool {
        true
    }

    /// Request each value once, in the order returned by args().
    fn numeric(&self, value: &mut Values<'_>) -> Result<Operand>;
}

/// A local shape query records only the operands needed for that result.
pub(crate) enum ShapeRule<'a> {
    Fixed(&'a Shape),
    Scalar,
    Same(&'a Expr),
    Broadcast(&'a [Expr]),
    MatMul(&'a Expr, &'a Expr),
    Sum(&'a Expr, usize),
    Index(&'a Expr, &'a IndexSpec),
    Transform(&'a Expr, fn(&Shape) -> Shape),
    Stack(&'a [Expr], fn(&Shape, &Shape) -> crate::Result<Shape>),
}
