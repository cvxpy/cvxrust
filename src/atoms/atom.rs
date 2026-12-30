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
use crate::expr::{Array, Expr, Shape};

pub(crate) trait Atom: Canonicalize + Send + Sync + RefUnwindSafe {
    /// All operand edges, in expression order, including repeated uses.
    fn args(&self) -> &[Expr];

    fn name(&self) -> &'static str;
    fn shape(&self) -> Shape;
    fn sign(&self) -> Request<Sign, SignRule>;
    fn curvature(&self) -> Composition;
    fn monotonicity(&self, index: usize, sign: &mut dyn FnMut(&Expr) -> Sign) -> Monotonicity;

    fn compose(&self, inputs: &[Curvature], sign: &mut dyn FnMut(&Expr) -> Sign) -> Curvature {
        self.curvature()
            .apply(inputs.iter().enumerate().map(|(i, &c)| {
                // Affine inputs always compose. Unknown curvature always fails.
                let direction = match c {
                    Curvature::Convex | Curvature::Concave => self.monotonicity(i, sign),
                    _ => Monotonicity::INCREASING,
                };
                (c, direction)
            }))
    }

    /// Check constant operands before applying the numerical kernel.
    fn in_domain(&self, _values: &[Array]) -> Option<bool> {
        Some(true)
    }

    /// A scalar reduction can read its first input without dense storage.
    fn sparse_input(&self) -> Option<&Expr> {
        None
    }

    fn numeric(&self, value: &mut dyn FnMut(&Expr) -> Result<Array>) -> Result<Array>;
}
