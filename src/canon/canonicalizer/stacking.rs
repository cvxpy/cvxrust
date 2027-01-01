/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Canonicalize vertical and horizontal stacks.

use super::{CanonArgs, CanonContext, CanonExpr, Canonicalize};
use crate::atoms::{self, ElementwiseDomain};
use crate::canon::LinExpr;
use crate::expr::{Expr, Shape};

fn invalid_literal(inputs: &[Expr], domain: ElementwiseDomain) -> bool {
    inputs
        .iter()
        .filter_map(Expr::constant_value)
        .any(|value| !domain.contains_all(value))
}

impl Canonicalize for atoms::VStack {
    fn literal_violates_domain(&self, domain: ElementwiseDomain) -> bool {
        invalid_literal(&self.0, domain)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        stack(args, LinExpr::vstack)
    }
}

impl Canonicalize for atoms::HStack {
    fn literal_violates_domain(&self, domain: ElementwiseDomain) -> bool {
        invalid_literal(&self.0, domain)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        stack(args, LinExpr::hstack)
    }
}

fn stack(args: CanonArgs<'_>, join: fn(&LinExpr, &LinExpr) -> LinExpr) -> CanonExpr {
    let mut operands = args.values.map(CanonExpr::into_linear);
    let Some(mut first) = operands.next() else {
        return CanonExpr::Linear(LinExpr::zeros(Shape::scalar()));
    };
    // Even a single scalar or vector forms a matrix when stacked.
    first.shape = Shape::matrix(first.shape.rows(), first.shape.cols());
    CanonExpr::Linear(operands.fold(first, |a, b| join(&a, &b)))
}
