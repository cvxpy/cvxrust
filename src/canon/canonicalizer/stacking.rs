/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Canonicalize vertical and horizontal stacks.

use super::{CanonContext, CanonExpr, Canonicalize};
use crate::atoms;
use crate::canon::lin_expr::LinExpr;
use crate::expr::{Expr, Shape};

impl Canonicalize for atoms::VStack {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let Self(exprs) = self;
        if exprs.is_empty() {
            return CanonExpr::Linear(LinExpr::zeros(Shape::scalar()));
        }
        let mut result = ctx.first_stack_operand(&exprs[0]);
        for e in &exprs[1..] {
            let ce = ctx.canonicalize_expr(e, false);
            result = result.vstack(ce.as_linear());
        }
        CanonExpr::Linear(result)
    }
}

impl Canonicalize for atoms::HStack {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let Self(exprs) = self;
        if exprs.is_empty() {
            return CanonExpr::Linear(LinExpr::zeros(Shape::scalar()));
        }
        let mut result = ctx.first_stack_operand(&exprs[0]);
        for e in &exprs[1..] {
            let ce = ctx.canonicalize_expr(e, false);
            result = result.hstack(ce.as_linear());
        }
        CanonExpr::Linear(result)
    }
}

impl CanonContext<'_> {
    fn first_stack_operand(&mut self, expr: &Expr) -> LinExpr {
        let mut result = self.canonicalize_expr(expr, false).as_linear().clone();
        // Even a single scalar or vector forms a matrix when stacked.
        result.shape = Shape::matrix(result.shape.rows(), result.shape.cols());
        result
    }
}
