/*
Copyright 2027 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Absolute value and vector and matrix norms.

use super::{CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms;
use crate::canon::LinExpr;
use crate::dcp::Sign;
use crate::expr::{ExprId, InducedNorm};

impl Canonicalize for atoms::Norm1 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.absolute_value(args.linear().flatten()).sum())
    }
}

impl Canonicalize for atoms::Norm2 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let x = args.linear();
        let t = ctx.norm_bound(&x, args.shared_id);
        ctx.constraints
            .push(ConeConstraint::SecondOrder { t: t.clone(), x });
        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::NormInf {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.norm_inf(&args.linear(), args.shared_id))
    }
}

impl Canonicalize for atoms::MatrixNorm {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let axis = match self.1 {
            InducedNorm::One => 0,
            InducedNorm::Infinity => 1,
        };
        let sums = ctx.absolute_value(args.linear()).sum_axis(axis);
        CanonExpr::Linear(ctx.norm_inf(&sums, None))
    }
}

impl Canonicalize for atoms::Abs {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.absolute_value(args.linear()))
    }
}

impl CanonContext<'_> {
    fn absolute_value(&mut self, x: LinExpr) -> LinExpr {
        match self.affine_sign(&x) {
            Sign::Nonnegative | Sign::Zero => x,
            Sign::Nonpositive => x.neg(),
            Sign::Unknown => {
                let t = self.positive_part_epigraph(&x);
                self.constraints
                    .push(ConeConstraint::Nonnegative { a: t.add(&x) });
                t
            }
        }
    }

    fn norm_inf(&mut self, x: &LinExpr, shared_id: Option<ExprId>) -> LinExpr {
        // One scalar bounds the absolute value of every entry.
        let t = self.norm_bound(x, shared_id);
        let bound = t.expand_scalar(x.shape.clone());
        self.constraints.push(ConeConstraint::Nonnegative {
            a: bound.add(&x.neg()),
        });
        self.constraints
            .push(ConeConstraint::Nonnegative { a: bound.add(x) });
        t
    }
}
