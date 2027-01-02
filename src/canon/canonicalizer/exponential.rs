/*
Copyright 2027 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Exponential and logarithmic functions.

use super::{AuxSign, CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms;
use crate::canon::LinExpr;
use crate::expr::Shape;

impl CanonContext<'_> {
    // The exponential family uses different orders of the cone coordinates.
    fn exponential_cones(
        &mut self,
        mut args: CanonArgs<'_>,
        sign: AuxSign,
        coordinates: impl FnOnce(LinExpr, LinExpr, LinExpr) -> (LinExpr, LinExpr, LinExpr),
    ) -> CanonExpr {
        let input = args.linear();
        let t = self.new_shared_aux_var(args.shared_id, input.shape.clone(), sign);
        let (x, y, z) = coordinates(input, t.clone(), LinExpr::ones(t.shape.clone()));
        self.constraints
            .push(ConeConstraint::Exponential { x, y, z });
        CanonExpr::Linear(t)
    }

    // These bounds are internal to a single reduction. Only its output is shared.
    fn exp_bound(&mut self, x: LinExpr) -> LinExpr {
        let u = self.new_aux_var(x.shape.clone(), AuxSign::Free);
        self.constraints.push(ConeConstraint::Exponential {
            x,
            y: LinExpr::ones(u.shape.clone()),
            z: u.clone(),
        });
        u
    }
}

impl Canonicalize for atoms::Exp {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // (x, 1, t) enforces t >= exp(x).
        ctx.exponential_cones(args, AuxSign::Positive, |x, t, one| (x, one, t))
    }
}

impl Canonicalize for atoms::LogSumExp {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // log(sum_i exp(x_i)) <= t iff sum_i exp(x_i - t) <= 1.
        let x = args.linear();
        let t = ctx.new_shared_aux_var(args.shared_id, Shape::scalar(), AuxSign::Free);
        let u = ctx.exp_bound(x.add(&t.neg()));
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: LinExpr::scalar(1.0).add(&u.sum().neg()),
        });
        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Logistic {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // log(1 + exp(x)) <= t iff exp(-t) + exp(x - t) <= 1 entrywise.
        let x = args.linear();
        let t = ctx.new_shared_aux_var(args.shared_id, x.shape.clone(), AuxSign::Positive);
        let neg_t = t.neg();
        let u = ctx.exp_bound(x.add(&neg_t));
        let v = ctx.exp_bound(neg_t);
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: LinExpr::scalar(1.0).add(&u.add(&v).neg()),
        });
        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Log {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // (t, 1, x) enforces t <= log(x).
        ctx.exponential_cones(args, AuxSign::Free, |x, t, one| (t, one, x))
    }
}

impl Canonicalize for atoms::Log1p {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // (t, 1, 1 + x) enforces t <= log(1 + x).
        ctx.exponential_cones(args, AuxSign::Free, |x, t, one| {
            let shifted = x.add(&one);
            (t, one, shifted)
        })
    }
}

impl Canonicalize for atoms::Entropy {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // (t, x, 1) enforces t <= -x * log(x).
        ctx.exponential_cones(args, AuxSign::Free, |x, t, one| (t, x, one))
    }
}

impl Canonicalize for atoms::Divergence {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let (x, y) = args.linear().broadcast_pair(args.linear());
        let sign = match self {
            Self::RelEntr(_) => AuxSign::Free,
            Self::KlDiv(_) => AuxSign::Nonnegative,
        };
        let t = ctx.new_shared_aux_var(args.shared_id, x.shape.clone(), sign);
        // (-u, x, y) enforces u >= x log(x/y). Share the full bound t in both cases.
        let first = match self {
            Self::RelEntr(_) => t.neg(),
            Self::KlDiv(_) => y.add(&x.neg()).add(&t.neg()),
        };
        ctx.constraints.push(ConeConstraint::Exponential {
            x: first,
            y: x,
            z: y,
        });
        CanonExpr::Linear(t)
    }
}
