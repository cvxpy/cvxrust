/*
Copyright 2027 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Positive and negative parts and elementwise extrema.

use super::{AuxSign, CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms::{self, Atom};
use crate::canon::LinExpr;
use crate::dcp::Sign;

impl Canonicalize for atoms::Pos {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.positive_part(args.linear()))
    }
}

impl Canonicalize for atoms::NegPart {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.positive_part(args.linear().neg()))
    }
}

impl Canonicalize for atoms::Maximum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        ctx.extremum(self.name(), args, true)
    }
}

impl Canonicalize for atoms::Minimum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        ctx.extremum(self.name(), args, false)
    }
}

impl CanonContext<'_> {
    fn positive_part(&mut self, x: LinExpr) -> LinExpr {
        match self.affine_sign(&x) {
            Sign::Nonnegative | Sign::Zero => x,
            Sign::Nonpositive => LinExpr::zeros(x.shape),
            Sign::Unknown => self.positive_part_epigraph(&x),
        }
    }

    // For a maximum, a nonnegative operand wins if all others are
    // nonpositive. Negating the signs gives the same test for a minimum.
    fn dominant_operand(&self, operands: &[CanonExpr], maximum: bool) -> Option<usize> {
        let mut candidate = None;
        let mut zero = None;
        for (i, operand) in operands.iter().enumerate() {
            let sign = self.affine_sign(operand.as_linear());
            let sign = if maximum { sign } else { sign.negate() };
            match sign {
                Sign::Nonpositive => {}
                Sign::Zero => zero = Some(i),
                Sign::Nonnegative if candidate.is_none() => candidate = Some(i),
                _ => return None,
            }
        }
        candidate.or(zero)
    }

    fn extremum(&mut self, name: &str, mut args: CanonArgs<'_>, maximum: bool) -> CanonExpr {
        let shape = args
            .values
            .as_slice()
            .iter()
            .map(|operand| operand.as_linear().shape.clone())
            .reduce(|a, b| a.try_broadcast(&b).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|| panic!("{name} requires at least one expression"));
        // All operands have already contributed their domain constraints.
        if let Some(i) = self.dominant_operand(args.values.as_slice(), maximum) {
            let x = args.values.nth(i).unwrap().into_linear();
            return CanonExpr::Linear(x.broadcast_to(&shape));
        }
        let t = self.new_aux_var(shape, AuxSign::Free);
        for operand in args.values {
            let x = operand.into_linear().broadcast_to(&t.shape);
            let slack = if maximum {
                t.add(&x.neg())
            } else {
                x.add(&t.neg())
            };
            self.constraints
                .push(ConeConstraint::Nonnegative { a: slack });
        }
        CanonExpr::Linear(t)
    }
}
