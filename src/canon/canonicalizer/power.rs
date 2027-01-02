/*
Copyright 2027 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise powers and square roots.

use super::{AuxSign, CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint, InputMode};
use crate::atoms;
use crate::canon::LinExpr;
use crate::expr::power::PowerKind;

impl Canonicalize for atoms::Power {
    fn input_mode(&self, _: usize) -> InputMode {
        if self.1 == 1.0 {
            InputMode::Inherit
        } else {
            InputMode::Linear
        }
    }

    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let p = self.1;
        let kind = PowerKind::classify(p).expect("power exponent must be finite");
        if kind == PowerKind::Identity {
            return args.take();
        }

        // Lower the operand even for x^0 to preserve its domain constraints.
        let cx = args.linear();
        if kind == PowerKind::Zero {
            let mut ones = LinExpr::zeros(cx.shape);
            ones.constant.fill(1.0);
            return CanonExpr::Linear(ones);
        }

        if kind == PowerKind::Convex {
            ctx.constraints
                .push(ConeConstraint::Nonnegative { a: cx.clone() });
        }

        // For p < 0, the cone enforces t * x^(-p) >= 1, so t > 0.
        // For p > 1, a nonzero input proves t > 0 only for a single entry.
        let sign = if kind == PowerKind::Negative
            || (p > 1.0 && cx.shape.is_scalar_like() && ctx.excludes_zero(&cx))
        {
            AuxSign::Positive
        } else {
            AuxSign::Nonnegative
        };
        let t = ctx.new_aux_var(cx.shape.clone(), sign);

        // Add one power cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = cx.element(i);
            let ti = t.element(i);
            let one_scalar = LinExpr::scalar(1.0);

            let cone = match kind {
                // (x, 1, t) in K_pow(p) means 0 <= t <= x^p.
                PowerKind::Concave => ConeConstraint::Power {
                    x: xi,
                    y: one_scalar,
                    z: ti,
                    alpha: p,
                },
                // (t, 1, x) in K_pow(1/p) means t >= |x|^p.
                PowerKind::Even | PowerKind::Convex => ConeConstraint::Power {
                    x: ti,
                    y: one_scalar,
                    z: xi,
                    alpha: 1.0 / p,
                },
                // Choose the smaller exponent to keep alpha strictly below 1.
                // Both orientations express t * x^(-p) >= 1.
                PowerKind::Negative if p >= -1.0 => ConeConstraint::Power {
                    x: xi,
                    y: ti,
                    z: one_scalar,
                    alpha: -p / (1.0 - p),
                },
                PowerKind::Negative => ConeConstraint::Power {
                    x: ti,
                    y: xi,
                    z: one_scalar,
                    alpha: 1.0 / (1.0 - p),
                },
                PowerKind::Zero | PowerKind::Identity => unreachable!(),
            };
            ctx.constraints.push(cone);
        }

        CanonExpr::Linear(t)
    }
}
