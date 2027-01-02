/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms expressed with auxiliary variables and cone constraints.

use super::{AuxSign, CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint, InputMode};
use crate::atoms::{self, Atom};
use crate::canon::LinExpr;
use crate::dcp::Sign;
use crate::expr::power::PowerKind;
use crate::expr::{ExprId, InducedNorm, Shape};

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

    fn positive_part_epigraph(&mut self, x: &LinExpr) -> LinExpr {
        let t = self.new_aux_var(x.shape.clone(), AuxSign::Nonnegative);
        self.constraints
            .push(ConeConstraint::Nonnegative { a: t.add(&x.neg()) });
        t
    }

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

    // The exponential family uses different orders of the cone coordinates.
    fn exponential_cones(
        &mut self,
        mut args: CanonArgs<'_>,
        sign: AuxSign,
        coordinates: impl Fn(LinExpr, LinExpr, LinExpr) -> (LinExpr, LinExpr, LinExpr),
    ) -> CanonExpr {
        let input = args.linear();
        let t = self.new_shared_aux_var(args.shared_id, input.shape.clone(), sign);
        self.push_exponential_cones(&input, &t, coordinates);
        CanonExpr::Linear(t)
    }

    fn push_exponential_cones(
        &mut self,
        input: &LinExpr,
        t: &LinExpr,
        coordinates: impl Fn(LinExpr, LinExpr, LinExpr) -> (LinExpr, LinExpr, LinExpr),
    ) {
        for i in 0..input.size() {
            let (x, y, z) = coordinates(input.element(i), t.element(i), LinExpr::scalar(1.0));
            self.constraints
                .push(ConeConstraint::Exponential { x, y, z });
        }
    }

    // These bounds are internal to a single reduction. Only its output is shared.
    fn exp_bound(&mut self, x: LinExpr) -> LinExpr {
        let u = self.new_aux_var(x.shape.clone(), AuxSign::Free);
        self.push_exponential_cones(&x, &u, |x, u, one| (x, one, u));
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

impl Canonicalize for atoms::Entropy {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // (t, x, 1) enforces t <= -x * log(x).
        ctx.exponential_cones(args, AuxSign::Free, |x, t, one| (t, x, one))
    }
}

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
