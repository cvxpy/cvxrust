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
use crate::expr::{InducedNorm, Shape};

impl Canonicalize for atoms::Norm1 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.absolute_value(args.linear().flatten()).sum())
    }
}

impl Canonicalize for atoms::Norm2 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let x = args.linear();
        let t = ctx.norm_bound(&x);
        ctx.constraints
            .push(ConeConstraint::SecondOrder { t: t.clone(), x });
        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::NormInf {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        CanonExpr::Linear(ctx.norm_inf(&args.linear()))
    }
}

impl Canonicalize for atoms::MatrixNorm {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let axis = match self.1 {
            InducedNorm::One => 0,
            InducedNorm::Infinity => 1,
        };
        let sums = ctx.absolute_value(args.linear()).sum_axis(axis);
        CanonExpr::Linear(ctx.norm_inf(&sums))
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
        // t >= x_i for every argument.
        ctx.extremum(self.name(), args, |t, x| t.add(&x.neg()))
    }
}

impl Canonicalize for atoms::Minimum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr {
        // t <= x_i for every argument.
        ctx.extremum(self.name(), args, |t, x| x.add(&t.neg()))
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

    fn norm_bound(&mut self, x: &LinExpr) -> LinExpr {
        let sign = if self.excludes_zero(x) {
            AuxSign::Positive
        } else {
            AuxSign::Nonnegative
        };
        self.new_aux_var(Shape::scalar(), sign)
    }

    fn norm_inf(&mut self, x: &LinExpr) -> LinExpr {
        // One scalar bounds the absolute value of every entry.
        let t = self.norm_bound(x);
        let bound = t.expand_scalar(x.shape.clone());
        self.constraints.push(ConeConstraint::Nonnegative {
            a: bound.add(&x.neg()),
        });
        self.constraints
            .push(ConeConstraint::Nonnegative { a: bound.add(x) });
        t
    }

    fn extremum(
        &mut self,
        name: &str,
        args: CanonArgs<'_>,
        slack: fn(&LinExpr, &LinExpr) -> LinExpr,
    ) -> CanonExpr {
        let shape = args
            .values
            .as_slice()
            .iter()
            .map(|operand| operand.as_linear().shape.clone())
            .reduce(|a, b| a.try_broadcast(&b).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|| panic!("{name} requires at least one expression"));
        let t = self.new_aux_var(shape, AuxSign::Free);
        for operand in args.values {
            let x = operand.into_linear().broadcast_to(&t.shape);
            self.constraints
                .push(ConeConstraint::Nonnegative { a: slack(&t, &x) });
        }
        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Exp {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // Place each (x, 1, t) in the exponential cone to enforce t >= exp(x).
        let cx = args.linear();
        let t = ctx.new_aux_var(cx.shape.clone(), AuxSign::Positive);

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = cx.element(i);
            let ti = t.element(i);
            let one_scalar = LinExpr::scalar(1.0);

            // (x_i, 1, t_i) in K_{exp} means t_i >= exp(x_i)
            ctx.constraints.push(ConeConstraint::Exponential {
                x: xi,
                y: one_scalar,
                z: ti,
            });
        }

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Log {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // Place each (t, 1, x) in the exponential cone to enforce t <= log(x).
        let cx = args.linear();

        // Create auxiliary variable t for the result
        let t = ctx.new_aux_var(cx.shape.clone(), AuxSign::Free);

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = cx.element(i);
            let ti = t.element(i);
            let one_scalar = LinExpr::scalar(1.0);

            // (t_i, 1, x_i) in K_{exp} means 1 * exp(t_i/1) <= x_i
            // which simplifies to exp(t_i) <= x_i, so t_i <= log(x_i)
            ctx.constraints.push(ConeConstraint::Exponential {
                x: ti,
                y: one_scalar,
                z: xi,
            });
        }

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Entropy {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // entropy(x) = -x * log(x)
        // Using exp cone: (t, x, 1) in K_{exp} means x * exp(t/x) <= 1
        // which gives t <= -x * log(x) = entropy(x) (hypograph)
        let cx = args.linear();

        // Create auxiliary variable t for the result
        let t = ctx.new_aux_var(cx.shape.clone(), AuxSign::Free);

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = cx.element(i);
            let ti = t.element(i);
            let one_scalar = LinExpr::scalar(1.0);

            // (t_i, x_i, 1) in K_{exp} means x_i * exp(t_i/x_i) <= 1
            // i.e., exp(t_i/x_i) <= 1/x_i, i.e., t_i/x_i <= -log(x_i)
            // i.e., t_i <= -x_i * log(x_i) = entropy(x_i)
            ctx.constraints.push(ConeConstraint::Exponential {
                x: ti,
                y: xi,
                z: one_scalar,
            });
        }

        CanonExpr::Linear(t)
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
        let sign = if kind == PowerKind::Negative {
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
