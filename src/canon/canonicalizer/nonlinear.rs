/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms expressed with auxiliary variables and cone constraints.

use super::{CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms;
use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::canon::lin_expr::LinExpr;
use crate::expr::power::PowerKind;
use crate::expr::{Expr, InducedNorm, Shape};

impl Canonicalize for atoms::Norm1 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // ||x||_1 = sum(|x_i|)
        // Introduce t_i >= 0, -t_i <= x_i <= t_i
        // Then ||x||_1 = sum(t_i)
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        let cx = ctx.flatten_lin(&cx);
        let size = cx.size();
        let (_, t) = ctx.new_nonneg_aux_var(Shape::vector(size));

        // Constraints: t >= x, t >= -x
        // i.e., t - x >= 0, t + x >= 0
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: t.add(&cx.neg()),
        });
        ctx.constraints
            .push(ConeConstraint::Nonnegative { a: t.add(&cx) });

        // Return sum(t)
        ctx.canonicalize_sum_lin(&t)
    }
}

impl Canonicalize for atoms::Norm2 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // ||x||_2: Introduce t >= 0, SOC(t, x)
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        let (_, t) = ctx.new_nonneg_aux_var(Shape::scalar());

        // SOC constraint: ||x||_2 <= t
        ctx.constraints.push(ConeConstraint::SecondOrder {
            t: t.clone(),
            x: cx,
        });

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::NormInf {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // ||x||_{inf} = max(|x_i|)
        // Introduce t >= 0, -t <= x_i <= t for all i
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        let cx = ctx.flatten_lin(&cx);
        let size = cx.size();
        let (_, t) = ctx.new_nonneg_aux_var(Shape::scalar());

        // Expand t to match x's size
        let t_expanded = ctx.expand_scalar(&t, size);

        // Constraints: t >= x_i, t >= -x_i for all i
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: t_expanded.add(&cx.neg()),
        });
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: t_expanded.add(&cx),
        });

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::MatrixNorm {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let axis = match self.1 {
            InducedNorm::One => 0,
            InducedNorm::Infinity => 1,
        };
        let sums = atoms::sum_axis(&atoms::abs(&self.0), axis);
        atoms::NormInf(sums).canonicalize(ctx, false)
    }
}

impl Canonicalize for atoms::Abs {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // |x| element-wise: same as norm1 but keeping element-wise
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        let shape = cx.shape.clone();
        let (_, t) = ctx.new_nonneg_aux_var(shape);

        // Constraints: t >= x, t >= -x
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: t.add(&cx.neg()),
        });
        ctx.constraints
            .push(ConeConstraint::Nonnegative { a: t.add(&cx) });

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Pos {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // pos(x) = max(x, 0)
        // Introduce t >= 0, t >= x
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        let shape = cx.shape.clone();
        let (_, t) = ctx.new_nonneg_aux_var(shape);

        // Constraint: t >= x, i.e., t - x >= 0
        ctx.constraints.push(ConeConstraint::Nonnegative {
            a: t.add(&cx.neg()),
        });

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::NegPart {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // neg(x) = max(-x, 0) = pos(-x)
        let neg_x = Expr::atom(atoms::Neg(self.0.clone()));
        atoms::Pos(neg_x).canonicalize(ctx, false)
    }
}

impl Canonicalize for atoms::Maximum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let exprs = &self.0;
        // max(x_1, ..., x_n): Introduce t, t >= x_i for all i
        if exprs.is_empty() {
            panic!("maximum requires at least one expression");
        }
        let first_shape = exprs[0].shape();
        let all_same_shape = exprs.iter().all(|expr| expr.shape() == first_shape);
        let shape = if all_same_shape {
            first_shape
        } else {
            exprs
                .iter()
                .map(|expr| expr.shape())
                .reduce(|acc, shape| {
                    acc.broadcast(&shape)
                        .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", acc, shape))
                })
                .expect("maximum requires at least one expression")
        };
        let (_, t) = ctx.new_aux_var(shape);

        if all_same_shape {
            for e in exprs {
                let ce = ctx.canonicalize_expr(e, false).as_linear().clone();
                // t >= x_i, i.e., t - x_i >= 0
                ctx.constraints.push(ConeConstraint::Nonnegative {
                    a: t.add(&ce.neg()),
                });
            }
            return CanonExpr::Linear(t);
        }

        let (_, exprs) = broadcast_elementwise_exprs(exprs.iter().cloned());
        for e in &exprs {
            let ce = ctx.canonicalize_expr(e, false).as_linear().clone();
            // t >= x_i, i.e., t - x_i >= 0
            ctx.constraints.push(ConeConstraint::Nonnegative {
                a: t.add(&ce.neg()),
            });
        }

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Minimum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let exprs = &self.0;
        // min(x_1, ..., x_n): Introduce t, t <= x_i for all i
        if exprs.is_empty() {
            panic!("minimum requires at least one expression");
        }
        let first_shape = exprs[0].shape();
        let all_same_shape = exprs.iter().all(|expr| expr.shape() == first_shape);
        let shape = if all_same_shape {
            first_shape
        } else {
            exprs
                .iter()
                .map(|expr| expr.shape())
                .reduce(|acc, shape| {
                    acc.broadcast(&shape)
                        .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", acc, shape))
                })
                .expect("minimum requires at least one expression")
        };
        let (_, t) = ctx.new_aux_var(shape);

        if all_same_shape {
            for e in exprs {
                let ce = ctx.canonicalize_expr(e, false).as_linear().clone();
                // t <= x_i, i.e., x_i - t >= 0
                ctx.constraints.push(ConeConstraint::Nonnegative {
                    a: ce.add(&t.neg()),
                });
            }
            return CanonExpr::Linear(t);
        }

        let (_, exprs) = broadcast_elementwise_exprs(exprs.iter().cloned());
        for e in &exprs {
            let ce = ctx.canonicalize_expr(e, false).as_linear().clone();
            // t <= x_i, i.e., x_i - t >= 0
            ctx.constraints.push(ConeConstraint::Nonnegative {
                a: ce.add(&t.neg()),
            });
        }

        CanonExpr::Linear(t)
    }
}

impl Canonicalize for atoms::Exp {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // Place each (x, 1, t) in the exponential cone to enforce t >= exp(x).
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (_, t) = ctx.new_nonneg_aux_var(cx.shape.clone());

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = ctx.extract_element(&cx, i);
            let ti = ctx.extract_element(&t, i);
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
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // Place each (t, 1, x) in the exponential cone to enforce t <= log(x).
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (_, t) = ctx.new_aux_var(cx.shape.clone());

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = ctx.extract_element(&cx, i);
            let ti = ctx.extract_element(&t, i);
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
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        // entropy(x) = -x * log(x)
        // Using exp cone: (t, x, 1) in K_{exp} means x * exp(t/x) <= 1
        // which gives t <= -x * log(x) = entropy(x) (hypograph)
        let cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (_, t) = ctx.new_aux_var(cx.shape.clone());

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = ctx.extract_element(&cx, i);
            let ti = ctx.extract_element(&t, i);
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
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, for_objective: bool) -> CanonExpr {
        let (x, p) = (&self.0, self.1);
        let kind = PowerKind::classify(p).expect("power exponent must be finite");
        if kind == PowerKind::Identity {
            return ctx.canonicalize_expr(x, for_objective);
        }

        // Lower the operand even for x^0 to preserve its domain constraints.
        let cx = ctx.canonicalize_expr(x, false).as_linear().clone();
        if kind == PowerKind::Zero {
            let mut ones = LinExpr::zeros(cx.shape);
            ones.constant.fill(1.0);
            return CanonExpr::Linear(ones);
        }

        if kind == PowerKind::Convex {
            ctx.constraints
                .push(ConeConstraint::Nonnegative { a: cx.clone() });
        }

        // Create auxiliary variable t for the result
        let (_, t) = ctx.new_nonneg_aux_var(cx.shape.clone());

        // Add one power cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = ctx.extract_element(&cx, i);
            let ti = ctx.extract_element(&t, i);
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
