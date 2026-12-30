/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Typed entry points for the conic and quadratic reductions.

use super::{CanonContext, CanonExpr, Canonicalize};
use crate::atoms;

impl Canonicalize for atoms::Norm1 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_norm1(&self.0)
    }
}

impl Canonicalize for atoms::Norm2 {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_norm2(&self.0)
    }
}

impl Canonicalize for atoms::NormInf {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_norm_inf(&self.0)
    }
}

use crate::expr::InducedNorm;
impl Canonicalize for atoms::MatrixNorm {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let axis = match self.1 {
            InducedNorm::One => 0,
            InducedNorm::Infinity => 1,
        };
        ctx.canonicalize_norm_inf(&atoms::sum_axis(&atoms::abs(&self.0), axis))
    }
}

impl Canonicalize for atoms::Abs {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_abs(&self.0)
    }
}

impl Canonicalize for atoms::Pos {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_pos(&self.0)
    }
}

impl Canonicalize for atoms::NegPart {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_neg_part(&self.0)
    }
}

impl Canonicalize for atoms::Maximum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_maximum(&self.0)
    }
}

impl Canonicalize for atoms::Minimum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_minimum(&self.0)
    }
}

impl Canonicalize for atoms::Exp {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_exp(&self.0)
    }
}

impl Canonicalize for atoms::Log {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_log(&self.0)
    }
}

impl Canonicalize for atoms::Entropy {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_entropy(&self.0)
    }
}

impl Canonicalize for atoms::Power {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        ctx.canonicalize_power(&self.0, self.1, objective)
    }
}

impl Canonicalize for atoms::QuadForm {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        ctx.canonicalize_quad_form(&self.0[0], &self.0[1], objective)
    }
}

impl Canonicalize for atoms::SumSquares {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        ctx.canonicalize_sum_squares(&self.0, objective)
    }
}

impl Canonicalize for atoms::QuadOverLin {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_quad_over_lin(&self.0[0], &self.0[1])
    }
}

impl Canonicalize for atoms::Add {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        let (a, b) = atoms::broadcast::broadcast_exprs(self.0[0].clone(), self.0[1].clone());
        ctx.canonicalize_expr(&a, objective)
            .add(ctx.canonicalize_expr(&b, objective))
    }
}

impl Canonicalize for atoms::Neg {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        ctx.canonicalize_expr(&self.0, objective).neg()
    }
}

impl Canonicalize for atoms::Mul {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, objective: bool) -> CanonExpr {
        ctx.canonicalize_mul(&self.0[0], &self.0[1], objective)
    }
}

impl Canonicalize for atoms::MatMul {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_matmul(&self.0[0], &self.0[1])
    }
}

impl Canonicalize for atoms::Promote {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_promote(&self.0, &self.1)
    }
}

impl Canonicalize for atoms::Sum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_sum(&self.0, self.1)
    }
}

impl Canonicalize for atoms::Cumsum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_cumsum(&self.0, self.1)
    }
}

impl Canonicalize for atoms::Trace {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_trace(&self.0)
    }
}

impl Canonicalize for atoms::Index {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_index(&self.0, &self.1)
    }
}

impl Canonicalize for atoms::Reshape {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_reshape(&self.0, &self.1)
    }
}

impl Canonicalize for atoms::VStack {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_vstack(&self.0)
    }
}

impl Canonicalize for atoms::HStack {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_hstack(&self.0)
    }
}

impl Canonicalize for atoms::Transpose {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_transpose(&self.0)
    }
}

impl Canonicalize for atoms::Diag {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        ctx.canonicalize_diag(&self.0)
    }
}
