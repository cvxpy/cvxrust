/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Expression canonicalization.
//!
//! Canonicalization transforms arbitrary DCP expressions into standard form:
//! - Affine expressions become LinExpr
//! - Quadratic objectives become QuadExpr (with P matrix for native QP)
//! - Nonlinear atoms are reformulated as affine + cone constraints

use std::collections::HashSet;

use super::{LinExpr, QuadExpr};
use crate::expr::eval::{ConstantEvaluation, evaluate_for_canonicalization};
use crate::expr::{Expr, ExprId, ExprKind, Shape};

mod affine;
mod nonlinear;
mod quadratic;
mod stacking;
mod structural;

#[cfg(test)]
mod tests;

/// A cone constraint in standard form: `A x + b in K`.
#[derive(Debug, Clone)]
pub enum ConeConstraint {
    /// Zero cone: `A x + b = 0` (equality).
    Zero { a: LinExpr },
    /// Nonnegative cone: `A x + b >= 0`.
    Nonnegative { a: LinExpr },
    /// Second-order cone: `||x||_2 <= t`.
    /// Represented as `[t; x] in K_{soc}`.
    SecondOrder {
        /// The scalar t expression.
        t: LinExpr,
        /// The vector x expression.
        x: LinExpr,
    },
    /// Exponential cone:
    ///
    /// ```text
    /// {(x, y, z) | y > 0, y * exp(x/y) <= z}
    /// union {(x, y, z) | x <= 0, y = 0, z >= 0}
    /// ```
    ///
    /// Variable order is `(x, y, z)`.
    Exponential {
        /// The x expression.
        x: LinExpr,
        /// The y expression.
        y: LinExpr,
        /// The z expression.
        z: LinExpr,
    },
    /// Power cone: `{(x, y, z) | x^(alpha) * y^(1-alpha) >= |z|, (x, y) >= 0}`
    /// with `alpha in (0, 1)`. Variable order is `(x, y, z)`.
    Power {
        /// The x expression.
        x: LinExpr,
        /// The y expression.
        y: LinExpr,
        /// The z expression.
        z: LinExpr,
        /// The power `alpha in (0, 1)`.
        alpha: f64,
    },
}

/// Result of canonicalizing an expression.
#[derive(Debug)]
pub struct CanonResult {
    /// The canonicalized expression (affine or quadratic).
    pub expr: CanonExpr,
    /// Additional cone constraints introduced during canonicalization.
    pub constraints: Vec<ConeConstraint>,
    /// Auxiliary variables introduced during canonicalization.
    pub aux_vars: Vec<(ExprId, Shape)>,
}

/// The type of canonicalized expression.
#[derive(Debug)]
pub enum CanonExpr {
    /// Linear expression.
    Linear(LinExpr),
    /// Quadratic expression (for objectives only).
    Quadratic(QuadExpr),
}

impl CanonExpr {
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Linear(a), Self::Linear(b)) => Self::Linear(a.add(&b)),
            (a, b) => Self::Quadratic(a.into_quadratic().add(&b.into_quadratic())),
        }
    }

    fn neg(self) -> Self {
        match self {
            Self::Linear(l) => Self::Linear(l.neg()),
            Self::Quadratic(q) => Self::Quadratic(q.scale(-1.0)),
        }
    }

    /// Get as linear expression, panicking if quadratic.
    pub fn as_linear(&self) -> &LinExpr {
        match self {
            CanonExpr::Linear(l) => l,
            CanonExpr::Quadratic(_) => panic!("Expected linear expression, got quadratic"),
        }
    }

    /// Get as quadratic expression, converting linear if needed.
    pub fn into_quadratic(self) -> QuadExpr {
        match self {
            CanonExpr::Linear(l) => QuadExpr::from_linear(l),
            CanonExpr::Quadratic(q) => q,
        }
    }
}

/// Variable bounds and strict domain requirements for one compilation.
///
/// Create fresh state with [`Self::default`] for each independent problem.
/// Reuse it across expressions in the same problem, retaining the constraints
/// returned by every call to [`canonicalize`]. The state tracks variable IDs
/// but does not store the constraints themselves.
#[derive(Default)]
pub struct VariableDomains {
    nonneg: HashSet<ExprId>,
    nonpos: HashSet<ExprId>,
    positive_denominators: HashSet<ExprId>,
}

impl VariableDomains {
    // At a zero numerator the closed ratio cone alone allows y = 0.
    // Check direct bounds after collecting all constraints so their order
    // cannot affect domain enforcement or supply signs to DCP analysis.
    pub(crate) fn check_denominators(&self, cones: &mut Vec<ConeConstraint>) {
        if self.positive_denominators.is_empty() {
            return;
        }
        let conflict = cones.iter().any(|cone| {
            let (row, equality) = match cone {
                ConeConstraint::Zero { a } => (a, true),
                ConeConstraint::Nonnegative { a } => (a, false),
                _ => return false,
            };
            if row.size() != 1 || row.coeffs.len() != 1 {
                return false;
            }
            let (&id, matrix) = row.coeffs.iter().next().unwrap();
            if !self.positive_denominators.contains(&id) {
                return false;
            }
            let &[a] = matrix.values() else { return false };
            let b = row.constant[(0, 0)];
            // a*y + b >= 0 excludes every y > 0 if a < 0 and b <= 0.
            // An equality also imposes the reverse inequality.
            (a < 0.0 && b <= 0.0) || (equality && a > 0.0 && b >= 0.0)
        });
        if conflict {
            cones.push(ConeConstraint::Zero {
                a: LinExpr::scalar(1.0),
            });
        }
    }
}

/// Canonicalize an expression using explicit variable domain state.
///
/// This converts the expression tree into affine form plus cone constraints.
/// For objectives, quadratic expressions are preserved for native QP support.
/// Variable sign declarations are included as elementwise bounds. Declarations
/// on clones with the same variable ID combine, so opposite signs require zero.
/// Only variables referenced by the expression contribute bounds.
///
/// Reuse `domains` across expressions whose results form one problem. Each call
/// returns only newly emitted variable bounds, so combine the constraints from
/// all calls sharing that state. For an independent result, use fresh state.
pub fn canonicalize(
    expr: &Expr,
    for_objective: bool,
    domains: &mut VariableDomains,
) -> CanonResult {
    let mut ctx = CanonContext::new(domains);
    let canon_expr = ctx.canonicalize_expr(expr, for_objective);
    CanonResult {
        expr: canon_expr,
        constraints: ctx.constraints,
        aux_vars: ctx.aux_vars,
    }
}

/// Each operation supplies a typed conversion, implemented alongside the
/// cone and quadratic reductions.
pub(crate) trait Canonicalize {
    fn canonicalize(&self, context: &mut CanonContext<'_>, for_objective: bool) -> CanonExpr;
}

/// Context for canonicalization, tracking auxiliary variables and constraints.
pub(crate) struct CanonContext<'a> {
    constraints: Vec<ConeConstraint>,
    aux_vars: Vec<(ExprId, Shape)>,
    domains: &'a mut VariableDomains,
}

impl<'a> CanonContext<'a> {
    fn new(domains: &'a mut VariableDomains) -> Self {
        CanonContext {
            constraints: Vec::new(),
            aux_vars: Vec::new(),
            domains,
        }
    }

    /// Create a new auxiliary variable.
    fn new_aux_var(&mut self, shape: Shape) -> (ExprId, LinExpr) {
        let var_id = ExprId::new();
        self.aux_vars.push((var_id, shape.clone()));
        (var_id, LinExpr::variable(var_id, shape))
    }

    /// Create a new non-negative auxiliary variable.
    fn new_nonneg_aux_var(&mut self, shape: Shape) -> (ExprId, LinExpr) {
        let (var_id, lin_var) = self.new_aux_var(shape);
        // Add t >= 0 constraint
        self.constraints
            .push(ConeConstraint::Nonnegative { a: lin_var.clone() });
        (var_id, lin_var)
    }

    fn canonicalize_folded(&mut self, value: ConstantEvaluation, shape: Shape) -> CanonExpr {
        let lin = match value {
            ConstantEvaluation::Value(value) => LinExpr::from_array(value, shape),
            ConstantEvaluation::InvalidDomain => {
                self.constraints.push(ConeConstraint::Zero {
                    a: LinExpr::scalar(1.0),
                });
                LinExpr::zeros(shape)
            }
        };
        CanonExpr::Linear(lin)
    }

    fn canonicalize_variable(
        &mut self,
        id: ExprId,
        shape: Shape,
        nonneg: bool,
        nonpos: bool,
    ) -> CanonExpr {
        let lin = LinExpr::variable(id, shape);
        if nonneg && self.domains.nonneg.insert(id) {
            self.constraints
                .push(ConeConstraint::Nonnegative { a: lin.clone() });
        }
        if nonpos && self.domains.nonpos.insert(id) {
            self.constraints
                .push(ConeConstraint::Nonnegative { a: lin.neg() });
        }
        CanonExpr::Linear(lin)
    }

    // Keep arithmetic and constraint temporaries out of the recursive frame.
    fn canonicalize_expr(&mut self, expr: &Expr, for_objective: bool) -> CanonExpr {
        if let Some(value) = evaluate_for_canonicalization(expr) {
            return self.canonicalize_folded(value, expr.shape());
        }
        match expr.kind() {
            ExprKind::Variable(v) => {
                self.canonicalize_variable(expr.id(), v.shape.clone(), v.nonneg, v.nonpos)
            }
            ExprKind::Constant(c) => {
                CanonExpr::Linear(LinExpr::from_array(c.value.clone(), c.shape.clone()))
            }
            ExprKind::Atom(atom) => atom.canonicalize(self, for_objective),
        }
    }
}
