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

use std::collections::{HashMap, HashSet};

use super::{LinExpr, QuadExpr};
use crate::dcp::Sign;
use crate::dcp::sign::{add_sign, mul_sign};
use crate::expr::eval::{ConstantEvaluation, evaluate_for_canonicalization};
use crate::expr::{Array, Expr, ExprId, ExprKind, Shape};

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
    fn into_linear(self) -> LinExpr {
        match self {
            Self::Linear(l) => l,
            Self::Quadratic(_) => panic!("Expected linear expression, got quadratic"),
        }
    }

    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Linear(a), Self::Linear(b)) => {
                let (a, b) = a.broadcast_pair(b);
                Self::Linear(a.add(&b))
            }
            (a, b) => Self::Quadratic(a.into_quadratic().add(&b.into_quadratic())),
        }
    }

    pub(crate) fn neg(self) -> Self {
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

/// Variable bounds and shared auxiliary variables emitted in one compilation.
///
/// Create fresh state with [`Self::default`] for each independent problem.
/// Reuse it across expressions in the same problem, retaining the constraints
/// and auxiliary variables returned by every call to [`canonicalize`].
#[derive(Default)]
pub struct CanonState {
    nonneg: HashSet<ExprId>,
    nonpos: HashSet<ExprId>,
    shared: HashMap<ExprId, SharedResult>,
}

/// Reuse the result without emitting its cones or contradiction again.
enum SharedResult {
    Variable {
        id: ExprId,
        shape: Shape,
        sign: AuxSign,
    },
    InvalidDomain(Shape),
}

/// Canonicalize one expression in a problem.
///
/// This converts the expression tree into affine form plus cone constraints.
/// For objectives, quadratic expressions are preserved for native QP support.
/// Variable sign declarations are included as elementwise bounds. Declarations
/// on clones with the same variable ID combine, so opposite signs require zero.
/// Only variables referenced by the expression contribute bounds.
///
/// Reuse `state` across expressions whose results form one problem. Each call
/// returns only newly emitted bounds and auxiliary variables. For an
/// independent result, use fresh state.
pub fn canonicalize(expr: &Expr, for_objective: bool, state: &mut CanonState) -> CanonResult {
    let mut ctx = CanonContext::new(state);
    let canon_expr = ctx.canonicalize_expr(expr, for_objective);
    CanonResult {
        expr: canon_expr,
        constraints: ctx.constraints,
        aux_vars: ctx.aux_vars,
    }
}

/// How to lower one operand before applying its parent.
pub(crate) enum InputMode {
    /// Represent nonlinear terms by affine bounds and cones.
    Linear,
    /// Preserve quadratic terms if the parent is part of the objective.
    Inherit,
    /// Enforce child domains before extracting a constant multiplier.
    Coefficient,
    /// The reduction reads this literal parameter directly.
    Skip,
}

/// Completed operands in expression order, owned by this reduction.
pub(crate) struct CanonArgs<'a> {
    values: std::vec::Drain<'a, CanonExpr>,
    for_objective: bool,
    shared_id: Option<ExprId>,
}

impl CanonArgs<'_> {
    fn take(&mut self) -> CanonExpr {
        self.values.next().expect("operand was canonicalized")
    }

    fn linear(&mut self) -> LinExpr {
        self.take().into_linear()
    }
}

/// Each atom reduces its completed operands without descending into them.
pub(crate) trait Canonicalize {
    /// Negation preserves the magnitude of its operand exactly.
    fn negated_input(&self) -> Option<&Expr> {
        None
    }

    /// Can folding these operands leave a rounding residual at zero?
    fn fold_may_cancel(&self, _values: &[Array]) -> bool {
        false
    }

    fn input_mode(&self, _index: usize) -> InputMode {
        InputMode::Linear
    }

    fn canonicalize(&self, context: &mut CanonContext<'_>, args: CanonArgs<'_>) -> CanonExpr;
}

/// Bounds guaranteed by the cones introducing an auxiliary variable.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AuxSign {
    Free,
    Nonnegative,
    /// The caller's cone must guarantee strict positivity of every entry.
    Positive,
}

/// Context for canonicalization, tracking auxiliary variables and constraints.
pub(crate) struct CanonContext<'a> {
    constraints: Vec<ConeConstraint>,
    aux_vars: Vec<(ExprId, Shape)>,
    aux_signs: HashMap<ExprId, AuxSign>,
    state: &'a mut CanonState,
}

impl<'a> CanonContext<'a> {
    fn new(state: &'a mut CanonState) -> Self {
        CanonContext {
            constraints: Vec::new(),
            aux_vars: Vec::new(),
            aux_signs: HashMap::new(),
            state,
        }
    }

    fn new_aux_var(&mut self, shape: Shape, sign: AuxSign) -> LinExpr {
        self.new_shared_aux_var(None, shape, sign)
    }

    /// Pass a shared expression ID only when this variable is the complete
    /// result in both objective and constraint contexts.
    fn new_shared_aux_var(
        &mut self,
        shared_id: Option<ExprId>,
        shape: Shape,
        sign: AuxSign,
    ) -> LinExpr {
        let var_id = ExprId::new();
        self.aux_vars.push((var_id, shape.clone()));
        if let Some(expr_id) = shared_id {
            self.state.shared.insert(
                expr_id,
                SharedResult::Variable {
                    id: var_id,
                    shape: shape.clone(),
                    sign,
                },
            );
        }
        let t = LinExpr::variable(var_id, shape);
        if sign != AuxSign::Free {
            self.aux_signs.insert(var_id, sign);
            self.constraints
                .push(ConeConstraint::Nonnegative { a: t.clone() });
        }
        t
    }

    fn reuse_shared(&mut self, expr_id: ExprId) -> Option<LinExpr> {
        Some(match self.state.shared.get(&expr_id)? {
            SharedResult::Variable { id, shape, sign } => {
                if *sign != AuxSign::Free {
                    self.aux_signs.insert(*id, *sign);
                }
                LinExpr::variable(*id, shape.clone())
            }
            SharedResult::InvalidDomain(shape) => LinExpr::zeros(shape.clone()),
        })
    }

    fn variable_sign(&self, id: &ExprId) -> Sign {
        Sign::from_predicates(
            self.aux_signs.contains_key(id) || self.state.nonneg.contains(id),
            self.state.nonpos.contains(id),
        )
    }

    /// Infer a common sign from the offset and each sparse coefficient block.
    fn affine_sign(&self, x: &LinExpr) -> Sign {
        fn sign(values: &[f64]) -> Sign {
            Sign::from_predicates(
                values.iter().all(|&v| v >= 0.0),
                values.iter().all(|&v| v <= 0.0),
            )
        }

        // A rounded residual cannot certify a bound. Leave nonfinite
        // inputs in the cone for validation.
        if x.may_cancel || !x.is_finite() {
            return Sign::Unknown;
        }
        let mut result = sign(x.constant.as_slice());
        for (id, a) in &x.coeffs {
            // Rounding can erase an opposing coefficient. For rounded maps
            // only propagate signs through strictly positive cone bounds.
            if x.rounded_coeffs && self.aux_signs.get(id) != Some(&AuxSign::Positive) {
                return Sign::Unknown;
            }
            result = add_sign(result, mul_sign(sign(a.values()), self.variable_sign(id)));
            if result == Sign::Unknown {
                break;
            }
        }
        result
    }

    /// A fixed nonzero entry or a strictly signed term without cancellation
    /// rules out the all-zero vector.
    fn excludes_zero(&self, x: &LinExpr) -> bool {
        let nonzero_offset = x.has_offset();
        if x.is_reliable_constant() {
            return nonzero_offset && x.is_finite();
        }
        let strict_term = nonzero_offset
            || x.coeffs.iter().any(|(id, a)| {
                self.aux_signs.get(id) == Some(&AuxSign::Positive)
                    && a.values().iter().any(|&v| v != 0.0)
            });
        (strict_term && matches!(self.affine_sign(x), Sign::Nonnegative | Sign::Nonpositive))
            || (nonzero_offset && x.has_fixed_nonzero_entry())
    }

    /// A nonzero offset needs reliable coefficients too, since an erased
    /// term could cancel it. At exact zero only a positive cone can certify
    /// a strict bound.
    fn norm_bound_sign(&self, x: &LinExpr) -> AuxSign {
        if !x.rounded_offset && (!x.rounded_coeffs || !x.has_offset()) && self.excludes_zero(x) {
            AuxSign::Positive
        } else {
            AuxSign::Nonnegative
        }
    }

    fn norm_bound(&mut self, x: &LinExpr, shared_id: Option<ExprId>) -> LinExpr {
        self.new_shared_aux_var(shared_id, Shape::scalar(), self.norm_bound_sign(x))
    }

    fn invalid_domain(&mut self, shared_id: Option<ExprId>, shape: Shape) -> CanonExpr {
        if let Some(id) = shared_id {
            self.state
                .shared
                .insert(id, SharedResult::InvalidDomain(shape.clone()));
        }
        self.constraints.push(ConeConstraint::Zero {
            a: LinExpr::scalar(1.0),
        });
        CanonExpr::Linear(LinExpr::zeros(shape))
    }

    fn canonicalize_variable(
        &mut self,
        id: ExprId,
        shape: Shape,
        nonneg: bool,
        nonpos: bool,
    ) -> CanonExpr {
        let lin = LinExpr::variable(id, shape);
        if nonneg && self.state.nonneg.insert(id) {
            self.constraints
                .push(ConeConstraint::Nonnegative { a: lin.clone() });
        }
        if nonpos && self.state.nonpos.insert(id) {
            self.constraints
                .push(ConeConstraint::Nonnegative { a: lin.neg() });
        }
        CanonExpr::Linear(lin)
    }

    // Visit operands from left to right and reduce their parent last.
    // Each pending reduction owns the suffix starting at its result offset.
    fn canonicalize_expr(&mut self, expr: &Expr, for_objective: bool) -> CanonExpr {
        enum Step<'a> {
            Visit(&'a Expr, bool, bool),
            Reduce(&'a dyn crate::atoms::Atom, bool, usize, Option<ExprId>),
            Coefficient,
        }

        let mut pending = vec![Step::Visit(expr, for_objective, false)];
        let mut results = Vec::<CanonExpr>::new();
        while let Some(step) = pending.pop() {
            let (expr, objective, shared_parent) = match step {
                Step::Visit(expr, objective, shared) => (expr, objective, shared),
                Step::Reduce(atom, for_objective, start, shared_id) => {
                    let args = CanonArgs {
                        values: results.drain(start..),
                        for_objective,
                        shared_id,
                    };
                    let result = atom.canonicalize(self, args);
                    results.push(result);
                    continue;
                }
                Step::Coefficient => {
                    let value = results
                        .pop()
                        .expect("coefficient was canonicalized")
                        .into_linear();
                    results.push(CanonExpr::Linear(value.into_coefficient()));
                    continue;
                }
            };
            match expr.kind() {
                ExprKind::Variable(v) => results.push(self.canonicalize_variable(
                    expr.id(),
                    v.shape.clone(),
                    v.nonneg,
                    v.nonpos,
                )),
                ExprKind::Constant(c) => results.push(CanonExpr::Linear(LinExpr::from_array(
                    c.value.clone(),
                    c.shape.clone(),
                ))),
                ExprKind::Atom(atom) => {
                    // A shared parent can be the sole owner of its child.
                    let shared_id = (shared_parent || expr.is_shared()).then_some(expr.id());
                    if let Some(t) = shared_id.and_then(|id| self.reuse_shared(id)) {
                        results.push(CanonExpr::Linear(t));
                        continue;
                    }
                    // Fold before scheduling operands, including sparse reductions.
                    if let Some((value, may_cancel)) = evaluate_for_canonicalization(expr) {
                        results.push(match value {
                            ConstantEvaluation::Value(value) => CanonExpr::Linear(LinExpr {
                                may_cancel,
                                rounded_offset: folded_offset_may_round(expr),
                                ..LinExpr::from_array(value, expr.shape())
                            }),
                            ConstantEvaluation::InvalidDomain => {
                                self.invalid_domain(shared_id, expr.shape())
                            }
                        });
                        continue;
                    }
                    pending.push(Step::Reduce(
                        atom.as_ref(),
                        objective,
                        results.len(),
                        shared_id,
                    ));
                    for (i, arg) in atom.args().iter().enumerate().rev() {
                        let mode = match atom.input_mode(i) {
                            InputMode::Linear => false,
                            InputMode::Inherit => objective,
                            InputMode::Coefficient => {
                                pending.push(Step::Coefficient);
                                false
                            }
                            InputMode::Skip => continue,
                        };
                        pending.push(Step::Visit(arg, mode, shared_id.is_some()));
                    }
                }
            }
        }
        results.pop().expect("root was canonicalized")
    }
}

// Negation and scalar promotion preserve literal entries exactly.
fn folded_offset_may_round(mut expr: &Expr) -> bool {
    while let ExprKind::Atom(atom) = expr.kind() {
        let Some(input) = atom.negated_input().or_else(|| atom.promoted_input()) else {
            return true;
        };
        expr = input;
    }
    false
}
