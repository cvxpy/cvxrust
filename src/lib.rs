/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! # cvxrust
//!
//! A Rust implementation of Disciplined Convex Programming (DCP).
//!
//! cvxrust provides a domain-specific language for specifying convex optimization
//! problems in Rust, with automatic verification of convexity rules and efficient
//! solving via the Clarabel solver.
//!
//! ## Quick Start
//!
//! Use [`Expr::value`] to evaluate a variable or a compound
//! expression at a solution. [`Array::as_scalar`] extracts
//! the number from a result with exactly one entry.
//!
//! ```
//! use cvxrust::prelude::*;
//! # fn main() -> Result<()> {
//!
//! // Minimize ||x||_2 subject to sum(x) = 1, x >= 0.
//! let x = variable(5);
//! let solution = Problem::minimize(norm2(&x))
//!     .subject_to([sum(&x).eq(1.0), x.ge(0.0)])
//!     .solve()?;
//!
//! assert_eq!(solution.status, SolveStatus::Optimal);
//! let point = x.value(&solution)?;
//! let total = sum(&x).value(&solution)?.as_scalar()?;
//! println!("x = {point:?}, sum(x) = {total}");
//! # Ok(())
//! # }
//! ```
//!
//! ## DCP Rules
//!
//! cvxrust enforces [Disciplined Convex Programming](https://dcp.stanford.edu/) rules:
//!
//! - **Objective:** `minimize(convex)` or `maximize(concave)`
//! - **Constraints:** `convex <= concave`, `concave >= convex`, `affine == affine`
//!
//! Absolute value, supported norms, positive even integer powers, and
//! [`sum_squares`] are convex for affine, nonnegative convex, or nonpositive
//! concave arguments. The same rule applies to the numerator of
//! [`quad_over_lin`], whose scalar denominator must be concave or affine.
//! For example, `norm2(&exp(&x))` is convex. A bound such as `x.ge(0.0)`
//! does not change the sign inferred for `x` during DCP analysis.
//!
//! Operators `+`, `-`, `*`, and `/` act elementwise with broadcasting.
//! Use [`matmul`] for matrix multiplication.
//!
//! DCP multiplication (`*` or `matmul`) requires a constant operand. Nonnegative
//! weights preserve convexity and concavity; nonpositive weights reverse them.
//! Mixed-sign weights require an affine operand. Zero weights retain domain
//! restrictions and do not make non-DCP operands valid. Finite constant
//! subexpressions are evaluated with their nonlinear domains checked.
//!
//! Division follows the same sign rules. Divisors may contain only constants,
//! arithmetic, and shape operations, without variables or nonlinear atoms.
//! Entries must be finite and nonzero, with finite reciprocals; invalid divisors
//! or incompatible shapes panic at construction.
//!
//! ## Supported Atoms
//!
//! ### Affine
//!
//! | Operation | Atoms |
//! | --- | --- |
//! | Arithmetic | `+`, `-`, `*`, `/` under the rules above |
//! | Aggregation | [`sum`], [`sum_axis`], [`cumsum`], [`cumsum_axis`], [`trace`] |
//! | Shape and layout | [`reshape`], [`flatten`], [`transpose`], [`diag`], [`promote`], [`vstack`], [`hstack`] |
//! | Indexing | [`index`], [`index_col`], [`slice`](fn@slice), [`slice_cols`], [`select`] |
//! | Products | [`matmul`], [`dot`] with a constant operand |
//!
//! ### Convex
//!
//! - [`norm`], [`norm1`], [`norm2`], [`norm_inf`], [`norm_fro`]
//! - [`abs`], [`pos`], [`neg_part`], [`maximum`]
//! - [`exp`], [`log_sum_exp`], [`logistic`], [`rel_entr`], [`kl_div`]
//! - [`sum_squares`], [`quad_over_lin`], [`quad_form`] with a PSD matrix
//! - [`inv_pos`], [`power`] for `p > 1` or `p < 0`
//!
//! ### Concave
//!
//! - [`log`], [`log1p`], [`sqrt`], [`entropy`], [`minimum`]
//! - [`quad_form`] with an NSD matrix
//! - [`power`] for `0 < p < 1`
//!
//! ## Architecture
//!
//! - **Expressions** share immutable subexpressions
//! - **DCP verification** via curvature and sign tracking
//! - **Canonicalization** transforms to affine + cone constraints
//! - **Quadratic objectives** use native quadratic terms for eligible affine inputs
//! - **Clarabel** solves linear and quadratic programs with second-order,
//!   exponential, and power cones

mod atoms;
mod canon;
mod constraints;
mod dcp;
mod error;
mod expr;
mod problem;
mod solver;
mod sparse;

pub use atoms::{
    abs, cumsum, cumsum_axis, diag, dot, entropy, exp, flatten, hstack, index, index_col, inv_pos,
    kl_div, log, log_sum_exp, log1p, logistic, matmul, maximum, minimum, neg_part, norm, norm_fro,
    norm_inf, norm1, norm2, pos, power, promote, quad_form, quad_over_lin, rel_entr, reshape,
    select, slice, slice_cols, sqrt, sum, sum_axis, sum_squares, trace, transpose, vstack,
};
pub use constraints::{Constraint, ConstraintId};
pub use dcp::{Curvature, Sign};
pub use error::{CvxError, Result, SolverFailure};
pub use expr::{
    Array, AxisIndex, ConstantInput, Evaluable, Expr, ExprId, Shape, VariableBuilder, constant,
    eye, ones, variable, zeros,
};
pub use problem::{CompiledProblem, Cone, Objective, Problem};
pub use solver::{Settings, Solution, SolveStatus};

/// Common imports for modeling and solving problems.
pub mod prelude {
    pub use crate::{
        Array, AxisIndex, Constraint, ConstraintId, Curvature, CvxError, Evaluable, Expr, ExprId,
        Objective, Problem, Result, Settings, Shape, Sign, Solution, SolveStatus, VariableBuilder,
        abs, constant, constraint, cumsum, cumsum_axis, diag, dot, entropy, exp, eye, flatten,
        hstack, index, index_col, inv_pos, kl_div, log, log_sum_exp, log1p, logistic, matmul,
        maximum, minimum, neg_part, norm, norm_fro, norm_inf, norm1, norm2, ones, pos, power,
        promote, quad_form, quad_over_lin, rel_entr, reshape, select, slice, slice_cols, sqrt, sum,
        sum_axis, sum_squares, trace, transpose, variable, vstack, zeros,
    };
}
