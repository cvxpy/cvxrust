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
//! ```ignore
//! use cvxrust::prelude::*;
//!
//! // Create variables
//! let x = variable(5);
//!
//! // Build and solve a least-squares problem
//! let a = constant_dmatrix(/* your matrix */);
//! let b = constant_vec(/* your vector */);
//!
//! let solution = Problem::minimize(sum_squares(&(matmul(&a, &x) - &b)))
//!     .subject_to([x.ge(constant(0.0))])
//!     .solve()?;
//!
//! println!("Optimal value: {}", solution.value.unwrap());
//! ```
//!
//! ## DCP Rules
//!
//! cvxrust enforces [Disciplined Convex Programming](https://dcp.stanford.edu/) rules:
//!
//! - **Objective:** `minimize(convex)` or `maximize(concave)`
//! - **Constraints:** `convex <= concave`, `concave >= convex`, `affine == affine`
//!
//! Curvature follows DCP composition rules (e.g., `convex + convex = convex`).
//! See <https://dcp.stanford.edu/> for details.
//!
//! The operators `+`, `-`, `*`, and `/` act elementwise and broadcast compatible
//! shapes. Use [`atoms::matmul`] for matrix multiplication.
//!
//! Division accepts constant scalar, vector, or matrix divisors, including
//! expressions built from constants, arithmetic, and shape operations. Divisors
//! containing variables or nonlinear atoms are rejected. Each divisor entry
//! must be finite and nonzero, with a finite reciprocal; invalid divisors panic
//! when constructing the expression. Division uses multiplication by these
//! reciprocals, so the same DCP sign rules apply.
//!
//! ```
//! use cvxrust::prelude::*;
//!
//! let x = variable((2, 2));
//! let divisors = constant_matrix(vec![2.0, 4.0], 1, 2);
//! let quotient = &x / &divisors;
//! let solution = Problem::minimize(sum(&quotient))
//!     .constraint(x.eq(8.0))
//!     .solve()
//!     .unwrap();
//!
//! let values = quotient.value(&solution);
//! assert!((values[(0, 0)] - 4.0).abs() < 1e-6);
//! assert!((values[(1, 1)] - 2.0).abs() < 1e-6);
//! ```
//!
//! Multiplication by constant scalars or arrays preserves convexity
//! and concavity when their entries are known to be nonnegative, and reverses
//! them when the entries are known to be nonpositive. Mixed-sign weights require
//! an affine operand. All-zero weights give constant curvature while retaining
//! the operand's domain restrictions. An operand with unknown curvature remains
//! non-DCP even when multiplied by zero.
//!
//! For example, minimize the weighted L1 norm `2 * abs(x_0) + 3 * abs(x_1)`:
//!
//! ```
//! use cvxrust::prelude::*;
//!
//! let x = variable(2);
//! let weights = constant_vec(vec![2.0, 3.0]);
//! let solution = Problem::minimize(sum(&(weights * abs(&x))))
//!     .subject_to([x.ge(0.0), sum(&x).eq(1.0)])
//!     .solve()
//!     .unwrap();
//!
//! assert!((solution[&x][(0, 0)] - 1.0).abs() < 1e-5);
//! assert!(solution[&x][(1, 0)].abs() < 1e-5);
//! assert!((solution.value.unwrap() - 2.0).abs() < 1e-5);
//! ```
//!
//! ## Supported Atoms
//!
//! ### Affine (both convex and concave)
//! - Elementwise arithmetic: `+`, `-`; `*` and `/` by constant scalars or arrays
//!   (nonzero divisors)
//! - Aggregation: `sum`, `sum_axis`, `cumsum`, `cumsum_axis`, `trace`
//! - Structural: `reshape`, `transpose`, `vstack`, `hstack`
//! - Linear algebra: `matmul`, `dot`
//! - Broadcasting: `promote`
//!
//! ### Convex
//! - Norms: `norm1`, `norm2`, `norm_inf`
//! - Element-wise: `abs`, `pos`, `neg_part`
//! - Aggregation: `maximum`, `sum_squares`
//! - Quadratic: `quad_form` (with PSD matrix), `quad_over_lin`
//!
//! ### Concave
//! - Aggregation: `minimum`
//! - Quadratic: `quad_form` (with NSD matrix)
//!
//! ## Architecture
//!
//! - **Expression trees** built using the `Expr` enum with `Arc` sharing
//! - **DCP verification** via curvature and sign tracking
//! - **Canonicalization** transforms to affine + cone constraints
//! - **Native QP** for quadratic objectives (not SOCP reformulation)
//! - **Clarabel solver** for LP, QP, and SOCP problems

pub mod atoms;
pub mod canon;
pub mod constraints;
pub mod dcp;
pub mod error;
pub mod expr;
pub mod problem;
pub mod solver;
pub mod sparse;

/// Prelude module for convenient imports.
///
/// ```ignore
/// use cvxrust::prelude::*;
/// ```
pub mod prelude {
    // Expression types
    pub use crate::expr::{
        Array, AxisIndex, Evaluable, Expr, ExprId, IntoConstant, Shape, VariableBuilder,
        VariableExt, constant, constant_dmatrix, constant_matrix, constant_sparse, constant_vec,
        eye, ones, variable, zeros,
    };

    // Atoms
    pub use crate::atoms::{
        abs, cumsum, cumsum_axis, diag, dot, entropy, exp, flatten, hstack, indexc, log, matmul,
        max2, maximum, min2, minimum, neg_part, norm, norm_inf, norm1, norm2, pos, power, promote,
        quad_form, quad_over_lin, reshape, select, slicec, sqrt, sum, sum_axis, sum_squares, trace,
        transpose, try_norm, vstack,
    };

    // Constraints
    pub use crate::constraint;
    pub use crate::constraints::{Constraint, ConstraintExt};

    // DCP
    pub use crate::dcp::{Curvature, Sign};

    // Problem
    pub use crate::problem::{Objective, Problem, ProblemBuilder};

    // Solver
    pub use crate::solver::{Settings, Solution, SolveStatus};

    // Errors
    pub use crate::error::{CvxError, Result};
}

// Re-export main types at crate root
pub use error::{CvxError, Result};
pub use problem::Problem;
pub use solver::{Solution, SolveStatus};
