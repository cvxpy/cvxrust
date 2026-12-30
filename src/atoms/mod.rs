/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Atom functions for building expressions.
//!
//! Atoms are the building blocks of optimization problems. They include:
//!
//! - **Affine atoms**: Operations that preserve linearity (add, mul, sum, reshape, etc.)
//! - **Nonlinear atoms**: Operations with specific curvature (norms, quadratic forms, etc.)

pub mod affine;
pub(crate) mod arithmetic;
mod atom;
pub(crate) mod broadcast;
pub(crate) mod exponential;
pub(crate) mod norms;
pub(crate) mod piecewise;
pub(crate) mod power;
pub(crate) use atom::{Atom, ShapeRule};
pub(crate) mod quadratic;
pub(crate) mod reductions;

// Re-export affine operations
pub use affine::{
    diag, flatten, hstack, index, index_col, reshape, select, slice, slice_cols, transpose, vstack,
};
pub use arithmetic::{dot, matmul, promote};
pub use reductions::{cumsum, cumsum_axis, sum, sum_axis, trace};

// Re-export nonlinear atoms
pub use exponential::{entropy, exp, log};
pub use norms::{abs, norm, norm_fro, norm_inf, norm1, norm2};
pub use piecewise::{maximum, minimum, neg_part, pos};
pub use power::{power, sqrt};
pub use quadratic::{quad_form, quad_over_lin, sum_squares};

pub(crate) use norms::{Abs, MatrixNorm, Norm1, Norm2, NormInf};

pub(crate) use piecewise::{Maximum, Minimum, NegPart, Pos};

pub(crate) use exponential::{Entropy, Exp, Log};

pub(crate) use power::Power;

pub(crate) use quadratic::{QuadForm, QuadOverLin, SumSquares};

pub(crate) use arithmetic::{Add, MatMul, Mul, Neg, Promote};

pub(crate) use reductions::{Cumsum, Sum, Trace};
