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
pub(crate) mod broadcast;
pub mod nonlinear;

// Re-export affine operations
pub use affine::{
    cumsum, cumsum_axis, diag, dot, flatten, hstack, index, indexc, matmul, promote, reshape,
    select, slice, slicec, sum, sum_axis, trace, transpose, vstack,
};

// Re-export nonlinear atoms
pub use nonlinear::{
    abs, entropy, exp, log, max2, maximum, min2, minimum, neg_part, norm, norm_inf, norm1, norm2,
    pos, power, quad_form, quad_over_lin, sqrt, sum_squares, try_norm,
};
