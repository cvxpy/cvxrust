/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Private atom families with public constructors re-exported by the crate.

pub(crate) mod arithmetic;
pub(crate) mod broadcast;
pub(crate) mod exponential;
pub(crate) mod norms;
pub(crate) mod piecewise;
pub(crate) mod power;
pub(crate) mod properties;
pub(crate) mod quadratic;
pub(crate) mod reductions;
pub(crate) mod structural;

pub use arithmetic::{dot, matmul, promote};
pub use reductions::{cumsum, cumsum_axis, sum, sum_axis, trace};
pub use structural::{
    diag, flatten, hstack, index, index_col, reshape, select, slice, slice_cols, transpose, vstack,
};

pub use exponential::{entropy, exp, log};
pub use norms::{abs, norm, norm_fro, norm_inf, norm1, norm2};
pub use piecewise::{maximum, minimum, neg_part, pos};
pub use power::{power, sqrt};
pub use quadratic::{quad_form, quad_over_lin, sum_squares};
