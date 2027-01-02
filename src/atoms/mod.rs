/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Private atom families with public constructors re-exported by the crate.

mod arithmetic;
mod atom;
mod broadcast;
mod exponential;
mod norms;
mod piecewise;
mod power;
mod quadratic;
mod reductions;
mod structural;

pub(crate) use arithmetic::{Add, MatMul, Mul, Neg, Promote, add_exprs, mul_exprs, sub_exprs};
pub(crate) use atom::{Atom, ShapeRule};
pub(crate) use exponential::{Divergence, Entropy, Exp, Log, Log1p, LogSumExp, Logistic};
pub(crate) use norms::{Abs, MatrixNorm, Norm1, Norm2, NormInf};
pub(crate) use piecewise::{Maximum, Minimum, NegPart, Pos};
pub(crate) use power::Power;
pub(crate) use quadratic::{QuadForm, QuadOverLin, SumSquares};
pub(crate) use reductions::{Cumsum, Sum, Trace};
pub(crate) use structural::{Diag, HStack, Index, Reshape, Transpose, VStack};

pub use arithmetic::{dot, matmul, promote};
pub use reductions::{cumsum, cumsum_axis, sum, sum_axis, trace};
pub use structural::{
    diag, flatten, hstack, index, index_col, reshape, select, slice, slice_cols, transpose, vstack,
};

pub use exponential::{entropy, exp, kl_div, log, log_sum_exp, log1p, logistic, rel_entr};
pub use norms::{abs, norm, norm_fro, norm_inf, norm1, norm2};
pub use piecewise::{maximum, minimum, neg_part, pos};
pub use power::{inv_pos, power, sqrt};
pub use quadratic::{quad_form, quad_over_lin, sum_squares};
