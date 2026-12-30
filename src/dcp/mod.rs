/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! DCP (Disciplined Convex Programming) analysis.
//!
//! This module provides the core DCP analysis functionality:
//! - Curvature tracking (convex, concave, affine, constant)
//! - Sign tracking (non-negative, non-positive, unknown)
//! - DCP composition rules

mod analysis;
pub(crate) mod composition;
pub mod curvature;
pub(crate) mod monotonicity;
pub mod sign;

pub(crate) use analysis::Analysis;
pub(crate) use analysis::Request;
pub use curvature::Curvature;
#[cfg(test)]
pub(crate) use curvature::PsdStatus;
pub use sign::Sign;
