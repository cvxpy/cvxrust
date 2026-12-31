/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Linear and quadratic expressions in canonical form.

mod linear;
mod products;
mod quadratic;
mod stacking;

#[cfg(test)]
mod tests;

pub use linear::LinExpr;
pub(super) use linear::SignAccuracy;
pub use quadratic::QuadExpr;
