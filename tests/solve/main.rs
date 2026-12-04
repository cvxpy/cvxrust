/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solve integration tests, grouped by behavior.

mod atoms;
mod broadcasting;
mod constant_products;
mod constants;
mod division;
mod domains;
mod matrix;
mod objectives;
mod power;
mod statuses;
mod stress;
mod weighted;

/// Tolerance for comparing floating point results.
const TOL: f64 = 1e-4;
