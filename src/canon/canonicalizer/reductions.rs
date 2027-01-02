/*
Copyright 2027 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sums, cumulative sums, and traces.

use nalgebra::DMatrix;

use super::{AuxSign, CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms;
use crate::canon::LinExpr;
use crate::expr::eval::numeric::stored_values;
use crate::expr::{Array, Expr, Shape};
use crate::sparse::{csc_to_dense, dense_to_csc};

// With at most two nonzero literals, only one addition can round.
// Ignore both explicit and implicit zeros without densifying sparse inputs.
fn folded_sum_may_cancel(input: &Expr, values: &[Array]) -> bool {
    if let Some(literal) = input.constant_value() {
        let mut terms = stored_values(literal).iter().filter(|&&v| v != 0.0);
        if terms.nth(2).is_none() {
            return false;
        }
    }
    values.iter().any(Array::has_mixed_signs)
}

impl Canonicalize for atoms::Sum {
    fn fold_may_cancel(&self, values: &[Array]) -> bool {
        folded_sum_may_cancel(&self.0, values)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let ca = args.linear();
        CanonExpr::Linear(match self.1 {
            Some(axis) => ca.sum_axis(axis),
            None => ca.sum(),
        })
    }
}

impl Canonicalize for atoms::Trace {
    fn fold_may_cancel(&self, values: &[Array]) -> bool {
        folded_sum_may_cancel(&self.0, values)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let ca = args.linear();
        // Trace: sum of diagonal elements
        let n = ca.shape.rows().min(ca.shape.cols());
        let nrows = ca.shape.rows();

        // Sum diagonal of constant matrix
        let trace_const: f64 = (0..n).map(|i| ca.constant[(i, i)]).sum();

        // Sum diagonal elements of coefficient matrices
        // Diagonal position (i, i) in column-major order is at flat index i * nrows + i
        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &ca.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let mut new_coeff = DMatrix::zeros(1, var_size);

            for j in 0..var_size {
                let mut sum = 0.0;
                for i in 0..n {
                    let diag_idx = i * nrows + i; // column-major flat index for (i, i)
                    if diag_idx < coeff_dense.nrows() {
                        sum += coeff_dense[(diag_idx, j)];
                    }
                }
                new_coeff[(0, j)] = sum;
            }
            new_coeffs.insert(*var_id, dense_to_csc(&new_coeff));
        }

        CanonExpr::Linear(LinExpr {
            coeffs: new_coeffs,
            constant: DMatrix::from_element(1, 1, trace_const),
            shape: Shape::scalar(),
            may_cancel: ca.sum_may_cancel(),
            rounded_coeffs: ca.sum_rounds_coeffs(),
            rounded_offset: ca.rounded_offset || ca.has_offset(),
        })
    }
}

impl Canonicalize for atoms::Cumsum {
    fn fold_may_cancel(&self, values: &[Array]) -> bool {
        folded_sum_may_cancel(&self.0, values)
    }

    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let axis = self.1.unwrap_or(0);
        assert!(axis <= 1, "cumsum axis must be 0 or 1");

        let mut cx = args.linear();
        let rows = cx.shape.rows();
        let cols = cx.shape.cols();
        if [rows, cols][axis] == 1 {
            return CanonExpr::Linear(cx);
        }
        if cx.is_constant() {
            cx.may_cancel = cx.sum_may_cancel();
            cx.rounded_offset |= cx.has_offset();
            if axis == 0 {
                for j in 0..cx.constant.ncols() {
                    for i in 1..cx.constant.nrows() {
                        cx.constant[(i, j)] += cx.constant[(i - 1, j)];
                    }
                }
            } else {
                for j in 1..cx.constant.ncols() {
                    for i in 0..cx.constant.nrows() {
                        cx.constant[(i, j)] += cx.constant[(i, j - 1)];
                    }
                }
            }
            cx.coeffs.clear();
            return CanonExpr::Linear(cx);
        }
        let y = ctx.new_aux_var(cx.shape.clone(), AuxSign::Free);

        // Enforce y[i] - y[previous] = x[i], resetting at each axis boundary.
        for col in 0..cols {
            for row in 0..rows {
                let i = row + col * rows;
                let previous = match axis {
                    0 if row > 0 => Some(i - 1),
                    1 if col > 0 => Some(i - rows),
                    _ => None,
                };
                let yi = y.element(i);
                let xi = cx.element(i);
                let mut diff = yi.add(&xi.scale(-1.0));
                if let Some(previous) = previous {
                    let yi_prev = y.element(previous);
                    diff = diff.add(&yi_prev.scale(-1.0));
                }
                ctx.constraints.push(ConeConstraint::Zero { a: diff });
            }
        }

        CanonExpr::Linear(y)
    }
}
