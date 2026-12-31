/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Affine arithmetic, products, and reductions.

use nalgebra::DMatrix;

use super::{CanonContext, CanonExpr, Canonicalize, ConeConstraint};
use crate::atoms;
use crate::atoms::broadcast::broadcast_exprs;
use crate::canon::lin_expr::LinExpr;
use crate::expr::{Expr, ExprKind, Shape};
use crate::sparse::{csc_to_dense, dense_to_csc};

impl Canonicalize for atoms::Add {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, for_objective: bool) -> CanonExpr {
        let [a, b] = &self.0;
        let (a, b) = broadcast_exprs(a.clone(), b.clone());
        ctx.canonicalize_expr(&a, for_objective)
            .add(ctx.canonicalize_expr(&b, for_objective))
    }
}

impl Canonicalize for atoms::Neg {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, for_objective: bool) -> CanonExpr {
        ctx.canonicalize_expr(&self.0, for_objective).neg()
    }
}

impl Canonicalize for atoms::Mul {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, for_objective: bool) -> CanonExpr {
        let [a, b] = &self.0;
        let result_shape = a
            .shape()
            .broadcast(&b.shape())
            .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", a.shape(), b.shape()));
        // Direct multiplication operands need the same broadcasting as operator-built ones.
        let (a, b) = broadcast_exprs(a.clone(), b.clone());
        let (a, b) = (&a, &b);

        // Variable-free nonlinear atoms can still introduce auxiliary coefficients.
        let a_is_const = a.curvature().is_constant();
        let b_is_const = b.curvature().is_constant();

        // Handle scalar multiplication first (most common case)
        let scalar_operand = scalar_constant_value(a)
            .map(|scalar| (scalar, b))
            .or_else(|| scalar_constant_value(b).map(|scalar| (scalar, a)));
        if let Some((scalar, other)) = scalar_operand {
            return match ctx.canonicalize_expr(other, for_objective) {
                CanonExpr::Linear(l) => CanonExpr::Linear(LinExpr {
                    shape: result_shape,
                    ..l.scale(scalar)
                }),
                CanonExpr::Quadratic(q) => CanonExpr::Quadratic(q.scale(scalar)),
            };
        }

        let (constant, other) = match (a_is_const, b_is_const) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            (true, true) => {
                let ca = ctx.canonicalize_expr(a, false).as_linear().clone();
                let cb = ctx.canonicalize_expr(b, false).as_linear().clone();
                let result = ca.constant.component_mul(&cb.constant);
                return CanonExpr::Linear(LinExpr {
                    coeffs: std::collections::HashMap::new(),
                    constant: result,
                    shape: result_shape,
                });
            }
            (false, false) => {
                panic!("cannot canonicalize product of two non-constant expressions")
            }
        };
        let constant = ctx.canonicalize_expr(constant, false).as_linear().clone();
        if constant.shape.is_scalar() {
            let scalar = constant.constant[(0, 0)];
            return match ctx.canonicalize_expr(other, for_objective) {
                CanonExpr::Linear(l) => CanonExpr::Linear(LinExpr {
                    shape: result_shape,
                    ..l.scale(scalar)
                }),
                CanonExpr::Quadratic(q) => CanonExpr::Quadratic(q.scale(scalar)),
            };
        }
        let other = ctx.canonicalize_expr(other, false);
        CanonExpr::Linear(LinExpr {
            shape: result_shape,
            ..other.as_linear().mul_elementwise(&constant.constant)
        })
    }
}

impl Canonicalize for atoms::MatMul {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let [a, b] = &self.0;
        let a_is_const = a.curvature().is_constant();
        let b_is_const = b.curvature().is_constant();
        let result_shape = a.shape().matmul(&b.shape()).unwrap_or_else(|| {
            panic!(
                "cannot matrix-multiply shapes {} and {}",
                a.shape(),
                b.shape()
            )
        });

        if a_is_const && !b_is_const {
            let ca = ctx.canonicalize_expr(a, false).as_linear().clone();
            let cb = ctx.canonicalize_expr(b, false);
            let left = if a.shape().is_vector() {
                ca.constant.transpose()
            } else {
                ca.constant
            };
            return CanonExpr::Linear(cb.as_linear().left_multiply(&left, result_shape));
        }
        if b_is_const && !a_is_const {
            let ca = ctx.canonicalize_expr(a, false);
            let cb = ctx.canonicalize_expr(b, false);
            return CanonExpr::Linear(
                ca.as_linear()
                    .right_multiply(&cb.as_linear().constant, result_shape),
            );
        }
        if a_is_const && b_is_const {
            // Both constant - evaluate and return constant
            let ca = ctx.canonicalize_expr(a, false).as_linear().clone();
            let cb = ctx.canonicalize_expr(b, false).as_linear().clone();
            let left = if a.shape().is_vector() {
                ca.constant.transpose()
            } else {
                ca.constant
            };
            let result = left * cb.constant;
            return CanonExpr::Linear(LinExpr {
                coeffs: std::collections::HashMap::new(),
                constant: result.reshape_generic(
                    nalgebra::Dyn(result_shape.rows()),
                    nalgebra::Dyn(result_shape.cols()),
                ),
                shape: result_shape,
            });
        }
        panic!("cannot canonicalize matrix product of two non-constant expressions")
    }
}

impl Canonicalize for atoms::Sum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let ca = ctx.canonicalize_expr(&self.0, false);
        CanonExpr::Linear(match self.1 {
            Some(axis) => ca.as_linear().sum_axis(axis),
            None => ca.as_linear().sum(),
        })
    }
}

impl Canonicalize for atoms::Trace {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let ca = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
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
        })
    }
}

impl Canonicalize for atoms::Cumsum {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, _: bool) -> CanonExpr {
        let axis = self.1.unwrap_or(0);
        assert!(axis <= 1, "cumsum axis must be 0 or 1");

        let mut cx = ctx.canonicalize_expr(&self.0, false).as_linear().clone();
        if cx.is_constant() {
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
        let rows = cx.shape.rows();
        let cols = cx.shape.cols();
        let (_, y) = ctx.new_aux_var(cx.shape.clone());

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

fn scalar_constant_value(expr: &Expr) -> Option<f64> {
    match expr.kind() {
        ExprKind::Constant(c) => c.value.scalar_entry(),
        ExprKind::Atom(atom) => scalar_constant_value(atom.promoted_input()?),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{VariableDomains, canonicalize};
    use crate::prelude::*;
    use crate::problem::tests::{assert_infeasible, solve};
    use nalgebra::DMatrix;

    #[test]
    fn constant_products_preserve_shapes_and_domains() {
        let x = variable(());
        let nonnegative = x.with_variable_data(|v| v.nonneg = true);
        for zero in [0.0 * &nonnegative, quad_form(&nonnegative, &constant(0.0))] {
            for (left_shape, right_shape, expected) in [
                (Shape::vector(2), Shape::matrix(2, 1), 5.0),
                (Shape::matrix(2, 1), Shape::vector(2), 5.0),
                (Shape::vector(2), Shape::vector(2), 5.0),
                (Shape::matrix(2, 1), Shape::matrix(2, 1), 5.0),
                (Shape::matrix(1, 2), Shape::matrix(1, 2), 5.0),
                (Shape::scalar(), Shape::scalar(), 2.0),
            ] {
                let a = promote(&zero, left_shape) + constant(1.0);
                let b = if right_shape.is_scalar() {
                    &zero + constant(2.0)
                } else {
                    reshape(&constant(vec![2.0, 3.0]), right_shape)
                };
                for product in [&a * &b, &b * &a] {
                    let objective = if product.shape().is_vector() {
                        sum(&diag(&product))
                    } else {
                        sum(&product)
                    };
                    solve(
                        &Problem::minimize(objective.clone()).subject_to([x.eq(1.0)]),
                        expected,
                    );
                    let canonical = canonicalize(&product, false, &mut VariableDomains::default());
                    assert_eq!(canonical.expr.as_linear().shape, product.shape());
                    let infeasible = Problem::minimize(objective).subject_to([x.le(-1.0)]);
                    assert_infeasible(infeasible);
                }
            }
        }
    }

    #[test]
    fn linear_products_preserve_vector_shape() {
        let x = variable((2, 1));
        let coefficients = reshape(&constant(vec![2.0, 3.0]), 2);
        let scalar = promote(&constant(2.0), 2);
        let column = constant(DMatrix::from_vec(2, 1, vec![2.0, 3.0]));
        for (product, expected) in [
            (&scalar * &column, 10.0),
            (&column * &scalar, 10.0),
            (&coefficients * &x, 5.0),
            (&x * &coefficients, 5.0),
        ] {
            assert_eq!(product.shape(), Shape::vector(2));
            solve(
                &Problem::minimize(sum(&diag(&product))).subject_to([x.eq(1.0)]),
                expected,
            );
            let canonical = canonicalize(&product, false, &mut VariableDomains::default());
            assert_eq!(canonical.expr.as_linear().shape, product.shape());
        }
    }

    #[test]
    fn cumulative_constant_multipliers_preserve_values_and_domains() {
        let x = variable(());
        let zero = quad_form(&x.with_variable_data(|v| v.nonneg = true), &constant(0.0));
        let y = variable(2);
        let matrix = variable((2, 2));
        let coefficients = cumsum(&(&zero + constant(vec![1.0, 2.0])));
        let matrix_constant = &zero + constant(DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let row_sums = cumsum(&matrix_constant);
        let column_sums = cumsum_axis(&matrix_constant, 1);
        for (objective, expected) in [
            (cumsum(&(&zero + constant(2.0))) * &x, 6.0),
            (sum(&(&coefficients * &y)), 4.0),
            (sum(&(&y * &coefficients)), 4.0),
            (matmul(&transpose(&coefficients), &y), 4.0),
            (matmul(&transpose(&y), &coefficients), 4.0),
            (sum(&(cumsum(&coefficients) * &y)), 5.0),
            (sum(&(&row_sums * &matrix)), 14.0),
            (sum(&matmul(&row_sums, &y)), 14.0),
            (sum(&(&column_sums * &matrix)), 13.0),
        ] {
            solve(
                &Problem::minimize(objective.clone()).subject_to([
                    x.eq(3.0),
                    y.eq(1.0),
                    matrix.eq(1.0),
                ]),
                expected,
            );
            let infeasible =
                Problem::minimize(objective).subject_to([x.le(-1.0), y.eq(1.0), matrix.eq(1.0)]);
            assert_infeasible(infeasible);
        }
    }
}
