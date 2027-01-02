/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Arithmetic, matrix products, and scalar promotion.

use super::{CanonArgs, CanonContext, CanonExpr, Canonicalize, InputMode};
use crate::atoms;
use crate::canon::LinExpr;
use crate::expr::{Array, Expr, ExprKind, Shape};

fn negated_input(expr: &Expr) -> Option<&Expr> {
    match expr.kind() {
        ExprKind::Atom(op) => op.negated_input(),
        _ => None,
    }
}

impl atoms::Add {
    fn has_opposite_inputs(&self) -> bool {
        let [a, b] = &self.0;
        negated_input(b).is_some_and(|x| x.id() == a.id())
            || negated_input(a).is_some_and(|x| x.id() == b.id())
    }
}

impl Canonicalize for atoms::Add {
    fn fold_may_cancel(&self, values: &[Array]) -> bool {
        // One addition of signed literals preserves the sign. A previously
        // rounded operand can instead leave a spurious nonzero residual.
        if self.has_opposite_inputs()
            || self
                .0
                .iter()
                .all(|x| negated_input(x).unwrap_or(x).is_constant())
        {
            return false;
        }
        matches!(values, [a, b] if (!a.is_nonneg() && !b.is_nonpos())
            || (!a.is_nonpos() && !b.is_nonneg()))
    }

    fn input_mode(&self, _: usize) -> InputMode {
        InputMode::Inherit
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let (left, right) = (args.take(), args.take());
        // A shared expression minus itself is zero even if its two
        // occurrences introduced distinct auxiliaries. Keep both domains
        // and leave nonfinite data visible for validation.
        match (&left, &right) {
            (CanonExpr::Linear(x), CanonExpr::Linear(y))
                if self.has_opposite_inputs() && x.is_finite() && y.is_finite() =>
            {
                CanonExpr::Linear(LinExpr::zeros(x.shape.clone()))
            }
            _ => left.add(right),
        }
    }
}

impl Canonicalize for atoms::Neg {
    fn negated_input(&self) -> Option<&Expr> {
        Some(&self.0)
    }

    fn input_mode(&self, _: usize) -> InputMode {
        InputMode::Inherit
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        args.take().neg()
    }
}

fn product_input_mode(args: &[Expr; 2], index: usize, default_mode: InputMode) -> InputMode {
    // A literal already supplies the coefficient. Otherwise identify a
    // computed coefficient before lowering, as in (0 * x + 1) * y.
    if args.iter().any(Expr::is_constant) || !args[index].curvature().is_constant() {
        default_mode
    } else {
        InputMode::Coefficient
    }
}

impl CanonArgs<'_> {
    fn product_operand(&mut self, expr: &Expr) -> CanonExpr {
        let value = self.take();
        let CanonExpr::Linear(mut x) = value else {
            return value;
        };
        // After enforcing domains, drop zero blocks before products densify them.
        x.coeffs
            .retain(|_, block| block.values().iter().any(|&v| v != 0.0));
        // Overflow can hide a zero multiplier. Only then revisit curvature
        // to keep a computed constant's overflow in the affected entries.
        if x.coeffs
            .values()
            .any(|block| block.values().iter().any(|v| !v.is_finite()))
            && expr.curvature().is_constant()
        {
            x = x.into_coefficient();
        }
        CanonExpr::Linear(x)
    }
}

impl atoms::Mul {
    // A promoted literal can scale sparse coefficients directly.
    fn scalar_factor(&self) -> Option<(usize, f64)> {
        self.0.iter().enumerate().find_map(|(i, expr)| {
            let mut value = expr;
            while let ExprKind::Atom(atom) = value.kind() {
                value = atom.promoted_input()?;
            }
            Some((i, value.constant_value()?.scalar_entry()?))
        })
    }
}

impl Canonicalize for atoms::Mul {
    fn input_mode(&self, index: usize) -> InputMode {
        if let Some((i, _)) = self.scalar_factor() {
            return if index == i {
                InputMode::Skip
            } else {
                InputMode::Inherit
            };
        }
        product_input_mode(&self.0, index, InputMode::Inherit)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        if let Some((i, scalar)) = self.scalar_factor() {
            return scale(args.take(), scalar, &self.0[i].shape());
        }
        let a = args.product_operand(&self.0[0]);
        let b = args.product_operand(&self.0[1]);
        let (factor, other) = match (a, b) {
            (CanonExpr::Linear(c), other) if c.coeffs.is_empty() => (c, other),
            (other, CanonExpr::Linear(c)) if c.coeffs.is_empty() => (c, other),
            _ => panic!("cannot canonicalize product of two non-constant expressions"),
        };
        if factor.shape.is_scalar_like() {
            let mut result = scale(other, factor.constant[(0, 0)], &factor.shape);
            if let CanonExpr::Linear(l) = &mut result {
                l.may_cancel |= factor.may_cancel;
                l.rounded_coeffs = true;
                l.rounded_offset = true;
            }
            return result;
        }
        let (factor, other) = factor.broadcast_pair(other.into_linear());
        CanonExpr::Linear(other.mul_elementwise(&factor))
    }
}

fn scale(expr: CanonExpr, scalar: f64, shape: &Shape) -> CanonExpr {
    match expr {
        CanonExpr::Linear(l) => {
            let shape = l
                .shape
                .try_broadcast(shape)
                .unwrap_or_else(|e| panic!("{e}"));
            CanonExpr::Linear(l.broadcast_to(&shape).scale(scalar))
        }
        CanonExpr::Quadratic(q) => CanonExpr::Quadratic(q.scale(scalar)),
    }
}

impl Canonicalize for atoms::MatMul {
    fn fold_may_cancel(&self, values: &[Array]) -> bool {
        values.iter().any(Array::has_mixed_signs)
    }

    fn input_mode(&self, index: usize) -> InputMode {
        product_input_mode(&self.0, index, InputMode::Linear)
    }

    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let a = args.product_operand(&self.0[0]).into_linear();
        let b = args.product_operand(&self.0[1]).into_linear();
        let shape = a
            .shape
            .try_matmul(&b.shape)
            .unwrap_or_else(|e| panic!("{e}"));
        // Each output entry sums products of the two operands.
        let may_cancel = a.sum_may_cancel() || b.sum_may_cancel();
        let mut result = if a.coeffs.is_empty() {
            let left = if a.shape.is_vector() {
                a.constant.transpose()
            } else {
                a.constant
            };
            b.left_multiply(&left, shape)
        } else if b.coeffs.is_empty() {
            a.right_multiply(&b.constant, shape)
        } else {
            panic!("cannot canonicalize matrix product of two non-constant expressions")
        };
        result.may_cancel = may_cancel;
        result.rounded_coeffs = true;
        result.rounded_offset = true;
        CanonExpr::Linear(result)
    }
}

impl Canonicalize for atoms::Promote {
    fn canonicalize(&self, _: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let Self(_, target_shape) = self;
        let value = args.take();
        if value.as_linear().size() != 1 {
            return value;
        }
        CanonExpr::Linear(value.as_linear().expand_scalar(target_shape.clone()))
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{CanonState, canonicalize};
    use crate::prelude::*;
    use crate::problem::tests::{assert_infeasible, solve};
    use nalgebra::DMatrix;

    #[test]
    fn literal_products_drop_zero_coefficient_blocks() {
        let x = variable(3);
        let a = 0.0 * &x + ones(3);
        let w = ones(3);
        for product in [&w * &a, &a * &w, matmul(&ones((1, 3)), &a), dot(&a, &w)] {
            let result = canonicalize(&product, false, &mut CanonState::default());
            assert!(result.expr.as_linear().coeffs.is_empty());
        }
    }

    #[test]
    fn literal_products_keep_overflow_local_to_its_entry() {
        let x = variable(());
        let a = f64::MAX * &x;
        let v = vstack(vec![constant(4.0), 0.0 * (&a + &a)]);
        for product in [&v * ones(2), ones(2) * &v, matmul(&v, &ones((1, 1)))] {
            let sums = cumsum(&product);
            let prefix = |i| Problem::minimize(index(&sums, i)).subject_to([x.eq(0.0)]);
            solve(&prefix(0), 4.0);
            assert!(matches!(
                prefix(1).compile(),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn literal_products_preserve_computed_coefficient_domains() {
        let x = variable(2);
        let y = variable(2);
        let a = 0.0 * log(&x) + ones(2);
        let weights = constant(vec![2.0, 3.0]);
        let matrix = constant(DMatrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 3.0]));
        for coefficient in [
            &weights * &a,
            &a * &weights,
            matmul(&matrix, &a),
            matmul(&a, &matrix),
        ] {
            let objective = sum(&(&coefficient * &y));
            let problem = Problem::minimize(objective).subject_to([y.eq(1.0)]);
            solve(&problem.clone().subject_to([x.eq(1.0)]), 5.0);
            assert_infeasible(problem.subject_to([x.eq(-1.0)]));
        }
    }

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
                    let canonical = canonicalize(&product, false, &mut CanonState::default());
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
            let canonical = canonicalize(&product, false, &mut CanonState::default());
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
