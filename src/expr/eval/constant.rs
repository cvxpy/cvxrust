/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Finite constant values with nonlinear domain checks.

use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;

use super::{Array, Expr, ExprId};
use crate::expr::ExprKind;

#[derive(Clone)]
pub(crate) enum ConstantEvaluation {
    Value(Array),
    InvalidDomain,
}

/// Scalar reductions that can consume a sparse operand without dense storage.
pub(super) fn reduction_input(expr: &Expr) -> Option<&Expr> {
    match expr.kind() {
        ExprKind::Atom(atom) => atom.sparse_reduction_input(),
        _ => None,
    }
}

pub(crate) fn sparse_reduction_literal(expr: &Expr) -> Option<&Array> {
    reduction_input(expr)?
        .constant_value()
        .filter(|v| matches!(v, Array::Sparse(_)))
}

/// Evaluate one constant and report whether cancellation could affect its sign.
pub(crate) fn evaluate_for_canonicalization(expr: &Expr) -> Option<(ConstantEvaluation, bool)> {
    let mut evaluator = ConstantEvaluator::default();
    let value = evaluator.evaluate_for_canonicalization(expr)?;
    Some((value, evaluator.may_cancel))
}

/// Constant results shared within one query, keyed by node and overflow policy.
#[derive(Default)]
pub(crate) struct ConstantEvaluator {
    shared: FxHashMap<(ExprId, bool), Option<ConstantEvaluation>>,
    /// A canonicalization fold may combine opposing terms at any depth.
    may_cancel: bool,
    #[cfg(test)]
    folds: FxHashMap<ExprId, usize>,
}

enum FoldMode {
    Value,
    Canonicalization,
    Curvature,
}

impl ConstantEvaluator {
    /// Return None for variable-dependent or unsupported numerical expressions.
    pub(crate) fn evaluate_constant(&mut self, expr: &Expr) -> Option<ConstantEvaluation> {
        fold_constant(self, expr, FoldMode::Value)
    }

    /// Keep overflowing reductions scalar. Indexing may discard them before we
    /// check the final conic data for nonfinite entries.
    fn evaluate_for_canonicalization(&mut self, expr: &Expr) -> Option<ConstantEvaluation> {
        fold_constant(self, expr, FoldMode::Canonicalization)
    }

    /// Curvature uses the same overflow rules as canonicalization.
    pub(crate) fn fold_for_curvature(&mut self, expr: &Expr) -> Option<ConstantEvaluation> {
        fold_constant(self, expr, FoldMode::Curvature)
    }

    #[cfg(test)]
    pub(crate) fn fold_count(&self, id: ExprId) -> usize {
        self.folds.get(&id).copied().unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn cached_array_count(&self) -> usize {
        self.shared
            .values()
            .flatten()
            .filter(|value| {
                matches!(
                    value,
                    ConstantEvaluation::Value(Array::Dense(_) | Array::Sparse(_))
                )
            })
            .count()
    }
}

fn fold_constant(
    evaluator: &mut ConstantEvaluator,
    expr: &Expr,
    mode: FoldMode,
) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    enum Step<'a> {
        Visit(&'a Expr, bool),
        Fold(&'a Expr, usize, bool),
    }
    use Step::{Fold, Visit};

    if let Some(value) = expr.constant_value() {
        return all_entries(value, f64::is_finite).then(|| Value(value.clone()));
    }

    // Skip variable-dependent trees before checking storage. Checking each
    // matrix product's shape would otherwise revisit every nested product.
    if expr.has_variables() {
        return None;
    }

    // Keep pending operations on the heap. Fold in operand order so domain
    // errors and nonfinite intermediate results retain their usual meaning.
    let allow_nonfinite = !matches!(mode, FoldMode::Value) && reduction_input(expr).is_some();
    let mut pending = vec![Visit(expr, allow_nonfinite)];
    let mut results = Vec::new();
    while let Some(step) = pending.pop() {
        let (expr, allow_nonfinite) = match step {
            Visit(expr, allow) => (expr, allow),
            Fold(expr, start, allow) => {
                let mut operands = Vec::with_capacity(results.len() - start);
                let mut invalid = false;
                for child in results.drain(start..) {
                    match child {
                        Value(value) => operands.push(value),
                        InvalidDomain => invalid = true,
                    }
                }
                #[cfg(test)]
                {
                    *evaluator.folds.entry(expr.id()).or_default() += 1;
                }
                if let ExprKind::Atom(atom) = expr.kind() {
                    atom.prepare_fold(&mut operands)?;
                    if matches!(mode, FoldMode::Canonicalization) && !evaluator.may_cancel {
                        evaluator.may_cancel = atom.fold_may_cancel(&operands);
                    }
                }
                let result = fold_node(expr, operands, invalid)?;
                if !allow && matches!(&result, Value(value) if !all_entries(value, f64::is_finite))
                {
                    return None;
                }
                if let Entry::Occupied(mut entry) = evaluator.shared.entry((expr.id(), allow)) {
                    // A cloned constraint can share a root with no parent edges.
                    // Analysis caches its curvature. Direct value queries can
                    // still reuse the array through a cloned root.
                    let uses = expr.constant_operand_count();
                    if matches!(result, Value(Array::Dense(_) | Array::Sparse(_)))
                        && (uses == 1 || (uses == 0 && matches!(mode, FoldMode::Curvature)))
                    {
                        entry.remove();
                    } else {
                        entry.insert(Some(result.clone()));
                    }
                }
                results.push(result);
                continue;
            }
        };
        // Keep only shared intermediates. Literals already own their values.
        if expr.is_shared() && !expr.is_constant() {
            match evaluator.shared.entry((expr.id(), allow_nonfinite)) {
                Entry::Occupied(entry) => {
                    results.push(entry.get().clone()?);
                    continue;
                }
                Entry::Vacant(entry) => {
                    // In a DAG a node finishes before its next visit. An early
                    // return leaves each unfinished ancestor unavailable.
                    entry.insert(None);
                }
            }
        }
        if matches!(expr.kind(), ExprKind::Atom(atom) if !atom.valid_parameters()) {
            return None;
        }
        expr.validate_result_storage().ok()?;
        pending.push(Fold(expr, results.len(), allow_nonfinite));

        // A reduction can consume a literal directly, including sparse data.
        // Its denominator, if any, still needs a finite value and a domain check.
        if allow_nonfinite {
            if let Some(value) = reduction_input(expr).and_then(Expr::constant_value) {
                results.push(Value(value.clone()));
                for arg in expr.kind().args()[1..].iter().rev() {
                    pending.push(Visit(arg, false));
                }
                continue;
            }
        }

        // Let indexing discard nonfinite entries through affine operations.
        // Domain violations always propagate, even from an unselected entry.
        let allow_child = match expr.kind() {
            ExprKind::Atom(atom) => atom.allow_nonfinite_inputs(allow_nonfinite),
            _ => false,
        };
        expr.kind()
            .for_each_child_rev(|child| pending.push(Visit(child, allow_child)));
    }
    results.pop()
}

fn fold_node(expr: &Expr, values: Vec<Array>, invalid: bool) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    if invalid {
        // A domain violation can only represent infeasibility for a well-shaped expression.
        expr.try_shape().ok()?;
        return Some(InvalidDomain);
    }
    let in_domain = match expr.kind() {
        ExprKind::Atom(atom) => atom.in_domain(&values)?,
        _ => true,
    };
    if !in_domain {
        return Some(InvalidDomain);
    }

    let mut values = values.into_iter();
    let value = expr
        .eval_with(|_| Ok(values.next().expect("constant operand was evaluated")))
        .ok()?;
    Some(Value(value))
}

pub(crate) fn all_entries(array: &Array, predicate: impl Fn(f64) -> bool) -> bool {
    match array {
        Array::Scalar(v) => predicate(*v),
        Array::Dense(m) => m.iter().all(|&v| predicate(v)),
        Array::Sparse(m) => {
            m.values().iter().all(|&v| predicate(v))
                && (predicate(0.0) || m.nrows().checked_mul(m.ncols()) == Some(m.nnz()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstantEvaluation, ConstantEvaluator};
    use crate::atoms::{
        entropy, exp, hstack, index, log, matmul, power, promote, quad_form, quad_over_lin,
        reshape, select, slice, sum_squares, vstack,
    };
    use crate::dcp::{Curvature, Sign};
    use crate::expr::eval::evaluate_constant;
    use crate::expr::{Array, AxisIndex, Expr, VariableBuilder, constant};

    fn assert_scalar(expr: Expr, expected: f64) {
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&expr) else {
            panic!("expected a finite constant value");
        };
        assert!((value.as_scalar().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn singleton_selection_folding_preserves_array_variants() {
        let vector = reshape(&constant(vec![2.0, 0.0, 5.0]), 3);
        let matrix = constant(nalgebra_sparse::CscMatrix::identity(2));
        for (expression, scalar, expected) in [
            (slice(&vector, 2, 3), false, 5.0),
            (index(&vector, 2), true, 5.0),
            (
                select(&matrix, AxisIndex::Slice(0, 1), AxisIndex::Slice(1, 2)),
                false,
                0.0,
            ),
            (
                select(&matrix, AxisIndex::Index(0), AxisIndex::Index(1)),
                true,
                0.0,
            ),
        ] {
            let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&expression) else {
                panic!("expected a finite constant selection");
            };
            if scalar {
                assert!(matches!(value, Array::Scalar(_)));
            } else {
                let Array::Dense(matrix) = &value else {
                    panic!("expected a dense singleton");
                };
                assert_eq!(matrix.shape(), (1, 1));
            }
            assert!((value[(0, 0)] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn nonlinear_constants_respect_domain_boundaries() {
        for (expression, expected) in [
            (log(&constant(std::f64::consts::E)), 1.0),
            (entropy(&constant(0.0)), 0.0),
            (
                quad_over_lin(&constant(vec![-3.0, 4.0]), &constant(5.0)),
                5.0,
            ),
            (power(&constant(-2.0), 0.0), 1.0),
            (power(&constant(-2.0), 1.0), -2.0),
            (power(&constant(-2.0), 2.0), 4.0),
            (power(&constant(-2.0), 4.0), 16.0),
            (power(&constant(-2.0), 6.0), 64.0),
            (power(&constant(0.0), 0.5), 0.0),
            (power(&constant(4.0), 0.5), 2.0),
            (power(&constant(2.0), -1.0), 0.5),
        ] {
            assert_scalar(expression, expected);
        }
        for expression in [
            log(&constant(0.0)),
            log(&constant(-1.0)),
            entropy(&constant(-1.0)),
            quad_over_lin(&constant(1.0), &constant(0.0)),
            quad_over_lin(&constant(1.0), &constant(-1.0)),
            power(&constant(-1.0), 0.5),
            power(&constant(-1.0), 1.5),
            power(&constant(-1.0), 3.0),
            power(&constant(-1.0), 1.0 - 1e-12),
            power(&constant(-1.0), 1.0 + 1e-12),
            power(&constant(-1.0), 2.0 - 1e-12),
            power(&constant(-1.0), 2.0 + 1e-12),
            power(&constant(0.0), -1.0),
            power(&constant(0.0), -1e-12),
        ] {
            assert!(matches!(
                evaluate_constant(&expression),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
    }

    #[test]
    fn quadratic_ratios_fold_at_the_closed_domain_boundary() {
        let zero = constant(0.0);
        let sparse_zero = constant(nalgebra_sparse::CscMatrix::zeros(2, 3));
        assert_scalar(quad_over_lin(&zero, &zero), 0.0);
        assert_scalar(quad_over_lin(&sparse_zero, &zero), 0.0);

        // Squaring this nonzero entry underflows to zero.
        let tiny = constant(vec![0.0, f64::MIN_POSITIVE]);
        let invalid = log(&constant(-1.0));
        for expression in [
            quad_over_lin(&tiny, &zero),
            quad_over_lin(&zero, &constant(-1.0)),
            quad_over_lin(&invalid, &zero),
            quad_over_lin(&zero, &invalid),
        ] {
            assert!(matches!(
                evaluate_constant(&expression),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
    }

    #[test]
    fn indexing_preserves_ratio_domain_violations() {
        let discard = |y| {
            let ratio = quad_over_lin(&constant(f64::INFINITY), &constant(y));
            index(&vstack(vec![ratio, constant(2.0)]), 1)
        };
        assert_scalar(discard(1.0), 2.0);
        for y in [0.0, -1.0] {
            assert!(matches!(
                evaluate_constant(&discard(y)),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
    }

    #[test]
    fn sparse_implicit_zeros_participate_in_domain_checks() {
        let identity = constant(nalgebra_sparse::CscMatrix::identity(2));
        for expression in [log(&identity), power(&identity, -1.0)] {
            assert!(matches!(
                evaluate_constant(&expression),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&entropy(&identity)) else {
            panic!("zero entropy arguments are valid");
        };
        for row in 0..2 {
            for column in 0..2 {
                assert!(value[(row, column)].abs() < 1e-12);
            }
        }
    }

    #[test]
    fn zero_results_do_not_hide_invalid_child_domains() {
        for invalid in [log(&constant(-1.0)), entropy(&constant(-1.0))] {
            for expression in [power(&invalid, 0.0), 0.0 * &invalid, &invalid * 0.0] {
                assert!(matches!(
                    evaluate_constant(&expression),
                    Some(ConstantEvaluation::InvalidDomain)
                ));
            }
        }
    }

    #[test]
    fn shared_doublings_fold_once_per_addition() {
        for depth in [4, 16, 40] {
            let expr = (0..depth).fold(constant(1.0), |x, _| &x + &x);
            let mut evaluator = ConstantEvaluator::default();
            let Some(ConstantEvaluation::Value(value)) = evaluator.evaluate_constant(&expr) else {
                panic!("expected a finite sum");
            };
            assert!((value.as_scalar().unwrap() - 2f64.powi(depth)).abs() < 1e-12);
            // Each addition has two operands, but only the literal may be read twice.
            assert_eq!(evaluator.fold_count(expr.id()), 1);
            assert!(evaluator.folds.values().sum::<usize>() <= depth as usize + 2);
            assert_eq!(expr.sign(), Sign::Nonnegative);
            assert_eq!(expr.curvature(), Curvature::Constant);
        }
    }

    #[test]
    fn shared_folds_respect_the_overflow_policy_in_either_order() {
        use ConstantEvaluation::{InvalidDomain, Value};

        let overflow = sum_squares(&constant(f64::MAX));
        let invalid = sum_squares(&log(&constant(-1.0)));
        let discard = |x: &Expr| index(&vstack(vec![x.clone(), constant(2.0)]), 1);
        let selected = discard(&overflow);
        let invalid_selection = discard(&invalid);
        for strict_first in [true, false] {
            let mut evaluator = ConstantEvaluator::default();
            for strict in [strict_first, !strict_first, strict_first] {
                if strict {
                    assert!(evaluator.evaluate_constant(&overflow).is_none());
                    assert!(matches!(
                        evaluator.evaluate_constant(&invalid),
                        Some(InvalidDomain)
                    ));
                } else {
                    assert!(matches!(
                        evaluator.evaluate_constant(&selected),
                        Some(Value(x)) if (x.as_scalar().unwrap() - 2.0).abs() < 1e-12
                    ));
                    assert!(matches!(
                        evaluator.evaluate_for_canonicalization(&overflow),
                        Some(Value(Array::Scalar(x))) if x.is_infinite()
                    ));
                    assert!(matches!(
                        evaluator.evaluate_constant(&invalid_selection),
                        Some(InvalidDomain)
                    ));
                }
            }
            assert_eq!(evaluator.fold_count(overflow.id()), 2);
            assert_eq!(evaluator.fold_count(invalid.id()), 2);
        }
    }

    #[test]
    fn unavailable_operand_prunes_and_caches_its_shared_parent() {
        let overflow = exp(&constant(1000.0));
        let overflow_id = overflow.id();
        let skipped = log(&constant(-1.0));
        let parent = overflow + &skipped;
        let repeated = &parent + &parent;
        let mut evaluator = ConstantEvaluator::default();
        assert!(evaluator.evaluate_constant(&repeated).is_none());
        assert!(evaluator.evaluate_constant(&parent).is_none());
        assert_eq!(evaluator.fold_count(overflow_id), 1);
        assert_eq!(evaluator.fold_count(skipped.id()), 0);
    }

    #[test]
    fn unshared_intermediates_do_not_retain_arrays() {
        let expr = (0..64).fold(constant(vec![1.0; 128]), |x, _| -x);
        let mut evaluator = ConstantEvaluator::default();
        assert!(evaluator.evaluate_constant(&expr).is_some());
        assert!(evaluator.shared.is_empty());
    }

    #[test]
    fn retained_handles_do_not_keep_single_use_arrays_in_the_cache() {
        let mut chain = vec![promote(&constant(1.0), 128)];
        for _ in 0..64 {
            let last = chain.last().unwrap();
            // Dropped parents no longer use this operand.
            drop(last + last);
            chain.push(-last);
        }
        let mut evaluator = ConstantEvaluator::default();
        assert!(evaluator.evaluate_constant(chain.last().unwrap()).is_some());
        assert!(evaluator.shared.is_empty());
    }

    #[test]
    fn retained_bounds_do_not_keep_single_use_fold_roots_in_the_cache() {
        let x = crate::variable(128);
        let bounds: Vec<_> = (1..=16)
            .map(|i| promote(&constant(f64::from(i)), 128))
            .collect();
        let constraints: Vec<_> = bounds.iter().map(|b| x.le(b)).collect();
        let mut evaluator = ConstantEvaluator::default();
        for bound in &bounds {
            assert!(evaluator.evaluate_for_canonicalization(bound).is_some());
        }
        assert!(evaluator.shared.is_empty());
        drop(constraints);
    }

    #[test]
    fn shared_arrays_fold_once_across_doublings_and_separate_roots() {
        let first = promote(&constant(1.0), 8);
        let shared = (0..32).fold(first.clone(), |x, _| &x + &x);
        let a = &shared + constant(1.0);
        let b = &shared + constant(2.0);
        let repeated_a = a.clone();
        let mut evaluator = ConstantEvaluator::default();
        for (root, offset) in [(&a, 1.0), (&b, 2.0), (&repeated_a, 1.0)] {
            let Some(ConstantEvaluation::Value(Array::Dense(value))) =
                evaluator.evaluate_constant(root)
            else {
                panic!("expected a finite array");
            };
            let expected = 2f64.powi(32) + offset;
            assert!(value.iter().all(|v| (v - expected).abs() < 1e-12));
        }
        assert_eq!(evaluator.fold_count(first.id()), 1);
        assert_eq!(evaluator.fold_count(shared.id()), 1);
        assert!(evaluator.folds.values().all(|&count| count == 1));
    }

    #[test]
    fn folding_stops_at_overflow_in_a_shared_expression() {
        // Each layer doubles the number of paths to the same constant.
        let expr = (0..35).fold(constant(2.0), |x, _| {
            sum_squares(&hstack(vec![x.clone(), x]))
        });
        assert!(!expr.has_variables());
        assert!(evaluate_constant(&expr).is_none());
        assert!(expr.is_nonneg());
    }

    #[test]
    fn variable_presence_prevents_folding_invalid_children() {
        let invalid = log(&constant(nalgebra::DMatrix::from_vec(1, 1, vec![-1.0])));
        let x = VariableBuilder::new((1, 1)).nonneg().build();
        let mut evaluator = ConstantEvaluator::default();
        for expression in [
            &invalid + &x,
            &x + &invalid,
            &invalid * &x,
            &x * &invalid,
            matmul(&invalid, &x),
            matmul(&x, &invalid),
        ] {
            assert!(evaluator.evaluate_constant(&expression).is_none());
        }
        assert_eq!(evaluator.fold_count(invalid.id()), 0);
    }

    #[test]
    fn unsupported_numerics_are_not_domain_failures() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(evaluate_constant(&constant(value)).is_none());
            assert!(evaluate_constant(&power(&constant(2.0), value)).is_none());
        }
        for expression in [
            exp(&constant(1000.0)),
            constant(f64::MAX) * constant(2.0),
            power(&exp(&constant(1000.0)), 0.0),
        ] {
            assert!(evaluate_constant(&expression).is_none());
        }
    }

    #[test]
    fn invalid_child_domains_cannot_hide_indefinite_quadratic_forms() {
        let x = log(&constant(vec![-1.0, 1.0]));
        let identity = constant(nalgebra::DMatrix::identity(2, 2));
        let indefinite = constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, -1.0]));

        assert!(matches!(
            evaluate_constant(&quad_form(&x, &identity)),
            Some(ConstantEvaluation::InvalidDomain)
        ));
        assert!(evaluate_constant(&quad_form(&x, &indefinite)).is_none());
    }

    #[test]
    fn quadratic_forms_apply_supported_corrections() {
        let x = constant(vec![1.0, 2.0]);
        assert_scalar(
            quad_form(
                &x,
                &constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0])),
            ),
            5.0,
        );
        assert_scalar(
            quad_form(
                &x,
                &constant(nalgebra::DMatrix::from_vec(
                    2,
                    2,
                    vec![1.0, 0.0, 1e-12, 1.0],
                )),
            ),
            5.0 + 2e-12,
        );
        let scaled = constant(vec![1.0, 1e8]);
        for sign in [1.0, -1.0] {
            let q = quad_form(
                &scaled,
                &constant(nalgebra::DMatrix::from_vec(
                    2,
                    2,
                    vec![sign, 0.0, 0.0, -sign * 1e-16],
                )),
            );
            assert_scalar(q.clone(), sign);
            assert_scalar(&q * &q, 1.0);
        }
        for entries in [
            vec![1.0, 0.0, 0.0, -1.0],
            vec![1.0, 0.0, 0.5, 1.0],
            vec![1.0, 0.0, 0.0, f64::INFINITY],
        ] {
            let matrix = constant(nalgebra::DMatrix::from_vec(2, 2, entries));
            assert!(evaluate_constant(&quad_form(&x, &matrix)).is_none());
        }
        assert!(evaluate_constant(&quad_form(&x, &constant(1.0))).is_none());
        assert!(
            evaluate_constant(&quad_form(
                &constant(nalgebra::DMatrix::from_vec(1, 2, vec![1.0, 2.0])),
                &constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0])),
            ))
            .is_none()
        );
    }
}
