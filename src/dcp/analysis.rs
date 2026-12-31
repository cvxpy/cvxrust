/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Demand-driven analysis of shared expressions.

use std::slice;

use rustc_hash::FxHashMap;

use super::curvature::Curvature;
use super::sign::{Sign, SignRule, array_sign};
use crate::expr::eval::{ConstantEvaluation, ConstantEvaluator};
use crate::expr::{Array, Expr, ExprId, ExprKind};

/// Results live for one query. A variable declaration belongs to its
/// occurrence, so two variable leaves with the same ID can differ in sign.
#[derive(Default)]
pub(crate) struct Analysis {
    signs: FxHashMap<ExprId, Sign>,
    curvatures: FxHashMap<ExprId, Curvature>,
    constants: ConstantEvaluator,
    #[cfg(test)]
    curvature_visits: Vec<ExprId>,
    #[cfg(test)]
    sign_visits: Vec<ExprId>,
}

// All arguments of an unfinished operation are either on the pending stack
// or in its suffix of the results stack, one result per occurrence.
struct Frame<'a, Rule> {
    expr: &'a Expr,
    rule: Rule,
    pending_start: usize,
    results_start: usize,
}

/// A query can finish at this node or need facts from its operands.
pub(crate) enum Request<T, Rule> {
    Known(T),
    Operands(Rule),
}

fn folded_sign(expr: &Expr, value: &Array) -> Sign {
    match (expr.kind(), value) {
        // A promotion repeats one scalar. Empty arrays satisfy both sign predicates.
        (ExprKind::Atom(atom), Array::Dense(m)) if atom.promoted_input().is_some() => m
            .as_slice()
            .first()
            .map_or(Sign::Zero, |&x| array_sign(&Array::Scalar(x))),
        _ => array_sign(value),
    }
}

impl Analysis {
    pub(super) fn sign(&mut self, root: &Expr) -> Sign {
        self.analyze(
            root,
            |a| &mut a.signs,
            Self::sign_rule,
            SignRule::consume,
            |_, rule, inputs| rule.apply(inputs),
        )
    }

    fn sign_rule(&mut self, expr: &Expr) -> Request<Sign, SignRule> {
        #[cfg(test)]
        self.sign_visits.push(expr.id());
        // The literal rule can read the stored array without copying it.
        if expr.is_constant() {
            return SignRule::of(expr.kind());
        }
        match self.constants.evaluate_constant(expr) {
            Some(ConstantEvaluation::Value(value)) => Request::Known(folded_sign(expr, &value)),
            Some(ConstantEvaluation::InvalidDomain) => Request::Known(Sign::Unknown),
            None => SignRule::of(expr.kind()),
        }
    }

    pub(crate) fn curvature(&mut self, root: &Expr) -> Curvature {
        // Curvature may need a sign, but sign analysis never needs curvature.
        // Each traversal uses its own stack and both use this query's cache.
        self.analyze(
            root,
            |a| &mut a.curvatures,
            Self::curvature_rule,
            |atom, input| atom.decisive(input),
            |a, rule, inputs| rule.compose(inputs, &mut |x| a.sign(x)),
        )
    }

    fn curvature_rule<'a>(
        &mut self,
        expr: &'a Expr,
    ) -> Request<Curvature, &'a dyn crate::atoms::Atom> {
        #[cfg(test)]
        self.curvature_visits.push(expr.id());
        let atom = match expr.kind() {
            ExprKind::Variable(_) => return Request::Known(Curvature::Affine),
            ExprKind::Constant(_) => return Request::Known(Curvature::Constant),
            ExprKind::Atom(atom) => atom,
        };
        if let Some(result) = self.constants.fold_for_curvature(expr) {
            // Products can request a coefficient's sign after its array is
            // released. Scalar reductions have a different overflow policy.
            if let ConstantEvaluation::Value(value @ (Array::Dense(_) | Array::Sparse(_))) = result
            {
                self.signs
                    .entry(expr.id())
                    .or_insert_with(|| folded_sign(expr, &value));
            }
            return Request::Known(Curvature::Constant);
        }
        if !atom.valid_parameters() || !atom.valid_curvature_input(expr) {
            Request::Known(Curvature::Unknown)
        } else {
            Request::Operands(atom.as_ref())
        }
    }

    // Visit operands from left to right. A cache hit contributes the same
    // stack entry as a completed visit, even for the second operand of e + e.
    fn analyze<'a, T: Copy, Rule>(
        &mut self,
        root: &'a Expr,
        cache: impl Fn(&mut Self) -> &mut FxHashMap<ExprId, T>,
        request: impl Fn(&mut Self, &'a Expr) -> Request<T, Rule>,
        consume: impl Fn(&mut Rule, T) -> bool,
        apply: impl Fn(&mut Self, Rule, &[T]) -> T,
    ) -> T {
        // Each pending slice is an unvisited suffix. A wide maximum or
        // minimum can stop after its first argument without queuing the rest.
        let mut pending = vec![slice::from_ref(root)];
        let mut parents = Vec::<Frame<Rule>>::new();
        let mut results = Vec::new();

        loop {
            // A completed child contributes exactly once, including a cache
            // hit and the last operand of a variadic operation.
            let complete = parents.last_mut().is_some_and(|frame| {
                results[frame.results_start..]
                    .last()
                    .is_some_and(|&v| consume(&mut frame.rule, v))
                    || pending.len() == frame.pending_start
            });
            let (expr, value) = if complete {
                let frame = parents.pop().unwrap();
                pending.truncate(frame.pending_start);
                let value = apply(self, frame.rule, &results[frame.results_start..]);
                results.truncate(frame.results_start);
                (frame.expr, value)
            } else {
                let Some(operands) = pending.pop() else {
                    return results[0];
                };
                let Some((expr, rest)) = operands.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    pending.push(rest);
                }
                if let Some(&value) = cache(self).get(&expr.id()) {
                    results.push(value);
                    continue;
                }
                match request(self, expr) {
                    Request::Known(value) => (expr, value),
                    Request::Operands(rule) => {
                        parents.push(Frame {
                            expr,
                            rule,
                            pending_start: pending.len(),
                            results_start: results.len(),
                        });
                        pending.push(expr.kind().args());
                        continue;
                    }
                }
            };
            if !expr.is_variable() {
                cache(self).insert(expr.id(), value);
            }
            results.push(value);
        }
    }
}

#[cfg(test)]
impl Analysis {
    pub(crate) fn curvature_count(&self, id: ExprId) -> usize {
        self.curvature_visits
            .iter()
            .filter(|&&visit| visit == id)
            .count()
    }

    pub(crate) fn fold_count(&self, id: ExprId) -> usize {
        self.constants.fold_count(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn promoted_constants_keep_their_folded_sign() {
        for (expr, expected) in [
            (promote(&constant(2.0), 4), Sign::Nonnegative),
            (
                promote(&(constant(1.0) - constant(2.0)), (2, 3)),
                Sign::Nonpositive,
            ),
            (promote(&constant(0.0), 3), Sign::Zero),
            (promote(&constant(-1.0), (0, 3)), Sign::Zero),
        ] {
            assert_eq!(expr.sign(), expected);
            let mut analysis = Analysis::default();
            assert_eq!(analysis.curvature(&expr), Curvature::Constant);
            assert_eq!(analysis.sign(&expr), expected);
            assert_eq!(analysis.fold_count(expr.id()), 1);
        }
    }

    #[test]
    fn single_use_coefficients_keep_signs_without_retaining_arrays() {
        let x = exp(&variable(2));
        for (values, expected) in [
            ([1.0, 0.0], Curvature::Convex),
            ([-1.0, 0.0], Curvature::Concave),
            ([0.0, 0.0], Curvature::Constant),
            ([1.0, -1.0], Curvature::Unknown),
        ] {
            let coefficient = constant(values.to_vec()) + constant(0.0);
            let product = &coefficient * &x;
            let mut analysis = Analysis::default();
            assert_eq!(analysis.curvature(&product), expected);
            assert_eq!(analysis.fold_count(coefficient.id()), 1);
            assert_eq!(analysis.constants.cached_array_count(), 0);
        }
    }

    #[test]
    fn retained_soc_constraints_cache_curvature_without_array_values() {
        let t = variable(());
        let constraints: Vec<_> = (1..=16)
            .map(|i| Constraint::soc(t.clone(), promote(&constant(i), 128)))
            .collect();
        let problem = Problem::minimize(t).subject_to(constraints.clone());
        let mut analysis = Analysis::default();
        for (original, constraint) in constraints.iter().zip(problem.constraints()) {
            let bound = original.expressions()[1].id();
            assert!(original.is_dcp_with(&mut analysis));
            assert!(constraint.is_dcp_with(&mut analysis));
            assert_eq!(analysis.curvature_count(bound), 1);
            assert_eq!(analysis.fold_count(bound), 1);
        }
        assert_eq!(analysis.constants.cached_array_count(), 0);
    }

    #[test]
    fn cloned_soc_constraints_retain_only_the_shared_array() {
        let t = variable(());
        let shared = promote(&constant(1.0), 128);
        let constraints = [
            Constraint::soc(t.clone(), -&shared),
            Constraint::soc(t, &shared + constant(2.0)),
        ];
        let mut analysis = Analysis::default();
        for constraint in &constraints {
            assert!(constraint.clone().is_dcp_with(&mut analysis));
            assert!(constraint.is_dcp_with(&mut analysis));
            assert_eq!(analysis.fold_count(constraint.expressions()[1].id()), 1);
            assert_eq!(analysis.constants.cached_array_count(), 1);
        }
        assert_eq!(analysis.fold_count(shared.id()), 1);
    }

    #[test]
    fn deep_negations_and_nested_norms_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let expr = (0..20_000).fold(exp(&variable(())), |e, _| -e);
                assert_eq!(expr.sign(), Sign::Nonnegative);
                assert_eq!(expr.curvature(), Curvature::Convex);
                // The outer atom needs the sign of the whole nonlinear chain.
                assert_eq!(abs(&expr).curvature(), Curvature::Convex);
                assert!(Problem::minimize(expr).is_dcp());

                let x = variable(2);
                let nested = (0..20_000).fold(exp(&x), |e, _| norm2(&e));
                assert!(nested.shape().is_scalar());
                assert_eq!(nested.variables(), [x.id()]);
                assert!(format!("{nested:?}").len() < 256);
                assert!(Problem::minimize(nested).is_dcp());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn shared_doublings_visit_each_node_once() {
        for depth in [1, 10, 40] {
            let expr = (0..depth).fold(exp(&variable(())), |e, _| &e + &e);
            let mut analysis = Analysis::default();
            assert_eq!(analysis.sign(&expr), Sign::Nonnegative);
            assert_eq!(analysis.sign_visits.len(), depth + 1);
            assert_eq!(analysis.curvature(&expr), Curvature::Convex);
            assert_eq!(analysis.curvature_visits.len(), depth + 2);
        }
    }

    #[test]
    fn signed_composition_reuses_signs_and_skips_affine_arguments() {
        let x = variable(());
        let y = exp(&x);
        let expr = norm2(&y) + abs(&y) + abs(&x) + norm2(&x);
        let mut analysis = Analysis::default();
        assert_eq!(analysis.curvature(&expr), Curvature::Convex);
        assert_eq!(analysis.sign_visits, [y.id()]);
    }

    #[test]
    fn curvature_prunes_after_an_invalid_argument() {
        let x = variable(());
        let later = exp(&x);
        for expr in [
            maximum([log(&x), later.clone()]),
            quad_over_lin(&(&x * &x), &later),
        ] {
            let mut analysis = Analysis::default();
            assert_eq!(analysis.curvature(&expr), Curvature::Unknown);
            assert!(!analysis.curvature_visits.contains(&later.id()));
        }
    }

    #[test]
    fn invalid_exponents_skip_the_argument() {
        let input = promote(&constant(1.0), 16);
        let mut analysis = Analysis::default();
        assert_eq!(
            analysis.curvature(&power(&input, f64::NAN)),
            Curvature::Unknown
        );
        assert_eq!(analysis.curvature_count(input.id()), 0);
        assert_eq!(analysis.fold_count(input.id()), 0);
    }

    #[test]
    fn invalid_constants_have_distinct_sign_and_curvature_results() {
        let invalid = log(&constant(-1.0));
        assert_eq!(invalid.sign(), Sign::Unknown);
        assert_eq!(invalid.curvature(), Curvature::Constant);
        crate::problem::tests::assert_infeasible(Problem::minimize(invalid));
    }

    #[test]
    fn sign_prunes_operands_in_order() {
        let x = variable(());
        let positive = exp(&x);
        let skipped = -&x;
        let expr = maximum([positive.clone(), skipped]);
        let mut analysis = Analysis::default();
        assert_eq!(analysis.sign(&expr), Sign::Nonnegative);
        assert_eq!(analysis.sign_visits, [expr.id(), positive.id()]);
    }

    #[test]
    fn zero_and_unknown_determine_the_sign_of_an_extremum() {
        let x = variable(());
        let skipped = log(&x);
        for (expr, expected) in [
            (
                maximum([constant(0.0), x.clone(), skipped.clone()]),
                Sign::Nonnegative,
            ),
            (
                minimum([x.clone(), constant(0.0), skipped.clone()]),
                Sign::Nonpositive,
            ),
        ] {
            let mut analysis = Analysis::default();
            assert_eq!(analysis.sign(&expr), expected);
            assert!(!analysis.sign_visits.contains(&skipped.id()));
        }
    }

    #[test]
    fn pruning_a_wide_minimum_resumes_its_parent_at_the_next_operand() {
        let x = variable(());
        let positive = norm2(&exp(&x));
        let negative = -&positive;
        let skipped = log(&x);
        let inner = minimum(
            std::iter::once(negative.clone()).chain(std::iter::repeat_n(skipped.clone(), 4096)),
        );
        let outer = maximum([inner.clone(), positive.clone(), skipped]);
        let mut analysis = Analysis::default();
        assert_eq!(analysis.sign(&outer), Sign::Nonnegative);
        assert_eq!(
            analysis.sign_visits,
            [outer.id(), inner.id(), negative.id(), positive.id()]
        );
    }

    #[test]
    fn cached_signs_preserve_operand_positions_and_unknown_results() {
        let x = variable(());
        let negative = -exp(&x);
        assert_eq!((&negative * &negative).sign(), Sign::Nonnegative);

        let unknown = log(&x);
        let expr = minimum([unknown.clone(), unknown.clone()]);
        let mut analysis = Analysis::default();
        assert_eq!(analysis.sign(&expr), Sign::Unknown);
        assert_eq!(analysis.sign_visits, [expr.id(), unknown.id()]);
    }

    #[test]
    fn signs_use_each_variable_declaration() {
        let x = variable(());
        let pos = x.with_variable_data(|v| v.nonneg = true);
        let neg = x.with_variable_data(|v| v.nonpos = true);
        assert_eq!((&pos + &neg).sign(), Sign::Unknown);
        assert_eq!((&neg * &pos).sign(), Sign::Nonpositive);
        assert_eq!((&neg * &neg).sign(), Sign::Nonnegative);
    }
}
