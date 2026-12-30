/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Demand-driven analysis of shared expressions.

use rustc_hash::FxHashMap;

use super::sign::{Sign, SignRule, array_sign};
use crate::expr::eval::{ConstantEvaluation, ConstantEvaluator};
use crate::expr::{Expr, ExprId};

/// Results live for one query. A variable declaration belongs to its
/// occurrence, so two variable leaves with the same ID can differ in sign.
#[derive(Default)]
pub(super) struct Analysis {
    signs: FxHashMap<ExprId, Sign>,
    constants: ConstantEvaluator,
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

impl Analysis {
    pub(super) fn sign(&mut self, root: &Expr) -> Sign {
        let mut pending = vec![root];
        let mut parents = Vec::<Frame<SignRule>>::new();
        let mut results = Vec::new();

        loop {
            let (expr, sign) = if let Some(frame) = parents.last().filter(|frame| {
                pending.len() == frame.pending_start
                    || results[frame.results_start..]
                        .last()
                        .is_some_and(|&s| frame.rule.decisive(s))
            }) {
                // A decisive result lets us skip this parent's remaining operands.
                pending.truncate(frame.pending_start);
                let frame = parents.pop().unwrap();
                let sign = frame.rule.apply(&results[frame.results_start..]);
                results.truncate(frame.results_start);
                (frame.expr, sign)
            } else {
                let Some(expr) = pending.pop() else {
                    return results[0];
                };
                if let Some(&sign) = self.signs.get(&expr.id()) {
                    results.push(sign);
                    continue;
                }
                #[cfg(test)]
                self.sign_visits.push(expr.id());
                let rule = match self.constants.evaluate_constant(expr) {
                    Some(ConstantEvaluation::Value(value)) => SignRule::Known(array_sign(&value)),
                    Some(ConstantEvaluation::InvalidDomain) => SignRule::Known(Sign::Unknown),
                    None => SignRule::of(expr.kind()),
                };
                let SignRule::Known(sign) = rule else {
                    parents.push(Frame {
                        expr,
                        rule,
                        pending_start: pending.len(),
                        results_start: results.len(),
                    });
                    expr.kind().for_each_child_rev(|child| pending.push(child));
                    continue;
                };
                (expr, sign)
            };
            if !expr.is_variable() {
                self.signs.insert(expr.id(), sign);
            }
            results.push(sign);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn deep_negations_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let expr = (0..20_000).fold(exp(&variable(())), |e, _| -e);
                assert_eq!(expr.sign(), Sign::Nonnegative);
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
        }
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
