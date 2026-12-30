/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Evaluate expressions with [`Expr::value`] using a [`crate::Solution`] or a
//! custom [`Evaluable`] context.

use nalgebra::DMatrix;

use super::{Array, Expr, ExprId, ExprKind, Shape};

mod affine;
mod broadcast;
mod constant;
pub(crate) mod numeric;
mod structural;

#[cfg(test)]
pub(crate) mod tests;

use affine::{eval_cumsum, eval_sum, eval_trace};
pub(crate) use broadcast::{broadcast_arrays, broadcast_pair};
pub(crate) use constant::{
    ConstantEvaluation, ConstantEvaluator, all_entries, sparse_reduction_input,
};
use structural::{eval_diag, eval_hstack, eval_index, eval_reshape, eval_transpose, eval_vstack};

/// Evaluate a constant outside a shared analysis.
pub(crate) fn evaluate_constant(expr: &Expr) -> Option<ConstantEvaluation> {
    ConstantEvaluator::default().evaluate_constant(expr)
}

/// Evaluate a constant for one canonicalization step.
pub(crate) fn evaluate_for_canonicalization(expr: &Expr) -> Option<ConstantEvaluation> {
    ConstantEvaluator::default().evaluate_for_canonicalization(expr)
}

/// Supplies variable values to [`Expr::value`].
///
/// [`crate::Solution`] implements this trait. A custom context can supply
/// values without solving a problem. Store vectors as column matrices.
pub trait Evaluable {
    /// Borrow the value of a variable, or return `None` if it is unavailable.
    fn primal(&self, id: ExprId) -> Option<&Array>;
}

/// Convert an array to a dense column-major matrix.
pub(crate) fn arr_to_dense(a: Array) -> DMatrix<f64> {
    match a {
        Array::Dense(m) => m,
        Array::Scalar(v) => DMatrix::from_element(1, 1, v),
        Array::Sparse(m) => crate::sparse::csc_to_dense(&m),
    }
}

// A vector of length n and an n x 1 matrix have the same storage dimensions.
pub(crate) fn check_shape(array: &Array, expected: &Shape) -> crate::Result<()> {
    expected.validate_rank()?;
    let dimensions = match array {
        Array::Scalar(_) => (1, 1),
        Array::Dense(m) => m.shape(),
        Array::Sparse(m) => (m.nrows(), m.ncols()),
    };
    if dimensions != (expected.rows(), expected.cols()) {
        return Err(crate::CvxError::InvalidProblem(format!(
            "Evaluated shape {} does not match expression shape {expected}",
            array.shape()
        )));
    }
    Ok(())
}

/// Carry the broadcast shape through arithmetic chains. Inferring it from
/// scratch at every addition would make long sums quadratic.
pub(crate) struct Operand {
    pub(crate) value: Array,
    pub(crate) shape: Option<Shape>,
}

pub(crate) type Values<'a> = dyn FnMut(&Expr) -> crate::Result<Operand> + 'a;

impl From<Array> for Operand {
    fn from(value: Array) -> Self {
        Self { value, shape: None }
    }
}

impl Operand {
    pub(crate) fn with_shape(self, expr: &Expr) -> crate::Result<(Array, Shape)> {
        Ok((self.value, self.shape.map_or_else(|| expr.try_shape(), Ok)?))
    }
}

// Keep pending operations on the heap. Apply each atom after evaluating its
// operands from left to right, preserving the original grouping.
fn eval_expression<E: Evaluable>(expr: &Expr, ctx: &E) -> crate::Result<Array> {
    enum Step<'a> {
        Visit(&'a Expr, bool),
        Apply(&'a Expr, usize),
    }
    use Step::{Apply, Visit};

    let mut pending = vec![Visit(expr, false)];
    let mut results = Vec::<Operand>::new();
    while let Some(step) = pending.pop() {
        let operand = match step {
            Visit(expr, needs_dense) => {
                let Some(value) = expr.leaf_value(ctx)? else {
                    expr.validate_result_storage()?;
                    pending.push(Apply(expr, results.len()));
                    let dense = constant::reduction_input(expr).is_none();
                    expr.kind()
                        .for_each_child_rev(|child| pending.push(Visit(child, dense)));
                    continue;
                };
                if needs_dense && matches!(value, Array::Sparse(_)) {
                    value.shape().validate_storage()?;
                }
                Operand { value, shape: None }
            }
            Apply(expr, start) => {
                let mut operands = results.drain(start..);
                let mut next = || operands.next().expect("operand was evaluated");
                match expr.kind() {
                    ExprKind::Atom(atom) => atom.numeric(&mut |_| Ok(next()))?,
                    _ => expr.eval_with(|_| Ok(next().value))?.into(),
                }
            }
        };
        results.push(operand);
    }
    Ok(results.pop().expect("root was evaluated").value)
}

impl Expr {
    // Check operations whose dense result can be larger than any input.
    // Do this before evaluating operands that may themselves need converting.
    pub(crate) fn validate_result_storage(&self) -> crate::Result<()> {
        match self.kind() {
            ExprKind::Atom(atom) => atom.validate_storage(self),
            ExprKind::Sum(_, Some(_))
            | ExprKind::VStack(_)
            | ExprKind::HStack(_)
            | ExprKind::Diag(_) => self.try_evaluation_shape()?.validate_storage(),
            _ => Ok(()),
        }
    }

    /// Evaluate this expression at the variable values in `ctx`.
    ///
    /// The result is an owned [`Array`]. Use [`Array::as_scalar`] to extract
    /// a single entry. Constants require no variable values. With a
    /// [`crate::Solution`], check its status before treating the returned
    /// iterate as optimal. Numerical results can include NaN and infinity.
    ///
    /// # Errors
    ///
    /// Returns an error if a required variable is missing or has a value with
    /// the wrong dimensions. Variables, promotions, and reshapes support at
    /// most two axes. Operations can also return errors during evaluation.
    ///
    /// # Example
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    /// let x = variable(2);
    /// let solution = Problem::minimize(sum(&x))
    ///     .subject_to([x.eq(constant(vec![3.0, 4.0]))])
    ///     .solve()?;
    ///
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let point = x.value(&solution)?;
    /// let length = norm2(&x).value(&solution)?.as_scalar()?;
    /// println!("x = {point:?}, norm = {length}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn value<E: Evaluable>(&self, ctx: &E) -> crate::Result<Array> {
        match self.leaf_value(ctx)? {
            Some(value) => Ok(value),
            None => eval_expression(self, ctx),
        }
    }

    fn leaf_value<E: Evaluable>(&self, ctx: &E) -> crate::Result<Option<Array>> {
        if let ExprKind::Variable(v) = self.kind() {
            let value = ctx.primal(self.id()).ok_or_else(|| {
                let name = v
                    .name
                    .clone()
                    .unwrap_or_else(|| self.id().raw().to_string());
                crate::CvxError::InvalidProblem(format!("Missing value for variable {name}"))
            })?;
            check_shape(value, &v.shape)?;
            return Ok(Some(value.clone()));
        }
        Ok(self.constant_value().cloned())
    }

    /// Evaluate one node using the supplied operand values.
    pub(crate) fn eval_with(
        &self,
        mut evaluate: impl FnMut(&Expr) -> crate::Result<Array>,
    ) -> crate::Result<Array> {
        let check_operand = |value: Array| {
            // A slice or axis sum can hide an oversized input behind a small result.
            if matches!(value, Array::Sparse(_)) && constant::reduction_input(self).is_none() {
                value.shape().validate_storage()?;
            }
            Ok(value)
        };
        let mut evaluate = |operand: &Expr| evaluate(operand).and_then(check_operand);
        match self.kind() {
            ExprKind::Variable(_) => evaluate(self),
            ExprKind::Constant(c) => Ok(c.value.clone()),
            ExprKind::Atom(atom) => atom
                .numeric(&mut |x| evaluate(x).map(Into::into))
                .map(|result| result.value),

            ExprKind::Sum(a, axis) => evaluate(a).and_then(|v| eval_sum(v, *axis)),
            ExprKind::Reshape(a, shape) => evaluate(a).and_then(|v| eval_reshape(v, shape)),
            ExprKind::Index(a, spec) => {
                evaluate(a).and_then(|v| eval_index(v, &a.try_shape()?, spec))
            }
            ExprKind::VStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(&mut evaluate).collect();
                arrs.and_then(eval_vstack)
            }
            ExprKind::HStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(&mut evaluate).collect();
                arrs.and_then(eval_hstack)
            }
            ExprKind::Transpose(a) => evaluate(a).map(eval_transpose),
            ExprKind::Trace(a) => evaluate(a).map(eval_trace),
            ExprKind::Cumsum(a, axis) => evaluate(a).and_then(|v| eval_cumsum(v, *axis)),
            ExprKind::Diag(a) => evaluate(a).and_then(|v| eval_diag(v, &a.try_shape()?)),
        }
    }
}
