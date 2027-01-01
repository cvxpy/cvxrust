/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::*;
use crate::prelude::*;
use nalgebra::DMatrix;
use std::collections::HashMap;

/// Simple test context using a HashMap of variable values.
#[derive(Default)]
pub(crate) struct TestCtx(pub(crate) HashMap<ExprId, Array>);

impl Evaluable for TestCtx {
    fn primal(&self, id: ExprId) -> Option<&Array> {
        self.0.get(&id)
    }
}

pub(crate) fn make_var_scalar(val: f64) -> (Expr, TestCtx) {
    let x = variable(());
    let id = x.id();
    let mut map = HashMap::new();
    map.insert(id, Array::Scalar(val));
    (x, TestCtx(map))
}

pub(crate) fn make_var_vec(vals: Vec<f64>) -> (Expr, TestCtx) {
    let n = vals.len();
    let x = variable(n);
    let id = x.id();
    let mut map = HashMap::new();
    map.insert(id, Array::from(vals));
    (x, TestCtx(map))
}

fn direct_elementwise(a: &Expr, b: &Expr) -> [Expr; 4] {
    let a = a.clone();
    let b = b.clone();
    [
        Expr::atom(crate::atoms::Add([a.clone(), b.clone()])),
        Expr::atom(crate::atoms::Mul([a.clone(), b.clone()])),
        Expr::atom(crate::atoms::Maximum(vec![a.clone(), b.clone()])),
        Expr::atom(crate::atoms::Minimum(vec![a, b])),
    ]
}

fn assert_direct_elementwise_values(
    a: &Expr,
    b: &Expr,
    expanded_a: &DMatrix<f64>,
    expanded_b: &DMatrix<f64>,
    ctx: &TestCtx,
) {
    let expected = [
        expanded_a + expanded_b,
        expanded_a.component_mul(expanded_b),
        expanded_a.zip_map(expanded_b, f64::max),
        expanded_a.zip_map(expanded_b, f64::min),
    ];
    for (expression, expected) in direct_elementwise(a, b).into_iter().zip(expected) {
        let actual = arr_to_dense(expression.value(ctx).unwrap());
        assert_eq!(actual.shape(), expected.shape());
        assert!((actual - expected).norm() < 1e-12);
    }
}

#[test]
fn test_eval_direct_elementwise_scalar_like_broadcasts() {
    let (x, ctx) = make_var_vec(vec![1.0, 3.0]);
    let expected_x = DMatrix::from_vec(2, 1, vec![1.0, 3.0]);
    for value in [0.0, 2.0] {
        let matrix = DMatrix::from_element(1, 1, value);
        let expanded = DMatrix::from_element(2, 1, value);
        for scalar in [
            constant(value),
            reshape(&constant(value), 1),
            constant(matrix.clone()),
            constant(crate::sparse::dense_to_csc(&matrix)),
        ] {
            assert_direct_elementwise_values(&x, &scalar, &expected_x, &expanded, &ctx);
            assert_direct_elementwise_values(&scalar, &x, &expanded, &expected_x, &ctx);
        }
    }
}

#[test]
fn test_eval_direct_elementwise_matrix_broadcasts() {
    let ctx = TestCtx(HashMap::new());
    let row = constant(nalgebra::DMatrix::from_vec(1, 3, vec![1.0, 3.0, 5.0]));
    let col = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
    let matrix = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ));
    let row_expanded = DMatrix::from_vec(2, 3, vec![1.0, 1.0, 3.0, 3.0, 5.0, 5.0]);
    let col_expanded = DMatrix::from_vec(2, 3, vec![2.0, 4.0, 2.0, 4.0, 2.0, 4.0]);
    let matrix_values = DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for (a, b, expanded_a, expanded_b) in [
        (&row, &col, &row_expanded, &col_expanded),
        (&row, &matrix, &row_expanded, &matrix_values),
        (&col, &matrix, &col_expanded, &matrix_values),
    ] {
        assert_direct_elementwise_values(a, b, expanded_a, expanded_b, &ctx);
        assert_direct_elementwise_values(b, a, expanded_b, expanded_a, &ctx);
    }
}

#[test]
fn test_eval_direct_elementwise_preserves_vector_shape_rules() {
    let (vector, ctx) = make_var_vec(vec![1.0, 3.0]);
    let column = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
    let vector_values = DMatrix::from_vec(2, 1, vec![1.0, 3.0]);
    let column_values = DMatrix::from_vec(2, 1, vec![2.0, 4.0]);
    assert_direct_elementwise_values(&vector, &column, &vector_values, &column_values, &ctx);

    for other in [
        constant(nalgebra::DMatrix::from_vec(1, 2, vec![2.0, 4.0])),
        constant(nalgebra::DMatrix::from_vec(2, 3, vec![2.0; 6])),
        constant(vec![1.0, 2.0, 3.0]),
    ] {
        for expression in direct_elementwise(&vector, &other) {
            assert!(matches!(
                expression.value(&ctx),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
}

#[test]
fn test_eval_direct_elementwise_rejects_mismatched_context_shape() {
    let x = variable(2);
    let ctx = TestCtx(HashMap::from([(x.id(), Array::from(vec![1.0, 2.0, 3.0]))]));
    for expression in direct_elementwise(&x, &constant(2.0)) {
        assert!(matches!(
            expression.value(&ctx),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_eval_rejects_mismatched_variable_values() {
    let x = variable(2);
    for binding in [Array::Scalar(1.0), Array::Dense(DMatrix::zeros(1, 2))] {
        let ctx = TestCtx(HashMap::from([(x.id(), binding)]));
        for expr in [&x, &norm2(&x)] {
            assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn test_eval_rejects_variables_with_more_than_two_axes() {
    for k in [0, 1, 2] {
        let x = variable(vec![1, 1, k]);
        let ctx = TestCtx(HashMap::from([(x.id(), Array::Scalar(3.0))]));
        for expr in [&x, &sum(&x)] {
            assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn test_eval_rejects_targets_with_more_than_two_axes() {
    let (x, ctx) = make_var_scalar(3.0);
    for k in [0, 1, 2] {
        let shape = vec![1, 1, k];
        for expr in [
            promote(&x, shape.clone()),
            promote(&constant(3.0), shape.clone()),
            reshape(&ones(k), shape.clone()),
            ones(shape.clone()),
            zeros(shape.clone()),
        ] {
            assert_eq!(expr.shape().dims(), shape);
            for value in [expr.value(&ctx), sum(&expr).value(&ctx)] {
                assert!(matches!(value, Err(CvxError::InvalidProblem(_))));
            }
        }
    }
}

#[test]
fn test_eval_variable() {
    let (x, ctx) = make_var_scalar(3.0);
    assert_eq!(x.value(&ctx).unwrap()[(0, 0)].to_bits(), 3.0_f64.to_bits());
}

#[test]
fn test_eval_constant() {
    let c = constant(5.0);
    let (_, ctx) = make_var_scalar(0.0);
    assert_eq!(c.value(&ctx).unwrap()[(0, 0)].to_bits(), 5.0_f64.to_bits());
}

#[test]
fn test_eval_rejects_mismatched_compound_operand_shape() {
    let (vector, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
    let operand = reshape(&ones(3), 3);
    for expr in direct_elementwise(&operand, &constant(2.0))
        .into_iter()
        .chain([
            diag(&operand),
            matmul(&operand, &vector),
            matmul(&vector, &operand),
            // Both evaluated operands are 1 x 1, so their inner dimensions agree.
            matmul(&operand, &operand),
        ])
    {
        let result = expr.eval_with(|child| {
            if child.id() == operand.id() {
                Ok(Array::Scalar(1.0))
            } else {
                child.value(&ctx)
            }
        });
        assert!(matches!(result, Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn dense_result_sizes_are_checked_before_evaluation() {
    let n = isize::MAX as usize / size_of::<f64>();
    let column = constant(nalgebra_sparse::CscMatrix::zeros(n, 1));
    let pair = hstack(vec![column.clone(), column.clone()]);
    let vector = variable(n);
    let ctx = TestCtx(HashMap::from([(
        vector.id(),
        column.constant_value().unwrap().clone(),
    )]));
    for expr in [
        matmul(&sum_axis(&pair, 0), &ones(2)),
        pair,
        vstack(vec![column.clone(), column]),
        sum_axis(&zeros((0, n + 1)), 0),
        sum_axis(&zeros((n + 1, 0)), 1),
        diag(&vector),
    ] {
        assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        assert!(evaluate_constant(&expr).is_none());
        let problem = Problem::minimize(sum(&expr));
        // The expressions are affine even though their dense results cannot be stored.
        assert!(problem.is_dcp());
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn sparse_reductions_use_only_stored_entries() -> Result<()> {
    let rows = isize::MAX as usize / size_of::<f64>();
    let matrix = nalgebra_sparse::CscMatrix::try_from_csc_data(
        rows,
        2,
        vec![0, 2, 3],
        vec![0, rows - 1, rows - 1],
        vec![-3.0, 4.0, -5.0],
    )
    .unwrap();
    let x = constant(matrix.clone());
    let y = variable((rows, 2));
    let ctx = TestCtx(HashMap::from([(y.id(), Array::Sparse(matrix))]));
    for expr in [
        sum_axis(&x, 0),
        sum_axis(&y, 0),
        &x + &x,
        &y + &y,
        &x * &x,
        &y * &x,
        -&x,
        -&y,
    ] {
        assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        assert!(evaluate_constant(&expr).is_none());
    }
    for (expr, bound, expected) in [
        (norm(&x, 1.0), norm(&y, 1.0), 7.0),
        (norm(&x, f64::INFINITY), norm(&y, f64::INFINITY), 9.0),
        (sum(&x), sum(&y), -4.0),
        (sum_squares(&x), sum_squares(&y), 50.0),
        (
            quad_over_lin(&x, &constant(2.0)),
            quad_over_lin(&y, &constant(2.0)),
            25.0,
        ),
    ] {
        assert!((expr.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
        assert!((bound.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
        let Some(ConstantEvaluation::Value(folded)) = evaluate_constant(&expr) else {
            panic!("expected a finite scalar reduction");
        };
        assert!((folded.as_scalar()? - expected).abs() < 1e-12);
        let compiled = Problem::minimize(expr).compile()?;
        assert!((compiled.objective_offset() - expected).abs() < 1e-12);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!((solution.value.unwrap() - expected).abs() < 1e-12);
    }
    // A variable denominator requires a dense cone formulation.
    let problem = Problem::minimize(quad_over_lin(&x, &variable(())));
    assert!(matches!(
        problem.compile(),
        Err(CvxError::InvalidProblem(_))
    ));
    Ok(())
}

#[test]
fn addition_preserves_operand_grouping() -> Result<()> {
    let (x, ctx) = make_var_scalar(1.0);
    let large = constant(1e20);
    let left = (&x + &large) + (-&large);
    let right = &x + (&large + (-&large));
    assert!(left.value(&ctx)?.as_scalar()?.abs() < 1e-12);
    assert!((right.value(&ctx)?.as_scalar()? - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn test_eval_long_addition_chain() -> Result<()> {
    let (x, ctx) = make_var_scalar(2.0);
    for objective in [
        (0..400).fold(constant(0.0), |total, _| total + &x),
        (0..400).fold(constant(0.0), |total, _| &x + total),
    ] {
        assert!((objective.value(&ctx)?.as_scalar()? - 800.0).abs() < 1e-12);
        let problem = Problem::minimize(objective).subject_to([x.eq(1.0)]);
        let solution = problem.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!((solution.value.unwrap() - 400.0).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn test_eval_long_product_chain() -> Result<()> {
    let (x, ctx) = make_var_scalar(2.0);
    let expected = 2.0 * 0.99_f64.powi(400);
    for product in [
        (0..400).fold(x.clone(), |v, _| v * 0.99),
        (0..400).fold(x, |v, _| 0.99 * v),
    ] {
        assert!((product.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn test_eval_with_solution() -> Result<()> {
    let x = variable(());
    let obj = &x * 2.0;
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(3.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    // x ~= 3.0, so 2*x ~= 6.0
    let v = obj.value(&solution)?.as_scalar()?;
    assert!((v - 6.0).abs() < 1e-4);
    Ok(())
}
