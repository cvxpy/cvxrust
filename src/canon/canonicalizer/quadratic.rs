/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Quadratic objectives and cone reformulations.

use nalgebra::DMatrix;

use super::{
    CanonArgs, CanonContext, CanonExpr, Canonicalize, ConeConstraint, ConstantEvaluation, InputMode,
};
use crate::atoms;
use crate::canon::{LinExpr, QuadExpr};
use crate::expr::Shape;
use crate::expr::semidefinite::{self, Definiteness};
use crate::sparse::{csc_to_dense, dense_to_csc};

impl Canonicalize for atoms::QuadForm {
    fn input_mode(&self, index: usize) -> InputMode {
        // The matrix is a literal parameter used directly below.
        if index == 0 {
            InputMode::Linear
        } else {
            InputMode::Skip
        }
    }

    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let [_, p] = &self.0;
        // Retain x's bounds when P = 0.
        let cx = args.linear();
        let p_value = p
            .constant_value()
            .expect("quad_form requires a constant matrix");
        let analysis =
            semidefinite::analyze(p_value).expect("quad_form requires a finite symmetric matrix");
        let p_mat = analysis.matrix;
        assert!(
            cx.shape.cols() == 1 && p_mat.nrows() == cx.size() && p_mat.ncols() == cx.size(),
            "quad_form requires a vector x and a matching square matrix P"
        );
        if analysis.kind == Definiteness::Zero {
            return CanonExpr::Linear(LinExpr::scalar(0.0));
        }
        let sign = match analysis.kind {
            Definiteness::Psd => 1.0,
            Definiteness::Nsd => -1.0,
            _ => panic!("quad_form requires a PSD or NSD matrix"),
        };

        if args.for_objective {
            // x = sum_i A_i v_i + b gives Q_{ij} = A_i^T P A_j,
            // q_i = 2 A_i^T P b, and r = b^T P b.
            let coeffs: Vec<_> = cx
                .coeffs
                .iter()
                .map(|(&id, coeff)| (id, csc_to_dense(coeff)))
                .collect();
            let pb = &p_mat * &cx.constant;
            let mut quad_coeffs = std::collections::HashMap::new();
            let mut linear_coeffs = std::collections::HashMap::new();
            for (var_i, ai) in &coeffs {
                let ai_t_p = ai.transpose() * &p_mat;
                for (var_j, aj) in &coeffs {
                    quad_coeffs.insert((*var_i, *var_j), dense_to_csc(&(&ai_t_p * aj)));
                }
                linear_coeffs.insert(
                    *var_i,
                    dense_to_csc(&(ai.transpose() * &pb * 2.0).transpose()),
                );
            }
            return CanonExpr::Quadratic(QuadExpr {
                quad_coeffs,
                linear: LinExpr {
                    coeffs: linear_coeffs,
                    constant: DMatrix::zeros(1, 1),
                    shape: Shape::scalar(),
                },
                constant: cx.constant.dot(&pb),
            });
        }

        // P = sign * R^T R: use t >= ||R x||_2^2 and return sign * t.
        let factor = analysis.factor.expect("a semidefinite matrix has a factor");
        let weighted_x = LinExpr {
            coeffs: cx
                .coeffs
                .iter()
                .map(|(&id, coeff)| (id, dense_to_csc(&(&factor * csc_to_dense(coeff)))))
                .collect(),
            constant: &factor * &cx.constant,
            shape: Shape::vector(factor.nrows()),
        };
        let epigraph = ctx.canonicalize_sum_squares_lin(&weighted_x, false);
        CanonExpr::Linear(epigraph.as_linear().scale(sign))
    }
}

impl Canonicalize for atoms::SumSquares {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        // Only affine inputs give native QP objectives. Check the original
        // input since a nonlinear atom has already become an affine bound.
        let use_quadratic = args.for_objective && self.0.is_affine();
        let cx = args.linear().flatten();
        ctx.canonicalize_sum_squares_lin(&cx, use_quadratic)
    }
}

impl Canonicalize for atoms::QuadOverLin {
    fn canonicalize(&self, ctx: &mut CanonContext<'_>, mut args: CanonArgs<'_>) -> CanonExpr {
        let cx = args.linear().flatten();
        let cy = args.linear();
        let fixed_y = cy.is_constant();
        let nonpositive = if fixed_y {
            cy.constant[(0, 0)] <= 0.0
        } else {
            self.0[1].is_nonpos()
        };
        // Keep nonfinite data in the cone for validation before solving.
        if !nonpositive || !cx.is_finite() || !cy.is_finite() {
            return ctx.squared_norm_epigraph(&cx, &cy);
        }

        // For y <= 0 the only point in the domain is x = 0, y = 0.
        let fixed_x = cx.is_constant();
        if ctx.excludes_zero(&cx, fixed_x) || ctx.excludes_zero(&cy, fixed_y) {
            return ctx.canonicalize_folded(ConstantEvaluation::InvalidDomain, Shape::scalar());
        }
        if !fixed_x {
            ctx.constraints.push(ConeConstraint::Zero { a: cx });
        }
        if !fixed_y {
            ctx.constraints.push(ConeConstraint::Nonnegative { a: cy });
        }
        CanonExpr::Linear(LinExpr::scalar(0.0))
    }
}

impl CanonContext<'_> {
    /// A finite affine expression cannot vanish if all active variables are
    /// strictly positive and the nonzero coefficients and offsets share a sign.
    fn excludes_zero(&self, x: &LinExpr, fixed: bool) -> bool {
        if fixed {
            // Even a single nonzero entry below solver tolerance rules out zero.
            return x.constant.iter().any(|&v| v != 0.0);
        }
        if self.positive_aux.is_empty()
            || x.coeffs.iter().any(|(id, a)| {
                !self.positive_aux.contains(id) && a.values().iter().any(|&v| v != 0.0)
            })
        {
            return false;
        }

        // A nonconstant expression has at least one nonzero coefficient.
        let mut terms = x
            .constant
            .iter()
            .chain(x.coeffs.values().flat_map(|a| a.values()));
        terms.clone().all(|&v| v >= 0.0) || terms.all(|&v| v <= 0.0)
    }

    fn canonicalize_sum_squares_lin(&mut self, x: &LinExpr, use_quadratic: bool) -> CanonExpr {
        if use_quadratic {
            // ||A x + c||_2^2 = x^T A^T A x + 2 c^T A x + ||c||_2^2.
            let vars = x.variables();
            let c = &x.constant;

            let mut quad_coeffs = std::collections::HashMap::new();
            let mut linear_coeffs = std::collections::HashMap::new();

            for &var_i in &vars {
                let ai = csc_to_dense(&x.coeffs[&var_i]);
                for &var_j in &vars {
                    let aj = csc_to_dense(&x.coeffs[&var_j]);
                    let ai_t_aj = dense_to_csc(&(ai.transpose() * &aj));
                    quad_coeffs.insert((var_i, var_j), ai_t_aj);
                }
                let q_col = ai.transpose() * c;
                let q_row = dense_to_csc(&(q_col * 2.0).transpose());
                linear_coeffs.insert(var_i, q_row);
            }

            let constant: f64 = c.iter().map(|v| v * v).sum();

            return CanonExpr::Quadratic(QuadExpr {
                quad_coeffs,
                linear: LinExpr {
                    coeffs: linear_coeffs,
                    constant: DMatrix::zeros(1, 1),
                    shape: Shape::scalar(),
                },
                constant,
            });
        }

        self.squared_norm_epigraph(x, &LinExpr::scalar(1.0))
    }

    // ||[t - y; 2 x]||_2 <= t + y gives t y >= ||x||_2^2 with t, y >= 0.
    // At y = 0 this forces x = 0 and permits t = 0.
    // An upper bound on a nonnegative convex input or a lower bound on a
    // nonpositive concave input can only increase the squared norm.
    fn squared_norm_epigraph(&mut self, x: &LinExpr, y: &LinExpr) -> CanonExpr {
        let t = self.new_nonneg_aux_var(Shape::scalar());
        let soc_t = t.add(y);
        let soc_x = t.add(&y.neg()).vstack(&x.scale(2.0));
        self.constraints
            .push(ConeConstraint::SecondOrder { t: soc_t, x: soc_x });

        CanonExpr::Linear(t)
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{ConeConstraint, LinExpr, VariableDomains, canonicalize};
    use crate::dcp::PsdStatus;
    use crate::prelude::*;
    use crate::problem::tests::{assert_infeasible, solve};
    use crate::sparse::{csc_to_dense, dense_to_csc};
    use approx::assert_abs_diff_eq;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn zero_exclusion_allows_cancellation_and_ignores_zero_coefficients() {
        let mut domains = VariableDomains::default();
        let mut ctx = super::CanonContext::new(&mut domains);
        let x = variable(());
        let y = variable(());
        let a = exp(&x);
        let b = exp(&y);
        for (expr, excludes_zero) in [
            (&a + &b, true),
            (&a - &b, false),
            (&a - constant(1.0), false),
            (&a + &y, false),
            (&a + 0.0 * &y, true),
            (0.0 * &a, false),
        ] {
            let lin = ctx.canonicalize_expr(&expr, false).into_linear();
            assert_eq!(ctx.excludes_zero(&lin, lin.is_constant()), excludes_zero);
        }
    }

    #[test]
    fn signed_nonlinear_square_objectives_use_a_cone() {
        let x = variable(2);
        for input in [exp(&x), -exp(&x)] {
            let result = canonicalize(&sum_squares(&input), true, &mut VariableDomains::default());
            assert!(matches!(result.expr, super::CanonExpr::Linear(_)));
            assert!(result.constraints.iter().any(
                |cone| matches!(cone, ConeConstraint::SecondOrder { x, .. } if x.size() == 3)
            ));
        }
    }

    fn diagonal(values: &[f64]) -> DMatrix<f64> {
        DMatrix::from_diagonal(&DVector::from_column_slice(values))
    }

    fn representations(matrix: DMatrix<f64>) -> [Expr; 2] {
        [constant(dense_to_csc(&matrix)), constant(matrix)]
    }

    fn assert_mapped_quadratic(p: &Expr, map: &DMatrix<f64>, expected: &DMatrix<f64>, sign: f64) {
        let x = variable(map.ncols());
        let id = x.id();
        let q = quad_form(&matmul(&constant(map.clone()), &x), p);
        let native = canonicalize(&q, true, &mut VariableDomains::default())
            .expr
            .into_quadratic();
        assert_abs_diff_eq!(
            csc_to_dense(&native.quad_coeffs[&(id, id)]),
            expected,
            epsilon = 1e-12
        );
        let cone = canonicalize(&q, false, &mut VariableDomains::default());
        let soc = cone
            .constraints
            .iter()
            .find_map(|constraint| match constraint {
                ConeConstraint::SecondOrder { x, .. } => Some(x),
                _ => None,
            })
            .unwrap();
        let coefficients = csc_to_dense(&soc.coeffs[&id]);
        let factor = coefficients.rows(1, coefficients.nrows() - 1) * 0.5;
        assert_abs_diff_eq!(
            factor.transpose() * factor * sign,
            expected,
            epsilon = 1e-12
        );
    }

    fn two_blocks(small: &DMatrix<f64>) -> DMatrix<f64> {
        DMatrix::from_fn(4, 4, |i, j| match (i < 2, j < 2) {
            (true, true) => 1.0,
            (false, false) => small[(i - 2, j - 2)],
            _ => 0.0,
        })
    }

    fn small_block_map(scale: f64) -> DMatrix<f64> {
        DMatrix::from_row_slice(
            4,
            2,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / scale.sqrt(),
                0.0,
                0.0,
                1.0 / scale.sqrt(),
            ],
        )
    }

    #[test]
    fn disconnected_and_interleaved_blocks_preserve_quadratics() -> Result<()> {
        let small = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        let matrix = two_blocks(&(&small * 1e-16));
        let map = small_block_map(1e-16);
        for order in [[0, 1, 2, 3], [0, 2, 1, 3]] {
            let permuted = DMatrix::from_fn(4, 4, |i, j| matrix[(order[i], order[j])]);
            let map = DMatrix::from_fn(4, 2, |i, j| map[(order[i], j)]);
            for sign in [1.0, -1.0] {
                for p in representations(&permuted * sign) {
                    assert_mapped_quadratic(&p, &map, &(&small * sign), sign);

                    let y = variable(());
                    let z = matmul(&constant(map.columns(0, 1).into_owned()), &y);
                    let q = quad_form(&z, &p);
                    let bound = if sign > 0.0 { q.le(2.0) } else { q.ge(-2.0) };
                    let solution = Problem::maximize(y.clone())
                        .subject_to([bound])
                        .solve()
                        .unwrap();
                    assert_eq!(solution.status, SolveStatus::Optimal);
                    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn scalar_blocks_survive_global_normalization_underflow() {
        for small in [1e-18, f64::from_bits(1)] {
            let matrix = DMatrix::from_row_slice(
                3,
                3,
                &[1e308, 1e308, 0.0, 1e308, 1e308, 0.0, 0.0, 0.0, small],
            );
            let map = DMatrix::from_column_slice(3, 1, &[0.0, 0.0, 1.0 / small.sqrt()]);
            for sign in [1.0, -1.0] {
                for p in representations(&matrix * sign) {
                    assert_mapped_quadratic(&p, &map, &DMatrix::from_element(1, 1, sign), sign);
                }
            }
        }
    }

    #[test]
    fn connected_small_positive_directions_survive_permutations() -> Result<()> {
        for (large, small) in [(1.0, 1e-16_f64), (1.0, 1e-18), (3.0, 1e-18), (1e308, 1e-18)] {
            let matrix = DMatrix::from_row_slice(
                3,
                3,
                &[
                    large, small, large, small, small, small, large, small, large,
                ],
            );
            let map = DMatrix::from_column_slice(3, 1, &[0.0, 1.0 / small.sqrt(), 0.0]);
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let permuted = DMatrix::from_fn(3, 3, |i, j| matrix[(order[i], order[j])]);
                let map = DMatrix::from_fn(3, 1, |i, j| map[(order[i], j)]);
                for sign in [1.0, -1.0] {
                    for p in representations(&permuted * sign) {
                        assert_eq!(
                            PsdStatus::of_array(p.constant_value().unwrap()),
                            if sign > 0.0 {
                                PsdStatus::Psd
                            } else {
                                PsdStatus::Nsd
                            },
                            "large={large}, small={small}, order={order:?}"
                        );
                        assert_mapped_quadratic(&p, &map, &DMatrix::from_element(1, 1, sign), sign);
                        let y = variable(());
                        let q = quad_form(&matmul(&constant(map.clone()), &y), &p);
                        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
                        let solution = Problem::maximize(y.clone())
                            .subject_to([bound])
                            .solve()
                            .unwrap();
                        assert_eq!(solution.status, SolveStatus::Optimal);
                        assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-6);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn weakly_connected_small_blocks_retain_all_positive_directions() {
        let small_block = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        for (large, small) in [(1.0, 1e-18_f64), (1e308, 1e-18)] {
            let matrix = DMatrix::from_fn(4, 4, |i, j| match (i < 2, j < 2) {
                (true, true) => large,
                (false, false) => small * small_block[(i - 2, j - 2)],
                _ => small,
            });
            let map = small_block_map(small);
            for order in [[0, 1, 2, 3], [0, 2, 1, 3], [2, 0, 3, 1], [3, 2, 1, 0]] {
                let permuted = DMatrix::from_fn(4, 4, |i, j| matrix[(order[i], order[j])]);
                let map = DMatrix::from_fn(4, 2, |i, j| map[(order[i], j)]);
                for sign in [1.0, -1.0] {
                    for p in representations(&permuted * sign) {
                        assert_mapped_quadratic(&p, &map, &(&small_block * sign), sign);
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_sign_blocks_use_the_global_spectral_tolerance() {
        // The large block has spectral radius 2; the full matrix has dimension 4.
        let tolerance = 16.0 * 4.0 * f64::EPSILON * 2.0;
        for sign in [1.0, -1.0] {
            for (small, accepted) in [(0.75 * tolerance, true), (1.25 * tolerance, false)] {
                let matrix = two_blocks(&DMatrix::from_row_slice(2, 2, &[0.0, small, small, 0.0]));
                for p in representations(matrix * sign) {
                    let status = PsdStatus::of_array(p.constant_value().unwrap());
                    if accepted {
                        assert_eq!(
                            status,
                            if sign > 0.0 {
                                PsdStatus::Psd
                            } else {
                                PsdStatus::Nsd
                            }
                        );
                        // Clip the wrong-sign eigenvalue, retaining the small correctly
                        // signed eigenvalue despite its size relative to the large block.
                        assert_mapped_quadratic(
                            &p,
                            &small_block_map(small),
                            &DMatrix::from_element(2, 2, sign * 0.5),
                            sign,
                        );
                    } else {
                        assert_eq!(status, PsdStatus::Neither);
                        assert!(!Problem::minimize(quad_form(&variable(4), &p)).is_dcp());
                    }
                }
            }
        }
    }

    #[test]
    fn entirely_wrong_sign_blocks_can_be_global_roundoff() {
        let small = 1e-15;
        for sign in [1.0, -1.0] {
            let matrix = two_blocks(&DMatrix::from_row_slice(
                2,
                2,
                &[-2.0 * small, -small, -small, -2.0 * small],
            ));
            for p in representations(matrix * sign) {
                for map in [small_block_map(small), small_block_map(1e-32)] {
                    assert_mapped_quadratic(&p, &map, &DMatrix::zeros(2, 2), sign);
                }
            }
            let matrix =
                DMatrix::from_row_slice(3, 3, &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -small]);
            for p in representations(matrix * sign) {
                let map = DMatrix::from_column_slice(3, 1, &[0.0, 0.0, 1.0 / small.sqrt()]);
                assert_mapped_quadratic(&p, &map, &DMatrix::zeros(1, 1), sign);
            }
        }
    }

    #[test]
    fn singular_gram_forms_survive_permutations() -> Result<()> {
        let a = DMatrix::from_row_slice(2, 3, &[5.0, 0.0, 9.0, 4.0, 1.0, -10.0]);
        let matrix = a.transpose() * a;
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let permuted = DMatrix::from_fn(3, 3, |i, j| matrix[(order[i], order[j])]);
            for sign in [1.0, -1.0] {
                for p in representations(&permuted * sign) {
                    let array = p.constant_value().unwrap();
                    assert_eq!(array.is_psd(), Some(sign > 0.0), "order={order:?}");
                    assert_eq!(
                        PsdStatus::of_array(array),
                        if sign > 0.0 {
                            PsdStatus::Psd
                        } else {
                            PsdStatus::Nsd
                        }
                    );
                    let x = variable(3);
                    let q = quad_form(&x, &p);
                    let native = if sign > 0.0 {
                        Problem::minimize(q)
                    } else {
                        Problem::maximize(q)
                    };
                    solve(&native.subject_to([x.eq(1.0)]), sign * 221.0);

                    let t = variable(());
                    let z = promote(&t, 3);
                    let q = quad_form(&z, &p);
                    let bound = if sign > 0.0 {
                        q.le(221.0)
                    } else {
                        q.ge(-221.0)
                    };
                    let solution = solve(&Problem::maximize(t.clone()).subject_to([bound]), 1.0);
                    assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn zero_forms_preserve_domains_and_duals() -> Result<()> {
        let mut zero_matrices = vec![constant(0.0)];
        for n in [1, 2] {
            zero_matrices.extend(representations(DMatrix::zeros(n, n)));
        }
        for p in zero_matrices {
            let x = variable(p.shape().rows());
            let q = quad_form(&x.with_variable_data(|v| v.nonneg = true), &p);
            assert_eq!(q.curvature(), Curvature::Constant);
            assert_eq!(q.sign(), Sign::Zero);
            for problem in [Problem::minimize(q.clone()), Problem::maximize(q.clone())] {
                solve(&problem.subject_to([sum(&x).eq(2.0)]), 0.0);
            }

            let problem = Problem::minimize(&q + sum(&x)).subject_to([
                q.eq(0.0),
                sum(&x).ge(2.0),
                sum(&x).le(3.0),
            ]);
            let solution = solve(&problem, 2.0);
            assert_eq!(problem.constraints().len(), 3);
            let constraints = problem.constraints();
            assert!(
                constraints[0]
                    .dual_value(&solution)?
                    .as_scalar()?
                    .is_finite()
            );
            assert_abs_diff_eq!(
                constraints[1].dual_value(&solution)?.as_scalar()?,
                1.0,
                epsilon = 1e-5
            );
            assert_abs_diff_eq!(
                constraints[2].dual_value(&solution)?.as_scalar()?,
                0.0,
                epsilon = 1e-5
            );
            assert!(problem.compile()?.constraint_rows(3).is_none());

            let infeasible = Problem::minimize(q).subject_to([x.eq(-1.0)]);
            assert_infeasible(infeasible);
            assert!(!Problem::minimize(quad_form(&abs(&x), &p)).is_dcp());
        }
        Ok(())
    }

    #[test]
    fn zero_forms_in_products_preserve_variable_domains() {
        let x = variable(());
        let q = quad_form(&x.with_variable_data(|v| v.nonneg = true), &constant(0.0));
        let y = variable(2);
        let matrix = variable((2, 2));
        let zero_matrix = promote(&q, (2, 2));
        for (product, expected) in [
            (&q * &y, 0.0),
            (&y * &q, 0.0),
            ((&q + constant(2.0)) * &y, 4.0),
            (&y * (&q + constant(2.0)), 4.0),
            (matmul(&zero_matrix, &matrix), 0.0),
            (matmul(&matrix, &zero_matrix), 0.0),
        ] {
            solve(
                &Problem::minimize(sum(&product)).subject_to([
                    y.eq(1.0),
                    matrix.eq(1.0),
                    x.eq(1.0),
                ]),
                expected,
            );
            let infeasible = Problem::minimize(sum(&product)).subject_to([
                y.eq(1.0),
                matrix.eq(1.0),
                x.le(-1.0),
            ]);
            assert_infeasible(infeasible);
        }
    }

    #[test]
    fn roundoff_projection_agrees_in_native_and_cone_forms() -> Result<()> {
        for sign in [1.0, -1.0] {
            for p in representations(diagonal(&[sign, -sign * 1e-15])) {
                let z = constant(vec![0.0, 1e8]);
                let q = 100.0 * quad_form(&z, &p);
                let native = if sign > 0.0 {
                    Problem::minimize(q.clone())
                } else {
                    Problem::maximize(q.clone())
                };
                let cone = if sign > 0.0 {
                    Problem::minimize(maximum([q.clone(), constant(-1.0)]))
                } else {
                    Problem::maximize(minimum([q.clone(), constant(1.0)]))
                };
                for (problem, expected) in [(native, -sign * 1000.0), (cone, -sign)] {
                    let mut canonical = canonicalize(
                        &(sign * problem.objective().expr()),
                        true,
                        &mut VariableDomains::default(),
                    );
                    // A fixed scalar also permits solving the constant native objective.
                    let fixed = variable(());
                    let id = fixed.id();
                    canonical.aux_vars.push((id, fixed.shape()));
                    canonical.constraints.push(ConeConstraint::Zero {
                        a: LinExpr::variable(id, fixed.shape()),
                    });
                    let stuffed = crate::solver::stuff_problem(
                        &canonical.expr.into_quadratic(),
                        &canonical.constraints,
                        &canonical.aux_vars,
                    );
                    let projected = crate::solver::solve(&stuffed, &Settings::default())?;
                    assert_eq!(projected.status, SolveStatus::Optimal);
                    let canonical_value = sign * projected.value.unwrap();
                    assert_abs_diff_eq!(canonical_value, 0.0, epsilon = 1e-5);

                    let solution = solve(&problem, expected);
                    let evaluated = q.value(&solution)?.as_scalar()?;
                    assert_abs_diff_eq!(evaluated, -sign * 1000.0, epsilon = 1e-8);
                    let error_bound = 16.0 * 2.0 * f64::EPSILON * 100.0 * 1e16;
                    assert!((canonical_value - evaluated).abs() <= error_bound);
                }
            }
        }
        Ok(())
    }
}
