# Copyright 2026 CVXRust Authors
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the scalar minimization cases with Python 3.12.

python -m pip install cvxpy==1.10.0 clarabel==0.11.1
python tests/reference/generate.py
"""

from pathlib import Path

import clarabel
import cvxpy as cp
import numpy as np


def solve(name, x, objective, *, unique_dual=True):
    assert objective.shape == ()
    bound = x >= 0
    problem = cp.Problem(cp.Minimize(objective), [bound])
    curvature = objective.curvature if objective.is_dcp() else "UNKNOWN"
    fields = [name, objective.sign, curvature]
    if not problem.is_dcp():
        return " ".join(fields + ["rejected"])

    value = problem.solve(solver=cp.CLARABEL)
    fields.append(problem.status)
    if problem.status == cp.OPTIMAL:
        fields.append(f"{value:.7f}")
        if unique_dual:
            fields.extend(f"{d:.5f}" for d in np.ravel(bound.dual_value, order="F"))
    else:
        assert problem.status == cp.INFEASIBLE
    return " ".join(fields)


def cases():
    for name, shape, outer in [
        ("abs", (), cp.abs),
        ("norm1", 2, cp.norm1),
        ("norm2", 2, cp.norm2),
        ("norm_inf", 2, cp.norm_inf),
        ("fro", (2, 3), lambda x: cp.norm(x, "fro")),
        ("induced1", (2, 3), lambda x: cp.norm(x, 1)),
        ("induced_inf", (2, 3), lambda x: cp.norm(x, "inf")),
    ]:
        x = cp.Variable(shape)
        for arg, inner in [
            ("x", x),
            ("exp", cp.exp(x)),
            ("-exp", -cp.exp(x)),
            ("shift", cp.exp(x) - 1),
            ("sqrt", cp.sqrt(x)),
            ("-sqrt", -cp.sqrt(x)),
        ]:
            # At a kink the lower bound may have many valid multipliers.
            smooth = arg != "x" and name in ("abs", "norm1", "norm2", "fro")
            yield solve(f"{name}/{arg}", x, outer(inner), unique_dual=smooth)

    x = cp.Variable()
    yield solve("nested_exp", x, cp.exp(cp.exp(x)))
    yield solve("squares_exp", x, cp.sum_squares(cp.exp(x)))
    yield solve("squares_neg_exp", x, cp.sum_squares(-cp.exp(x)))
    yield solve("ratio_exp", x, cp.quad_over_lin(cp.exp(x), 1))
    yield solve("ratio_neg_exp", x, cp.quad_over_lin(-cp.exp(x), 1))
    yield solve("maximum", x, cp.maximum(x + 1, -x))
    yield solve("power", x, cp.power(x + 1, 2))
    yield solve("ratio", x, cp.quad_over_lin(x + 1, 2))
    yield solve("log", x, -cp.log(1 - x))
    yield solve("domain", x, -cp.log(-1 - x))
    x = cp.Variable((2, 3))
    entries = cp.vec(x + np.array([[1, 2, 3], [4, 5, 6]]), order="F")
    yield solve("cumulative_sum", x, cp.sum(cp.cumsum(entries)))


if __name__ == "__main__":
    assert (cp.__version__, clarabel.__version__) == ("1.10.0", "0.11.1")
    rows = ["case sign curvature status [value [bound_duals...]]", *cases()]
    Path(__file__).with_name("cases.txt").write_text("\n".join(rows) + "\n")
