"""IRIV against the authors' libPLS 1.95 ``iriv.m`` (Yun et al. 2014).

The recorded run calls ``iriv_traced``: the vendored
``bindings/octave/libPLS_1.95/iriv.m`` with statements inserted after the
lines that compute the initial cross-validation, the RMSECV vectors of each
round, the DMEAN/H vectors and the backward-elimination path, copying those
values into a global, and with an error raised where iriv.m would loop
forever (fewer than 5 retained variables). No computing statement is
changed. ``randperm`` is
recorded through the harness shadows and replayed through the native
``draws`` fit input.

iriv.m draws its binary matrix until every row holds two variables: with
4 retained variables that takes about 4.5e7 draws, with 3 or fewer it never
ends. The designs below keep the retained count above 4, the native refuses
such a round.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# (iriv.m statement, inserted statements after it)
TRACE_AFTER = (
    ("A=CV.optLV;", "global N4M_IRIV; N4M_IRIV.cv0=CV.RMSECV; N4M_IRIV.A=A;"),
    (
        "RMSECV = get_matrix_result( X,y,binary_matrix,A,fold);",
        "N4M_IRIV.origin{end+1}=RMSECV(:)'; N4M_IRIV.rows(end+1)=row;",
    ),
    (
        "RMSECV_replace = get_replace_result(X,y,binary_matrix,A,fold);",
        "N4M_IRIV.replace{end+1}=RMSECV_replace(:)';",
    ),
    ("ST{j}=H;", "N4M_IRIV.dmean{end+1}=DMEAN; N4M_IRIV.h{end+1}=double(H);"),
    ("RMSECV0 = CV.RMSECV_min;", "global N4M_IRIV; N4M_IRIV.backward(end+1)=RMSECV0;"),
    ("RMSECV0=minRMSECV;", "N4M_IRIV.backward(end+1)=RMSECV0;"),
)
REMOVED_BEFORE = "X(:,minRMSECVIndex)=[];"
# Raised instead of the endless binary-matrix loop (the native refusal).
GUARD_BEFORE = "RMSECV=zeros(row,1);"
GUARD = (
    "if Nx<5; error('n4m:iriv', 'iriv.m cannot draw its binary matrix with %d variables', Nx);"
    " end"
)


def traced_source(libpls: Path) -> str:
    """iriv.m renamed iriv_traced, with the trace statements inserted."""
    lines = (libpls / "iriv.m").read_text().split("\n")
    out = []
    pending = dict(TRACE_AFTER)
    for line in lines:
        code = line.split("%", 1)[0].strip()
        if code.startswith("function F=iriv("):
            line = line.replace("function F=iriv(", "function F=iriv_traced(", 1)
        if code == REMOVED_BEFORE:
            out.append("N4M_IRIV.removed(end+1)=varnumber(minRMSECVIndex);")
        if code == GUARD_BEFORE:
            out.append(GUARD)
        out.append(line)
        if code in pending:
            out.append(pending.pop(code))
    if pending or REMOVED_BEFORE not in "\n".join(lines):
        raise RuntimeError(f"iriv.m statements not found: {sorted(pending)}")
    return "\n".join(out)


def run_iriv(lane, X, y, params, seed):
    out = lane.run_octave(
        "run_iriv",
        "iriv",
        X,
        y,
        params,
        seed,
        prepare=lambda dst: (dst / "iriv_traced.m").write_text(
            traced_source(lane.LIBPLS)
        ),
    )
    res = out["result"]
    out["result"] = {
        key: np.atleast_1d(np.asarray(res[key], float)).tolist()
        for key in (
            "selected",
            "remaining",
            "round_variables",
            "p_values",
            "initial_rmsecv",
            "rmsecv_origin",
            "rmsecv_replace",
            "rows",
            "dmean",
            "significant",
            "backward_rmsecv",
            "backward_removed",
        )
    }
    out["versions"]["source"] = "libPLS 1.95 iriv.m (vendored), traced copy"
    return out


# (A_max, fold, pretreatment 0 center / 1 autoscaling), (n, p)
SETTINGS = (
    ((5, 5, 0), (40, 12)),
    ((4, 4, 1), (36, 10)),
    ((6, 5, 0), (40, 20)),
)


def cases(lane):
    pre = ["center", "autoscaling"]
    for i, ((a_max, fold, pretreatment), shape) in enumerate(SETTINGS):
        prm = {"n_components": a_max, "n_folds": fold, "pretreatment": pretreatment}
        yield lane.Case(
            "selection.iriv",
            "libPLS 1.95 iriv (primary)",
            "IRIV",
            {**prm, "pretreatment": pre[pretreatment]},
            prm,
            lambda X, y, p, s: run_iriv(lane, X, y, p, s),
            [
                ("remaining", "remaining_per_round"),
                ("round_variables", "round_variables"),
                ("p_values", "p_values"),
                ("initial_rmsecv", "initial_rmsecv"),
                ("rmsecv_origin", "rmsecv_origin"),
                ("rmsecv_replace", "rmsecv_replace"),
                ("rows", "binary_matrix_rows"),
                ("dmean", "dmean"),
                ("significant", "significant"),
                ("backward_rmsecv", "backward_rmsecv"),
                ("backward_removed", "backward_removed"),
            ],
            220 + i,
            shape,
        )
