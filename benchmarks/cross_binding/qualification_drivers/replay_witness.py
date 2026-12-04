# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Dedicated exact-replay route through the public n4m Python binding.

    python replay_witness.py METHOD [FIXTURE]

METHOD is one of ranking, hdbscan, fanova, mixed, modelshap, treeshap or
preflight. Each method calls the public API on the inputs embedded in the
matching R driver (ranking.R, hdbscan.R, ...) and prints the rows of the
standalone C++ witness. The script is an I/O adapter only: it reorders and
flattens API results and casts integers to binary64 as the native witness
does. Values the API reports as ``None`` (nonfinite) are printed as NaN, unless
the result names their nonfinite kind (``nonfinite_diagnostics``). fANOVA rows
hold the API's unique i < j pairs (see matched_witness_replays.canonical_rows).
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from n4m import component_analysis, explain, ranking
from n4m.metrics import diagnostics, preflight


def bits(value) -> str:
    return struct.pack(">d", math.nan if value is None else float(value)).hex()


def emit(prefix: str, name: str, values) -> None:
    print(prefix, name, *(bits(value) for value in values))


def json_number(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def json_hex(text: str) -> float:
    return struct.unpack(">d", bytes.fromhex(text))[0]


RANKING_METHODS = ["average_rank", "elo", "bradley_terry", "trueskill", "openskill"]
CANDIDATE_FIELDS = [
    "score", "uncertainty", "average_rank", "observations", "matches",
    "component", "wins", "ties", "losses", "rank",
]


def run_ranking(fixture: str) -> None:
    fields = Path(fixture).read_text(encoding="utf-8").split()
    cursor = 0

    def take(count: int) -> list[str]:
        nonlocal cursor
        if cursor + count > len(fields):
            raise ValueError("truncated ranking fixture")
        values = fields[cursor:cursor + count]
        cursor += count
        return values

    while cursor < len(fields):
        case_id = take(1)[0]
        method, higher, rows, cols = map(int, take(4))
        scores = np.array(take(rows * cols), dtype=np.float64).reshape(rows, cols)
        present = np.array(take(rows * cols), dtype=np.int64).reshape(rows, cols) == 1
        scores[~present] = np.nan
        result = ranking.rank(scores, method=RANKING_METHODS[method], present=present,
                              higher_is_better=higher == 1)
        candidates = [row[name] for row in result["candidates"] for name in CANDIDATE_FIELDS]
        coverage, inference = result["coverage"], result["inference"]
        convergence = result["convergence"]
        summary = [
            coverage["blocks"], coverage["complete_blocks"], coverage["paired_comparisons"],
            coverage["connected_components"], inference["friedman_statistic"],
            inference["degrees_of_freedom"], float(convergence["converged"]),
            convergence["iterations"], inference["friedman_p_value"],
        ]
        row = {"id": case_id, "candidates": [json_number(v) for v in candidates],
               "summary": [json_number(v) for v in summary]}
        print("N4M_RANKING_ROUTE_ROW " + json.dumps(row, separators=(",", ":")))


def run_hdbscan(fixture: str) -> None:
    spec = json.loads(Path(fixture).read_text(encoding="utf-8"))
    for case in spec["cases"]:
        x = np.array([json_hex(t) for t in case["input_hex"]]).reshape(case["rows"], case["cols"])
        params = case["params"]
        result = diagnostics.hdbscan(
            x, params["min_cluster_size"], params["min_samples"],
            selection=["eom", "leaf"][params["selection_method"]],
            allow_single_cluster=bool(params["allow_single_cluster"]),
        )
        labels = [int(v) for v in result.labels]
        sizes = [0] * len(result.persistence)
        for label in labels:
            if label >= 0:
                sizes[label] += 1
        tree = result.tree
        row = {
            "id": case["name"], "labels": labels, "cluster_sizes": sizes,
            "membership": [bits(v) for v in result.membership],
            "outlier_scores": [bits(v) for v in result.outlier_scores],
            "persistence": [bits(v) for v in result.persistence],
            "tree_parent": [int(v) for v in tree.parent],
            "tree_size": [int(v) for v in tree.size],
            "tree_label": [int(v) for v in tree.label],
            "tree_lambda_birth": [bits(v) for v in tree.lambda_birth],
            "tree_lambda_death": [bits(v) for v in tree.lambda_death],
            "tree_stability": [bits(v) for v in tree.stability],
        }
        print("N4M_HDBSCAN_ROUTE_ROW " + json.dumps(row, separators=(",", ":")))


FANOVA_DIAGNOSTICS = [
    "fit_state", "observations", "features", "trees", "informative_trees",
    "marginal_evaluations", "total_variance_mean", "remaining_fraction",
    "train_rmse", "validation_rmse", "validation_r2",
]


def run_fanova() -> None:
    a = np.tile([0.0, 0.0, 1.0, 1.0], 8)
    b = np.tile([0.0, 1.0], 16)
    x = np.column_stack([a, b])
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
    plans = {"main_only": 2 * a + b, "interaction": 2 * a + b + 3 * a * b,
             "constant": np.full(32, 2.0)}
    for name, y in plans.items():
        validation = {} if name == "constant" else {"X_valid": x[:4], "y_valid": y[:4]}
        fit = component_analysis.fanova(
            x, y, np.array([0, 2]), bounds, n_trees=12, seed=9007199254740993,
            max_order=1 if name == "main_only" else 2, **validation,
        )
        if fit["reason"] == "fanova_backend_not_compiled":
            emit("FANOVA", "backend_off", [0.0])
            return
        if fit["state"] != ("unavailable" if name == "constant" else "ready"):
            raise AssertionError(f"unexpected fANOVA state for {name}")
        p = x.shape[1]
        mains = [v for row in fit["feature_importance"] for v in (row["fraction"], row["tree_sd"])]
        # The API lists each unordered pair once (i < j, row-major). With max_order=1 it
        # lists none, and the ABI contract reports every pair as NaN (absent).
        upper = [[i, j] for i in range(p) for j in range(i + 1, p)]
        listed = [entry["indices"] for entry in fit["interactions"]]
        if listed not in (upper, []):
            raise AssertionError(f"unexpected fANOVA interaction listing for {name}: {listed}")
        pairs = ([v for e in fit["interactions"] for v in (e["fraction"], e["tree_sd"])]
                 or [math.nan] * (2 * len(upper)))
        diagnostics_ = [fit["diagnostics"][key] for key in FANOVA_DIAGNOSTICS]
        emit("FANOVA", name, [*mains, *pairs, *diagnostics_])


MIXED_STATES = ["fitted", "fitted_boundary", "rank_deficient", "unidentifiable",
                "nonconverged", "numerical_refusal"]
MIXED_DIAGNOSTICS = [
    "fit_state", "reason", "converged", "singular", "boundary", "optimizer_status",
    "observations", "fixed_effects", "group_terms", "design_rank", "total_group_levels",
    "evaluations", "objective", "log_likelihood", "residual_df", "condition_number",
]


def run_mixed() -> None:
    i = np.repeat(np.arange(6), 4)
    j = np.tile(np.arange(4), 6)
    x = np.column_stack([np.ones(24), j - 1.0])
    offsets = np.array([-2, 0.5, 1.5, -1, 2, 0])
    y = 3 + 2 * (j - 1) + offsets[i] + ((i * 3 + j * 5) % 7 - 3) / 8
    groups = np.int64(9007199254740993) + i.astype(np.int64)
    plans = {"ml": (x, False), "reml": (x, True),
             "rank_deficient": (np.ones((24, 2)), True)}
    for name, (design, reml) in plans.items():
        fit = component_analysis.mixed_effects(design, y, groups, reml=reml)
        if fit["reason"] == "mixed_effects_backend_not_compiled":
            emit("MIXED", "backend_off", [0.0])
            return
        if fit["state"] != ("unavailable" if name == "rank_deficient" else "ready"):
            raise AssertionError(f"unexpected mixed-effects state for {name}")
        diag = dict(fit["diagnostics"])
        diag["fit_state"] = MIXED_STATES.index(diag["fit_state"])
        # Bindings with the additive map keep +/-Inf distinct from NaN (older ones: absent).
        for key, kind in fit.get("nonfinite_diagnostics", {}).items():
            if diag[key] is not None:
                raise AssertionError(f"{key} is finite but listed as {kind}")
            diag[key] = float(kind)
        emit("MIXED", name, [
            *fit["beta"], *(v for row in fit["covariance"] for v in row),
            *fit["standard_errors"], *fit["variances"],
            *(diag[key] for key in MIXED_DIAGNOSTICS),
        ])


def run_modelshap() -> None:
    x = np.array([[2.0, 3, 4], [-1, 2, -3]])
    background = np.array([[0.0, 0, 0], [1, 1, 1]])

    def predict(z):
        return np.column_stack([z[:, 0] * z[:, 2] + 2 * z[:, 1] + 7, 3 * z[:, 2] - 2 * z[:, 0]])

    for name in ("exact", "permutation", "kernel"):
        result = explain.explain(
            predict, x, background=background, feature_group=[0, 0, 1],
            method=f"{name}_shap", n_outputs=2, n_permutations=4, max_batch_rows=3, seed=19,
        )
        values = [*result.attributions.ravel(), *result.expected.ravel(),
                  *result.predictions.ravel()]
        if result.std_error is not None:
            values += list(result.std_error.ravel())
        emit("MODELSHAP", name, values)


def run_treeshap() -> None:
    x = np.array([[-1.0, 1], [0, 2], [1, 3], [np.nan, np.nan]])
    for decision in (0, 1):
        ensemble = explain.TreeEnsemble(
            tree_offsets=[0, 3, 6], feature=[0, -1, -1, 1, -1, -1],
            threshold=[0.0, 0, 0, 2, 0, 0], left=[1, -1, -1, 1, -1, -1],
            right=[2, -1, -1, 2, -1, -1], cover=[8.0, 2, 6, 8, 4, 4],
            value=[0.0, 0, 1, -2, 3, 4, 0, 0, -1, 2, 7, 6], n_outputs=2,
            decision_type=decision, default_left=[1, 0, 0, 0, 0, 0],
            base_offset=[0.25, -0.5], tree_scale=0.5,
        )
        result = explain.tree_shap(x, ensemble, feature_group=[0, 0] if decision else None)
        emit("TREESHAP", "grouped_lt" if decision else "features_le",
             [*result.attributions.ravel(), *result.expected.ravel(), *result.predictions.ravel()])


def run_preflight() -> None:
    for rows in (4, 2):
        x = np.array([1.0, 2, 0, 3, 5, 6, 9, 12]).reshape(rows, -1)
        p = preflight.pca(x, 2)
        emit("PREFLIGHT", "pca_tall" if rows == 4 else "pca_wide",
             [*p.scores.ravel(), *p.loadings.ravel(), *p.eigenvalues, *p.full_moments,
              p.resolution, *p.unresolved.astype(np.float64)])
    s = preflight.summary(np.array([-4.0, np.nan, 6, 9, 0]),
                          valid_mask=np.array([True, False, True, False, True]))
    emit("PREFLIGHT", "summary", [float(v) for v in s])
    x = np.array([[1.0, 2, 4, 6, 9], [2, 3, 5, 7, 11], [11, 12, 14, 17, 18], [12, 13, 16, 20, 21]])
    groups = np.array([0, 0, 1, 1])
    valid = np.ones((4, 5), dtype=bool)
    valid[3, 2] = False
    rep = preflight.repeatability(x, groups, valid_mask=valid)
    emit("PREFLIGHT", "repeatability",
         [*rep.pooled_sd, *rep.icc, *rep.complete_groups.astype(np.float64),
          *rep.status.astype(np.float64)])
    noise = preflight.noise_proxy(x, 3, 1, valid_mask=valid)
    emit("PREFLIGHT", "noise_proxy",
         [*noise.band_noise, *noise.band_counts.astype(np.float64), noise.pooled, noise.gain])
    snv = preflight.snv(x, groups=groups, n_groups=2)
    emit("PREFLIGHT", "grouped_snv", [*snv.values.ravel(), *snv.error_bounds])
    near = preflight.nearest_neighbors(x, x, 3, query_groups=groups, reference_groups=groups)
    emit("PREFLIGHT", "nearest_neighbors",
         [*near.indices.ravel().astype(np.float64), *near.distances.ravel()])
    for kind, target in (("continuous", [1.0, 4, 9, 15]), ("categorical", [0.0, 1, 1, 0])):
        contrast = preflight.local_contrast(np.array(target), near.indices, groups=groups,
                                            categorical=kind == "categorical")
        emit("PREFLIGHT", f"contrast_{kind}", [float(v) for v in contrast])
    for name, reference in (("pairs_within", None), ("pairs_across", x)):
        pairs = preflight.pairs_within_tolerance(
            x, 18, reference=reference, query_groups=groups,
            reference_groups=None if reference is None else groups, max_pairs=2,
        )
        values = [*pairs.indices.ravel().astype(np.float64), *pairs.distances,
                  *pairs.query_flags.astype(np.float64)]
        if pairs.reference_flags is not None:
            values += list(pairs.reference_flags.astype(np.float64))
        emit("PREFLIGHT", name, [*values, float(pairs.total_pairs), float(pairs.candidate_pairs)])
    factors = np.array([-4, -4, 2, 2, 7, 7, 7, -4])
    for kind, target in (("continuous", [1.0, 4, 9, 15, 20, 25, 30, 2]),
                         ("categorical", [1.0, 0, 1, 1, 0, 0, 0, 1])):
        result = preflight.factor_association(
            np.array(target), factors, categorical=kind == "categorical",
            permutations=31, seed=9007199254740993,
        )
        emit("PREFLIGHT", f"factor_{kind}", [float(v) for v in result])


def loaded_libraries() -> str:
    paths = []
    with open("/proc/self/maps", encoding="utf-8") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and "libn4m" in fields[5]:
                path = fields[5].strip()
                if path not in paths:
                    paths.append(path)
    return ",".join(paths)


def main(argv: list[str]) -> int:
    runners = {"ranking": run_ranking, "hdbscan": run_hdbscan, "fanova": run_fanova,
               "mixed": run_mixed, "modelshap": run_modelshap, "treeshap": run_treeshap,
               "preflight": run_preflight}
    if not argv or argv[0] not in runners:
        raise SystemExit(f"usage: replay_witness.py {{{','.join(runners)}}} [FIXTURE]")
    method, rest = argv[0], argv[1:]
    print("N4M_DEDICATED_RUNTIME python")
    if method in ("ranking", "hdbscan"):
        if len(rest) != 1:
            raise SystemExit(f"{method} requires the fixture path")
        runners[method](rest[0])
    else:
        if rest:
            raise SystemExit(f"{method} takes no fixture")
        runners[method]()
    print(f"N4M_REPLAY_LIBRARY {loaded_libraries()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
