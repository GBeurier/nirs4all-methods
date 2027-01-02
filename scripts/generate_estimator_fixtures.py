#!/usr/bin/env python3
"""Write the cross-language N4ME fixture of the generic estimator roles.

Every X-based estimator of the native manifest is fitted once on a fixed synthetic
dataset; the fixture stores its N4ME bytes, the held-out rows and the native
outputs of its roles (predictions, transformed rows, selected columns, class
labels, decision scores and probabilities). The R, JS/WASM and Rust suites
import the same bytes, check exact re-export and compare their fits with Python.
Use --check to verify the committed JSON and R files without writing either.

    N4M_LIB_PATH=... PYTHONPATH=bindings/python/src python scripts/generate_estimator_fixtures.py \
        --out /tmp/qualification-roles.json --r-out /tmp/qualification-roles.R
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import n4m
import numpy as np
from n4m import roles
from n4m.roles._base import _REGISTRY

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "parity" / "fixtures" / "estimator_roles_n4me.json"
# Same content as R source, so the R package tests need no JSON dependency.
R_OUTPUT = (
    REPO / "bindings" / "r" / "n4m" / "tests" / "testthat" / "fixture-estimator-roles.R"
)
N_FEATURES = 12

# Values for parameters the test data needs (required ones, or defaults too
# large for 12 columns).
EXPLICIT_PARAMS = {
    "mode_j": 3,
    "mode_k": 4,
    "top_k": 4,
    # biPLS: four intervals of three columns.
    "n_intervals": 4,
    "thresholds": [0.05, 0.1, 0.3],
    "alpha_thresholds": [0.95, 0.99],
    "start": 2,
    "end": 10,
    "num_samples": 8,
    "edges": [0.25, 0.5, 0.75],
    "kernel_size": 5,
    "alphas": [0.0, 1.0],
    "sigmas": [1.0, 2.0],
    "n_neighbors": 10,
    "n_components_per_block": [1, 1, 1],
    "n_unique_per_block": [1, 1, 1],
    # AOM chains and operator banks: identity, then a first-order detrend.
    "chain_offsets": [0, 1, 2],
    "op_kinds": [0, 7],
    "param_offsets": [0, 0, 1],
    "chain_params": [1.0],
    "op_params": [1.0],
    # Linear stack compression of the 12 X columns (base outputs), one target.
    "base_intercepts": [0.1 * j - 0.5 for j in range(N_FEATURES)],
    "meta_weights": [0.05 * j + 0.1 for j in range(N_FEATURES)],
    "meta_intercept": [0.5],
}
# Fit input name -> n4m_fit_input_t index (n4m/estimator.h).
DATA_INPUTS = {"feature_groups": 4, "blocks": 5, "axis": 6, "X_target": 7}
AXIS = (1000.0 + 2.0 * np.arange(N_FEATURES)).tolist()
CAP_SERIALIZABLE = 1 << 7
# Unequal group sizes keep dispersion defined while leaving enough groups for stratified folds.
N_GROUPS = 13
# Procedure inputs -> fixture data; procedures reading another X.
INPUT_DATA = {
    "y": "y_train",
    "groups": "groups",
    "fold_ids": "fold_ids",
    "axis": "axis",
    "X_target": "x_target",
}
PROCEDURE_X = {
    "diagnostics.bh_adjust": "x_probabilities",
    "diagnostics.classification_metrics": "x_class_predictions",
    "diagnostics.correlation_test": "x_predictions",
    "diagnostics.holm_adjust": "x_probabilities",
    "diagnostics.paired_bootstrap": "x_paired_scores",
    "diagnostics.model_comparison": "x_paired_scores",
    "diagnostics.regression_metrics": "x_predictions",
    "diagnostics.regression_scores": "x_predictions",
    "model_selection.normalize_loss": "x_losses",
    "model_selection.relative_gain": "x_paired_losses",
    # One Dirichlet parameter per component.
    "utilities.concentration_sampler": "x_probabilities",
}
PROCEDURE_Y = {
    "diagnostics.classification_metrics": "y_class_observed",
    "model_selection.normalize_loss": "y_loss_baselines",
}


def dataset():
    rng = np.random.default_rng(20260927)
    scores = rng.normal(size=(48, 2)) * np.array([3.0, 2.0])
    loadings = rng.normal(size=(2, N_FEATURES))
    X = scores @ loadings + 0.1 * rng.normal(size=(48, N_FEATURES))
    y = scores[:, 0] - 0.5 * scores[:, 1] + 0.05 * rng.normal(size=48)
    # Paired transfer methods need one target row per training row. The noise
    # keeps it full rank: subspace metrics on a rank-2 target would compare
    # null-space directions that rounding alone decides.
    X_target = (
        rng.normal(size=(36, 2)) @ loadings
        + 0.3
        + 0.05 * rng.normal(size=(36, N_FEATURES))
    )
    # Strictly positive, reflectance-like values keep every conversion defined.
    shift = 1.0 - min(X.min(), X_target.min())
    X, X_target = (X + shift) / (2 * shift), (X_target + shift) / (2 * shift)
    return X[:36], y[:36], X[36:], X_target, y[36:]


def class_labels(y) -> np.ndarray:
    """Three classes cut from the response; non-contiguous ids exercise the remap."""
    return 10 * (1 + np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])))


def survival(y) -> np.ndarray:
    """PLS-Cox response: time falling with y, then the event flag (every fourth row censored)."""
    return np.column_stack(
        [np.exp(-0.3 * y), (np.arange(y.size) % 4 != 0).astype(float)]
    )


# Estimators fitted on another response than y (the case's "y" names it).
TARGETS = {
    "models.heads.pls_cox": "survival_train",
    "models.multiblock.o2pls": "o2pls_train",
    "models.pls.pls_canonical": "o2pls_train",
    "models.pls.pls_svd": "o2pls_train",
}


def explicit_params(cls) -> dict:
    params = {k: v for k, v in EXPLICIT_PARAMS.items() if k in cls._param_types}
    if cls in (roles.CARS, roles.SPA, roles.VIPSPA, roles.VISSA):
        # The default selection procedures determine their own subset size.
        params.pop("top_k")
    if cls is roles.RandomFrog:
        params["initial_size"] = 6
    if cls is roles.RecursivePLS:
        params["window_size"] = 20  # IRF also has a window_size
    if cls is roles.IRF:
        # irf.m's windows of 10 and 20 initial windows exceed the 12 columns.
        params.update(window_size=3, initial_intervals=4, n_iterations=20)
    if cls is roles.EMCUVE:
        params["noise_features"] = 12  # 50 noise columns swamp 12 real ones
    if cls is roles.TargetSampler:
        params.pop("thresholds")  # for classes only
    if cls is roles.CorrelationOptimizedWarping:
        # cow.m refuses a segment longer than the 12 columns (default 32).
        params.update(interval_size=5, max_shift=2)
    if cls._method_id.startswith("aom_pop."):
        params.pop("alphas", None)  # the AOM Ridge grids keep their defaults
    return params


def fit_inputs(cls, X_target):
    """The data inputs the manifest declares required for ``cls``."""
    values = {
        "feature_groups": np.arange(N_FEATURES) // 4,
        "blocks": [4, 4, 4],
        "axis": AXIS,
        "X_target": X_target,
    }
    info = roles.method_info(cls._method_id)
    return {n: values[n] for n, i in DATA_INPUTS.items() if info.inputs[i] == 2}


def procedure_case(cls, data: dict) -> dict:
    """Default-parameter run of a procedure on the fixture data."""
    method_id = cls._method_id
    need = cls(**qualification_params(cls)).fit_input_requirements()
    names = [name for name in INPUT_DATA if need[name] == "required"]
    x_name = PROCEDURE_X.get(method_id, "x_train")
    X = np.asarray(data[x_name])
    input_data = dict(INPUT_DATA)
    if method_id in PROCEDURE_Y:
        input_data["y"] = PROCEDURE_Y[method_id]
    kw = {name: np.asarray(data[input_data[name]]) for name in names}
    params = qualification_params(cls)
    proc = cls(**params)
    case = {"method_id": method_id, "x": x_name, "inputs": names, "params": params}
    if method_id in PROCEDURE_Y:
        case["y"] = PROCEDURE_Y[method_id]
    if need["labels"] == "required":
        labels = data["labels_train"] // 10 - 1
        if cls is roles.FactorAssociationExact:
            # One rare factor level keeps exact enumeration to one allocation per row.
            labels = (np.arange(X.shape[0]) == 0).astype(np.int64)
        names.append("labels")
        kw["labels"] = labels
        case["labels"] = labels.tolist()
    if issubclass(cls, roles.NativeSplitter):
        folds = proc.split(X, kw.get("y"), kw.get("groups"))
        case["folds"] = [[tr.tolist(), te.tolist()] for tr, te in folds]
    elif issubclass(cls, roles.NativeAugmenter):
        out = proc.augment(X, kw.get("y"), axis=kw.get("axis"))
        if isinstance(out, tuple):  # target-mixing: y mixed with the draw of X
            out, case["Y"] = out[0], out[1].tolist()
        case["X"] = out.tolist()
    else:
        y = kw.pop("y", None)
        out = proc.run(X, y, **kw)
        # Some procedure outputs have defined missing positions. JSON
        # stores the mask separately so every host can compare it exactly.
        masks = {}
        if cls is roles.PreflightNoiseProxy:
            masks["band_noise"] = np.asarray(out["band_counts"]).reshape(-1, 1) == 0
        elif cls is roles.PreflightRepeatability:
            masks["icc"] = (
                np.asarray(out["status"]).reshape(-1, 1) == 2
            )  # unbalanced groups
        elif cls is roles.TransferChoice:
            # CKA needs paired observations. TransferChoice compares unpaired domains.
            cka = out["measure_names"].index("cka_similarity")
            for name in ("measures", "raw_measures"):
                masks[name] = np.zeros_like(out[name], dtype=bool)
                masks[name][:, cka] = True
        for name, mask in masks.items():
            np.testing.assert_array_equal(np.isnan(out[name]), mask)
            case.setdefault("nan_masks", {})[name] = mask.astype(int).tolist()
            out[name] = np.where(mask, 0.0, out[name])
        case["outputs"] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()
        }
    return case


def qualification_params(cls) -> dict:
    params = explicit_params(cls)
    required = {
        roles.PreflightFactorAssociation: {"n_permutations": 17},
        roles.PreflightNoiseProxy: {"window_length": 5, "polyorder": 2},
        roles.AomStagedChainCampaign: {"stage_offsets": [0, 1, 2]},
        roles.ReflectanceFromReferences: {"white_reference": [1.0] * N_FEATURES},
        roles.SpliceCorrection: {"splices": [AXIS[4], AXIS[8]]},
        # One Voigt band for each column of X.
        roles.ComponentMixture: {
            "wavelengths": np.linspace(1000.0, 1022.0, 15).tolist(),
            "band_centers": AXIS,
            "band_sigmas": [2.0 + 0.5 * j for j in range(N_FEATURES)],
            "band_gammas": [0.4 * j for j in range(N_FEATURES)],
            "band_amplitudes": [1.0 - 0.05 * j for j in range(N_FEATURES)],
            "band_components": list(range(N_FEATURES)),
        },
        roles.ConcentrationSampler: {"n_samples": 5},
        roles.TargetSampler: {
            "coefficients": [0.1 * j - 0.4 for j in range(N_FEATURES)],
            "law": "lognormal",
            "noise_std": 0.1,
        },
        roles.FiniteColumnQuantiles: {"probabilities": [0.1, 0.5, 0.9]},
        roles.AomChainScores: {"cv": 3, "ridge_lambdas": [0.125, 1.0]},
        roles.ClusterJaccardMatrix: {"n_clusters_a": 3, "n_clusters_b": N_GROUPS},
        roles.RaggedSummary: {"offsets": [0, 7, 18, 36]},
        # Both domains have two latent scores. Comparing ten directions after
        # smoothing includes null-space directions that depend on rounding.
        roles.TransferChoice: {"n_components": 2},
        roles.TransferMetrics: {"paired": True},
        roles.Ranking: {"method": "trueskill_1v1"},
    }
    return {**params, **required.get(cls, {})}


def build_fixture() -> dict:
    X, y, X_test, X_target, y_test = dataset()
    labels = class_labels(y)
    targets = {
        "survival_train": survival(y),
        # O2PLS fits joint structure in two multivariate blocks. Four
        # responses give room for predictive and Y-orthogonal components.
        "o2pls_train": np.column_stack((y, 0.5 * y[:, None] + 0.1 * X[:, :3])),
    }
    losses = np.linspace(0.0, 3.0, y.size)
    baselines = np.linspace(1.0, 2.0, y.size)
    variances = np.linspace(0.01, 0.1, y.size)
    high_code = (1 << 53) - 1
    data = {
        "x_train": X,
        "y_train": y,
        "labels_train": labels,
        "groups": np.arange(X.shape[0]) % N_GROUPS,
        "fold_ids": np.arange(X.shape[0]) % 3,
        "axis": AXIS,
        "x_target": X_target,
        # Regression metrics read a prediction column against y.
        "x_predictions": (y + 0.1 * np.sin(np.arange(y.size))).reshape(-1, 1),
        # Imbalanced binary labels keep specificity and agreement defined.
        "x_class_predictions": np.array([[7], [high_code], [7], [7], [high_code], [7]]),
        "y_class_observed": np.array([7, 7, 7, 7, high_code, high_code]),
        "x_probabilities": np.linspace(0.01, 0.99, y.size).reshape(-1, 1),
        "x_losses": losses.reshape(-1, 1),
        # Default mean_score compares the two models on the same observations.
        "x_paired_scores": np.column_stack((baselines, losses + 0.125)),
        "x_paired_losses": np.column_stack((baselines, losses + 0.125, variances)),
        "y_loss_baselines": baselines,
    }
    labelled = {m["method_id"] for m in roles.manifest()["methods"] if m.get("named_inputs")}
    procedures = [
        procedure_case(cls, data)
        for mid, cls in sorted(_REGISTRY.items())
        if mid not in labelled and not issubclass(cls, roles.NativeEstimator)
    ]
    cases = []
    for method_id in sorted(_REGISTRY.keys() - labelled):
        cls = _REGISTRY[method_id]
        if not issubclass(cls, roles.NativeEstimator):
            continue  # procedures have no fitted state
        params = qualification_params(cls)
        target = labels if issubclass(cls, roles.NativeClassifier) else y
        if method_id in TARGETS:
            target = targets[TARGETS[method_id]]
        no_target = not roles.method_info(method_id).inputs[0] and not issubclass(
            cls, roles.NativeClassifier
        )
        est = cls(**params).fit(X, None if no_target else target, **fit_inputs(cls, X_target))
        serializable = roles.method_info(method_id).capabilities & CAP_SERIALIZABLE
        case = {
            "method_id": method_id,
            "fit_inputs": sorted(fit_inputs(cls, X_target)),
            "params": params,
            **({"y": TARGETS[method_id]} if method_id in TARGETS else {}),
            **({"no_target": True} if no_target else {}),
            # Filters are train-only; the X-outlier state is not serializable.
            "n4me_base64": (
                base64.b64encode(est.to_n4me(allow_training_rows=True)).decode()
                if serializable
                else None
            ),
        }
        if isinstance(est, roles.NativeRegressor):
            case["predict"] = est.predict(X_test).tolist()
        if isinstance(est, (roles.NativeTransformer, roles.NativeSelector)):
            case["transform"] = est.transform(X_test).tolist()
        if isinstance(est, roles.NativeSelector):
            case["selected_indices"] = est.selected_indices_.tolist()
        if isinstance(est, roles.NativeSampleFilter):
            case["mask"] = est.get_mask(X_test, y_test).astype(int).tolist()
            keep = est.get_mask(X, y)
            # MATLAB/Octave exposes filters only as training pipeline steps.
            # The direct mask gives a manually filtered reference ridge fit.
            case["filtered_predict"] = (
                roles.Ridge().fit(X[keep], y[keep]).predict(X_test).tolist()
            )
        if isinstance(est, roles.NativeClassifier):
            case["classes"] = est.classes_.tolist()
            case["predict_labels"] = est.predict(X_test).tolist()
            case["decision_function"] = est.decision_function(X_test).tolist()
            if hasattr(est, "predict_proba"):
                case["predict_proba"] = est.predict_proba(X_test).tolist()
        cases.append(case)
    return {
        # X-based N4ME states keep the 2.32 wire ABI in 2.33.
        "abi": "2.32.0" if n4m.abi_version()[:2] == (2, 33) else ".".join(map(str, n4m.abi_version())),
        "x_train": X.tolist(),
        "y_train": y.tolist(),
        "labels_train": labels.tolist(),
        **{name: target.tolist() for name, target in targets.items()},
        "x_target": X_target.tolist(),
        "feature_groups": (np.arange(N_FEATURES) // 4).tolist(),
        "blocks": [4, 4, 4],
        "axis": AXIS,
        "x_test": X_test.tolist(),
        "y_test": y_test.tolist(),
        "groups": data["groups"].tolist(),
        "fold_ids": data["fold_ids"].tolist(),
        "x_predictions": data["x_predictions"].tolist(),
        "x_class_predictions": data["x_class_predictions"].tolist(),
        "y_class_observed": data["y_class_observed"].tolist(),
        "x_probabilities": data["x_probabilities"].tolist(),
        "x_losses": data["x_losses"].tolist(),
        "x_paired_scores": data["x_paired_scores"].tolist(),
        "x_paired_losses": data["x_paired_losses"].tolist(),
        "y_loss_baselines": data["y_loss_baselines"].tolist(),
        "cases": cases,
        "procedures": procedures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify the committed JSON and R fixtures"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--r-out", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.out or args.r_out:
            parser.error("--check reads the committed fixtures")
    else:
        if not args.out or not args.r_out:
            parser.error("provide both --out and --r-out, or use --check")
        outputs = {args.out.resolve(), args.r_out.resolve()}
        if len(outputs) != 2 or outputs & {OUTPUT.resolve(), R_OUTPUT.resolve()}:
            parser.error(
                "Use two distinct output paths outside the checked-in replay fixtures"
            )

    doc = build_fixture()
    encoded = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    r_source = render_r(doc)
    if args.check:
        for path, expected in ((OUTPUT, encoded), (R_OUTPUT, r_source)):
            if path.read_text(encoding="utf-8") != expected:
                raise SystemExit(
                    f"Generated fixture differs from {path.relative_to(REPO)}"
                )
        print(f"verified {OUTPUT} and {R_OUTPUT}")
    else:
        args.out.write_text(encoded, encoding="utf-8")
        args.r_out.write_text(r_source, encoding="utf-8")
        print(f"wrote {args.out} and {args.r_out}")
    print(f"{len(doc['cases'])} estimators, {len(doc['procedures'])} procedures")


def r_value(value) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, list):
        return r_vector(value)
    if isinstance(value, str):
        return json.dumps(value)
    return f"{value}L" if isinstance(value, int) else repr(float(value))


def r_vector(values) -> str:
    return "c(" + ", ".join(repr(float(v)) for v in values) + ")"


def r_matrix(rows) -> str:
    arr = np.asarray(rows, dtype=float)
    return f"matrix({r_vector(arr.ravel())}, nrow = {arr.shape[0]}, byrow = TRUE)"


def r_heldout(rows) -> str:
    """Preserve binary64 probes even when R parses decimals without extended precision."""
    data = ", ".join(float(value).hex() for row in rows for value in row)
    return f"matrix(c({data}), nrow = {len(rows)}, byrow = TRUE)"


def render_r(doc: dict) -> str:
    out = [
        "# Generated by scripts/generate_estimator_fixtures.py from the Python binding. Do not edit.",
        f"# N4ME states written by n4m ABI {doc['abi']}.",
        "estimator_roles_fixture <- list(",
        f"  x_train = {r_matrix(doc['x_train'])},",
        f"  y_train = {r_vector(doc['y_train'])},",
        f"  labels_train = {r_vector(doc['labels_train'])},",
        f"  survival_train = {r_matrix(doc['survival_train'])},",
        f"  o2pls_train = {r_matrix(doc['o2pls_train'])},",
        f"  x_target = {r_matrix(doc['x_target'])},",
        f"  feature_groups = {r_vector(doc['feature_groups'])},",
        f"  blocks = {r_vector(doc['blocks'])},",
        f"  axis = {r_vector(doc['axis'])},",
        f"  x_test = {r_heldout(doc['x_test'])},",
        f"  groups = {r_vector(doc['groups'])},",
        f"  fold_ids = {r_int_vector(doc['fold_ids'])},",
        f"  x_predictions = {r_matrix(doc['x_predictions'])},",
        f"  x_class_predictions = {r_matrix(doc['x_class_predictions'])},",
        f"  y_class_observed = {r_vector(doc['y_class_observed'])},",
        f"  x_probabilities = {r_matrix(doc['x_probabilities'])},",
        f"  x_losses = {r_matrix(doc['x_losses'])},",
        f"  x_paired_scores = {r_matrix(doc['x_paired_scores'])},",
        f"  x_paired_losses = {r_matrix(doc['x_paired_losses'])},",
        f"  y_loss_baselines = {r_vector(doc['y_loss_baselines'])},",
        f"  y_test = {r_vector(doc['y_test'])},",
        "  cases = list(",
    ]
    cases = []
    for case in doc["cases"]:
        hexa = (
            "NULL"
            if case["n4me_base64"] is None
            else f'"{base64.b64decode(case["n4me_base64"]).hex()}"'
        )
        inputs = ", ".join(f'"{n}"' for n in case["fit_inputs"])
        params = ", ".join(f"{k} = {r_value(v)}" for k, v in case["params"].items())
        fields = [
            f'    method_id = "{case["method_id"]}"',
            f"    n4me = {hexa}",
            f"    fit_inputs = c({inputs})",
            f"    params = list({params})",
        ]
        if case.get("no_target"):
            fields.append("    no_target = TRUE")
        if "writer_abi" in case:
            major, minor, patch = case["writer_abi"].split(".")
            fields.append(f"    writer_abi = c({major}L, {minor}L, {patch}L)")
        if "y" in case:
            fields.append(f'    y = "{case["y"]}"')
        if "predict" in case:
            values = case["predict"]
            fields.append(f"    predict = {r_output(values)}")
        if "selected_indices" in case:
            fields.append(
                f"    selected_indices = {r_vector(case['selected_indices'])}"
            )
        if "transform" in case:
            fields.append(f"    transform = {r_matrix(case['transform'])}")
        for name in ("classes", "predict_labels", "mask"):
            if name in case:
                fields.append(f"    {name} = {r_vector(case[name])}")
        for name in ("decision_function", "predict_proba"):
            if name in case:
                fields.append(f"    {name} = {r_matrix(case[name])}")
        cases.append("   list(\n" + ",\n".join(fields) + ")")
    procedures = []
    for case in doc["procedures"]:
        inputs = ", ".join(f'"{n}"' for n in case["inputs"])
        params = ", ".join(f"{k} = {r_value(v)}" for k, v in case["params"].items())
        fields = [
            f'    method_id = "{case["method_id"]}"',
            f'    x = "{case["x"]}"',
            f"    inputs = c({inputs})",
            f"    params = list({params})",
        ]
        if "writer_abi" in case:
            major, minor, patch = case["writer_abi"].split(".")
            fields.append(f"    writer_abi = c({major}L, {minor}L, {patch}L)")
        if "y" in case:
            fields.append(f'    y = "{case["y"]}"')
        if "labels" in case:
            fields.append(f"    labels = {r_int_vector(case['labels'])}")
        if "folds" in case:
            folds = ", ".join(
                f"list({r_int_vector(tr)}, {r_int_vector(te)})"
                for tr, te in case["folds"]
            )
            fields.append(f"    folds = list({folds})")
        if "X" in case:
            fields.append(f"    X = {r_matrix(case['X'])}")
        if "Y" in case:
            fields.append(f"    Y = {r_vector(case['Y'])}")
        if "nan_masks" in case:
            masks = ", ".join(
                f"`{k}` = {r_matrix(v)}" for k, v in case["nan_masks"].items()
            )
            fields.append(f"    nan_masks = list({masks})")
        if "outputs" in case:
            outputs = ", ".join(
                f"`{k}` = {r_output(v)}" for k, v in case["outputs"].items()
            )
            fields.append(f"    outputs = list({outputs})")
        procedures.append("   list(\n" + ",\n".join(fields) + ")")
    out += [
        ",\n".join(cases),
        "  ),",
        "  procedures = list(",
        ",\n".join(procedures),
        "  )",
        ")",
        "",
    ]
    return "\n".join(out)


def r_int_vector(values) -> str:
    return (
        "c(" + ", ".join(f"{int(v)}" for v in values) + ")" if values else "numeric(0)"
    )


def r_output(value) -> str:
    """A native output: matrix (nested list), vector or scalar."""
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return r_matrix(value)
        if value and isinstance(value[0], str):
            return "c(" + ", ".join(json.dumps(item) for item in value) + ")"
        return r_vector(value) if value else "numeric(0)"
    return repr(float(value))


if __name__ == "__main__":
    main()
