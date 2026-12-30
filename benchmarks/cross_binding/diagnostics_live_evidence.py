# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify standalone diagnostics and optional analysis against live references."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import reference_model, stock_fanova
from benchmarks.cross_binding.qualification_validation import (
    budget,
    warning_justification,
)
from benchmarks.cross_binding.qualify_binding_roles import (
    artifact,
    capture,
    linked_library,
    verify_artifact,
)
from benchmarks.cross_binding.qualify_predict import (
    REFERENCE_VERSIONS,
    REPO,
    digest,
    store_array,
)
from benchmarks.cross_binding.replay_evidence import read_output

ARTIFACT = "diagnostics-live-evidence-v1.json"
DRIVER = "benchmarks/cross_binding/qualification_drivers/diagnostics_live_native.cpp"
PRE_FLIGHT = "diagnostics.preflight_qualification"
TREE_SHAP = "diagnostics.explain.tree_shap"
FANOVA = "model_selection.fanova"
MIXED = "model_selection.mixed_effects"
# C++ operations are also the wire schemas: matrix names get a shape prefix,
# the other inputs have lengths implied by the matrices and parameters.
WIRE = {
    "pca": ("X", "components"),
    "pca_resolved": ("X", "components"),
    "repeatability": ("X", "groups", "valid"),
    "summary": ("X", "valid"),
    "neighbors_and_contrast": ("X", "groups", "targets", "neighbors", "categorical"),
    "noise_proxy": ("X", "valid", "width", "degree"),
    "grouped_snv": ("X", "groups", "n_groups"),
    "tolerance_pairs": ("X", "reference", "q_groups", "r_groups", "tolerance"),
    "factor_association": ("X", "groups", "categorical", "permutations", "seed"),
    "tree_shap": (
        "X",
        "n_trees",
        "offsets",
        "feature",
        "threshold",
        "left",
        "right",
        "cover",
        "value",
        "scale",
        "base",
    ),
    "fanova": ("X", "Y", "domain", "validation_X", "validation_Y", "types", "seed"),
    "mixed": ("X", "Y", "group_matrix", "reml"),
    "diagnostics.explain.model_agnostic": ("X", "background", "method", "model", "n_permutations", "seed"),
}
MATRICES = {
    "X",
    "Y",
    "domain",
    "reference",
    "validation_X",
    "validation_Y",
    "group_matrix",
    "background",
    "train_x",
    "train_y",
}
PREFLIGHT = {
    "pca": ("NumPy centered SVD", ("pca_compute",), ("17x7-pca", "9x18-pca")),
    "pca_resolved": (
        "NumPy centered SVD",
        ("pca_compute_resolved",),
        ("17x7-pca_resolved", "9x18-pca_resolved"),
    ),
    "repeatability": (
        "NumPy one-way ANOVA and pooled within-unit variance",
        ("repeatability_compute",),
        ("complete", "masked"),
    ),
    "summary": (
        "NumPy masked summary and linear quantiles",
        ("summary_compute",),
        ("masked-finite-moments",),
    ),
    "neighbors_and_contrast": (
        "SciPy cdist and NumPy local contrast",
        ("nearest_neighbors", "local_contrast"),
        ("categorical", "continuous"),
    ),
    "noise_proxy": (
        "SciPy Savitzky–Golay residual kernel and masked NumPy RMS",
        ("noise_proxy_compute",),
        ("width-5-degree-2", "width-7-degree-3"),
    ),
    "grouped_snv": (
        "NumPy row SNV and group means",
        ("snv_compute",),
        ("three-groups-constant-row",),
    ),
    "tolerance_pairs": (
        "SciPy cdist and NumPy tolerance predicate",
        ("pairs_within_tolerance",),
        ("group-excluding-cross-pairs",),
    ),
    "factor_association": (
        "SciPy ANOVA or contingency test and NumPy PCG64 permutations",
        ("factor_association",),
        ("continuous", "categorical"),
    ),
}
ANALYSIS = {
    "tree_shap": (
        TREE_SHAP,
        "explain",
        "path_dependent_tree_explainer_v1",
        "SHAP TreeExplainer and scikit-learn tree models",
        ("n4m_explain_tree_path_dependent_v1",),
        ("tree", "forest", "gbr"),
    ),
    "fanova": (
        FANOVA,
        "fit_integrate",
        "stock_fanova_forest_v1",
        stock_fanova.LABEL,
        ("n4m_fanova_options_init_v1", "n4m_fanova_fit_v1"),
        ("False-31", "False-227", "True-31", "True-227"),
    ),
    "mixed": (
        MIXED,
        "fit",
        "live_lme4_crossed_nested_ml_reml_v1",
        "R lme4 lmer (bobyqa), vcov and summary",
        ("n4m_mixed_effects_options_init_v1", "n4m_mixed_effects_fit_v1"),
        ("crossed-ml", "crossed-reml", "nested-ml", "nested-reml"),
    ),
}
PINS = {**REFERENCE_VERSIONS, "shap": "0.48.0", "R": "4.3.3", "lme4": "2.0.1"}
INTEGER_FIELDS = {
    "unresolved",
    "counts",
    "band_status",
    "indices",
    "query_flags",
    "reference_flags",
    "informative_trees",
}
SOURCE_FILES = (
    "bench/cpp/CMakeLists.txt",
    DRIVER,
    "benchmarks/campaign/optimizer_precision.py",
    "benchmarks/cross_binding/diagnostics_live_evidence.py",
    "benchmarks/cross_binding/live_preflight_cases.py",
    "benchmarks/cross_binding/stock_fanova.py",
    "parity/environments/fanova-references.lock",
    "parity/environments/shap-references.lock",
    "parity/generate_mixed_effects_reference.py",
)


def declaration(entry: str) -> tuple:
    if entry in ANALYSIS:
        return ANALYSIS[entry]
    reference, symbols, labels = PREFLIGHT[entry]
    operation = "pca" if entry == "pca_resolved" else entry
    return (
        PRE_FLIGHT,
        operation,
        f"{operation}_external_v1",
        reference,
        tuple(f"n4m_preflight_{name}" for name in symbols),
        labels,
    )


def versions(entry: str) -> dict[str, str]:
    if entry == "fanova":
        return {"numpy": PINS["numpy"], **stock_fanova.PINS}
    if entry == "mixed":
        return {"R": PINS["R"], "lme4": PINS["lme4"]}
    keys = (
        ("numpy", "shap", "scikit-learn")
        if entry == "tree_shap"
        else ("numpy", "scipy")
        if "SciPy" in declaration(entry)[3]
        else ("numpy",)
    )
    return {key: PINS[key] for key in keys}


def environment_pins(entries: set[str] | None) -> dict[str, str]:
    if entries == {"mixed"}:
        return versions("mixed")
    return PINS


def installed_python_versions(pins: dict[str, str]) -> dict[str, str]:
    # R package versions are verified from the lmer process on each mixed cell.
    return {
        name: importlib.metadata.version(name) for name in pins if name not in {"R", "lme4"}
    }


def tree_cases():
    import shap
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 6)).astype(np.float32).astype(np.float64)
    y = x[:, 0] * x[:, 1] + np.sin(x[:, 2]) + 0.1 * rng.normal(size=200)
    explained = x[:10]
    for kind, estimator in (
        ("tree", DecisionTreeRegressor(max_depth=5, random_state=0)),
        ("forest", RandomForestRegressor(n_estimators=12, max_depth=5, random_state=0)),
        (
            "gbr",
            GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=0),
        ),
    ):
        model = estimator.fit(x, y)
        if kind == "tree":
            trees, scale, base = [model], 1.0, 0.0
        elif kind == "forest":
            trees, scale, base = model.estimators_, 1 / len(model.estimators_), 0.0
        else:
            trees, scale = model.estimators_[:, 0], model.learning_rate
            base = model.predict(x[:1])[0] - scale * sum(
                t.predict(x[:1])[0] for t in trees
            )
        nodes = [tree.tree_ for tree in trees]
        inputs = {
            "X": explained,
            "train_X": x,
            "train_Y": y,
            "offsets": np.cumsum([0, *(tree.node_count for tree in nodes)]),
            "value": np.concatenate([tree.value[:, 0, 0] for tree in nodes]),
            **{
                target: np.concatenate([getattr(tree, source) for tree in nodes])
                for target, source in (
                    ("feature", "feature"),
                    ("threshold", "threshold"),
                    ("left", "children_left"),
                    ("right", "children_right"),
                    ("cover", "weighted_n_node_samples"),
                )
            },
        }
        ref = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        yield (
            kind,
            "tree_shap",
            inputs,
            {"n_trees": len(trees), "scale": scale, "base": base},
            {
                "attributions": ref.shap_values(explained),
                "expected": np.full(len(explained), np.ravel(ref.expected_value)[0]),
                "predictions": model.predict(explained),
            },
        )


def fanova_control_cases():
    """The archived factorial designs with the NumPy finite factorial integration of their planted surface (a control)."""
    sizes = (2, 3, 2)
    grid = np.array(list(product(*(range(n) for n in sizes))), dtype=float)
    a, b, c = grid.T
    a, b, c = 2 * a - 1, b - 1, 2 * c - 1
    for higher, seed in product((False, True), (31, 227)):
        response = 2 * a + b - 0.75 * c + 1.25 * a * b - 0.5 * b * c
        if higher:
            response += 0.65 * a * b * c
        surface = response.reshape(sizes)
        total = surface.var()
        main = [
            surface.mean(axis=tuple(j for j in range(3) if j != i)).var()
            for i in range(3)
        ]
        pairs = [
            surface.mean(axis=3 - i - j).var() - main[i] - main[j]
            for i, j in combinations(range(3), 2)
        ]
        yield (
            f"{higher}-{seed}",
            "fanova",
            {
                "X": np.tile(grid, (128, 1)),
                "Y": np.tile(response, 128),
                "domain": np.array([[0, 1], [0, 2], [0, 1]], dtype=float),
                "validation_X": grid,
                "validation_Y": response,
                "types": np.array(sizes, dtype=np.uint32),
            },
            {"seed": seed},
            {
                "main_fractions": np.array(main) / total,
                "pair_fractions": np.array(pairs) / total,
                "informative_trees": 16,
                "total_variance": total,
                "remaining_fraction": 1 - (sum(main) + sum(pairs)) / total,
                "validation_rmse": 0.0,
            },
        )


def fanova_cases(*, with_reference: bool = True):
    """The same designs with the stock fANOVA's own result as the reference; the NumPy integration stays a control."""
    for label, entry, inputs, params, _theory in fanova_control_cases():
        yield label, entry, inputs, params, stock_fanova.reference(inputs, params) if with_reference else None


def mixed_cases(*, with_reference: bool = True):
    from parity.generate_mixed_effects_reference import (
        design,
        live_mixed_effects_reference,
    )

    for kind, reml in product(("crossed", "nested"), (False, True)):
        x, y, groups = design(kind)
        expected = None
        if with_reference:
            expected = live_mixed_effects_reference(x, y, groups, reml)
            if expected.pop("versions") != versions("mixed"):
                raise ValueError("The executed lme4 reference environment differs from the declared one")
        yield (
            f"{kind}-{'reml' if reml else 'ml'}",
            "mixed",
            {"X": x, "Y": y, "group_matrix": groups},
            {"reml": int(reml)},
            expected,
        )


def cases(entries: set[str] | None = None, *, with_mixed_reference: bool = True, with_fanova_reference: bool = True):
    from benchmarks.cross_binding import live_preflight_cases

    for generator in live_preflight_cases.CASES:
        yield from (case for case in generator() if not entries or case[1] in entries)
    if not entries or "tree_shap" in entries:
        yield from tree_cases()
    if not entries or "fanova" in entries:
        yield from fanova_cases(with_reference=with_fanova_reference)
    if not entries or "mixed" in entries:
        yield from mixed_cases(with_reference=with_mixed_reference)


def encode(entry: str, inputs: dict, params: dict) -> str:
    fields = []
    arguments = WIRE[entry]
    if entry == "diagnostics.explain.model_agnostic" and params["model"] == "ridge":
        arguments = (*arguments, "train_x", "train_y")
    for name in arguments:
        if name in params:
            fields.append(str(params[name]))
            continue
        value = inputs[name]
        if name in MATRICES:
            cols = value.shape[1] if value.ndim == 2 else 1
            fields.append(f"{len(value)} {cols}")
        fields.append(" ".join(map(str, value.ravel().tolist())))
    return "\n".join(fields) + "\n"


def read_native(stdout: str, revision: str) -> dict[str, np.ndarray]:
    header, *lines = stdout.splitlines()
    if header != f"REVISION {revision}":
        raise ValueError("The C++ process loaded a different revision")
    result = {}
    for line in lines:
        name, *values = line.split()
        if name in result:
            raise ValueError(f"Duplicate native field {name}")
        dtype = np.int64 if name in INTEGER_FIELDS else np.float64
        result[name] = np.asarray(values, dtype=dtype)
    return result


def tolerance(entry: str, field: str) -> tuple[float, float]:
    if field in INTEGER_FIELDS or field == "degrees_and_label_counts":
        return 0.0, 0.0
    if entry == "tree_shap":
        return 0.0, 1e-9 if field == "predictions" else 1e-7
    if entry == "mixed":
        atol, rtol = reference_model.equivalence_budget()
        return rtol, atol
    if entry == "fanova":
        return 0.0, 2e-12
    if field == "resolution":
        return 2e-12, 0.0
    if field == "rounding":
        return 0.0, 1e-12
    return 2e-12, 2e-12


def comparison_fields(entry: str, native: dict, expected: dict) -> tuple[dict, dict]:
    """Return observables in the same mathematical coordinates."""
    if set(native) != set(expected):
        raise ValueError(f"{entry}: native and reference fields differ")
    actual = {name: native[name].reshape(expected[name].shape) for name in expected}
    expected = dict(expected)
    if entry in {"pca", "pca_resolved"}:
        # A singular vector and its negation are the same direction. Compare
        # component-aligned scores, the projector, and raw score consistency.
        signs = np.sign(np.sum(actual["loadings"] * expected["loadings"], axis=1))
        expected["scores"] = expected["scores"] * signs
        for fields in (actual, expected):
            loadings = fields.pop("loadings")
            # The receipt replays the exact maximum error on a different CPU.
            # Form the three outer products separately so BLAS cannot fuse a
            # multiply-add or reorder the reduction on one of the runners.
            fields["loading_projector"] = sum(np.outer(row, row) for row in loadings)
    for fields in (actual, expected):
        if entry == "summary":
            fields["counts"] = fields["summary"][:1]
            fields["summary"] = fields["summary"][1:]
        if entry == "factor_association":
            statistics = fields["statistics"]
            fields["degrees_and_label_counts"] = statistics[2:6]
            fields["statistics"] = statistics[[0, 1, 6, 7]]
    return actual, expected


def compare(entry: str, native: dict, expected: dict, *, label=None, convergence_evidence=None) -> list[dict]:
    actual, expected = comparison_fields(entry, native, expected)
    edges = []
    for field in sorted(actual):
        left, right = actual[field], expected[field]
        rtol, atol = tolerance(entry, field)
        if field == "rounding" and np.any(left < 0):
            raise ValueError("Negative SNV rounding bounds")
        if np.isinf(left).any() or np.isinf(right).any():
            raise ValueError(f"Unexpected infinite result in {field}")
        both_finite = np.isfinite(left) & np.isfinite(right)
        error = float(np.max(np.abs(left[both_finite] - right[both_finite]), initial=0))
        passing = np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=True)
        evidence = {}
        status = "pass" if passing else "divergence"
        if entry == "mixed" and convergence_evidence is not None:
            try:
                validation = budget(left, right, tolerances=(atol, rtol))
            except ValueError as error:
                status = "divergence"
                validation = {"rule": "output-contract", "within_budget": False, "reason": str(error)}
            else:
                warning = warning_justification(
                    MIXED, f"mixed-{label}", field, validation, "r-lme4-lmer", convergence_evidence
                )
                if not passing and warning:
                    status = "warning"
                    validation["justified_warning"] = warning
            evidence = {"validation": validation}
        edges.append(
            {
                "left": "native_c_abi",
                "right": "reference",
                "metric": "elementwise_allclose",
                "field": field,
                "rtol": rtol,
                "atol": atol,
                "max_absolute_error": error,
                "status": status,
                **evidence,
            }
        )
    return edges


def bundle(out: Path, fields: dict[str, np.ndarray]) -> dict:
    names = sorted(fields)
    return {
        "output": store_array(
            out, np.concatenate([fields[name].ravel() for name in names])
        ),
        "fields": {name: list(fields[name].shape) for name in names},
    }


def unbundle(out: Path, operand: dict) -> dict:
    data = read_output(out, operand["output"])
    cursor = 0
    fields = {}
    for name, shape in sorted(operand["fields"].items()):
        length = int(np.prod(shape))
        fields[name] = data[cursor : cursor + length].reshape(shape)
        cursor += length
    if data.shape != (cursor,):
        raise ValueError("Invalid diagnostics output layout")
    return fields


def profile(entry: str) -> str:
    return "analysis-all" if entry in {"fanova", "mixed"} else "dev-release"


def source_hashes() -> dict:
    return {path: digest((REPO / path).read_bytes()) for path in SOURCE_FILES}


def scenario_id(entry: str, label: str) -> str:
    method, *_ = declaration(entry)
    return f"{method}/{entry}/{label}"


def operand_identity(entry: str, revision: str, library_sha: str) -> tuple[dict, dict]:
    _, _, _, reference, symbols, _ = declaration(entry)
    return (
        {
            "language": "C++",
            "kind": "standalone_c_abi",
            "status": "measured",
            "symbols": list(symbols),
            "library_revision": revision,
            "library_sha256": library_sha,
        },
        {
            "language": "R" if entry == "mixed" else "Python",
            "kind": "external",
            "status": "measured",
            "library": reference,
            "versions": versions(entry),
        },
    )


def native_run(
    binary: Path, entry: str, payload: str, env: dict
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(binary), entry],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
        check=True,
    )


def check_score_consistency(entry: str, native: dict, inputs: dict) -> None:
    if entry in {"pca", "pca_resolved"}:
        x = inputs["X"]
        np.testing.assert_allclose(
            native["scores"].reshape(len(x), 3),
            (x - x.mean(axis=0)) @ native["loadings"].reshape(3, x.shape[1]).T,
            rtol=2e-12,
            atol=2e-12,
        )


def fanova_execution(inputs: dict, params: dict, result: dict) -> dict:
    """What the stock fANOVA did for one fANOVA cell: its recorded calls, its controls and its identity."""
    fields, attestation = stock_fanova.attested(inputs, params)
    if fields.keys() != result.keys() or any(
        not np.array_equal(np.asarray(fields[key]), np.asarray(result[key])) for key in result
    ):
        raise ValueError("The stock fANOVA result is not reproducible in process")
    stock_fanova.check_attestation(attestation)
    controls = stock_fanova.controls(inputs, params, result)
    stock_fanova.check_controls(controls)
    return {"attestation": attestation, "controls": controls, "identity": stock_fanova.identity()}


def mixed_convergence(inputs, params, actual, expected):
    # These warnings use the interior variance score. Boundary fits require
    # a one-sided KKT check and are outside the qualified optimizer profiles.
    if any(not np.all(np.asarray(fit["variances"]) > 0) for fit in (actual, expected)):
        return None
    # Evaluate the score at the two *observed* fits. Near an optimum the
    # dense binary64 solve loses low bits differently across BLAS kernels.
    import mpmath as mp

    from benchmarks.campaign.optimizer_precision import mixed_equations

    with mp.workdps(50):
        evaluate = mixed_equations(inputs["X"], inputs["Y"], inputs["group_matrix"], params["reml"])
        evidence = {}
        for arm, fit in (("native", actual), ("reference", expected)):
            score, _, _ = evaluate(np.ravel(fit["variances"]).tolist(), mp.matrix(np.ravel(fit["beta"]).tolist()))
            evidence[arm] = {
                "variance_score": list(map(float, score)),
                "log_likelihood": float(np.asarray(fit["log_likelihood"]).item()),
            }
        return evidence


def cohort_status(edges):
    return next(
        (status for status in ("divergence", "warning") if any(edge["status"] == status for edge in edges)),
        "pass",
    )


def optimum_control(inputs, params, actual, expected, edges):
    """Certify the named interior lme4 warnings independently of the optimizer."""
    import mpmath as mp

    from benchmarks.campaign.optimizer_precision import mixed

    if cohort_status(edges) != "warning":
        return None
    warned = {edge["field"] for edge in edges if edge["status"] == "warning"}
    if not warned <= {"variances", "covariance", "standard_errors"}:
        raise ValueError("Unreviewed mixed-model warning")
    op = {
        "response": {"y": inputs["Y"]},
        "group_columns": [{"values": values} for values in inputs["group_matrix"].T],
        "reml": params["reml"],
    }
    roots = []
    for digits in (50, 80):
        with mp.workdps(digits):
            roots.append(mixed(inputs["X"], op, (actual, expected)))
    errors = {}
    for field, root in roots[1].items():
        if not np.array_equal(roots[0][field], root):
            raise ValueError(f"{field}: inconsistent 50/80-digit control")
        native = actual[field].reshape(root.shape)
        stock = expected[field].reshape(root.shape)
        native_error = float(np.max(np.abs(native - root)))
        stock_error = float(np.max(np.abs(stock - root)))
        if not np.allclose(native, root, atol=1e-12, rtol=1e-12) or (
            field in warned and not native_error < stock_error
        ):
            raise ValueError(f"{field}: failed independent score-root control")
        errors[field] = {"native": native_error, "lme4": stock_error}
    return {"digits": [50, 80], "max_absolute_errors": errors, "stock_status": "warning"}


def measure(
    out: Path, revision: str, binaries: dict[str, Path], entries: set[str] | None = None
) -> tuple[dict, list[dict]]:
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    builds = {}
    for preset, binary in binaries.items():
        dependency = linked_library(out, binary, env)
        identity = capture([str(binary), "--identity"], env).splitlines()
        if len(identity) != 2 or identity[0] != f"REVISION {revision}":
            raise ValueError(f"{binary} identifies a different revision")
        builds[preset] = {
            "library": dependency,
            "binary": artifact(out, binary),
            "version": identity[1].removeprefix("VERSION "),
        }
    cells = []
    for label, entry, inputs, params, expected in cases(entries):
        method, operation, declared_profile, _, _, _ = declaration(entry)
        preset = profile(entry)
        binary = binaries[preset]
        scenario = scenario_id(entry, label)
        payload = encode(entry, inputs, params)
        result = native_run(binary, entry, payload, env)
        native = read_native(result.stdout, revision)
        expected = {name: np.asarray(value) for name, value in expected.items()}
        check_score_consistency(entry, native, inputs)
        native_fields = {
            name: val.reshape(expected[name].shape) for name, val in native.items()
        }
        convergence_evidence = (
            mixed_convergence(inputs, params, native_fields, expected) if entry == "mixed" else None
        )
        edges = compare(entry, native, expected, label=label, convergence_evidence=convergence_evidence)
        control = optimum_control(inputs, params, native_fields, expected, edges) if entry == "mixed" else None
        native_meta, reference_meta = operand_identity(
            entry, revision, builds[preset]["library"]["sha256"]
        )
        log = out / "logs" / (f"{entry}-{label}.log")
        log.parent.mkdir(exist_ok=True)
        log.write_text(result.stdout, encoding="utf-8")
        cells.append(
            {
                "method": method,
                "operation": operation,
                "profile_id": declared_profile,
                "source_kind": "independent_reference",
                "canonical_reference": "reference",
                "scenario": {
                    "id": scenario,
                    "entry": entry,
                    "label": label,
                    "parameters": params,
                    "inputs": {
                        name: store_array(out, val) for name, val in inputs.items()
                    },
                },
                "native_run": {
                    "exit": result.returncode,
                    "log": artifact(out, log),
                    "input_sha256": digest(payload.encode()),
                    "preset": preset,
                },
                "operands": {
                    "native_c_abi": {**native_meta, **bundle(out, native_fields)},
                    "reference": {**reference_meta, **bundle(out, expected)},
                },
                "comparisons": edges,
                "status": "pass" if control else cohort_status(edges),
                **({"optimum_control": control} if control else {}),
                **({"convergence": convergence_evidence} if convergence_evidence else {}),
                **(
                    {"reference_execution": fanova_execution(inputs, params, expected)}
                    if entry == "fanova"
                    else {}
                ),
            }
        )
        print(f"{cells[-1]['status']} {scenario}", flush=True)
    return builds, cells


def check_fanova_execution(scenario: str, execution: dict) -> None:
    """The stock fANOVA ran the declared callables at the pinned versions, with one profile, and its controls hold."""
    identity = execution["identity"]
    stock_fanova.check_attestation(execution["attestation"])
    stock_fanova.check_controls(execution["controls"])
    if (
        identity["label"] != stock_fanova.LABEL
        or {name: row["version"] for name, row in identity["packages"].items()} != stock_fanova.PINS
        or identity["profile"] != stock_fanova.PROFILE
        or identity["callables"] != list(stock_fanova.CALLABLES)
        or identity["rng"]["same_training_stream"] is not False
        or identity["rng"]["stock_engine_in_pyrfr_binary"] is not True
        or not identity["code"]["fanova/fanova.py"]["record_verified"]
    ):
        raise ValueError(f"{scenario}: the stock fANOVA identity differs from the declared reference")


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    _probe_sha: str | None,
    *,
    entries: set[str] | None = None,
) -> tuple[dict, list[str]]:
    """Check clean-build provenance, scenario coverage and recorded comparisons.

    A receipt measured for chosen ``entries`` is accepted only when the caller names the same entries; the release gate does not,
    so it still requires every scenario.
    """
    try:
        raw = (directory / ARTIFACT).read_bytes()
        receipt = json.loads(raw)
        builds = receipt["native_builds"]
        if (
            receipt["schema_version"] != 1
            or receipt["release_sha"] != revision
            or receipt["source_dirty"] is not False
            or receipt["source_sha256"] != source_hashes()
            or receipt["reference_versions"] != environment_pins(entries)
            or receipt.get("entries") != (sorted(entries) if entries else None)
            or set(builds) != {profile(entry) for entry in (entries or (*PREFLIGHT, *ANALYSIS))}
            or ("dev-release" in builds and (not portable_sha or builds["dev-release"]["library"]["sha256"] != portable_sha))
        ):
            raise ValueError(
                "Diagnostics source, pinned references or portable binary differs"
            )
        for build in builds.values():
            for field in ("library", "binary"):
                verify_artifact(directory, build[field])
        wanted = {
            scenario_id(entry, label)
            for entry in (entries or (*PREFLIGHT, *ANALYSIS))
            for label in declaration(entry)[-1]
        }
        observed = Counter(cell["scenario"]["id"] for cell in receipt["cells"])
        if observed != Counter(wanted):
            raise ValueError("Unexpected diagnostics scenario inventory")
        for cell in receipt["cells"]:
            scenario, run = cell["scenario"], cell["native_run"]
            entry, label = scenario["entry"], scenario["label"]
            method, operation, declared_profile, _, _, _ = declaration(entry)
            preset = profile(entry)
            if (
                scenario["id"] != scenario_id(entry, label)
                or (cell["method"], cell["operation"], cell["profile_id"])
                != (method, operation, declared_profile)
                or cell["source_kind"] != "independent_reference"
                or cell["canonical_reference"] != "reference"
                or run["preset"] != preset
                or run["exit"] != 0
            ):
                raise ValueError(f"{scenario['id']}: unexpected measurement identity")
            native = read_native(
                verify_artifact(directory, run["log"]).read_text(), revision
            )
            inputs = {
                name: read_output(directory, ref)
                for name, ref in scenario["inputs"].items()
            }
            if run["input_sha256"] != digest(
                encode(entry, inputs, scenario["parameters"]).encode()
            ):
                raise ValueError(f"{scenario['id']}: inconsistent native inputs")
            native_meta, reference_meta = operand_identity(
                entry, revision, builds[preset]["library"]["sha256"]
            )
            saved_native, saved_ref = (
                cell["operands"][key] for key in ("native_c_abi", "reference")
            )
            for saved, meta in (
                (saved_native, native_meta),
                (saved_ref, reference_meta),
            ):
                if any(saved[key] != value for key, value in meta.items()):
                    raise ValueError(
                        f"{scenario['id']}: inconsistent operand provenance"
                    )
            actual = unbundle(directory, saved_native)
            expected = unbundle(directory, saved_ref)
            if native.keys() != actual.keys() or any(
                not np.array_equal(native[key], actual[key].ravel(), equal_nan=True)
                for key in actual
            ):
                raise ValueError(
                    f"{scenario['id']}: saved outputs differ from the C++ process"
                )
            check_score_consistency(entry, native, inputs)
            convergence_evidence = (
                mixed_convergence(inputs, scenario["parameters"], actual, expected)
                if entry == "mixed" else None
            )
            if cell.get("convergence") != convergence_evidence:
                raise ValueError(f"{scenario['id']}: inconsistent optimizer evidence")
            edges = compare(entry, native, expected, label=label, convergence_evidence=convergence_evidence)
            control = (optimum_control(inputs, scenario["parameters"], actual, expected, edges)
                       if entry == "mixed" else None)
            if cell.get("optimum_control") != control:
                raise ValueError(f"{scenario['id']}: inconsistent optimum control")
            if entry == "fanova":
                check_fanova_execution(scenario["id"], cell["reference_execution"])
            elif "reference_execution" in cell:
                raise ValueError(f"{scenario['id']}: unexpected reference execution record")
            if (
                cohort_status(edges) == "divergence"
                or cell["status"] != ("pass" if control else cohort_status(edges))
                or cell["comparisons"] != edges
            ):
                raise ValueError(
                    f"{scenario['id']}: inconsistent or failing comparison"
                )
        return {
            "sha256": digest(raw),
            "direct_reference_scenario_ids": sorted(wanted),
            "status": "checked",
        }, []
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AssertionError,
    ) as error:
        return {}, [str(error)]


def main() -> int:
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--portable", type=Path)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument(
        "--entry",
        action="append",
        default=[],
        help="measure only these operations (default: all, which also needs --portable)",
    )
    args = parser.parse_args()
    entries = set(args.entry) or None
    if entries and not entries <= {*PREFLIGHT, *ANALYSIS}:
        parser.error(f"Unknown operations: {sorted(entries - {*PREFLIGHT, *ANALYSIS})}")
    binaries = {"analysis-all": args.analysis.resolve()}
    if any(profile(entry) == "dev-release" for entry in (entries or (*PREFLIGHT, *ANALYSIS))):
        if args.portable is None:
            parser.error("--portable is required for the selected operations")
        binaries["dev-release"] = args.portable.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / ARTIFACT).exists():
        parser.error(f"{out / ARTIFACT} already exists")
    pins = environment_pins(entries)
    wanted_python = {name: value for name, value in pins.items() if name not in {"R", "lme4"}}
    installed = installed_python_versions(pins)
    if installed != wanted_python:
        parser.error(f"Pinned Python reference versions differ: {installed}")
    revision = capture(["git", "rev-parse", "HEAD"])
    dirty = bool(capture(["git", "status", "--porcelain"]))
    with threadpool_limits(limits=1):
        builds, cells = measure(out, revision, binaries, entries)
    report = {
        "schema_version": 1,
        "release_sha": revision,
        "source_dirty": dirty,
        "source_sha256": source_hashes(),
        "reference_versions": pins,
        "entries": sorted(entries) if entries else None,
        "native_builds": builds,
        "cells": cells,
    }
    (out / ARTIFACT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(any(cell["status"] == "divergence" for cell in cells))


if __name__ == "__main__":
    raise SystemExit(main())
