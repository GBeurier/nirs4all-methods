"""Verify live registry operands and the declared factorial synthetic campaign."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from benchmarks.cross_binding import cox_separation

from benchmarks.cross_binding.orchestrator import (
    DEFAULT_SEED_BASE,
    RELATED_REGISTRY_COMPARISONS,
    RELATED_REGISTRY_RNG_COMPARISONS,
    SELECTION_DIVERGENCE_ALLOWLIST,
)
from benchmarks.cross_binding.qualification_scenarios import generate
from benchmarks.cross_binding.qualify_predict import REFERENCE_VERSIONS
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.cross_binding.scripts.bench_registry_common import (
    adapted_params,
    benchmark_inputs,
)
from benchmarks.cross_binding.synthetic_registry_campaign import (
    CASES,
    DEFAULT_SEED,
    PROFILE,
    Case,
)
from benchmarks.parity_timing._comparator import (
    reference_parity,
    rms,
    selection_jaccard,
)
from benchmarks.parity_timing.reference_identity import is_owner_reference
from benchmarks.parity_timing.registry import (
    get_method,
    iter_reference_factories,
    method_names,
)

NATIVE = "registry_pls4all"
COMPARISONS = {"pass", "divergence", "related_comparison"}
ORACLE_GAPS = {
    "missing_reference",
    "native_invariant_required",
    "non_independent_oracle",
    "optional_runtime_unavailable",
    "oracle_error",
    "reference_withdrawn",
}


def binary_digest(value: object) -> bool:
    """Check the exact spelling used for a loaded shared-library digest."""
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _inputs(root: Path, row: dict, case: Case | None) -> None:
    method = get_method(row["method"])
    scenario = row["scenario"]
    seed = DEFAULT_SEED_BASE
    components = method.cell_params.get("n_components", 5)
    n, p = (int(method.cell_params[k]) for k in ("n_samples", "n_features"))
    if case is None:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, p))
        y = 2.0 * x[:, min(2, p - 1)] - x[:, min(5, p - 1)] + 0.5 * x[:, min(8, p - 1)]
        y += 0.05 * rng.standard_normal(n)
        expected = {
            "id": f"{method.name}/registry/{n}x{p}/{seed}",
            "generator": "registry normal float64 v1, PCG64",
        }
    else:
        seed = DEFAULT_SEED
        profile = case.scenario(seed)
        n, p, components = profile.train_rows, profile.features, profile.components
        generated = generate(profile)
        x, y = generated["x_train"], generated["y_train"][:, 0]
        expected = {
            "id": f"{method.name}/synthetic-registry/{case.name}-seed{seed}-v1",
            "generator": "prediction synthetic data v1, PCG64",
            "shape": case.shape,
            "distribution": profile.distribution,
            "input_scale": profile.input_scale,
            "input_offset": profile.input_offset,
            "requested_components": components,
            "timing_seed_range": [seed, seed + 2],
        }
    expected.update(
        rows=n, features=p, seed=seed, fit_scope="same rows for fit and reported output"
    )
    if any(scenario.get(key) != value for key, value in expected.items()):
        raise ValueError("input scenario differs from the declared registry case")
    params = adapted_params(method, n, p, components, registry_cell=True)
    if scenario.get("parameters") != {
        name: value.tolist() if isinstance(value, np.ndarray) else value
        for name, value in params.items()
    }:
        raise ValueError("input parameters differ from the registry case")
    target, extras = benchmark_inputs(method, x, y, params, seed)
    expected_inputs = {"X": x, "Y": target, **extras}
    receipts = scenario["inputs"]
    if receipts.keys() != expected_inputs.keys():
        raise ValueError("missing or unexpected registry input arrays")
    for key, expected_array in expected_inputs.items():
        observed = read_output(root, receipts[key])
        if observed.shape != expected_array.shape:
            raise ValueError(f"{key} input has the wrong shape")
        # The synthetic latent profiles use matrix multiplication. Allow the
        # last-bit rounding differences between the producer and verifier BLAS.
        if case is None or expected_array.dtype.kind in "iu":
            matches = np.array_equal(observed, expected_array)
        else:
            matches = np.allclose(observed, expected_array, rtol=1e-13, atol=1e-12)
        if not matches:
            raise ValueError(
                f"{key} input disagrees with the seeded registry generator"
            )


def _reference(row: dict, references: dict) -> None:
    method = get_method(row["method"])
    role, _ = next(iter_reference_factories(method), (None, None))
    name = row.get("canonical_reference")
    declared = (
        references.get(f"ref.{name.removeprefix('ref_')}")
        if isinstance(name, str)
        else None
    )
    if (
        not declared
        or name != f"ref_{declared['id']}"
        or role != declared["role"]
        or declared.get("comparison") == "diagnostic"
        or is_owner_reference(name, declared["library"])
    ):
        raise ValueError("canonical reference is not the declared independent source")
    operand = row["operands"].get(name, {})
    versions = operand.get("versions", {})
    library = declared["library"]
    version = versions.get("reference_version") or versions.get(library)
    if version == "in-tree":
        version = versions.get(library)
    if (
        operand.get("status") != "measured"
        or operand.get("kind") != "external"
        or operand.get("backend") != name
        or not operand.get("output")
        or versions.get("registry_cell") is not True
        or str(operand.get("language", "")).casefold()
        != declared["language"].casefold()
        or versions.get("reference_id", declared["id"]) != declared["id"]
        or versions.get("reference_library", library) != library
        or not isinstance(version, str)
        or not re.match(r"(?:R )?\d+\.\d+", version)
        or (library == "scikit-learn" and version != REFERENCE_VERSIONS[library])
    ):
        raise ValueError(
            "canonical reference lacks the measured output or version of its declared library"
        )


def check_reference_inventory(root: Path, row: dict, references: dict) -> None:
    """Require an auditable execution for every declared reference role in this case."""
    planned = {(ref["role"], f"ref_{ref['id']}"): ref for ref in references.values()}
    observed = row.get("reference_diagnostics", [])
    identities = Counter((item.get("role"), item.get("backend")) for item in observed)
    if identities != Counter(planned.keys()):
        raise ValueError(f"missing or unexpected declared reference roles: {dict(identities)}")
    native = row.get("operands", {}).get(NATIVE, {}).get("output")
    if not observed or native is None:
        return
    native_output = read_output(root, native)
    method = get_method(row["method"])
    for cell in observed:
        key = cell["role"], cell["backend"]
        declaration = planned[key]
        library = declaration["library"]
        measured = row.get("operands", {}).get(cell["backend"], {})
        versions = measured.get("versions", {})
        version = versions.get("reference_version") or versions.get(library)
        if version == "in-tree":
            version = versions.get(library)
        if is_owner_reference(cell["backend"], library):
            raise ValueError(f"reference role {cell['role']} ({library}) belongs to the Methods implementation family")
        if (cell["status"] != "measured" or measured.get("status") != "measured"
                or not measured.get("output") or versions.get("registry_cell") is not True
                or cell.get("library") != library or measured.get("kind") != "external"
                or str(measured.get("language", "")).casefold() != declaration["language"].casefold()
                or versions.get("reference_library", library) != library
                or not isinstance(version, str) or not re.match(r"(?:R )?\d+\.\d+", version)):
            raise ValueError(f"reference role {cell['role']} ({library}) has no measured, versioned output")
        external = read_output(root, measured["output"])
        if method.prediction_key == "mask":
            metric, delta = "jaccard_overlap", selection_jaccard(native_output, external)
        else:
            pair = reference_parity(native_output, external, method.rmse_rel_tol)
            if pair.note:
                raise ValueError(f"reference role {cell['role']} ({library}): {pair.note}")
            metric, delta = ("rmse_abs", pair.rmse_abs) if rms(external) <= 1e-9 else ("rmse_rel", pair.rmse_rel)
        reported = cell.get("difference", {})
        value = reported.get("value")
        if (reported.get("metric") != metric or not isinstance(value, (int, float))
                or isinstance(value, bool) or not math.isclose(value, delta, rel_tol=1e-13, abs_tol=0.0)):
            raise ValueError(f"reference role {cell['role']} ({library}) comparison does not replay")


def _informational(row: dict, edge: dict, synthetic: bool) -> bool:
    method = row["method"]
    reason = edge.get("reason") or ""
    if method in SELECTION_DIVERGENCE_ALLOWLIST and edge["metric"] == "jaccard_overlap":
        return reason.startswith("selection_divergence_allowed ") and reason.endswith(
            SELECTION_DIVERGENCE_ALLOWLIST[method]
        )
    related = RELATED_REGISTRY_RNG_COMPARISONS.get(method)
    if related is None and not synthetic:
        related = RELATED_REGISTRY_COMPARISONS.get(method)
    return related is not None and reason == f"cross_check {related[0]}: {related[1]}"


def _validate_cox_refusal(root: Path, row: dict, references: dict, case: Case | None) -> None:
    native = row["operands"][NATIVE]
    if (
        row["method"] != "pls_cox"
        or case is None
        or row["scenario"]["id"] != cox_separation.SCENARIO
        or native["versions"].get("native_status") != cox_separation.STATUS
        or native.get("reason") != cox_separation.MESSAGE
    ):
        raise ValueError("unexpected registry domain refusal")
    _reference(row, references)
    comparisons = row.get("comparisons", [])
    expected = {
        "left": NATIVE, "right": row["canonical_reference"], "status": "expected_refusal",
        "metric": cox_separation.CERTIFICATE, "direction": "higher_is_better",
        "tolerance": cox_separation.MINIMUM_MARGIN, "reason": cox_separation.MESSAGE,
    }
    if len(comparisons) != 1 or {
        key: value for key, value in comparisons[0].items() if key != "value"
    } != expected:
        raise ValueError("registry refusal lacks its declared certificate comparison")
    margin = cox_separation.receipt_margin(root, row)
    if not math.isclose(comparisons[0]["value"], margin, rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError("registry refusal's recorded risk-set margin does not replay")


def check_cell(
    root: Path,
    row: dict,
    references: dict,
    revision: str,
    portable_digest: str | None,
    category: str | None,
    case: Case | None = None,
) -> bool:
    """Return whether the receipt establishes a direct reference comparison.

    An informational comparator must still be measured and reproducible. It
    cannot qualify the method or turn a required divergence into a pass.
    """
    method = get_method(row["method"])
    native = row.get("operands", {}).get(NATIVE, {})
    versions = native.get("versions", {})
    refused = row["status"] == "expected_refusal"
    if (
        native.get("status") != ("domain_refusal" if refused else "measured")
        or native.get("backend") != NATIVE
        or native.get("kind") != "pls4all_binding"
        or bool(native.get("output")) == refused
        or versions.get("registry_cell") is not True
        or versions.get("registry_method") != method.name
        or versions.get("native_revision") != revision
        or not binary_digest(portable_digest)
        or versions.get("native_library_sha256") != portable_digest
    ):
        raise ValueError(
            "native result lacks the loaded release SHA and portable binary digest"
        )
    if row.get("operation") != method.prediction_key:
        raise ValueError(
            "registered output operation does not match the execution receipt"
        )
    _inputs(root, row, case)
    if refused:
        _validate_cox_refusal(root, row, references, case)
        return True
    values = read_output(root, native["output"])
    if not values.size or not np.isfinite(values).all():
        raise ValueError("native registry output is empty or nonfinite")

    status = row["status"]
    if category in {"original", "nonreplayable_reference"} and status in ORACLE_GAPS:
        return False
    if status not in COMPARISONS:
        raise ValueError(f"{status}: required reference comparison did not execute")
    _reference(row, references)
    name = row["canonical_reference"]
    native_edges = [
        edge for edge in row.get("comparisons", []) if edge.get("left") == NATIVE
    ]
    if len(native_edges) != 1 or native_edges[0].get("right") != name:
        raise ValueError("expected one directed native-to-reference comparison")
    edge = native_edges[0]
    mask = method.prediction_key == "mask"
    metric, direction, tolerance = (
        ("jaccard_overlap", "higher_is_better", 1.0)
        if mask
        else ("rmse_rel", "lower_is_better", float(method.rmse_rel_tol))
    )
    if mask and values.size != row["scenario"]["features"]:
        raise ValueError("selection mask does not describe the input feature space")
    if (
        edge.get("metric") != metric
        or edge.get("output") is not None
        or edge.get("direction") != direction
        or edge.get("tolerance") != tolerance
        or edge.get("status") != status
    ):
        raise ValueError(
            "comparison edge does not use the registered metric and tolerance"
        )
    measured = replay(root, row, edge)
    recorded = edge.get("value")
    if (
        not isinstance(recorded, (int, float))
        or isinstance(recorded, bool)
        or measured.get("value") is None
        or not math.isclose(recorded, measured["value"], rel_tol=1e-13, abs_tol=0.0)
    ):
        raise ValueError("recorded comparison delta does not replay")
    if status == "related_comparison":
        if not _informational(row, edge, case is not None):
            raise ValueError(
                "comparison is marked informational without a declared exception"
            )
        return False
    if measured["status"] != status:
        raise ValueError("recorded comparison outcome does not replay")
    return category not in {"original", "nonreplayable_reference"}


def synthetic_cells(
    data: dict, revision: str
) -> tuple[dict[tuple[str, str], Case], list[str]]:
    """Require every method and planned challenge exactly once, regardless of verdict."""
    expected = {
        (method, f"{method}/synthetic-registry/{case.name}-seed{DEFAULT_SEED}-v1"): case
        for method in method_names()
        for case in CASES
    }
    errors = []
    if (
        data.get("schema_version") != 1
        or data.get("release_sha") != revision
        or data.get("source_dirty") is not False
        or data.get("profile") != PROFILE
        or data.get("status") != "complete"
        or data.get("planned_cases") != [case.name for case in CASES]
    ):
        errors.append(
            "expected the complete, clean release campaign for the declared profile"
        )
    observed = Counter(
        (row.get("method"), row.get("scenario", {}).get("id"))
        for row in data.get("cells", [])
    )
    if observed != Counter(expected.keys()):
        missing = len(expected.keys() - observed.keys())
        unexpected = len(observed.keys() - expected.keys())
        duplicates = sum(count - 1 for count in observed.values() if count > 1)
        errors.append(
            f"synthetic grid has {missing} missing, {unexpected} unexpected and {duplicates} duplicate cells"
        )
    return expected, errors
