# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute joint spectra/target Mixup inside a calibration-only SDK recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from n4m import roles
from n4m._ffi import library_path
from sklearn.base import BaseEstimator, RegressorMixin

from benchmarks.cross_binding import python_sdk
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    MIXED_CALIBRATION,
    MIXTURE_VALUE_TOLERANCE,
    SDK_ENGINE,
    collect,
    read_archive,
    recipe_alternatives,
    validate_mixed_calibration,
)
from benchmarks.cross_binding.qualify_mixup_law import nonself_neighbors
from benchmarks.cross_binding.run_augmentation_qualification import augmentation_inputs
from benchmarks.cross_binding.run_standalone_originals import (
    mat,
    matrix_of,
    run_role_request,
)
from benchmarks.cross_binding.run_transform_qualification import (
    compare,
    runtime_versions,
    sdk_run_runtime,
    spectra,
)

MIX = "qualification_mix_calibration"
CAPTURE = "qualification_capture_mixed_calibration"
METHODS = {
    "augmentation.mixup.mixup": roles.Mixup,
    "augmentation.mixup.local_mixup": roles.LocalMixup,
}


def independent_mix(
    x: np.ndarray, target: np.ndarray, params: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute mixtures with NumPy PCG64 and a SciPy distance matrix."""
    rng = np.random.default_rng(params["seed"])
    alpha = params["alpha"]
    if "k_neighbors" in params:
        neighbors = nonself_neighbors(x, params["k_neighbors"])
        partners, weights = [], []
        for candidates in neighbors:
            if len(candidates) == 1:
                # The native sampler consumes a buffered integer even for a
                # singleton. NumPy's choice of a singleton leaves PCG64 alone.
                rng.integers(0, 2)
            partners.append(rng.choice(candidates))
            weights.append(rng.beta(alpha, alpha))
        weights = np.asarray(weights)[:, None]
    else:
        partners = rng.permutation(len(x))
        weights = rng.beta(alpha, alpha, len(x))[:, None]
    return (
        weights * x + (1 - weights) * x[partners],
        weights * target + (1 - weights) * target[partners],
        np.asarray(partners),
        weights.ravel(),
    )


class MixCalibration(RegressorMixin, BaseEstimator):
    """Mix the calibration rows and targets that the SDK gives to the final model.

    A Python step cannot change the targets, so the mixture is a part of the model. ``config`` is the augmenter step of
    the recipe. The model of the fold does nothing, because it does not read the ``rows`` of the whole cohort.
    """

    captured = None

    def __init__(self, config, rows):
        self.config = config
        self.rows = rows

    def fit(self, X, y, sample_ids=None):
        if len(X) == self.rows:
            type(self).captured = (X.copy(), np.array(y), list(sample_ids), *mix_calibration(self.config, X, y.reshape(-1, 1)))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def mix_calibration(config: dict, x, y) -> tuple:
    """The mixed rows, their targets, the partner of each row and the weight of the row itself."""
    method = config["method"]
    factory = METHODS[method]
    if config["operator"] == CPP_AUGMENTATION_OPERATOR:
        if config.get("lineage_observation") != "joint-target-identity-basis-v1":
            raise ValueError(f"{method}: the C++ mixture requires its calibration identity basis")
        # Jointly mixing a calibration identity basis exposes the native
        # parent weights. Only the real first target is recorded.
        basis = np.column_stack((y, np.eye(len(x))))
        request = {"id": method, "op": "procedure", "method_id": method,
                   "params": config["params"], "inputs": {"X": mat(x), "Y": mat(basis)}}
        result = run_role_request(config["native_runner"], request)["result"]
        mixed, observation = (matrix_of(result[key]["value"]) for key in ("X", "Y"))
        targets, parent_rows = observation[:, :1], observation[:, 1:]
        if parent_rows.shape != (len(x), len(x)):
            raise ValueError("The native mixture changed the shape of the calibration identity basis")
        weights = parent_rows.diagonal()
        partners = []
        for row, lineage in enumerate(parent_rows):
            nonzero = np.flatnonzero(lineage)
            if (len(nonzero) != 2 or row not in nonzero
                    or not np.isclose(lineage.sum(), 1, atol=1e-14, rtol=0)):
                raise ValueError("The native mixture must identify two distinct parents with unit total weight")
            (partner,) = nonzero[nonzero != row]
            partners.append(partner)
        return mixed, targets, partners, weights
    if config["operator"] == f"n4m.roles.{factory.__name__}":
        parameters = {**config["params"], "return_lineage": True}
        result = factory(**parameters).run(x, y)
        return result["X"], result["Y"], result["partner_indices"], result["primary_weights"].ravel()
    if config["operator"] in {
        "numpy_reference.PCG64Mixup",
        "scipy_reference.PCG64Mixup",
    }:
        return independent_mix(x, y, config["params"])
    raise ValueError(f"Unknown joint augmentation {config['operator']!r}")


def sdk_mixture(
    scenario: str, inputs: dict, recipe: dict, *, native_runner=None,
) -> tuple[dict, dict, float]:
    _, transform, _ = recipe["pipeline"]
    if native_runner is not None:
        transform = {**transform, "native_runner": native_runner}
    fit = inputs["fit"]
    data = python_sdk.dataset(scenario, inputs)
    MixCalibration.captured = None
    _, receipt, elapsed = python_sdk.run(
        [python_sdk.one_fold(data), MixCalibration(transform, len(fit["x"]))], data, engine=recipe["engine"], random_state=0
    )
    x, y, ids, mixed, targets, partners, weights = MixCalibration.captured
    if ids != fit["sample_ids"] or not np.array_equal(x, fit["x"]) or not np.array_equal(y, fit["y"]):
        raise ValueError("The mixture recipe changed original fit rows")
    if any(partner == row or not 0 < weight < 1 for row, (partner, weight) in enumerate(zip(partners, weights, strict=True))):
        raise ValueError(
            "This witness requires two distinct parents with identifiable weights"
        )
    output = spectra(
        [f"mixture-{row + 1}" for row in range(len(mixed))], fit["axis"], mixed, "Calibration input spectral axis",
    )
    output.update(
        partition=MIXED_CALIBRATION,
        axis_unit=fit["axis_unit"],
        parent_ids=[[ids[row], ids[partner]] for row, partner in enumerate(partners)],
        parent_weights=[[float(weight), float(1 - weight)] for weight in weights],
        y=np.asarray(targets)[:, 0].tolist(),
    )
    validate_mixed_calibration(output, inputs)
    return output, receipt, elapsed


def compare_mixtures(left: dict, right: dict, tolerance: float) -> dict:
    if left["parent_ids"] != right["parent_ids"]:
        raise ValueError("Mixed parent identities differ")
    for field in ("parent_weights", "y"):
        np.testing.assert_allclose(left[field], right[field], rtol=0, atol=tolerance)
    return {
        **compare(left, right, "Joint Python SDK augmentation", tolerance),
        "max_target_error": float(np.max(np.abs(np.asarray(left["y"]) - right["y"]))),
        "max_weight_error": float(
            np.max(np.abs(np.asarray(left["parent_weights"]) - right["parent_weights"]))
        ),
    }


def mixture_witnesses():
    """Yield the frozen supervised augmentation fixtures and their two recipes."""
    for method, factory in METHODS.items():
        neighbors = (None,) if factory is roles.Mixup else (2, 5)
        for neighbor_count in neighbors:
            scenario = (
                "joint-global-v1"
                if neighbor_count is None
                else f"joint-neighbors-{neighbor_count}-v1"
            )
            params = {"alpha": 0.65, "seed": 1}
            if neighbor_count is not None:
                params["k_neighbors"] = neighbor_count
            rng = np.random.default_rng(128870)
            x = rng.normal(size=(24, 7))
            y = (rng.normal(size=(len(x), 1)) + x[:, [0]]) / 3
            inputs = augmentation_inputs(
                scenario,
                {
                    "x_train": x[:17],
                    "y_train": y[:17],
                    "x_eval": x[17:],
                    "y_eval": y[17:],
                },
                np.linspace(1120, 1132, x.shape[1]),
                "nm",
            )
            template = {
                "language": "Python",
                "engine": SDK_ENGINE,
                "pipeline": [
                    {"id": "sample-control", "operator": MIX},
                    {"id": "augmenter"},
                    {"id": "observer", "operator": CAPTURE},
                ],
            }
            reference_operator = (
                "numpy_reference.PCG64Mixup"
                if neighbor_count is None
                else "scipy_reference.PCG64Mixup"
            )
            alternatives = recipe_alternatives(
                template,
                "augmenter",
                [
                    {
                        "id": f"python-{role}",
                        "role": role,
                        "implementation": {
                            "operator": operator,
                            "method": method,
                            "params": {**params, "return_lineage": True} if role == "binding" else params,
                        },
                    }
                    for role, operator in (
                        ("reference", reference_operator),
                        ("binding", f"n4m.roles.{factory.__name__}"),
                    )
                ],
            )
            yield method, scenario, inputs, alternatives


def collect_mixtures(out: Path, core: Path, node: str) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    cases = defaultdict(list)
    for method, scenario, inputs, alternatives in mixture_witnesses():
        runs = []
        for run in alternatives:
            observed, receipt, elapsed = sdk_mixture(
                scenario, inputs, run["recipe"]
            )
            versions = (
                native
                if run["role"] == "binding"
                else ({} if method == "augmentation.mixup.mixup" else {"scipy": version("scipy")})
            )
            runs.append(
                {
                    **run,
                    "mode": "in-n4a",
                    "outputs": [observed],
                    "runtime": {
                        **sdk_run_runtime({**sdk, **versions}, receipt, elapsed),
                        "qualification_controller": MIX,
                    },
                }
            )
        check = compare_mixtures(
            runs[1]["outputs"][0], runs[0]["outputs"][0], MIXTURE_VALUE_TOLERANCE
        )
        check["basis_note"] = (
            "Compare each mixed calibration spectrum and its actual mixed target. "
            "The archive records both parent sample IDs and convex weights."
        )
        cases[method].append(
            {"id": scenario, "inputs": inputs, "runs": runs, "comparisons": [check]}
        )
    for method, runs in cases.items():
        collect(
            {"method_id": method, "cases": runs}, "augmenter", out / method, core, node
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            contents = read_archive(archive, args.core_sdk, args.node)
            run = contents["run"]
            output, _, _ = sdk_mixture(
                run["scenario"], contents["dataset"], contents["recipe"]
            )
            (saved,) = contents["result"]["outputs"]
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": contents["sha256"],
                    **compare_mixtures(output, saved, 0),
                }
            )
        print(json.dumps(report, indent=2))
    else:
        collect_mixtures(args.out, args.core_sdk, args.node)


if __name__ == "__main__":
    main()
