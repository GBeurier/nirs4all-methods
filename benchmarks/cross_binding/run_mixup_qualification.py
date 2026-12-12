# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute joint spectra/target Mixup inside a calibration-only SDK recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections import defaultdict
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from n4m import roles
from n4m._ffi import library_path
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    MIXED_CALIBRATION,
    MIXTURE_VALUE_TOLERANCE,
    SDK_ENGINE,
    collect,
    read_archive,
    recipe_alternatives,
    run_sdk_strict,
    validate_mixed_calibration,
    write_sdk_pipeline,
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
METADATA = ["sample_id", "parent_0", "parent_1", "weight_0", "weight_1"]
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


@register_controller
class MixCalibration(OperatorController):
    """Call the declared joint augmentation and append independent SDK records."""

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == MIX

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        config = step_info.original_step[MIX]
        train = context.with_partition("train").selector
        x = np.asarray(dataset.x(train), dtype=np.float64)
        y = np.asarray(dataset.y(train), dtype=np.float64).reshape(-1, 1)
        ids = dataset.metadata(train, columns=["sample_id"])["sample_id"].to_list()
        factory = METHODS[config["method"]]
        if config["operator"] == CPP_AUGMENTATION_OPERATOR:
            method = config["method"]
            if (ids != config["fit_sample_ids"]
                    or config.get("lineage_observation") != "joint-target-identity-basis-v1"):
                raise ValueError(f"{method}: the SDK passed different mixture calibration identities")
            # Jointly mixing a calibration identity basis exposes the native
            # parent weights. Only the real first target enters SDK storage.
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
        elif config["operator"] == f"n4m.roles.{factory.__name__}":
            parameters = {**config["params"], "return_lineage": True}
            result = factory(**parameters).run(x, y)
            mixed, targets = result["X"], result["Y"]
            partners = result["partner_indices"]
            weights = result["primary_weights"].ravel()
        elif config["operator"] in {
            "numpy_reference.PCG64Mixup",
            "scipy_reference.PCG64Mixup",
        }:
            mixed, targets, partners, weights = independent_mix(x, y, config["params"])
        else:
            raise ValueError(f"Unknown joint augmentation {config['operator']!r}")
        meta = []
        for row, (partner, weight) in enumerate(zip(partners, weights, strict=True)):
            if not (0 <= partner < len(ids) and partner != row and 0 < weight < 1):
                raise ValueError(
                    "This witness requires two distinct parents with identifiable weights"
                )
            meta.append(
                [
                    f"mixture-{row + 1}",
                    ids[row],
                    ids[partner],
                    float(weight).hex(),
                    float(1 - weight).hex(),
                ]
            )
        dataset.add_samples(mixed, indexes={"partition": "train"})
        dataset.add_targets(targets[:, 0])
        dataset.add_metadata(np.asarray(meta), METADATA)
        return context, None


@register_controller
class CaptureMixedCalibration(OperatorController):
    """Read appended calibration records back from SDK storage."""

    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        train, test = (
            context.with_partition(part).selector for part in ("train", "test")
        )
        meta = dataset.metadata(train, columns=METADATA)
        generated = np.asarray([bool(value) for value in meta["parent_0"]])
        train_x, train_y = dataset.x(train), dataset.y(train).reshape(-1)
        rows = list(meta.filter(generated).iter_rows())
        ids, first, second, weight_0, weight_1 = zip(*rows, strict=True)
        output = spectra(
            list(ids),
            dataset.wavelengths_nm(),
            train_x[generated],
            "SDK SpectroDataset.wavelengths_nm()",
        )
        output.update(
            partition=MIXED_CALIBRATION,
            axis_unit=dataset.header_unit(0),
            parent_ids=[list(pair) for pair in zip(first, second, strict=True)],
            parent_weights=[
                [float.fromhex(a), float.fromhex(b)]
                for a, b in zip(weight_0, weight_1, strict=True)
            ],
            y=train_y[generated].tolist(),
        )
        type(self).captured = (
            output,
            (
                train_x[~generated],
                train_y[~generated],
                list(meta.filter(~generated)["sample_id"]),
            ),
            (
                dataset.x(test),
                dataset.y(test).reshape(-1),
                dataset.metadata(test, columns=["sample_id"])["sample_id"].to_list(),
            ),
        )
        return context, None


def sdk_mixture(
    scenario: str, inputs: dict, recipe: dict, *, native_runner=None,
) -> tuple[dict, dict, float]:
    data = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        data.add_samples(
            np.asarray(block["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        data.add_targets(np.asarray(block["y"], dtype=np.float64))
        data.add_metadata(
            np.asarray([[sid, "", "", "", ""] for sid in block["sample_ids"]]), METADATA
        )
    control, transform, observer = recipe["pipeline"]
    if native_runner is not None:
        transform = {**transform, "native_runner": native_runner, "fit_sample_ids": inputs["fit"]["sample_ids"]}
    CaptureMixedCalibration.captured = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(work) / "pipeline.json"
        receipt = write_sdk_pipeline(path, [{control["operator"]: transform}, {observer["operator"]: True}])
        start = perf_counter()
        _, engine_receipt = run_sdk_strict(
            str(path),
            data,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed = (perf_counter() - start) * 1000
    if (
        any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught)
        or CaptureMixedCalibration.captured is None
    ):
        raise ValueError(
            "The strict SDK calibration recipe did not capture mixed rows"
        )
    output, base, test = CaptureMixedCalibration.captured
    for (x, y, ids), role in ((base, "fit"), (test, "evaluate")):
        block = inputs[role]
        if (
            ids != block["sample_ids"]
            or not np.array_equal(x, block["x"])
            or not np.array_equal(y, block["y"])
        ):
            raise ValueError(f"The mixture recipe changed original {role} rows")
    validate_mixed_calibration(output, inputs)
    return output, {**engine_receipt, "sdk_execution": receipt}, elapsed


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
