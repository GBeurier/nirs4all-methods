# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Probe the DAG-ML Octave Methods controller for a spectral transform output.

The probe reopens one matched-cohort archive and runs the owner DAG-ML 0.7.1
Octave adapter on its calibration rows:

1. a model node whose ``N4mRolePipeline`` recipe holds only the tested
   transform is refused when the adapter builds it: a Methods role pipeline
   ends with a regressor or classifier, and the controller accepts regressors;
2. the same transform followed by the cohort's terminal Ridge runs REFIT and a
   fresh replay, whose only output is the terminal prediction per sample;
3. the adapter's own ``config.json`` transport, decoded by Octave
   ``jsondecode``, is compared with the archived binary64 rows.

The result records the owner API limit; it produces no qualification archive.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import dag_ml
import numpy as np

from benchmarks.cross_binding.pipeline_qualification import read_archive, write_json
from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
    file_sha256,
    owner_adapter,
    phase_inputs,
    prepared_worker,
)

TERMINAL = {
    "methodId": "models.regularized.ridge",
    "params": {"alpha": 0.125, "center_x": True, "center_y": True, "scale_x": False},
}
EXPECTED_REFUSAL = "a role pipeline ends with one regressor or classifier"


def partitions(dataset: dict) -> tuple[dict, dict]:
    names = [f"band-{index:03d}" for index in range(len(dataset["fit"]["axis"]))]

    def part(values: dict) -> dict:
        return {
            "sample_ids": values["sample_ids"],
            "feature_names": names,
            "x": values["x"],
            "y": [row[0] for row in values["y"]],
        }

    return part(dataset["fit"]), part(dataset["evaluate"])


def refit(args, adapter, fit, evaluate, steps, work, label):
    """REFIT one model node over the owner Octave adapter, then replay it on the held-out rows.

    The node carries no parameters of its own: the adapter forwards node
    parameters to the native recipe, which holds the complete step parameters.
    """
    operator = {"type": "N4mRolePipeline", "steps": steps}
    dsl, envelope, predict_envelope = phase_inputs(fit, evaluate, operator, {"n_components": 1}, label)
    dsl["steps"][0]["params"] = {}
    targets = {
        "sample_ids": fit["sample_ids"],
        "values": [[value] for value in fit["y"]],
    }
    capture = prepared_worker(
        adapter, args, work, f"{label}-capture", fit, operator, targets
    )
    try:
        with adapter.OctaveWorker(capture) as worker:
            result = json.loads(
                dag_ml.execute_phase_in_process(
                    dsl,
                    envelope,
                    [adapter.OCTAVE_MANIFEST],
                    worker.operator,
                    "REFIT",
                    training_sample_ids=fit["sample_ids"],
                    package_id=f"package:{label}",
                    artifact_callback=worker.artifact,
                )
            )
    except Exception as error:  # noqa: BLE001 - a refusal is the observation
        return {
            "status": "refused",
            "error_type": type(error).__name__,
            "message": str(error),
        }
    package = result["initial_full_refit_package"]
    (output,) = package["outputs"]
    replay_worker = prepared_worker(
        adapter, args, work, f"{label}-replay", evaluate, operator, None
    )
    with adapter.OctaveWorker(replay_worker) as worker:
        replay = dag_ml.replay_initial_full_refit_in_process(
            package,
            predict_envelope,
            worker.operator,
            {},
            [output["output_id"]],
            f"run:{label}:holdout",
            artifact_callback=worker.artifact,
        )
    blocks = replay["replay_outcome"]["outputs"]
    return {
        "status": "completed",
        "replay_output_blocks": [sorted(block) for block in blocks],
        "replay_predictions": [
            {
                "target_names": block["prediction"]["target_names"],
                "samples": len(block["prediction"]["sample_ids"]),
                "values_per_sample": sorted(
                    {len(row) for row in block["prediction"]["values"]}
                ),
            }
            for block in blocks
            if "prediction" in block
        ],
    }


def jsondecode_transport(args, config: Path, archived: np.ndarray, work: Path) -> dict:
    """Decode the adapter's own source rows with Octave and compare them bitwise."""
    output = work / "decoded.f64"
    script = (
        f"c = jsondecode(fileread('{config}'), 'makeValidName', false); "
        "r = c.sources.spectra.rows; if iscell(r), r = cell2mat(cellfun(@(v) v(:).', r, "
        "'UniformOutput', false)); end; "
        f"f = fopen('{output}', 'w'); fwrite(f, reshape(r.', [], 1), 'double', 0, 'ieee-le'); "
        "fclose(f);"
    )
    subprocess.run(
        [
            args.octave,
            "--no-gui",
            "--no-window-system",
            "--norc",
            "--quiet",
            "--eval",
            script,
        ],
        check=True,
        timeout=600,
    )
    decoded = np.fromfile(output, "<f8").reshape(archived.shape)
    different = decoded != archived
    return {
        "source": "adapter config.json sources.spectra.rows decoded by Octave jsondecode",
        "values": int(archived.size),
        "values_differing_from_archive": int(different.sum()),
        "max_abs_difference": float(np.max(np.abs(decoded - archived))),
        "decoded_not_binary32_representable": int(
            (decoded.astype(np.float32).astype(np.float64) != decoded).sum()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "archive",
        "dag-source",
        "octave",
        "methods-octave",
        "native-library",
        "core-sdk",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--node", required=True)
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.methods_octave = args.methods_octave.resolve(strict=True)
    args.octave = args.octave.resolve(strict=True)
    args.dag_source = args.dag_source.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    source = read_archive(args.archive, args.core_sdk, args.node)
    with zipfile.ZipFile(args.archive) as package:
        data = package.read("dataset.json")
    dataset = json.loads(data)
    if dataset != source["dataset"]:
        raise ValueError("The stored dataset differs from the Core-verified record")
    fit, evaluate = partitions(dataset)
    tested = source["recipe"]["pipeline"][0]
    steps = [{"methodId": source["run"]["method"], "params": tested["params"]}]
    adapter = owner_adapter(args.dag_source)
    args.out.mkdir(parents=True)
    with TemporaryDirectory(prefix="dag-octave-transform-", dir=args.out) as temp:
        work = Path(temp)
        refused = refit(args, adapter, fit, evaluate, steps, work, "transform-only")
        control = refit(
            args, adapter, fit, evaluate, [*steps, TERMINAL], work, "transform-ridge"
        )
        transport = jsondecode_transport(
            args,
            work / "transform-ridge-capture-adapter" / "config.json",
            np.asarray(fit["x"], dtype="<f8"),
            work,
        )
    result = {
        "schema_version": 1,
        "profile": "octave-dag-transform-owner-probe-v1",
        "archive": str(args.archive),
        "archive_sha256": source["sha256"],
        "method": source["run"]["method"],
        "scenario": source["run"]["scenario"],
        "dag_ml": importlib.metadata.version("dag-ml"),
        "dag_revision": subprocess.check_output(
            ["git", "-C", str(args.dag_source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "native_library": str(args.native_library),
        "native_library_sha256": file_sha256(args.native_library),
        "controller_manifest_output_ports": [
            {"name": port["name"], "kind": port["kind"]}
            for port in adapter.OCTAVE_MANIFEST["output_ports"]
        ],
        "controller_operator_kind": adapter.OCTAVE_MANIFEST["operator_kind"],
        "transform_only_refit": refused,
        "transform_with_terminal_ridge": control,
        "config_transport": transport,
        "conclusion": "The DAG-ML 0.7.1 Octave Methods controller has no transform output; "
        "post-transform spectra require an owner DAG-ML controller change.",
    }
    write_json(args.out / "probe.json", result)
    print(json.dumps(result, indent=2))
    expected = (
        refused["status"] == "refused"
        and EXPECTED_REFUSAL in refused["message"]
        and control["status"] == "completed"
        and control["replay_predictions"]
        == [
            {
                "target_names": ["y"],
                "samples": len(evaluate["sample_ids"]),
                "values_per_sample": [1],
            }
        ]
    )
    return 0 if expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
