# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the staged workflows in CLI and public Octave SDK routes."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.collect_portable_aom import observed_linkage

probe, octave, daglib = map(Path, sys.argv[1:4])
build, mode, native = sys.argv[4:7]
native = Path(native)
sha = sha256(native.read_bytes()).hexdigest()
original = json.loads((probe / "full-fixtures.json").read_text())
out = probe / f"octave-{mode}-{build}-full"
out.mkdir(exist_ok=True)
rows = []
for index, case in enumerate(original):
    stage = out / str(index)
    stage.mkdir(exist_ok=True)
    env = dict(os.environ, LD_DEBUG="libs", LD_PRELOAD=str(native), N4M_AOM_MODE=mode)
    for name in (
        "PREDICTIONS",
        "DAG_REQUEST",
        "DAG_OUTPUT",
        "CALIBRATION",
        "HOLDOUT",
        "ELAPSED_MS",
    ):
        env["AOM_" + name] = str(stage / name.lower())
    assert len(case["calibration_ids"]) == len(case["x"]) == len(case["y"])
    (stage / "calibration").write_text(
        json.dumps({key: case[key] for key in ("calibration_ids", "x", "y")})
    )
    (stage / "holdout").write_text(json.dumps(case["holdout"]))
    recipe = json.dumps(case["request"], allow_nan=False).encode()
    (stage / "dag_request").write_bytes(recipe)
    log = stage / "loader.log"
    with log.open("w") as stderr:
        subprocess.run(
            [
                octave,
                "--quiet",
                "--norc",
                "--path",
                env["N4M_TEST_OCTAVE_PATH"],
                "--eval",
                "staged_aom_octave(getenv('AOM_DAG_REQUEST'), getenv('AOM_DAG_OUTPUT'))",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            check=True,
        )
    observed_linkage(log, {"libn4m.so.2": native, "libdag_ml_capi.so": daglib})
    observed = json.loads((stage / "dag_output").read_text())
    values = np.asarray(json.loads((stage / "predictions").read_text())).reshape(-1)
    expected = np.asarray(case["predictions"]).reshape(-1)
    assert values.shape == expected.shape
    delta = float(np.max(np.abs(values - expected)))
    if (
        delta >= 1e-10
        or observed["winner"]["candidate_id"]
        != case["outcome"]["winner"]["candidate_id"]
    ):
        raise ValueError(
            f"{case['scenario_key']}: staged selection result differs from the native fixture"
        )
    rows.append(
        {
            "scenario_key": case["scenario_key"],
            "partition": case["partition"],
            "predictions": values.tolist(),
            "max_prediction_delta": delta,
            "elapsed_ms": float((stage / "elapsed_ms").read_text()),
            "native_library_sha256": sha,
            "entry_point": "nirs4all.runStagedSelectionPipeline"
            if mode == "sdk"
            else "Octave CLI / n4m",
            "recipe_sha256": sha256(recipe).hexdigest(),
        }
    )
(out.with_suffix(".json")).write_text(json.dumps(rows, allow_nan=False))
