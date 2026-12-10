# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Read output bytes from the current host runs and compare with the new anchors."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.run_anchored_spectral_fixtures import match_mode

HOSTS = {
    "r": "R",
    "js-wasm": "JavaScript",
    "octave": "GNU Octave",
    "rust-linked": "Rust",
    "rust-dynamic": "Rust",
}


def load(path):
    return json.loads(path.read_bytes())


def cli_runs(root):
    for row in load(root / "summary.json")["observations"]:
        family = row["family"]
        identifier = f"cli-{family}"
        if identifier in row["elapsed_ms"]:
            path = root / f"{row['method']}_{row['scenario']}" / f"output-{family}.bin"
            yield (
                (row["method"], row["scenario"]),
                row["fixture_sha256"],
                family,
                {
                    "id": identifier,
                    "mode": "cli",
                    "elapsed_ms": row["elapsed_ms"][identifier],
                    "timing_scope": row["timing_scope"],
                    "values": np.fromfile(path, dtype="<f8"),
                },
            )


def sdk_runs(family, root):
    for path in sorted(root.glob("**/comparison-index.json")):
        index = load(path)
        for case in index["cases"]:
            for record in case["runs"]:
                runtime = record["runtime"]
                with ZipFile(path.parent / record["archive"]) as package:
                    dataset = hashlib.sha256(package.read("dataset.json")).hexdigest()
                    (output,) = json.loads(package.read("result.json"))["outputs"]
                    recipe = package.read("recipe.json")
                if dataset != runtime["source_dataset_sha256"]:
                    raise ValueError(
                        f"{case['id']}: SDK archive changed the shared input"
                    )
                entry_point = runtime.get("execution_api", runtime.get("entrypoint"))
                if not entry_point or runtime.get("elapsed_ms") is None:
                    continue
                yield (
                    (index["method_id"], case["id"]),
                    dataset,
                    family,
                    {
                        "id": f"sdk-{family}",
                        "mode": "sdk",
                        "output": output,
                        "elapsed_ms": runtime["elapsed_ms"],
                        "version": runtime.get("sdk_version"),
                        "timing_scope": runtime.get(
                            "timing_scope", "SDK fit and held-out transform"
                        ),
                        "sdk_execution": {
                            "entry_point": entry_point,
                            "recipe_format": "json",
                            "recipe_sha256": runtime.get("sdk_recipe_sha256")
                            or hashlib.sha256(recipe).hexdigest(),
                        },
                    },
                )


def octave_runs(root):
    for job, cli, sdk in zip(
        load(root / "request.json"),
        load(root / "cli.json"),
        load(root / "sdk.json"),
        strict=True,
    ):
        recipe = Path(job["recipes"]["methods"]).read_bytes()
        digest = hashlib.sha256(recipe).hexdigest()
        if (
            any(run["matrix_sha256"] != job["input_sha256"] for run in (cli, sdk))
            or sdk["methods"]["recipe_sha256"] != digest
        ):
            raise ValueError(
                f"{job['scenario']}: Octave ran a different fixture or recipe"
            )
        for mode, run in (("cli", cli), ("sdk", sdk)):
            native = run["methods"]
            observation = {
                "id": f"{mode}-octave",
                "mode": mode,
                "values": np.asarray(native["values"]),
                "elapsed_ms": native["elapsed_ms"],
                "version": run["octave"],
                "timing_scope": "Octave fit and held-out transform",
            }
            if mode == "sdk":
                observation["sdk_execution"] = {
                    "entry_point": "nirs4all.runHostPipeline",
                    "recipe_format": "json",
                    "recipe_sha256": digest,
                }
            yield (
                (job["method"], job["scenario"]),
                job["fixture_sha256"],
                "octave",
                observation,
            )


def merge_hosts(scopes, cli, sdk, octave):
    observations = defaultdict(list)
    sources = ([cli_runs(cli)] if cli else []) + [
        sdk_runs(family, root) for family, root in sdk
    ]
    if octave:
        sources.append(octave_runs(octave))
    for rows in sources:
        for key, fixture, family, run in rows:
            observations[key, fixture].append((family, run))
    for case in scopes:
        identity = (case["method"], case["scenario"]), case["fixture_sha256"]
        for family, run in observations[identity]:
            mode = run["mode"]
            native = next(
                (r for r in case["runs"].get(mode, ()) if r["role"] == "native"), None
            )
            if not native or "axis" not in native["output"]:
                continue
            anchor = native["output"]
            dtype = anchor.get("dtype", "float64")
            if "output" not in run:
                values = (
                    run.pop("values")
                    .astype(dtype)
                    .reshape(np.asarray(anchor["values"]).shape)
                )
                run["output"] = {**anchor, "values": values.tolist()}
            else:
                run["output"]["values"] = np.asarray(
                    run["output"]["values"], dtype=dtype
                ).tolist()
            run.update(
                role="binding",
                implementation=f"n4m · {family}",
                language=HOSTS[family],
                binding_route=family.replace("-", "_"),
            )
            case["runs"][mode].append(run)
            case["comparisons"].append(match_mode(case, mode, native, run, False))
