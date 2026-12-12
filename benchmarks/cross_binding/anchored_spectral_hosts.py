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
    "python": "Python",
    "r": "R",
    "js-wasm": "JavaScript",
    "octave": "GNU Octave",
    "rust-linked": "Rust",
    "rust-dynamic": "Rust",
}


def load(path):
    return json.loads(path.read_bytes())


def cli_runs(root, expected_sha=None, family_filter=None):
    summary = load(root / "summary.json")
    mode = summary.get("mode", "cli")
    if expected_sha:
        for runtime in summary["runtime"].values():
            mapped = runtime["mapped_libn4m"]
            if (
                len(mapped) != 1
                or hashlib.sha256(Path(mapped[0]).read_bytes()).hexdigest()
                != expected_sha
            ):
                raise ValueError(f"{root}: direct host loaded a different library")
    for row in summary["observations"]:
        family = row["family"]
        if family_filter and family != family_filter:
            continue
        identifier = f"{mode}-{family}"
        if identifier in row.get("elapsed_ms", {}):
            path = root / f"{row['method']}_{row['scenario']}" / f"output-{family}.bin"
            yield (
                (row["method"], row["scenario"]),
                row["fixture_sha256"],
                family,
                {
                    "id": identifier,
                    "mode": mode,
                    "elapsed_ms": row["elapsed_ms"][identifier],
                    "timing_scope": row["timing_scope"],
                    "values": np.fromfile(path, dtype="<f8"),
                    **(
                        {"sdk_execution": row["sdk_execution"]} if mode == "sdk" else {}
                    ),
                },
            )


def sdk_runs(family, root, expected_sha=None):
    measured = root / "typed-spectral-runs.json"
    if measured.is_file():
        report = load(measured)
        if expected_sha and report["library_sha256"] != expected_sha:
            raise ValueError(f"{root}: SDK host loaded a different library")
        for row in report["observations"]:
            output = row["output"]
            values = np.asarray(output["values"], dtype=np.float64)
            output.update(shape=list(values.shape), dtype="float64")
            yield (
                (row["method"], row["scenario"]), row["fixture_sha256"], family,
                {**row, "id": f"sdk-{family}", "mode": "sdk"},
            )
        return
    for path in sorted(root.glob("**/comparison-index.json")):
        index = load(path)
        for case in index["cases"]:
            for record in case["runs"]:
                runtime = record["runtime"]
                if (
                    expected_sha
                    and runtime.get(
                        "native_sha256", runtime.get("native_library_sha256")
                    )
                    != expected_sha
                ):
                    raise ValueError(f"{root}: SDK host loaded a different library")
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


def octave_runs(root, expected_sha=None):
    for job, cli, sdk in zip(
        load(root / "request.json"),
        load(root / "cli.json"),
        load(root / "sdk.json"),
        strict=True,
    ):
        if expected_sha and any(
            run.get("native_library_sha256") != expected_sha for run in (cli, sdk)
        ):
            raise ValueError(f"{root}: Octave loaded a different library")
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
                # The Octave host recipe also fits its terminal ridge regressor inside the clock.
                "timing_scope": "Octave fit and held-out transform, including the terminal regressor fit",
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


def python_runs(report, expected_sha):
    source = load(report)
    if source["runtime"]["native_library_sha256"] != expected_sha:
        raise ValueError(f"{report}: Python loaded a different library")
    for row in source["observations"]:
        if "error" in row:
            continue
        mode = row["mode"]
        operation = (
            "augmentation"
            if "origin_ids" in row["output"]
            else "spectral fit and transform"
        )
        yield (
            (row["method"], row["scenario"]),
            row["fixture_sha256"],
            "python",
            {
                **{key: row[key] for key in ("mode", "output", "elapsed_ms")},
                "id": f"{mode}-python",
                "version": source["runtime"]["methods_version"],
                "timing_scope": f"Direct Python {operation}"
                if mode == "cli"
                else "Public nirs4all JSON recipe",
                **({"sdk_execution": row["sdk_execution"]} if mode == "sdk" else {}),
            },
        )


def merge_hosts(scopes, cli, sdk, octave, variants=()):
    observations = defaultdict(list)
    sources = [cli_runs(root) for root in cli] + [
        sdk_runs(family, root) for family, root in sdk
    ]
    if octave:
        sources.append(octave_runs(octave))
    for rows in sources:
        for key, fixture, family, run in rows:
            observations[key, fixture].append((family, run))
    for family, build, expected_sha, cli_root, sdk_root in variants:
        if family == "octave":
            lanes = (
                (octave_runs(cli_root, expected_sha),)
                if cli_root == sdk_root
                else (
                    cli_runs(cli_root, expected_sha, family),
                    cli_runs(sdk_root, expected_sha, family),
                )
            )
        elif family == "python":
            lanes = (
                python_runs(cli_root, expected_sha),
                python_runs(sdk_root, expected_sha),
            )
        else:
            lanes = (
                cli_runs(cli_root, expected_sha, family),
                sdk_runs(family, sdk_root, expected_sha),
            )
        for lane in lanes:
            for key, fixture, actual_family, run in lane:
                if actual_family != family:
                    raise ValueError(f"{build}: expected {family}, got {actual_family}")
                run.update(id=f"{run['id']}-{build}", build=build)
                observations[key, fixture].append((family, run))
    for case in scopes:
        identity = (case["method"], case["scenario"]), case["fixture_sha256"]
        for family, run in observations[identity]:
            mode = run["mode"]
            native = next(
                (r for r in case["runs"].get(mode, ()) if r["role"] == "native"), None
            )
            if not native or not ("axis" in native["output"] or family == "python"):
                continue
            anchor = native["output"]
            if "output" not in run:
                values = (
                    run.pop("values")
                    .astype(np.float64)
                    .reshape(np.asarray(anchor["values"]).shape)
                )
                run["output"] = {**anchor, "values": values.tolist(), "dtype": "float64"}
            elif "axis" in anchor:
                output = run["output"]
                output["values"] = np.asarray(output["values"], dtype=np.float64).tolist()
                output["dtype"] = "float64"
                if case["method"] == "preprocessing.resampling.axis_unit_conversion":
                    # The campaign records physical coordinates to twelve significant digits.
                    axis, expected = (np.asarray(item["axis"]) for item in (output, anchor))
                    if axis.shape != expected.shape or not np.allclose(axis, expected, rtol=5e-12, atol=0):
                        raise ValueError(f"{case['scenario']}: the {family} fitted axis differs")
                    output["raw_fitted_axis"] = output["axis"]
                    output["axis"] = anchor["axis"]
            run.update(
                role="binding",
                implementation=f"n4m · {family}",
                language=HOSTS[family],
                binding_route=family.replace("-", "_"),
            )
            case["runs"][mode].append(run)
            edge = match_mode(case, mode, native, run, False)
            # Host clocks that add file I/O or a terminal regressor are not at the C++ boundary.
            edge["timing_paired"] = run["timing_scope"] == native["timing_scope"]
            case["comparisons"].append(edge)
