# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replace duplicate prediction results with fresh timings on the matched archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
)
from benchmarks.cross_binding.pipeline_qualification import read_archives, write_json

SCOPE = "Python SDK run on the recorded folds and held-out rows"
RECEIPT = "prediction-timing-replacements.json"
ROLES = ("reference", "native")


def replacement_pairs(entry):
    """Match the bare case of a prediction to its independently attested SDK case."""
    cases = {case["id"]: case for case in entry["cases"]}
    scenarios = {row["id"]: row for row in entry["scenarios"]}
    for current in entry["cases"]:
        prior_id = current["id"].removesuffix("-matched-routes")
        prior = cases.get(prior_id)
        if (
            current.get("kind") != "prediction" or current.get("language") != "Python"
            or current["id"] == prior_id or not current.get("cppNative") or not prior or prior.get("kind") is not None
            or prior.get("language") != "Python"
            or any(prior.get(key) for key in ("variantArchives", "libraryArchives", "wasmReplay", "reviewedLimit"))
        ):
            continue
        if any(scenarios[prior_id].get(key) for key in ("variants", "libraries", "thirdPartyPairs")):
            continue
        yield prior, current, scenarios[prior_id], scenarios[current["id"]]


def same_measurement(prior, current, prior_row, current_row, before, now):
    """Retire an older pair only when every scientific observation is identical."""
    fields = ("metric", "value", "tolerance", "status")
    if any(prior["comparison"].get(key) != current["comparison"].get(key) for key in fields):
        return False
    identity = ("name", "language", "symbol", "version")
    return all(
        all(prior_row[role].get(key) == current_row[role].get(key) for key in identity)
        and a["datasetSha256"] == b["datasetSha256"]
        and a["recipe"] == b["recipe"]
        and a["result"]["outputs"] == b["result"]["outputs"]
        and a["result"]["metrics"] == b["result"]["metrics"]
        and a["run"]["method"] == b["run"]["method"]
        for role, a, b in zip(ROLES, before, now, strict=True)
    )


def archive_replay(record):
    """Check the archived environment and return one timed SDK call with exact outputs."""
    from importlib.metadata import version

    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_prediction_qualification import (
        R_LATENT_PACKAGES,
        r_latent_runtime,
        sdk_predictions,
    )
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    run = record["run"]
    recipe = record["recipe"]
    native, sdk = runtime_versions(Path(library_path()).resolve())
    current = {**native, **sdk, "scikit_learn": version("scikit-learn")}
    archived = run["runtime"]
    fields = ("library_revision", "native_library_sha256", "sdk", "sdk_version", "sdk_git_commit",
              "sdk_source_dirty", "engine", "python", "numpy", "scikit_learn")
    operator = recipe["pipeline"][-1]["operator"]
    if operator in R_LATENT_PACKAGES:
        current["r_latent_reference"] = r_latent_runtime({R_LATENT_PACKAGES[operator]})
        fields += ("r_latent_reference",)
    elif operator == "diplslib.DIPLS":
        current["diplslib"] = version("diPLSlib")
        fields += ("diplslib",)
    if any(current[key] != archived.get(key) for key in fields):
        raise ValueError(f"{run['method']}/{run['scenario']}: SDK or reference environment differs from the archive")

    def replay():
        fresh = sdk_predictions(run["scenario"], record["dataset"], recipe, record_refit_inputs=True)
        if (
            fresh["effective_input_sha256"] != archived["effective_input_sha256"]
            or any(fresh[key] != record["result"][key] for key in ("outputs", "metrics"))
        ):
            raise ValueError(f"{run['method']}/{run['scenario']}: timed replay changed inputs or outputs")
        return None, fresh["elapsed_ms"]

    return replay


def measure_archives(records, samples):
    """Alternate the two SDK arms after the shared warm-ups and return their samples."""
    trials = paired_trials(
        {role: archive_replay(record) for role, record in zip(ROLES, records, strict=True)}, samples
    )
    return [[ms for _, ms in trials[role][WARMUPS:]] for role in ROLES]


def verify_projected_timings(root, catalog):
    """Check that the published measurements retain their archive and host provenance.

    Receipts that predate the alternated protocol are not projected.
    """
    location = root / RECEIPT
    if not location.is_file():
        return False
    receipt = json.loads(location.read_bytes())
    if receipt["schema_version"] != 1 or not receipt["records"]:
        raise ValueError(f"{location}: invalid prediction timing receipt")
    if any(record.get("order") != ORDER for record in receipt["records"]):
        return False
    seen = set()
    for record in receipt["records"]:
        method, identifier = record["method"], record["case"]
        entry = catalog[method]
        key = (method, identifier)
        if key in seen or any(case["id"] == record["replaces"] for case in entry["cases"]):
            raise ValueError(f"{method}/{identifier}: duplicate timing observation")
        seen.add(key)
        case = next((case for case in entry["cases"] if case["id"] == identifier), {})
        scenario = next((row for row in entry["scenarios"] if row["id"] == identifier), {})
        hardware = record["hardware"]
        if (case.get("kind") != "prediction" or scenario.get("hardware") != hardware
                or hardware["source"] != "local" or hardware["threadsPerCell"] != 1
                or hardware["concurrentCells"] != 1 or record["warmupRuns"] != WARMUPS):
            raise ValueError(f"{method}/{identifier}: timing host or warmup differs from the receipt")
        for role in ROLES:
            operand = record["operands"][role]
            path = (root / operand["archive"]).resolve()
            samples = operand["samplesMs"]
            row = scenario[role]
            statistic = "median"
            if (
                not path.is_relative_to(root) or case[role] != operand["archive"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != operand["archiveSha256"]
                or not samples or any(type(ms) not in {int, float} or not math.isfinite(ms) or ms <= 0 for ms in samples)
                or row.get("milliseconds") != median(samples) or row.get("samples") != len(samples)
                or row.get("statistic") != statistic or row.get("timingScope") != record["scope"]
                or row.get("timingComparable") is not True
            ):
                raise ValueError(f"{method}/{identifier}: {role} timing differs from the receipt")
    return True



def campaign(args):
    from threadpoolctl import threadpool_limits

    source = args.preview.resolve()
    index = json.loads((source / "index.json").read_bytes())
    hardware = {"source": "local", "cpu": args.machine, "os": platform.platform(),
                "logicalCpus": 1, "threadsPerCell": 1, "concurrentCells": 1}
    records, errors = [], []
    counts = Counter()
    with threadpool_limits(limits=1):
        for method, entry in index.items():
            if args.method and method not in args.method:
                continue
            retired = set()
            for prior, current, prior_row, current_row in replacement_pairs(entry):
                paths = [source / case[role] for case in (prior, current) for role in ROLES]
                if not all(path.resolve().is_relative_to(source) for path in paths):
                    raise ValueError(f"{method}/{current['id']}: archive outside the preview")
                archived = read_archives(paths, args.core_sdk, args.node)
                if not same_measurement(prior, current, prior_row, current_row, archived[:2], archived[2:]):
                    counts["different_observation"] += 1
                    continue
                try:
                    samples = measure_archives(archived[2:], args.samples)
                except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    errors.append({"method": method, "case": current["id"], "reason": str(error)})
                    continue
                for role, elapsed in zip(ROLES, samples, strict=True):
                    current_row[role].update(milliseconds=median(elapsed), timingScope=SCOPE,
                                             statistic="median",
                                             samples=len(elapsed), timingComparable=True)
                current_row["hardware"] = hardware
                retired.add(prior["id"])
                records.append({
                    "method": method, "case": current["id"], "replaces": prior["id"],
                    "hardware": hardware, "cpuId": args.cpu, "warmupRuns": WARMUPS, "order": ORDER,
                    "scope": SCOPE,
                    "operands": {role: {"archive": current[role], "archiveSha256": record["sha256"],
                                        "samplesMs": elapsed}
                                 for role, record, elapsed in zip(ROLES, archived[2:], samples, strict=True)},
                })
            if retired:
                entry["cases"] = [case for case in entry["cases"] if case["id"] not in retired]
                entry["scenarios"] = [row for row in entry["scenarios"] if row["id"] not in retired]
                counts["retired"] += len(retired)

    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "preview"
        copy_file = os.link if source.stat().st_dev == stage.parent.stat().st_dev else shutil.copy2
        shutil.copytree(source, stage, copy_function=copy_file)
        pending = stage / "timed-index.tmp"
        write_json(pending, index)
        pending.replace(stage / "index.json")
        previous = json.loads((source / RECEIPT).read_bytes())["records"] if (source / RECEIPT).is_file() else []
        # Earlier unalternated records are not kept beside the paired ones.
        previous = [record for record in previous if record.get("order") == ORDER]
        pending = stage / "prediction-timing.tmp"
        write_json(pending, {"schema_version": 1, "records": [*previous, *records], "errors": errors})
        pending.replace(stage / RECEIPT)
        stage.rename(args.out)
    print(json.dumps({"summary": dict(counts), "errors": errors}, indent=2))
    return int(not records or bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--machine", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.samples < 5 or args.cpu not in os.sched_getaffinity(0):
        parser.error("Choose at least five samples and a CPU available to the process")
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the matched preview")
    os.sched_setaffinity(0, {args.cpu})
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
