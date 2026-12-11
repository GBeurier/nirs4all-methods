#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure and publish matched benchmark timings by category."""

import argparse
import ctypes
import gzip
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp


def load(directory, name):
    with gzip.open(directory / f"{name}.json.gz") as stream:
        return json.load(stream)


def audit(directory):
    campaign = load(directory, "anchored-campaign")
    cli = load(directory, "reference-cli-timings")
    sdk = load(directory, "reference-sdk-timings")
    categories = defaultdict(Counter)
    mixed_boundaries = Counter()
    routes = defaultdict(Counter)
    cli_protocols = defaultdict(Counter)
    for scope in campaign["scopes"]:
        method = scope["method"]
        counts = categories[method.split(".")[0]]
        counts["fixtures"] += 1
        runs = {(run["mode"], run["id"]): run for run in scope["runs"]}
        comparisons = {
            (row["mode"], row["left"], row["right"], row["timing_paired"])
            for row in scope["comparisons"]
        }
        for mode, left_id, right_id, paired in comparisons:
            if not paired:
                continue
            left, right = (runs[(mode, name)] for name in (left_id, right_id))
            different = left["timing_scope"] != right["timing_scope"]
            route = routes[method.partition(".")[0], mode, left["role"], right["role"]]
            route["historically_paired"] += 1
            route["different_declared_boundaries"] += int(different)
            if mode != "cli":
                continue
            counts["cli_raw_edges_previously_marked_paired"] += 1
            if different:
                counts["cli_raw_edges_with_different_declared_boundaries"] += 1
                mixed_boundaries[left["timing_scope"], right["timing_scope"]] += 1
    for method, pairs in cli["methods"].items():
        family = method.split(".")[0]
        for pair in pairs:
            categories[family]["cli_reference_receipts"] += 1
            if "clock_samples" in pair:
                categories[family]["cli_reference_receipts_with_raw_samples"] += 1
            if not pair.get("native_revision", cli.get("native_revision")):
                categories[family][
                    "cli_reference_receipts_without_native_revision"
                ] += 1
            cli_protocols[family][pair["scope"]] += 1
    for case in sdk["cases"]:
        counts = categories[case["method"].split(".")[0]]
        counts["archived_sdk_reference_pairs"] += len(case["pairs"])
    matched_sdk = directory / "augmentation-sdk-timings.json.gz"
    if matched_sdk.is_file():
        evidence = load(directory, "augmentation-sdk-timings")
        categories["augmentation"]["matched_sdk_reference_receipts"] = len(
            evidence["cases"]
        )
        categories["augmentation"]["matched_sdk_operator_receipts"] = sum(
            "operator" in case for case in evidence["cases"]
        )
        categories["augmentation"]["matched_cli_reference_receipts"] = categories["augmentation"][
            "cli_reference_receipts_with_raw_samples"
        ]
        categories["augmentation"]["sdk_reference_receipts_excluded"] = len(
            evidence["excluded"]
        )
    reviews = directory / "timing-reviews"
    if reviews.is_dir():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from benchmarks.cross_binding.category_timing_receipts import load_reviews

        reviewed, cli_pairs, sdk_pairs, excluded = load_reviews(
            reviews, (directory / "anchored-campaign.json.gz").read_bytes(),
            (directory / "reference-sdk-timings.json.gz").read_bytes(),
        )
        for category in reviewed:
            counts = categories[category]
            native_records = [pair for method, pairs in cli_pairs.items()
                              if method.partition(".")[0] == category for pair in pairs]
            counts["matched_cli_reference_receipts"] = len(native_records)
            counts["cli_reference_calls_only"] = sum(bool(pair.get("reference_limit")) for pair in native_records)
            records = [pair for method, pairs in sdk_pairs.items() if method.partition(".")[0] == category
                       for pair in pairs]
            counts["matched_sdk_reference_receipts"] = len(records)
            counts["sdk_reference_calls_only"] = sum(
                bool(record["projection"].get("reference_limit")) for record in records
            )
            counts["matched_sdk_operator_receipts"] = sum("operator" in record["projection"] for record in records)
            counts["review_exclusions"] = sum(
                len(gaps) for method, gaps in excluded.items() if method.partition(".")[0] == category
            )
    return {
        "categories": dict(categories),
        "different_raw_boundaries": [
            {"left": left, "right": right, "edges": edges}
            for (left, right), edges in mixed_boundaries.most_common()
        ],
        "cli_reference_protocols": dict(cli_protocols),
        "raw_route_boundary_screen": [
            {"category": category, "mode": mode, "left_role": left, "right_role": right, **counts}
            for (category, mode, left, right), counts in sorted(routes.items())
        ],
    }


def measure_category(args, root):
    evidence = args.evidence.resolve()
    build = args.build.resolve()
    output = args.out.resolve()
    runner = build / "bench/cpp/n4m_standalone_role_runner"
    identity = json.loads(subprocess.check_output([runner, "--identity"], text=True))[
        "identity"
    ]
    revision = identity["git_revision"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"The selected build has no embedded source revision: {build}")
    env = {
        **os.environ,
        "N4M_LIB_PATH": identity["library_path"],
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": os.pathsep.join(
            filter(None, (str(Path(identity["library_path"]).parent), os.environ.get("LD_LIBRARY_PATH")))
        ),
        "PYTHONPATH": os.pathsep.join(
            str(path)
            for path in (root / "bindings/python/src", args.sdk_source, os.environ.get("PYTHONPATH"))
            if path
        ),
    }
    if args.fitpack_python:
        env["N4M_SCIPY_FITPACK_PYTHON"] = str(args.fitpack_python.absolute())
    output.mkdir(parents=True, exist_ok=True)
    campaign = ["--campaign", evidence / "anchored-campaign.json.gz"]
    selected = [item for method in args.method for item in ("--method", method)]
    source_build = [
        "--probe", runner.with_name("n4m_spectral_estimator_probe"),
        "--library", identity["library_path"], "--revision", revision, "--version", identity["version"],
    ]
    manifests = []
    if args.command in {"models", "preprocessing", "diagnostics", "model_selection"}:
        manifests = [path.resolve() for path in args.manifest]
        if args.manifest_dir:
            manifests.extend(sorted(args.manifest_dir.resolve().glob("*/manifest.json")))
        if not manifests:
            raise ValueError("Provide the frozen fixture inventories with --manifest or --manifest-dir")
    if args.command == "filters":
        subprocess.run(
            [
                args.python, "-m", "benchmarks.cross_binding.remeasure_filter_timings",
                *campaign, *selected, "--sdk-timings", evidence / "reference-sdk-timings.json.gz",
                "--source", args.source.resolve(), "--out", output / "filters.json.gz",
                "--probe", runner.with_name("n4m_spectral_estimator_probe"), "--library", identity["library_path"],
                "--revision", revision, "--version", identity["version"],
                "--mode", args.mode, "--cli-samples", str(args.cli_samples), "--sdk-samples", str(args.sdk_samples),
            ],
            env=env, cwd=root, check=True,
        )
        return
    if args.command in {"models", "splitters"}:
        from benchmarks.cross_binding.category_timing_receipts import SCHEMA

        payload = {
            "schema": SCHEMA, "category": args.command, "cli": [], "sdk": [], "excluded": [],
            "campaign_sha256": sha256((evidence / "anchored-campaign.json.gz").read_bytes()).hexdigest(),
            "sdk_timings_sha256": sha256((evidence / "reference-sdk-timings.json.gz").read_bytes()).hexdigest(),
        }
        modes = ("cli", "sdk") if args.mode == "both" else (args.mode,)
        rscript = ["--rscript", args.rscript] if args.rscript else []
        if args.command == "splitters":
            selected = [item for name in args.method for item in ("--method", name.removeprefix("splitters."))]
            fixtures = ["--manifest", args.manifest.resolve()] if args.manifest else ["--archive", args.source.resolve()]
            drivers = {"splitter": [*fixtures, "--runner", runner, "--library", identity["library_path"], *rscript]}
            reports = TemporaryDirectory(prefix="n4m-category-clocks-")
        else:
            fixtures = [item for path in manifests for item in ("--manifest", path)]
            drivers = {
                "model": [*fixtures, *source_build, *(["--resume"] if args.resume else [])],
                "r_model": [*fixtures, *source_build, *rscript],
            }
            checkpoint = output / ".model-timing-checkpoints"
            checkpoint.mkdir(exist_ok=True)
            reports = nullcontext(checkpoint)
        with reports as directory:
            for mode in modes:
                for driver, options in drivers.items():
                    report = Path(directory) / f"{driver}-{mode}.json"
                    subprocess.run(
                        [
                            args.python, "-m", f"benchmarks.cross_binding.remeasure_{driver}_timings",
                            *campaign, *selected, *options, "--out", report, "--mode", mode,
                            "--samples", str(args.cli_samples if mode == "cli" else args.sdk_samples),
                        ],
                        env=env, cwd=root, check=True,
                    )
                    runs = json.loads(report.read_bytes())
                    if runs["campaign_sha256"] != payload["campaign_sha256"]:
                        raise ValueError(f"The {driver} {mode} clocks name another campaign")
                    payload[mode].extend(runs[mode])
                    payload["excluded"].extend(runs["excluded"])
        target = output / f"{args.command}.json.gz"
        target.write_bytes(gzip.compress((json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
        return
    timed_category_drivers = {
        "preprocessing": "preprocessing",
        "selection": "selection",
        "diagnostics": "diagnostic",
        "model_selection": "diagnostic",
        "utilities": "utility",
        "aom_pop": "utility",
    }
    if args.command in timed_category_drivers:
        driver = timed_category_drivers[args.command]
        if args.command == "preprocessing":
            options = [
                "--manifest", *manifests, "--mode", args.mode, "--sdk-operators", *source_build,
                *(["--octave", args.octave] if args.octave else []),
                *(["--beads-toolbox", args.beads_toolbox] if args.beads_toolbox else []),
                *(["--sdk-pipeline-receipts", args.sdk_pipeline_receipts] if args.sdk_pipeline_receipts else []),
            ]
        elif driver == "diagnostic":
            options = [
                "--category", args.command, "--manifest", *manifests,
                "--mode", args.mode, *source_build,
            ]
        elif driver == "utility":
            if args.mode != "both":
                raise ValueError(f"{args.command} writes CLI and SDK results together")
            options = [
                "--category", args.command, "--archive", args.source.resolve(), "--runner", runner,
                "--library", identity["library_path"],
            ]
        else:
            if args.mode != "both":
                raise ValueError("Selection writes CLI and SDK results together")
            options = [
                "--archive", args.source.resolve(), *source_build,
                *(["--rscript", args.rscript] if args.rscript else []),
            ]
        subprocess.run(
            [
                args.python, "-m", f"benchmarks.cross_binding.remeasure_{driver}_timings",
                *campaign, *selected, "--sdk-timings", evidence / "reference-sdk-timings.json.gz",
                *options, "--out", output / f"{args.command}.json.gz",
                "--samples", str(args.cli_samples), "--sdk-samples", str(args.sdk_samples),
            ],
            env=env, cwd=root, check=True,
        )
        return
    if args.mode in {"cli", "both"}:
        subprocess.run(
            [
                args.python,
                "-m",
                "benchmarks.cross_binding.remeasure_cli_pairs",
                "--augmentation",
                *campaign,
                *selected,
                "--merge",
                evidence / "reference-cli-timings.json.gz",
                "--out",
                output / "reference-cli-timings.json.gz",
                "--probe",
                runner.with_name("n4m_spectral_estimator_probe"),
                "--library",
                identity["library_path"],
                "--revision",
                revision,
                "--version",
                identity["version"],
                "--samples",
                str(args.cli_samples),
            ],
            env=env,
            cwd=root,
            check=True,
        )
    if args.mode in {"sdk", "both"}:
        subprocess.run(
            [
                args.python,
                "-m",
                "benchmarks.cross_binding.remeasure_augmentation_sdk",
                *campaign,
                *selected,
                "--sdk-timings",
                evidence / "reference-sdk-timings.json.gz",
                "--out",
                output / "augmentation-sdk-timings.json.gz",
                "--samples",
                str(args.sdk_samples),
            ],
            env=env,
            cwd=root,
            check=True,
        )


def record_review(receipt, evidence):
    """Verify and atomically update one category for the next preview."""
    from benchmarks.cross_binding.category_timing_receipts import (
        DIRECTORY,
        fixture_key,
        verify_reviews,
    )

    content = receipt.read_bytes()
    updated = json.loads(gzip.decompress(content))
    name = f"{updated['category']}.json.gz"
    archive = (
        (evidence / "anchored-campaign.json.gz").read_bytes(),
        (evidence / "reference-sdk-timings.json.gz").read_bytes(),
    )
    verify_reviews({name: content}, *archive)
    reviews = evidence / DIRECTORY
    reviews.mkdir(exist_ok=True)
    target = reviews / name
    previous_content = target.read_bytes() if target.is_file() else None
    if previous_content and previous_content != content:
        previous = json.loads(gzip.decompress(previous_content))
        collections = ("cli", "sdk", "excluded")
        measured = {
            (row["mode"] if collection == "excluded" else collection, fixture_key(row))
            for collection in collections for row in updated[collection]
        }
        for collection in collections:
            retained = [
                row for row in previous[collection]
                if (row["mode"] if collection == "excluded" else collection, fixture_key(row)) not in measured
            ]
            if collection == "sdk" and "runtime" in previous:
                retained = [{"runtime": previous["runtime"], **row} for row in retained]
            updated[collection].extend(retained)
        content = gzip.compress((json.dumps(updated, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0)
        verify_reviews({name: content}, *archive)
    with NamedTemporaryFile(dir=reviews, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(target)


def update_preview(args, root):
    """Build and verify a local preview before exchanging it with the served directory."""
    site = args.site.absolute()
    site.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=f"{site.name}-snapshot-", dir=site.parent))
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-j", str(args.jobs),
         "-b", "html", root / "docs", stage],
        cwd=root, check=True,
    )
    campaign = root / "docs/benchmarks/anchored-campaign.json.gz"
    subprocess.run(
        [sys.executable, root / "scripts/check_reference_campaign_site.py", stage, "--sha256",
         sha256(campaign.read_bytes()).hexdigest()],
        cwd=root, check=True,
    )
    if site.exists():
        if site.is_symlink() or not site.is_dir():
            raise ValueError(f"The preview path must be a directory: {site}")
        exchange = ctypes.CDLL(None, use_errno=True).renameat2
        exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        if exchange(-100, bytes(site), -100, bytes(stage), 2):
            raise OSError(ctypes.get_errno(), "Cannot exchange the verified preview", site)
        print(f"Previous preview retained at {stage}")
    else:
        stage.rename(site)
    print(f"Verified preview at {site}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    parser.add_argument("--evidence", type=Path, default=root / "docs/benchmarks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "audit", help="Screen every recorded category for timing boundary differences"
    )
    record = commands.add_parser("record", help="Verify and install a category timing receipt")
    record.add_argument("receipt", type=Path)
    preview = commands.add_parser("preview", help="Build and refresh the verified local timing pages")
    preview.add_argument("--site", type=Path, default=root / "docs/_build/reference-campaign-preview")
    preview.add_argument("--jobs", type=int, default=4)
    augmentation = commands.add_parser(
        "augmentation", help="Rerun the matched CLI and Python SDK experiments"
    )
    filters = commands.add_parser("filters", help="Rerun the row retention and column support timing comparisons")
    filters.add_argument("--source", type=Path, required=True, help="Root of the verified filter fixture archives")
    splitters = commands.add_parser("splitters", help="Rerun the matched fold allocation timings")
    splitter_fixtures = splitters.add_mutually_exclusive_group(required=True)
    splitter_fixtures.add_argument("--source", type=Path, help="Root of the verified splitter fixture archives")
    splitter_fixtures.add_argument("--manifest", type=Path, help="Frozen splitter fixture inventory")
    splitters.add_argument("--rscript", help="Rscript executable for the qualified stock reference")
    preprocessing = commands.add_parser("preprocessing", help="Rerun the matched spectral preprocessing timings")
    preprocessing.add_argument("--octave", help="Octave executable for the BEADS reference")
    preprocessing.add_argument("--beads-toolbox", type=Path)
    preprocessing.add_argument("--sdk-pipeline-receipts", type=Path)
    selection = commands.add_parser("selection", help="Rerun interval and fitted variable selection timings")
    selection.add_argument("--source", type=Path, required=True, help="Root of the verified selector fixture archives")
    selection.add_argument("--rscript", help="Rscript executable for the qualified stock reference")
    models = commands.add_parser("models", help="Rerun matched native model fitting and prediction")
    models.add_argument("--rscript", help="Rscript executable for the qualified stock references and SDK")
    models.add_argument("--resume", action="store_true", help="Reuse completed Python fixtures from the same output directory")
    diagnostics = commands.add_parser("diagnostics", help="Rerun matched diagnostic operations")
    model_selection = commands.add_parser("model_selection", help="Rerun matched scoring and model selection")
    utilities = commands.add_parser("utilities", help="Rerun matched standalone utilities")
    aom_pop = commands.add_parser("aom_pop", help="Rerun AOM comparisons with independent references")
    for mode in (utilities, aom_pop):
        mode.add_argument("--source", type=Path, required=True, help="Root of the verified fixture archives")
    for mode in (models, preprocessing, diagnostics, model_selection):
        mode.add_argument("--manifest", type=Path, action="append", default=[])
        mode.add_argument("--manifest-dir", type=Path)
    for mode in (
        augmentation, filters, splitters, preprocessing, selection, models,
        diagnostics, utilities, model_selection, aom_pop,
    ):
        mode.add_argument("--build", type=Path, default=root / "build/dev-release")
        mode.add_argument("--python", type=lambda path: Path(path).absolute(), default=Path(sys.executable))
        mode.add_argument("--sdk-source", type=lambda path: Path(path).resolve())
        mode.add_argument("--fitpack-python", type=Path)
        mode.add_argument("--out", type=Path, required=True)
        mode.add_argument("--mode", choices=("both", "cli", "sdk"), default="both")
        mode.add_argument("--method", action="append", default=[])
        mode.add_argument("--cli-samples", type=int, default=30)
        mode.add_argument("--sdk-samples", type=int, default=5)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.evidence), indent=2, sort_keys=True))
    elif args.command == "record":
        record_review(args.receipt, args.evidence)
    elif args.command == "preview":
        update_preview(args, root)
    else:
        measure_category(args, root)


if __name__ == "__main__":
    main()
