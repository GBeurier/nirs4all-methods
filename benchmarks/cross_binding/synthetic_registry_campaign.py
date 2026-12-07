"""Measure the live Methods registry on a crossed set of synthetic chemometric data."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.orchestrator import load_existing_records
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.cross_binding.qualify_predict import REPO
from benchmarks.cross_binding.registry_evidence import attribute_catalog_ids, export

PROFILE = "synthetic-registry-factorial-v1"
REPORT = "synthetic-registry-evidence-v1.json"
SHAPES = {"tall": (96, 24), "square": (48, 48), "wide": (32, 96)}
DISTRIBUTIONS = ("normal", "student_t", "latent_reflectance")
DEFAULT_SEED = 24570
REQUESTED_COMPONENTS = 5


@dataclass(frozen=True)
class Case:
    shape: str
    distribution: str
    units: str = "base"
    scale: float = 1.0
    offset: float = 0.0

    @property
    def name(self) -> str:
        suffix = "" if self.units == "base" else f"-{self.units}"
        return f"{self.shape}-{self.distribution.replace('_', '-')}{suffix}"

    def scenario(self, seed: int) -> Scenario:
        rows, features = SHAPES[self.shape]
        return Scenario(
            self.name,
            "registry",
            rows,
            features,
            1,
            REQUESTED_COMPONENTS,
            self.distribution,
            seed,
            input_scale=self.scale,
            input_offset=self.offset,
        )


CASES = (
    *(
        Case(shape, distribution)
        for shape, distribution in product(SHAPES, DISTRIBUTIONS)
    ),
    Case("tall", "normal", "small", scale=0.01),
    Case("tall", "normal", "large", scale=100.0),
    Case("tall", "normal", "offset", offset=500.0),
)


def stage_inputs(case: Case, directory: Path, seed: int, runs: int) -> None:
    """Stage exact shared arrays in the CSV shape expected by the live drivers."""
    directory.mkdir(parents=True)
    for dataset_seed in range(seed, seed + runs):
        profile = case.scenario(dataset_seed)
        arrays = generate(profile)
        matrix = np.hstack((arrays["x_train"], arrays["y_train"]))
        header = ",".join([*(f"x{i}" for i in range(profile.features)), "y"])
        path = (
            directory
            / f"data_{profile.train_rows}x{profile.features}_seed{dataset_seed}.csv"
        )
        np.savetxt(path, matrix, delimiter=",", header=header, comments="", fmt="%.17g")


def run_case(case: Case, args: argparse.Namespace) -> list[dict]:
    scenario = case.scenario(args.seed)
    run_dir = args.out / "raw" / case.name
    data_dir = run_dir / "data"
    stage_inputs(case, data_dir, args.seed, args.runs)
    csv_path = run_dir / "cells.csv"
    command = [
        sys.executable,
        "-u",
        "-m",
        "benchmarks.cross_binding.orchestrator",
        "--algorithms",
        "all",
        "--registry-cells",
        "--registry-shape",
        f"{scenario.train_rows}x{scenario.features}",
        "--canonical-pls4all-only",
        "--reference-backends",
        "registry",
        "--live-reference-only",
        "--n-runs",
        str(args.runs),
        "--n-components",
        str(scenario.components),
        "--seed-base",
        str(args.seed),
        "--workers",
        str(args.workers),
        "--threads",
        "1",
        "--libn4m-build",
        "dev-release",
        "--timeout",
        str(args.timeout),
        "--out-csv",
        str(csv_path),
    ]
    log_path = run_dir / "execution.log"
    with log_path.open("w") as log:
        result = subprocess.run(
            command,
            cwd=REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "N4M_BENCH_DATA_DIR": str(data_dir)},
        )
    if result.returncode:
        raise RuntimeError(f"{case.name}: registry execution exited with code {result.returncode}. See {log_path}")
    recorded = load_existing_records(csv_path)
    rows = export(
        recorded,
        args.out,
        args.seed,
        data_dir=data_dir,
        scenario={
            "id": f"{case.name}-seed{args.seed}-v1",
            "rows": scenario.train_rows,
            "features": scenario.features,
            "seed": args.seed,
            "distribution": scenario.distribution,
            "shape": case.shape,
            "input_scale": scenario.input_scale,
            "input_offset": scenario.input_offset,
            "requested_components": scenario.components,
            "generator": "prediction synthetic data v1, PCG64",
            "fit_scope": "same rows for fit and reported output",
            "target_policy": "the scalar target is unchanged in unit controls; registry sidecars use the scenario inputs",
            "timing_seed_range": [args.seed, args.seed + args.runs - 1],
        },
    )
    attribute_catalog_ids(rows, args.crosswalk)
    print(
        f"{case.name}: {dict(Counter(cell['status'] for cell in rows.values()))}",
        flush=True,
    )
    return list(rows.values())


def write_report(args: argparse.Namespace, cells: list[dict], state: str) -> None:
    report = {
        "schema_version": 1,
        "profile": PROFILE,
        "release_sha": args.revision,
        "source_dirty": args.source_dirty,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            **execution_host(),
            "python": platform.python_version(),
            "threads_per_cell": 1,
            "concurrent_cells": args.workers,
        },
        "status": state,
        "planned_cases": args.case or [case.name for case in CASES],
        "cells": cells,
    }
    path = args.out / REPORT
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", choices=[case.name for case in CASES]
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--timeout", type=int, default=900,
        help="Per-driver deadline in seconds, including wide IRIV sampling and timing repeats.",
    )
    args = parser.parse_args()
    if min(args.runs, args.workers, args.timeout) < 1:
        parser.error("--runs, --workers and --timeout must be positive")
    if args.seed < 0 or args.seed + args.runs > 2**32:
        parser.error("Dataset seeds must fit in an unsigned 32-bit integer.")
    args.out = args.out.resolve()
    args.revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    args.source_dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / REPORT).exists():
        parser.error(
            "Choose a fresh output directory for the completed or interrupted report."
        )
    cells = []
    cases = [case for case in CASES if args.case is None or case.name in args.case]
    for case in cases:
        cells.extend(run_case(case, args))
        write_report(args, cells, "incomplete")
    write_report(args, cells, "complete")
    return int(any(cell["status"] in {"missing_native", "native_error"} for cell in cells))


if __name__ == "__main__":
    raise SystemExit(main())
