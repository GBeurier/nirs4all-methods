# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the published-reference adapters of the models and diagnostics lane.

    python -m benchmarks.cross_binding.model_references.run \
        --library build/dev-release/cpp/src/libn4m.so --out <dir> [--only method,...]

Each cell fits or evaluates the native method through the n4m C ABI and the
published reference on the same inputs, then compares the named outputs at
atol 1e-12 + rtol 1e-10. Exit status 1 when a primary cell is outside budget or
errored; secondaries are measured and never change the status.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.cross_binding.model_references.common import ATOL, REPO, RTOL, run_case

FAMILIES = (
    "multiplicity",
    "pls",
    "multiblock",
    "heads",
    "diagnostics",
    "sparse_local",
    "stock_latent",
    "tensor",
    "opls",
    "press",
    "snv",
    "missing_nipals",
    "ari",
    "rolling_ball",
    "kneen_pascal",
    "vip_spa",
    "spectral_augmentation",
    "metrics",
)
ARTIFACT = "model-references-v1.json"


def all_cases(only: set[str]):
    for family in FAMILIES:
        module = importlib.import_module(
            f"benchmarks.cross_binding.model_references.{family}"
        )
        for case in module.cases():
            if not only or case.method in only:
                yield case


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="comma-separated method ids")
    args = parser.parse_args(argv)
    os.environ["N4M_LIB_PATH"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))
    only = {m for m in args.only.split(",") if m}
    cells = [run_case(case) for case in all_cases(only)]
    for cell in cells:
        print(
            f"{cell['status']:8s} {cell['role']:9s} {cell['id']}  "
            f"abs={cell.get('max_abs_diff', float('nan')):.2e} {cell.get('error', cell.get('reason', ''))}"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    artifact = {
        "schema_version": 1,
        "profile": "model-references-v1",
        "source_revision": revision,
        "library": str(args.library.resolve()),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ARTIFACT).write_text(
        json.dumps(artifact, indent=2, allow_nan=False) + "\n"
    )
    print(args.out / ARTIFACT)
    return int(
        any(
            c["role"] in ("primary", "candidate")
            and c["status"] not in ("within", "warning", "skipped", "outside-domain")
            for c in cells
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
