"""Compare the public-role suite across four locally compiled CPU builds."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_predict import REPO, digest
from benchmarks.cross_binding.registry_variant_evidence import CAPABILITIES

ARTIFACT = "role-cpu-builds-evidence-v1.json"
CONFIG_KEYS = {"method_id", "fit_inputs", "params", "y", "x", "inputs", "n4me_base64"}
ATOL = 1e-12
RTOL = 1e-10


def emit() -> None:
    import n4m
    from n4m._ffi import lib, library_path

    from scripts.generate_estimator_fixtures import build_fixture

    lib.n4m_get_git_revision.restype = ctypes.c_char_p
    identity = {
        "revision": lib.n4m_get_git_revision().decode(),
        "capabilities": n4m.build_info(),
        "version": n4m.version(),
        "library_sha256": digest(Path(library_path()).read_bytes()),
        "role_fixture_sha256": digest(
            (REPO / "scripts/generate_estimator_fixtures.py").read_bytes()
        ),
    }
    fixture = build_fixture()
    for case in fixture["cases"]:
        case.pop("n4me_base64")
    print(json.dumps({"identity": identity, "fixture": fixture}, allow_nan=False))


def fields(case):
    """Keep every observed field and use its declared shape rather than padding."""
    for key, value in case.items():
        if key in CONFIG_KEYS:
            continue
        if isinstance(value, dict):
            yield from ((f"{key}.{name}", array) for name, array in value.items())
        else:
            yield key, value


def compare(expected, measured):
    baseline = expected["fixture"]
    candidate = measured["fixture"]
    cases = {
        case["method_id"]: case
        for role in ("cases", "procedures")
        for case in baseline[role]
    }
    actual = {
        case["method_id"]: case
        for role in ("cases", "procedures")
        for case in candidate[role]
    }
    data = baseline.keys() - {"cases", "procedures"}
    if cases.keys() != actual.keys() or any(
        baseline[key] != candidate[key] for key in data
    ):
        raise ValueError(
            "The CPU builds produced different input or method inventories"
        )
    for method, case in sorted(cases.items()):
        expected_fields = dict(fields(case))
        actual_fields = dict(fields(actual[method]))
        parameters = CONFIG_KEYS - {"n4me_base64"}
        if (
            any(case.get(key) != actual[method].get(key) for key in parameters)
            or expected_fields.keys() != actual_fields.keys()
        ):
            raise ValueError(f"{method}: CPU build parameters or output fields differ")
        deltas = []
        for field, lhs in sorted(expected_fields.items()):
            rhs = actual_fields[field]
            if field == "folds":
                lhs, rhs = (
                    [value for fold in lhs for part in fold for value in part],
                    [value for fold in rhs for part in fold for value in part],
                )
                if expected_fields[field] != actual_fields[field]:
                    deltas.append(
                        {"field": field, "status": "fail", "different_partitions": True}
                    )
                    continue
            a, b = np.asarray(lhs), np.asarray(rhs)
            if a.shape != b.shape:
                deltas.append(
                    {"field": field, "status": "fail", "shape_mismatch": True}
                )
                continue
            if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
                deltas.append(
                    {"field": field, "status": "pass" if lhs == rhs else "fail"}
                )
                continue
            exact = (
                a.dtype.kind in "biu"
                and b.dtype.kind in "biu"
                or field
                in {
                    "mask",
                    "folds",
                    "classes",
                    "predict_labels",
                    "selected_indices",
                }
            )
            atol, rtol = (0.0, 0.0) if exact else (ATOL, RTOL)
            a, b = a.astype(float), b.astype(float)
            delta = float(np.max(np.abs(b - a), initial=0.0))
            deltas.append(
                {
                    "field": field,
                    "status": "pass"
                    if np.allclose(b, a, rtol=rtol, atol=atol)
                    else "fail",
                    "rtol": rtol,
                    "atol": atol,
                    "max_absolute_difference": delta,
                }
            )
        yield method, deltas


def collect(build_root, out, revision):
    out.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    for preset, (blas, openmp) in CAPABILITIES.items():
        path = (build_root / preset / "cpp/src/libn4m.so").resolve(strict=True)
        env = {
            **os.environ,
            "N4M_LIB_PATH": str(path),
            "N4M_LIBRARY_PATH": str(path),
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2" if openmp else "1",
            "PYTHONPATH": os.pathsep.join(
                (str(REPO / "bindings/python/src"), str(REPO))
            ),
        }
        raw = subprocess.check_output(
            [sys.executable, "-m", __spec__.name, "--emit"], cwd=REPO, env=env
        )
        item = json.loads(raw)
        identity = item["identity"]
        if (
            identity["revision"] != revision
            or identity["library_sha256"] != digest(path.read_bytes())
            or not identity["capabilities"].endswith(
                f";blas={blas};openmp={openmp};cuda=0"
            )
        ):
            raise ValueError(
                f"{preset}: wrong loaded CPU library or recorded capabilities"
            )
        (out / f"{preset}.json").write_bytes(raw)
        fixtures[preset] = {"sha256": digest(raw), **identity}
    return fixtures


def summarize(out, fixtures, revision):
    if fixtures.keys() != CAPABILITIES.keys():
        raise ValueError("Missing or unknown CPU builds")
    measured = {}
    for preset, provenance in fixtures.items():
        raw = (out / f"{preset}.json").read_bytes()
        if digest(raw) != provenance["sha256"]:
            raise ValueError(f"{preset}: raw fixture digest mismatch")
        measured[preset] = json.loads(raw)
        blas, openmp = CAPABILITIES[preset]
        identity = measured[preset]["identity"]
        if (
            identity
            != {key: value for key, value in provenance.items() if key != "sha256"}
            or identity["revision"] != revision
            or not identity["capabilities"].endswith(
                f";blas={blas};openmp={openmp};cuda=0"
            )
        ):
            raise ValueError(
                f"{preset}: raw fixture identity does not match the requested build"
            )
    baseline = measured.pop("dev-release")
    methods = {}
    for preset, item in measured.items():
        for method, fields in compare(baseline, item):
            methods.setdefault(method, {})[preset] = {
                "fields": fields,
                "status": "pass"
                if fields and all(field["status"] == "pass" for field in fields)
                else "fail",
            }
    return {
        "schema_version": 1,
        "release_sha": revision,
        "fixtures": fixtures,
        "methods": methods,
        "status": "pass"
        if all(
            build["status"] == "pass"
            for builds in methods.values()
            for build in builds.values()
        )
        else "fail",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--build-root", type=Path, default=REPO / "build")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    if args.emit:
        emit()
        return 0
    if args.out is None or args.revision is None:
        parser.error("--out and --revision are required")
    fixtures = collect(args.build_root, args.out, args.revision)
    report = summarize(args.out, fixtures, args.revision)
    (args.out / ARTIFACT).write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"CPU build comparisons: {len(report['methods'])} methods, {report['status']}"
    )
    return int(report["status"] == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
