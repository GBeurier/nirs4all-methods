"""Measure the catalog mixup law from both outputs of the standalone C++ probe."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import kstest

from benchmarks.cross_binding import spectral_estimator_probe as native_probe
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array

SEED = 921
DRAW_SEEDS = tuple(range(16))
ALPHA = 1.8
RTOL = 2e-13
ATOL = 2e-12
KS_LIMIT = 0.075


def nonself_neighbors(x: np.ndarray, count: int) -> np.ndarray:
    squared = cdist(x, x, metric="sqeuclidean")
    ordered = np.argsort(squared, axis=1, kind="stable")
    eligible = ordered[ordered != np.arange(len(x))[:, None]].reshape(len(x), len(x) - 1)
    return eligible[:, :count]


def assess(
    x: np.ndarray, y: np.ndarray, output: np.ndarray, neighbors: int | None
) -> dict:
    """Check affine pairing, partner admissibility and the theoretical beta law."""
    rows = np.arange(len(x))
    k_nearest = nonself_neighbors(x, neighbors) if neighbors is not None else None

    weights = []
    worst_x = worst_y = 0.0
    violations = 0
    for result in output:
        X_mix = result[:, : x.shape[1]]
        Y_mix = result[:, x.shape[1] :]
        weight = Y_mix[rows, rows]
        partner = np.argmax(Y_mix - weight[:, None] * y, axis=1)
        partner[weight == 1] = rows[weight == 1]
        violations += int(np.count_nonzero((weight < 0) | (weight > 1)))
        if k_nearest is None:
            violations += int(np.count_nonzero(np.sort(partner) != rows))
        else:
            violations += int(
                np.count_nonzero(~(partner[:, None] == k_nearest).any(axis=1))
            )
        weight = weight[:, None]
        expected_x = weight * x + (1 - weight) * x[partner]
        expected_y = weight * y + (1 - weight) * y[partner]
        worst_x = max(
            worst_x,
            float(
                np.max(np.abs(X_mix - expected_x) / (ATOL + RTOL * np.abs(expected_x)))
            ),
        )
        worst_y = max(
            worst_y,
            float(
                np.max(np.abs(Y_mix - expected_y) / (ATOL + RTOL * np.abs(expected_y)))
            ),
        )
        weights.extend(weight[partner != rows, 0])

    statistic = float(kstest(weights, "beta", args=(ALPHA, ALPHA)).statistic)
    return {
        "partner_violations": violations,
        "max_feature_tolerance_fraction": worst_x,
        "max_target_tolerance_fraction": worst_y,
        "non_self_weight_count": len(weights),
        "beta_ks_statistic": statistic,
        "status": "pass"
        if violations == 0
        and worst_x <= 1
        and worst_y <= 1
        and len(weights) > 800
        and statistic < KS_LIMIT
        else "fail",
    }


def main() -> int:
    from n4m import version as n4m_version
    from n4m._ffi import lib, library_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    library = Path(library_path()).resolve()
    probe = native_probe.find_probe(library)
    revision = ctypes.string_at(lib.n4m_get_git_revision()).decode()
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    if revision != source:
        raise RuntimeError("The standalone probe must load the current source revision")

    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(53, 11)) * np.geomspace(1, 4, 53)[:, None]
    x[1] = x[0]
    y = np.eye(len(x))
    scenarios = []
    for neighbors in (None, 1, 2, 5):
        method = (
            "augmentation.mixup.mixup"
            if neighbors is None
            else "augmentation.mixup.local_mixup"
        )
        params = {"alpha": ALPHA}
        if neighbors is not None:
            params["k_neighbors"] = neighbors
        outputs = []
        timings = []
        for seed in DRAW_SEEDS:
            result, elapsed = native_probe.probe_transform(
                probe,
                library,
                revision,
                n4m_version(),
                method,
                {**params, "seed": seed},
                x,
                x,
                y,
                None,
                False,
            )
            outputs.append(result)
            timings.append(elapsed)
        output = np.stack(outputs)
        scenarios.append(
            {
                "method": method,
                "parameters": params,
                "native_output_X_then_Y": store_array(args.out, output),
                "native_timings_ms": timings,
                "comparison": assess(x, y, output, neighbors),
            }
        )
    payload = {
        "schema_version": 1,
        "release_sha": revision,
        "source_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO)
        ),
        "measurement_source_sha256": digest(Path(__file__).read_bytes()),
        "native_probe_source_sha256": digest(native_probe.SOURCE.read_bytes()),
        "native_probe_sha256": digest(probe.read_bytes()),
        "native_library_sha256": digest(library.read_bytes()),
        "native_symbol": native_probe.transform_symbol(
            scenarios[0]["method"], {"y": True}
        ),
        "reference_symbol": "SciPy beta KS and Euclidean nearest neighbors; independent affine equations",
        "reference_versions": {
            package: version(package) for package in ("numpy", "scipy")
        },
        "data_seed": SEED,
        "draw_seeds": DRAW_SEEDS,
        "thresholds": {"rtol": RTOL, "atol": ATOL, "beta_ks": KS_LIMIT},
        "inputs": {"X": store_array(args.out, x), "y": store_array(args.out, y)},
        "scenarios": scenarios,
    }
    (args.out / "mixup-law-v1.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    for row in scenarios:
        print(row["method"], row["parameters"], row["comparison"])
    return int(any(row["comparison"]["status"] != "pass" for row in scenarios))


if __name__ == "__main__":
    raise SystemExit(main())
