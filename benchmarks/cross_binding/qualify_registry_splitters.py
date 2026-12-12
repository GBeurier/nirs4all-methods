"""Measure standalone splitters against their declared independent references."""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import subprocess
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import KBinsDiscretizer
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.qualification_scenarios import geometric_scales
from benchmarks.cross_binding.qualify_predict import (
    REFERENCE_VERSIONS,
    REPO,
    digest,
    store_array,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    SOURCE,
    find_probe,
    probe_transform,
)
from benchmarks.parity_timing.registry import R_ENV, R_PACKAGE_VERSIONS, RSCRIPT

ARTIFACT = "registry-splitter-evidence-v1.json"
PROFILE = "direct-c-abi-registry-splitters-v1"
SYMBOLS = [
    "n4m_procedure_run",
    "n4m_method_result_get_n_folds",
    "n4m_method_result_get_fold",
]
EDGE = {
    "left": "native_c_abi",
    "right": "reference",
    "metric": "elementwise_allclose",
    "rtol": 0.0,
    "atol": 0.0,
}
R_PINS = {"prospectr": "0.2.8", "twinning": "1.1", "base": "4.3.3"}
REF_VERSIONS = {
    "scikit-learn": REFERENCE_VERSIONS,
    "scipy": REFERENCE_VERSIONS,
    "prospectr": {"R": R_PINS["base"], "prospectr": R_PINS["prospectr"]},
    "twinning": {"R": R_PINS["base"], "twinning": R_PINS["twinning"]},
}
REFUSAL_PARAMS = {
    "splitters.kennard_stone": {"test_size": 0.25, "n_train": 3},
    "splitters.split_splitter": {"test_size": 1e-310},
}
REFS = {
    "kbins_stratified": (
        "sklearn KBinsDiscretizer and StratifiedShuffleSplit",
        "scikit-learn",
        "independent_split_v1",
    ),
    "kennard_stone": (
        "prospectr::kenStone with canonicalized initial pair",
        "prospectr",
        "prospectr_euclidean_v1",
    ),
    "kmeans": (
        "sklearn KMeans Lloyd with shared starting centroids",
        "scikit-learn",
        "sklearn_lloyd_shared_initialization_v1",
    ),
    "split_splitter": (
        "twinning::twin with shared starting row",
        "twinning",
        "r_twinning_shared_start_v1",
    ),
    "spxy": (
        "SciPy cdist with independent greedy maximin allocation",
        "scipy",
        "independent_split_v1",
    ),
}


@dataclass(frozen=True)
class Case:
    method: str
    label: str
    x: np.ndarray
    params: dict
    reference: Callable
    y: np.ndarray | None = None

    @property
    def id(self) -> str:
        return f"splitters.{self.method}/{self.label}"

    @property
    def inputs(self) -> dict[str, np.ndarray]:
        return {"X": self.x} if self.y is None else {"X": self.x, "Y": self.y}


def r_indices(x: np.ndarray, code: str, *args: int) -> list[np.ndarray]:
    source = io.StringIO()
    np.savetxt(source, x, delimiter=",")
    output = subprocess.run(
        [RSCRIPT, "--vanilla", "-e", code, *map(str, args)],
        input=source.getvalue(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
        env=R_ENV,
    )
    return [
        np.fromstring(line, sep=" ", dtype=np.int64)
        for line in output.stdout.splitlines()
    ]


def kennard_stone(x: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    train, test = r_indices(
        x,
        """
        x <- as.matrix(read.csv(file('stdin'), header=FALSE))
        split <- prospectr::kenStone(x, k=as.integer(commandArgs(TRUE)[1]), metric='euclid',
                                    .center=FALSE, .scale=FALSE)
        cat(paste(split$model - 1L, collapse=' '), '\\n', sep='')
        cat(paste(split$test - 1L, collapse=' '), '\\n', sep='')
        """,
        count,
    )
    train[:2] = np.sort(train[:2])
    return train, test


def twinning(x: np.ndarray, ratio: float, start: int) -> tuple[np.ndarray, np.ndarray]:
    (test,) = r_indices(
        x,
        """
        args <- as.integer(commandArgs(TRUE))
        x <- as.matrix(read.csv(file('stdin'), header=FALSE))
        cat(twinning::twin(x, r=args[1], u1=args[2]) - 1L, sep=' ')
        """,
        round(1.0 / ratio),
        start + 1,
    )
    return np.setdiff1d(np.arange(len(x)), test), test


def sklearn_kmeans(
    x: np.ndarray, count: int, seed: int, *, limit_threads: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    draws = np.random.default_rng(seed).random(count)
    choices = [int(draws[0] * len(x))]
    for draw in draws[1:]:
        squared = cdist(x, x[choices], metric="sqeuclidean").min(axis=1)
        choices.append(int(np.searchsorted(squared.cumsum(), draw * squared.sum())))
    if len(set(choices)) != count:
        raise ValueError("Invalid shared centroid initialization")
    model = KMeans(
        n_clusters=count,
        init=x[choices],
        n_init=1,
        algorithm="lloyd",
        tol=0.0,
        max_iter=100,
    )
    with threadpool_limits(limits=1) if limit_threads else nullcontext():
        model.fit(x)
    train = np.unique(
        cdist(model.cluster_centers_, x, metric="sqeuclidean").argmin(axis=1)
    )
    return train, np.setdiff1d(np.arange(len(x)), train)


def sklearn_kbins(
    x: np.ndarray, y: np.ndarray, strategy: str, seed: int, *, quantile_method: str | None = None
):
    bins = KBinsDiscretizer(
        n_bins=3, encode="ordinal", strategy=strategy, subsample=None
    )
    if quantile_method is not None:
        # scikit-learn 1.4.2 uses linear percentiles without a quantile_method parameter.
        if "quantile_method" in bins.get_params(deep=False):
            bins.set_params(quantile_method=quantile_method)
        elif quantile_method != "linear":
            raise ValueError("This scikit-learn version supports only linear quantiles for binning")
    strata = bins.fit_transform(y).ravel()
    return next(
        StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(
            x, strata
        )
    )


def scipy_spxy(x: np.ndarray, y: np.ndarray, fraction: float):
    x_dist, y_dist = cdist(x, x), cdist(y, y)
    combined = x_dist / x_dist.max() + y_dist / y_dist.max()
    train = list(np.unravel_index(combined.argmax(), combined.shape))
    remaining = set(range(len(x))) - set(train)
    target_count = len(x) - int(np.ceil(len(x) * fraction))
    while len(train) < target_count:
        index = max(remaining, key=lambda row: combined[row, train].min())
        train.append(index)
        remaining.remove(index)
    return train, sorted(remaining)


def cases() -> Iterator[Case]:
    for (n, p), distribution in product(
        [(40, 8), (20, 20), (9, 60)], ("normal", "student", "reflectance")
    ):
        rng = np.random.default_rng(413)
        shape = (n, p)
        if distribution == "normal":
            x = rng.normal(size=shape)
        elif distribution == "student":
            x = 0.01 * rng.standard_t(3, size=shape) + 500
        else:
            wavelength = np.linspace(0.0, 1.0, p)
            bands = np.exp(-(((wavelength - np.array([[0.3], [0.7]])) / 0.15) ** 2))
            x = 0.6 - rng.uniform(0.01, 0.2, size=(n, 2)) @ bands
            x += rng.normal(0.0, 0.002, size=shape)
        for count in (3, n - 2):
            yield Case(
                "kennard_stone",
                f"{distribution}/{n}x{p}/train{count}",
                x,
                {"n_train": count},
                lambda x=x, count=count: kennard_stone(x, count),
            )

    # twinning::twin takes an integer reciprocal r and selects ceil(n / r)
    # rows; at these ratios that is the native ceil(test_size * n).
    for (n, p), ratio, seed in product(
        [(48, 8), (25, 25), (13, 46)], (0.25, 0.5), (0, 1)
    ):
        rng = np.random.default_rng(413 * n + p)
        shape = (n, p)
        if p < n:
            x = rng.normal(size=shape)
        elif p == n:
            x = 35 + 0.01 * rng.standard_t(4, size=shape)
        else:
            wavelengths = np.linspace(0, 1, p)
            x = 0.5 - rng.uniform(0.01, 0.15, size=(n, 1)) * np.exp(
                -(((wavelengths - 0.25) / 0.1) ** 2)
            )
            x += rng.normal(0, 0.002, size=shape)
        start = int(np.random.default_rng(seed).random() * n)
        yield Case(
            "split_splitter",
            f"{n}x{p}/ratio{ratio}/seed{seed}",
            x,
            {"test_size": ratio, "seed": seed},
            lambda x=x, ratio=ratio, start=start: twinning(x, ratio, start),
        )

    for (n, p, count), seed in product([(53, 8, 3), (28, 28, 5), (21, 53, 2)], (1, 17)):
        rng = np.random.default_rng(374)
        centers = rng.normal(scale=30, size=(count, p))
        x = (
            centers[rng.permutation(np.arange(n) % count)]
            + rng.standard_t(4, size=(n, p)) * 0.2
        )
        yield Case(
            "kmeans",
            f"{n}x{p}/clusters{count}/seed{seed}",
            x,
            {"test_size": (n - count - 0.25) / n, "seed": seed, "max_iter": 100},
            lambda x=x, count=count, seed=seed: sklearn_kmeans(x, count, seed),
        )

    for n, strategy, seed in product((20, 33, 72), ("uniform", "quantile"), (0, 73)):
        rng = np.random.default_rng(227)
        y = (500 + rng.permutation(np.linspace(0.0, 1.0, n)) ** 1.4).reshape(-1, 1)
        x = np.zeros_like(y)
        yield Case(
            "kbins_stratified",
            f"{n}/{strategy}/seed{seed}",
            x,
            {"test_size": 0.25, "n_bins": 3, "strategy": strategy, "seed": seed},
            lambda x=x, y=y, strategy=strategy, seed=seed: sklearn_kbins(
                x, y, strategy, seed
            ),
            y,
        )

    for (n, p), ratio in product([(52, 8), (24, 24), (13, 48)], (0.2, 0.4)):
        rng = np.random.default_rng(413)
        x = rng.standard_t(4, size=(n, p)) * geometric_scales("spxy", p) + 35.0
        y = np.column_stack((x[:, 2] + rng.normal(size=n), rng.normal(size=n)))
        yield Case(
            "spxy",
            f"{n}x{p}/ratio{ratio}",
            x,
            {"test_size": ratio},
            lambda x=x, y=y, ratio=ratio: scipy_spxy(x, y, ratio),
            y,
        )


def source_hashes() -> dict:
    paths = (Path(__file__).resolve(), SOURCE)
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes()) for path in paths
    }


def split_output(values: np.ndarray, rows: int) -> np.ndarray:
    if values.shape != (1, rows + 1) or not np.isfinite(values).all():
        raise ValueError("invalid length-prefixed split values")
    indices = values.astype(np.int64)
    if (
        not np.array_equal(values, indices)
        or not 1 <= indices[0, 0] < rows
        or not np.array_equal(np.sort(indices[0, 1:]), np.arange(rows))
    ):
        raise ValueError("split indices must partition the ordered input")
    return indices


def run_case(
    case: Case,
    out: Path,
    probe: Path,
    library: Path,
    revision: str,
    version: str,
    sha: str,
    versions: dict,
) -> dict:
    name, package, profile = REFS[case.method]
    native = {
        "language": "C++",
        "kind": "standalone_c_abi",
        "symbols": SYMBOLS,
        "library_revision": revision,
        "library_sha256": sha,
    }
    ref = {
        "language": "R" if package in R_PINS else "Python",
        "kind": "external",
        "implementation": name,
        "library": package,
        "versions": versions[package],
    }
    row = {
        "method": f"splitters.{case.method}",
        "operation": "split",
        "profile_id": profile,
        "source_kind": "independent_reference",
        "canonical_reference": "reference",
        "scenario": {
            "id": case.id,
            "parameters": case.params,
            "inputs": {
                name: store_array(out, values) for name, values in case.inputs.items()
            },
        },
        "operands": {"native_c_abi": native, "reference": ref},
    }
    try:
        split, elapsed = probe_transform(
            probe,
            library,
            revision,
            version,
            row["method"],
            case.params,
            case.x,
            None,
            case.y,
            None,
            False,
            threads=1,
            role="split",
        )
        actual = split_output(split, len(case.x))
        native.update(
            status="measured",
            output=store_array(out, actual),
            split_ms=elapsed,
            out_of_range_fold_status="N4M_ERR_INVALID_ARGUMENT",
        )
        train, test = case.reference()
        expected = split_output(
            np.array([[len(train), *train, *test]], dtype=np.int64), len(case.x)
        )
        ref.update(status="measured", output=store_array(out, expected))
        mismatches = int(np.count_nonzero(actual[0, 1:] != expected[0, 1:]))
        status = (
            "pass"
            if mismatches == 0 and actual[0, 0] == expected[0, 0]
            else "divergence"
        )
        return {
            **row,
            "status": status,
            "index_mismatches": mismatches,
            "comparisons": [{**EDGE, "status": status}],
        }
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return {
            **row,
            "status": "error",
            "reason": getattr(error, "stderr", None) or str(error),
        }


def input_refusals(
    probe: Path, library: Path, revision: str, version: str, out: Path
) -> list[dict]:
    x = np.arange(12.0).reshape(-1, 1)
    refusals = []
    for identifier, params in REFUSAL_PARAMS.items():
        reason, code = "", 0
        try:
            probe_transform(
                probe,
                library,
                revision,
                version,
                identifier,
                params,
                x,
                None,
                None,
                None,
                False,
                threads=1,
                role="split",
            )
        except subprocess.CalledProcessError as error:
            reason, code = error.stderr.strip(), error.returncode
        refusals.append(
            {
                "method": identifier,
                "input": store_array(out, x),
                "parameters": params,
                "returncode": code,
                "reason": reason,
                "expected_abi_status": "N4M_ERR_INVALID_ARGUMENT",
                "status": "pass"
                if code == 1
                and reason.startswith("n4m_procedure_run returned status 1:")
                else "fail",
            }
        )
    return refusals


SIZE_ROWS = (13, 25, 48, 186, 525)
SIZE_RATIOS = (0.2, 0.25, 0.3, 1 / 3, 0.34, 0.4, 0.45, 0.49, 0.5, 1 / 93, 1 / 75)


def split_splitter_sizes(
    probe: Path, library: Path, revision: str, version: str, out: Path
) -> list[dict]:
    """SPlit holds ceil(test_size * n) test rows, as sklearn train_test_split."""
    from sklearn.model_selection import train_test_split

    checks = []
    for rows, ratio in product(SIZE_ROWS, SIZE_RATIOS):
        grid = np.arange(rows, dtype=float)
        x = np.column_stack((np.sin(0.37 * grid), np.cos(1.13 * grid)))
        _, expected = train_test_split(np.arange(rows), test_size=ratio, random_state=0)
        if not 2 <= len(expected) <= (rows + 1) // 2:
            continue  # outside the twinning domain: refused, checked below
        try:
            split, _ = probe_transform(
                probe,
                library,
                revision,
                version,
                "splitters.split_splitter",
                {"test_size": ratio, "seed": 0},
                x,
                None,
                None,
                None,
                False,
                threads=1,
                role="split",
            )
            actual = split_output(split, rows)
            n_test = rows - int(actual[0, 0])
            reason = None
        except subprocess.CalledProcessError as error:
            n_test, reason = None, error.stderr.strip()
        checks.append(
            {
                "method": "splitters.split_splitter",
                "rows": rows,
                "test_size": ratio,
                "input": store_array(out, x),
                "native_n_test": n_test,
                "reference": f"sklearn.model_selection.train_test_split "
                f"{REFERENCE_VERSIONS['scikit-learn']}",
                "reference_n_test": len(expected),
                **({"reason": reason} if reason else {}),
                "status": "pass" if n_test == len(expected) else "divergence",
            }
        )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    library = args.library.resolve()
    probe = find_probe(library)
    loaded, revision, version, *build = subprocess.check_output(
        [probe, "--identity"], text=True, timeout=30
    ).splitlines()
    git = ["git", "-C", str(REPO)]
    if (
        library != Path(loaded).resolve()
        or revision
        != subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    ):
        parser.error("The loaded build must identify the checkout revision")
    pins = {name: importlib.metadata.version(name) for name in REFERENCE_VERSIONS}
    if pins != REFERENCE_VERSIONS or any(
        R_PACKAGE_VERSIONS.get(name) != pin for name, pin in R_PINS.items()
    ):
        parser.error("The reference environments do not match the catalog pins")
    sha = digest(library.read_bytes())
    rows = [
        run_case(case, args.out, probe, library, revision, version, sha, REF_VERSIONS)
        for case in cases()
    ]
    refusals = input_refusals(probe, library, revision, version, args.out)
    sizes = split_splitter_sizes(probe, library, revision, version, args.out)
    artifact = {
        "schema_version": 1,
        "profile": PROFILE,
        "release_sha": revision,
        "source_dirty": bool(subprocess.check_output([*git, "status", "--porcelain"])),
        "source_sha256": source_hashes(),
        "native_build": {
            "version": version,
            "build_info": "\n".join(build).strip(),
            "threads": 1,
            "library": str(library),
            "library_sha256": sha,
            "binary": str(probe),
            "binary_sha256": digest(probe.read_bytes()),
        },
        "cells": rows,
        "input_refusals": refusals,
        "test_size_checks": sizes,
    }
    path = args.out / ARTIFACT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(path)
    return int(any(row["status"] != "pass" for row in [*rows, *refusals, *sizes]))


if __name__ == "__main__":
    raise SystemExit(main())
