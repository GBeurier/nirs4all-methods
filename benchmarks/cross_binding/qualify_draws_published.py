# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify stochastic methods by draw injection against published implementations.

The exemplars of the generic `draws` fit input (ABI 2.29) outside the
selectors: an augmentation, a permutation test and an ensemble. Each
reference runs with its random calls recorded; the records become the native
`draws` input, so both sides consume the same draws and their outputs must
agree within atol 1e-12 + rtol 1e-10.

* augmentation.noise.gaussian_noise: nirs4all 1.6.1
  ``GaussianAdditiveNoise`` (numpy ``Generator``; its ``normal`` call is
  recorded by wrapping the generator), an equivalent secondary: an ecosystem
  implementation is not an independent primary.
* diagnostics.permanova: R vegan 2.7.3 ``adonis2`` (Euclidean). The
  permutation matrix is drawn as adonis2 draws it for an integer
  ``permutations`` and passed back as ``permutations = P``; its rows are the
  records (one per stratum for the within-strata scheme).
* models.ensembles.bagging_pls and random_subspace_pls: scikit-learn
  ``BaggingRegressor(PLSRegression(scale=False))`` on the single-response
  domain, with its bootstrap rows or sampled columns recorded. R pls
  ``simpls.fit`` on the same bootstrap rows is the bagging secondary.

    python -m benchmarks.cross_binding.qualify_draws_published \\
        --library build/dev-release/cpp/src/libn4m.so --out <dir> [--time-repeats 5]

Requirements: the nirs4all Python package (operator source pinned below),
scikit-learn, Rscript ($N4M_RSCRIPT) with vegan, permute, pls and jsonlite.
A cell whose package is absent is skipped.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent / "draws_references"
RSCRIPT = os.environ.get("N4M_RSCRIPT", "Rscript")
ARTIFACT = "draws-published-reference-v1.json"
ATOL, RTOL = 1e-12, 1e-10
TIME_REPEATS = 0
# SHA-256 of the GaussianAdditiveNoise class source of nirs4all 1.6.1 (PyPI
# wheel sha256 b331c2c2...c084); a different operator source is refused.
GAUSSIAN_NOISE_SOURCE = (
    "c33fdbb1b3dab5568a31e85a8e54865da64f421dd4cb734bce71a362e941b908"
)


class SkipCell(Exception):
    """The reference package is not available."""


def band_data(seed: int, n: int, p: int, noise: float = 0.1):
    """Three Gaussian bands with random amplitudes; y from two of them."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, p)
    amplitudes = rng.uniform(0, 1, (n, 3))
    bands = np.stack([np.exp(-(((t - c) / 0.08) ** 2)) for c in (0.25, 0.5, 0.75)])
    X = amplitudes @ bands + noise * rng.standard_normal((n, p))
    y = 2 * amplitudes[:, 0] - amplitudes[:, 1] + 0.05 * rng.standard_normal(n)
    return X, y


def design_data(seed: int, n: int, k: int):
    """Rows with a three-level term effect and a two-level group (strata/condition)."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 3
    groups = (np.arange(n) // 3) % 2
    X = rng.standard_normal((n, k)) + 0.4 * labels[:, None] + 0.8 * groups[:, None]
    return X, labels.astype(np.int64), groups.astype(np.int64)


# --------------------------------------------------------------------------
# Recorders
# --------------------------------------------------------------------------


class RecordingGenerator:
    """A numpy Generator whose method calls are recorded (return values)."""

    def __init__(self, generator: np.random.Generator):
        self._generator = generator
        self.records: list[tuple[str, np.ndarray]] = []

    def __getattr__(self, name):
        attribute = getattr(self._generator, name)
        if not callable(attribute):
            return attribute

        def call(*args, **kwargs):
            value = attribute(*args, **kwargs)
            self.records.append((name, np.asarray(value, float).reshape(-1)))
            return value

        return call


def _class_source_sha(module, name: str) -> str:
    text = inspect.getsource(module)
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return hashlib.sha256(
                ast.get_source_segment(text, node).encode()
            ).hexdigest()
    raise LookupError(name)


def run_gaussian_noise(X, params: dict, seed: int, record: bool = True) -> dict:
    try:
        from nirs4all.operators.augmentation import spectral
    except ImportError as exc:
        raise SkipCell(f"nirs4all is not installed: {exc}") from exc
    if _class_source_sha(spectral, "GaussianAdditiveNoise") != GAUSSIAN_NOISE_SOURCE:
        raise SkipCell(
            "nirs4all GaussianAdditiveNoise source differs from the pinned 1.6.1 class"
        )
    op = spectral.GaussianAdditiveNoise(sigma=params["sigma"], random_state=seed).fit(X)
    recorder = RecordingGenerator(op._rng)
    if record:
        op._rng = recorder
    out = op.transform(X)
    return {
        "result": {"X": out},
        "records": [values for _, values in recorder.records],
        "calls": [name for name, _ in recorder.records],
        "versions": {
            "nirs4all": importlib.metadata.version("nirs4all"),
            "nirs4all_operator_source": "1.6.1 (pinned class source)",
            "numpy": np.__version__,
        },
    }


def permanova_records(
    permutations: np.ndarray, groups: np.ndarray, scheme: str
) -> list:
    """adonis2 permutation-matrix rows as the native records (record order in
    c_api/permutation_draws.hpp): one row per draw, split per stratum for the
    within-strata scheme (positions within the stratum's ascending members)."""
    rows = np.asarray(permutations, dtype=np.int64) - 1
    if scheme != "stratified":
        return [row.astype(float) for row in rows]
    records = []
    strata = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for row in rows:
        for members in strata:
            position = {int(m): j for j, m in enumerate(members)}
            records.append(
                np.array([position[int(row[m])] for m in members], dtype=float)
            )
    return records


def run_adonis2(X, labels, groups, params: dict, seed: int) -> dict:
    if shutil.which(RSCRIPT) is None:
        raise SkipCell(f"{RSCRIPT} not found")
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(
            json.dumps(
                {
                    "X": X.reshape(-1).tolist(),
                    "n": int(X.shape[0]),
                    "labels": labels.tolist(),
                    "groups": groups.tolist(),
                    "scheme": params["scheme"],
                    "n_permutations": params["n_permutations"],
                    "seed": seed,
                    "repeats": TIME_REPEATS,
                }
            )
        )
        done = subprocess.run(
            [RSCRIPT, str(HERE / "permanova_adonis2.R"), str(source), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            if "there is no package called" in done.stderr:
                raise SkipCell(done.stderr.strip()[-300:])
            raise RuntimeError(done.stderr[-800:])
        out = json.loads(target.read_text())
    result = {
        k: out[k]
        for k in (
            "ss_term",
            "ss_residual",
            "ss_total",
            "r_squared",
            "pseudo_f",
            "df_term",
            "df_residual",
            "p_value",
        )
    }
    if out["integer_form_p_value"] != out["p_value"]:
        raise RuntimeError(
            "adonis2 with the recorded matrix differs from its integer form"
        )
    return {
        "result": result,
        "records": permanova_records(
            np.asarray(out["permutations"]), groups, params["scheme"]
        ),
        "elapsed_ms": np.atleast_1d(out["elapsed_ms"]).tolist(),
        "versions": out["versions"],
    }


def run_bagging_sklearn(
    X, y, X_test, params: dict, seed: int, record: bool = True
) -> dict:
    try:
        import sklearn
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.ensemble import BaggingRegressor, _bagging
    except ImportError as exc:
        raise SkipCell(f"scikit-learn is not installed: {exc}") from exc

    subspace = "features_per_subspace" in params
    model = BaggingRegressor(
        PLSRegression(n_components=params["n_components"], scale=False),
        n_estimators=params["n_estimators"],
        bootstrap=not subspace,
        max_features=params.get("features_per_subspace", 1.0),
        bootstrap_features=False,
        random_state=seed,
        n_jobs=1,
    )
    generate = _bagging._generate_bagging_indices
    records = []

    def recording_indices(*args, **kwargs):
        # sklearn calls sample_without_replacement for features and
        # RandomState.randint(0, n, n) for bootstrap rows.
        features, rows = generate(*args, **kwargs)
        records.append((features if subspace else rows).copy())
        return features, rows

    if record:
        with patch.object(_bagging, "_generate_bagging_indices", recording_indices):
            model.fit(X, y)
        if len(records) != params["n_estimators"]:
            raise RuntimeError(f"recorded {len(records)} index calls")
    else:
        model.fit(X, y)
    return {
        "result": {"predictions": model.predict(X_test)},
        "records": records,
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }


def run_bagging_r_simpls(X, y, X_test, params: dict, records: list) -> dict:
    """Secondary: R pls::simpls.fit on each independently centered bootstrap."""
    if shutil.which(RSCRIPT) is None:
        raise SkipCell(f"{RSCRIPT} not found")
    script = """
suppressPackageStartupMessages(library(jsonlite))
a <- commandArgs(trailingOnly = TRUE)
input <- fromJSON(a[[1]])
X <- matrix(as.double(input$X), nrow = input$n, byrow = TRUE)
Y <- matrix(as.double(input$y), nrow = input$n, byrow = TRUE)
Xn <- matrix(as.double(input$X_test), nrow = input$n_test, byrow = TRUE)
draws <- matrix(as.integer(input$rows), nrow = input$members, byrow = TRUE) + 1L
bag <- function() {
  out <- matrix(0, nrow(Xn), ncol(Y))
  for (member in seq_len(nrow(draws))) {
    rows <- draws[member, ]
    k <- min(input$k, length(rows) - 1L, ncol(X))
    model <- pls::simpls.fit(X[rows, , drop = FALSE], Y[rows, , drop = FALSE],
                             ncomp = k, center = TRUE, stripped = TRUE)
    centered <- sweep(Xn, 2L, model$Xmeans, '-')
    predictions <- centered %*% matrix(model$coefficients[, , k], nrow = ncol(X))
    out <- out + sweep(predictions, 2L, model$Ymeans, '+')
  }
  out / nrow(draws)
}
out <- bag()
elapsed <- numeric()
for (r in seq_len(input$repeats)) {
  started <- proc.time()[["elapsed"]]
  bag()
  elapsed <- c(elapsed, 1000 * (proc.time()[["elapsed"]] - started))
}
writeLines(toJSON(list(predictions = as.numeric(t(out)), elapsed_ms = elapsed,
                       pls = as.character(packageVersion("pls"))), digits = NA,
                  auto_unbox = TRUE), a[[2]])
"""
    with tempfile.TemporaryDirectory() as tmp:
        code, source, target = (Path(tmp) / f for f in ("run.R", "in.json", "out.json"))
        code.write_text(script)
        source.write_text(
            json.dumps(
                {
                    "X": X.reshape(-1).tolist(),
                    "y": np.asarray(y).reshape(-1).tolist(),
                    "n": int(X.shape[0]),
                    "X_test": X_test.reshape(-1).tolist(),
                    "n_test": int(X_test.shape[0]),
                    "rows": np.concatenate(records).astype(int).tolist(),
                    "members": len(records),
                    "k": params["n_components"],
                    "repeats": TIME_REPEATS,
                }
            )
        )
        done = subprocess.run(
            [RSCRIPT, str(code), str(source), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(done.stderr[-800:])
        out = json.loads(target.read_text())
    return {
        "result": {"predictions": out["predictions"]},
        "records": records,
        "elapsed_ms": np.atleast_1d(out["elapsed_ms"]).tolist(),
        "versions": {"pls": out["pls"]},
    }


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


@dataclass
class Case:
    method: str
    reference: str  # harness label
    reference_id: str  # parity/reference_model.json id
    params: dict  # native parameters (draws replace `seed`)
    data_seed: int
    shape: tuple[int, int]
    # () -> (X, {"result", "records", "versions"}): the recorded reference run.
    recorded: Callable[[], tuple]
    # (X, records) -> native outputs named as the reference result.
    native: Callable[..., dict]
    timed: Callable[[], None] | None = None  # reference without recording
    timed_native: Callable[[], None] | None = None  # native on its own stream

    @property
    def id(self) -> str:
        values = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return (
            f"{self.method}/{self.reference_id}/{self.shape[0]}x{self.shape[1]}/"
            f"{self.data_seed}/{values}"
        )


def _gaussian_cases():
    from n4m.roles._base import method_class

    role = method_class("augmentation.noise.gaussian_noise")
    cases = []
    for sigma, seed, shape in (
        (0.01, 3, (20, 50)),
        (0.05, 11, (7, 120)),
        (0.2, 29, (40, 31)),
    ):
        params = {"sigma": sigma}

        def reference(seed=seed, params=params, shape=shape):
            X, _ = band_data(seed, *shape)
            return X, run_gaussian_noise(X, params, seed)

        def native(X, records, params=params):
            return {"X": role(**params).augment(X, draws=records)}

        def timed(seed=seed, params=params, shape=shape):
            X, _ = band_data(seed, *shape)
            run_gaussian_noise(X, params, seed, record=False)

        def timed_native(seed=seed, params=params, shape=shape):
            X, _ = band_data(seed, *shape)
            role(**params, seed=seed).augment(X)

        cases.append(
            Case(
                "augmentation.noise.gaussian_noise",
                "nirs4all GaussianAdditiveNoise",
                "python-nirs4all-gaussianadditivenoise",
                params,
                seed,
                shape,
                reference,
                native,
                timed,
                timed_native,
            )
        )
    return cases


def _permanova_cases():
    from n4m.roles._base import method_class

    role = method_class("diagnostics.permanova")
    cases = []
    for scheme, seed, shape, draws in (
        ("unrestricted", 5, (24, 3), 199),
        ("unrestricted", 17, (30, 6), 999),
        ("stratified", 23, (24, 4), 199),
        ("freedman_lane", 31, (30, 5), 199),
    ):
        params = {"scheme": scheme, "n_permutations": draws}

        def reference(seed=seed, params=params, shape=shape):
            X, labels, groups = design_data(seed, *shape)
            return X, run_adonis2(X, labels, groups, params, seed)

        def native(X, records, seed=seed, params=params, shape=shape):
            _, labels, groups = design_data(seed, *shape)
            inputs = {"labels": labels, "draws": records}
            if params["scheme"] != "unrestricted":
                inputs["groups"] = groups
            out = role(**params).run(X, **inputs)
            scale = 2.0 ** out["ss_exponent"]
            return {
                "ss_term": out["ss_term"] * scale,
                "ss_residual": out["ss_residual"] * scale,
                "ss_total": out["ss_total"] * scale,
                "r_squared": out["r_squared"],
                "pseudo_f": out["pseudo_f"],
                "df_term": out["df_term"],
                "df_residual": out["df_residual"],
                "p_value": out["p_value"],
            }

        def timed_native(seed=seed, params=params, shape=shape):
            X, labels, groups = design_data(seed, *shape)
            inputs = {"labels": labels}
            if params["scheme"] != "unrestricted":
                inputs["groups"] = groups
            role(**params, seed=seed).run(X, **inputs)

        cases.append(
            Case(
                "diagnostics.permanova",
                "vegan::adonis2",
                "r-vegan-adonis2",
                params,
                seed,
                shape,
                reference,
                native,
                None,
                timed_native,
            )
        )
    return cases


def _ensemble_cases(subspace: bool = False):
    from n4m.roles._base import method_class

    method = (
        "models.ensembles.random_subspace_pls"
        if subspace
        else "models.ensembles.bagging_pls"
    )
    role = method_class(method)
    cases = []
    for k, members, seed, shape in ((2, 10, 7, (30, 12)), (3, 25, 13, (45, 20))):
        params = {"n_components": k, "n_estimators": members}

        if subspace:
            params["features_per_subspace"] = shape[1] // 2

        def data(seed=seed, shape=shape):
            X, y = band_data(seed, *shape)
            X_test, _ = band_data(seed + 1000, 9, shape[1])
            return X, y, X_test

        def native(X, records, seed=seed, shape=shape, params=params):
            _, y, X_test = data(seed, shape)
            model = role(**params).fit(X, y, draws=records)
            return {"predictions": np.asarray(model.predict(X_test)).reshape(-1)}

        def primary(seed=seed, shape=shape, params=params):
            X, y, X_test = data(seed, shape)
            return X, run_bagging_sklearn(X, y, X_test, params, seed)

        def secondary(seed=seed, shape=shape, params=params):
            X, y, X_test = data(seed, shape)
            recorded = run_bagging_sklearn(X, y, X_test, params, seed)
            return X, run_bagging_r_simpls(X, y, X_test, params, recorded["records"])

        def timed_sklearn(seed=seed, shape=shape, params=params):
            X, y, X_test = data(seed, shape)
            run_bagging_sklearn(X, y, X_test, params, seed, record=False)

        def timed_native(seed=seed, shape=shape, params=params):
            X, y, _ = data(seed, shape)
            role(**params, seed=seed).fit(X, y)

        cases.append(
            Case(
                method,
                "scikit-learn BaggingRegressor",
                "python-scikit-learn-baggingregressor",
                params,
                seed,
                shape,
                primary,
                native,
                timed_sklearn,
                timed_native,
            )
        )
        if not subspace:
            cases.append(
                Case(
                    method,
                    "R pls::simpls.fit members",
                    "r-r-pls-simpls-fit-on-matched-bootstrap-draws",
                    params,
                    seed,
                    shape,
                    secondary,
                    native,
                    None,
                    timed_native,
                )
            )
    return cases


def all_cases():
    return (
        _gaussian_cases()
        + _permanova_cases()
        + _ensemble_cases()
        + _ensemble_cases(subspace=True)
    )


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


def numeric_check(ref, nat) -> dict:
    expected = np.asarray(ref, float).reshape(-1)
    actual = np.asarray(nat, float).reshape(-1)
    if expected.shape != actual.shape:
        return {"within_tolerance": False, "max_abs_diff": None, "max_rel_diff": None}
    difference = np.abs(actual - expected)
    nonzero = expected != 0
    return {
        "within_tolerance": bool(np.all(difference <= ATOL + RTOL * np.abs(expected))),
        "max_abs_diff": float(difference.max(initial=0.0)),
        "max_rel_diff": float(
            (difference[nonzero] / np.abs(expected[nonzero])).max(initial=0.0)
        ),
    }


def _clock(fn) -> list[float]:
    elapsed = []
    for repeat in range(TIME_REPEATS + 1):
        started = time.perf_counter()
        fn()
        if repeat:  # the first call warms up
            elapsed.append(1000 * (time.perf_counter() - started))
    return elapsed


def run_case(case: Case) -> dict:
    cell = {
        "id": case.id,
        "method": case.method,
        "reference": case.reference,
        "reference_id": case.reference_id,
        "data": {"seed": case.data_seed, "shape": list(case.shape)},
        "parameters": case.params,
        "uses_draws": True,
    }
    try:
        X, ref = case.recorded()
        nat = case.native(X, ref["records"])
        timing = {}
        if TIME_REPEATS:
            reference_ms = list(ref.get("elapsed_ms") or [])
            if not reference_ms and case.timed is not None:
                reference_ms = _clock(case.timed)
            timing = {
                "repeats": TIME_REPEATS,
                "native_ms": _clock(case.timed_native),
                "reference_ms": reference_ms,
            }
    except SkipCell as exc:
        return {**cell, "status": "skipped", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any reference or native failure fails the cell
        return {
            **cell,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}"[-800:],
        }
    checks = {
        name: numeric_check(value, nat[name]) for name, value in ref["result"].items()
    }
    return {
        **cell,
        "status": "pass"
        if all(c["within_tolerance"] for c in checks.values())
        else "fail",
        "n_draw_records": len(ref["records"]),
        "reference_versions": ref.get("versions", {}),
        "checks": checks,
        "outputs": {
            "reference": {
                k: np.asarray(v, float).reshape(-1).tolist()
                for k, v in ref["result"].items()
            },
            "native": {
                k: np.asarray(nat[k], float).reshape(-1).tolist() for k in ref["result"]
            },
        },
        "timing": timing,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="comma-separated method ids")
    parser.add_argument(
        "--time-repeats",
        type=int,
        default=0,
        help="timed calls of the native fit (own seed) and of each reference",
    )
    args = parser.parse_args(argv)
    global TIME_REPEATS
    TIME_REPEATS = args.time_repeats
    os.environ["N4M_LIB_PATH"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))
    from benchmarks.cross_binding.execution_host import execution_host

    only = {m for m in args.only.split(",") if m}
    cells = []
    for case in all_cases():
        if only and case.method not in only:
            continue
        cell = run_case(case)
        print(f"{cell['status']:8s} {cell['id']}", flush=True)
        cells.append(cell)
    revision = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    artifact = {
        "schema": "nirs4all-methods.draws-published-reference.v1",
        "source_revision": revision,
        "native_version": __import__("n4m").version(),
        "host": execution_host(),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "time_repeats": TIME_REPEATS,
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ARTIFACT).write_text(
        json.dumps(artifact, indent=1, allow_nan=False) + "\n"
    )
    return int(any(c["status"] in ("error",) for c in cells))


if __name__ == "__main__":
    raise SystemExit(main())
