"""Qualify distinct OnPLS, robust regression and missing-data profiles through C++."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.spectral_estimator_probe import (
    SOURCE,
    find_probe,
    probe_transform,
)
from benchmarks.parity_timing import registry
from benchmarks.parity_timing._comparator import reference_parity

ARTIFACT = "registry-model-observation-evidence-v1.json"
PROFILE = "direct-c-abi-model-observations-v1"
ONPLS = "models.multiblock.on_pls"
PRM = "models.regularized.robust_pls"
MISSING = "models.specialized.missing_aware_nipals"
ONPLS_VENDOR = REPO / "bindings/python/vendor/OnPLS"
R_VERSIONS = {"R": "4.3.3", "chemometrics": "1.4.4"}
MISSING_VERSIONS = {
    "R": "4.3.3",
    "mixOmics": "6.26.0",
    "pls": "2.8-5",
    "scikit-learn": "1.4.2",
    "numpy": "1.26.4",
}
SOFTIMPUTE_VERSION = "1.4-3"


@dataclass(frozen=True)
class Case:
    method: str
    seed: int
    inputs: dict[str, np.ndarray]
    parameters: dict

    @property
    def id(self) -> str:
        return f"{self.method}/seed{self.seed}"

    @property
    def operation(self) -> str:
        return (
            "fit_reconstruct_calibration_block0"
            if self.method == ONPLS
            else "fit_predict"
        )

    @property
    def tolerance(self) -> float:
        return 1e-6 if self.method == ONPLS else 1e-8

    @property
    def symbols(self) -> list[str]:
        if self.method == ONPLS:
            return ["n4m_estimators_on_pls_fit", "n4m_method_result_get_double_matrix"]
        return ["n4m_estimator_fit", "n4m_estimator_predict"]


def cases():
    for seed, n, p, k in [(9127, 72, 24, 2), (9721, 53, 31, 1)]:
        rng = np.random.default_rng(seed)
        width = p // 3
        sizes = np.array([width, width, p - 2 * width], dtype=np.int64)
        latent = rng.normal(size=(n, k))
        blocks = [
            latent @ rng.normal(size=(k, w))
            + 0.8 * rng.normal(size=(n, w))
            + np.linspace(1.2, 1.8, w)
            for w in sizes
        ]
        yield Case(
            ONPLS,
            seed,
            {"X": np.concatenate(blocks, axis=1), "block_sizes": sizes},
            {"n_joint": k, "n_unique_per_block": [1, 1, 1]},
        )

    for seed, n, p, k in [(3419, 82, 8, 2), (3613, 67, 13, 3)]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p)) + 2.0
        y = 0.7 * x[:, 0] - 1.1 * x[:, 1] + x[:, 3] + 0.3 * rng.normal(size=n)
        x[:5, :3] += rng.normal(loc=18.0, scale=3.0, size=(5, 3))
        y[:5] -= 16
        y[-4:] += 25
        query = rng.normal(size=(19, p)) + 2.0
        yield Case(
            PRM,
            seed,
            {"X": x, "y": y[:, None], "X_eval": query},
            # chemometrics::prm centres with medians and does not scale.
            {
                "n_components": k,
                "huber_k": 4.0,
                "max_irls_iter": 30,
                "scale_x": False,
                "scale_y": False,
            },
        )

    for seed, n, p, k in [(5513, 73, 9, 1), (6041, 58, 15, 3)]:
        rng = np.random.default_rng(seed)
        latent = rng.normal(size=(n + 16, 3))
        x = latent @ rng.normal(size=(3, p)) + 0.3 * rng.normal(size=(n + 16, p))
        x += np.linspace(2.0, 4.0, p)
        y = (latent[:n, 0] + 0.3 * latent[:n, 1] + 0.3 * rng.normal(size=n))[:, None]
        x[rng.random(x.shape) < 0.11] = np.nan
        y[rng.random(y.shape) < 0.08] = np.nan
        yield Case(
            MISSING,
            seed,
            {"X": x[:n], "y": y, "X_eval": x[n:]},
            {"n_components": k},
        )


def vendor_sha256() -> str:
    source = hashlib.sha256()
    for path in sorted(ONPLS_VENDOR.glob("*.py")):
        source.update(path.name.encode("utf-8") + b"\x00")
        source.update(hashlib.sha256(path.read_bytes()).digest())
    return source.hexdigest()


def source_hashes() -> dict:
    paths = (Path(__file__).resolve(), SOURCE, Path(registry.__file__).resolve())
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes()) for path in paths
    }


def comparison(case: Case, status: str) -> dict:
    return {
        "left": "native_c_abi",
        "right": "reference",
        "metric": "rmse_rel",
        "tolerance": case.tolerance,
        "status": status,
    }


class SoftImputePrediction(registry.RAdapter):
    """Related rank-two matrix completion followed by the same R PLS fit."""

    def __init__(self, components: int):
        super().__init__()
        self.components = components

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- softImpute::softImpute(X, rank.max=2L, lambda=0, type='svd',
                             thresh=1e-07, maxit=500L)
Xfit <- as.matrix(softImpute::complete(X, fit))
model <- pls::plsr(Y ~ X, data=data.frame(Y=I(Y), X=I(Xfit)),
                   ncomp={self.components}, method='simpls', scale=FALSE)
pred <- predict(model, ncomp={self.components}, newdata=data.frame(X=I(Xn)))
write.table(matrix(as.numeric(pred), ncol=1L), file='{pred_path}', sep=',',
            row.names=FALSE, col.names=FALSE)
"""


def run_case(
    case: Case,
    out: Path,
    probe: Path,
    library: Path,
    revision: str,
    build_version: str,
    sha: str,
) -> dict:
    x, y = case.inputs["X"], case.inputs.get("y")
    widths = case.inputs.get("block_sizes")
    query = case.inputs.get("X_eval")

    def native(role, evaluation, params=case.parameters):
        return probe_transform(
            probe,
            library,
            revision,
            build_version,
            case.method,
            params,
            x,
            evaluation,
            y,
            None,
            False,
            threads=1,
            role=role,
            block_sizes=widths,
        )

    diagnostics = {}
    if case.method == ONPLS:
        model = registry._OnPlsPythonReference(
            len(widths),
            case.parameters["n_joint"],
            case.parameters["n_unique_per_block"],
        )
        with threadpool_limits(limits=1):
            model.fit(x, None)
            expected = model.predict(x)
        assert model.library_source_sha256 == vendor_sha256()
        reference = {
            "library": "OnPLS",
            "language": "Python",
            "version": model.library_version,
            "library_source_sha256": model.library_source_sha256,
            "options": dict(model.options),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        }
        actual, elapsed = native("on_pls_reconstruction", None)
        scores, _ = native("on_pls_scores", x)
        diagnostics["generic_joint_scores"] = {
            "output": store_array(out, scores),
            "status": "different_operation",
            "symbol": "n4m_estimator_transform",
        }
        try:
            native(
                "on_pls_reconstruction",
                None,
                {**case.parameters, "n_unique_per_block": [1, 1]},
            )
            diagnostics["unique_counts_refusal"] = {"status": "fail"}
        except subprocess.CalledProcessError as error:
            reason = error.stderr.strip()
            diagnostics["unique_counts_refusal"] = {
                "status": "pass"
                if error.returncode == 1
                and reason.startswith("n4m_estimators_on_pls_fit returned status 3:")
                else "fail",
                "returncode": error.returncode,
                "reason": reason,
                "parameters": {**case.parameters, "n_unique_per_block": [1, 1]},
            }
    elif case.method == PRM:
        model = registry._RobustPlsChemometricsReference(
            case.parameters["n_components"]
        )
        model.fit(x, y)
        expected = model.predict(query)
        reference = {
            "library": "chemometrics::prm",
            "language": "R",
            "versions": R_VERSIONS,
            "fairct": 4.0,
            "max_irls_iter": 30,
            "centering": "median",
        }
        actual, elapsed = native("predict", query)
        # Compare equally scoped calibration outputs in the related legacy counterexample.
        calibration = model.predict(x)
        legacy, _ = native("legacy_robust_fit", None)
        delta = reference_parity(legacy, calibration, case.tolerance)
        diagnostics["legacy_huber_calibration"] = {
            "status": "related_only",
            "rmse_rel": delta.rmse_rel,
            "legacy": store_array(out, legacy),
            "reference": store_array(out, calibration),
            "symbol": "n4m_config_set_robust_pls_legacy + n4m_estimators_robust_pls_fit",
        }
    else:
        # NIPALS that skips missing X cells, fitted on the rows with an
        # observed response; a missing query cell contributes nothing after
        # centring (its training mean).
        oracle = registry.MissingAwareNipalsMixOmicsReference(
            case.parameters["n_components"]
        )
        oracle.fit(x, y)
        expected = oracle.predict(query)
        reference = {
            "library": "R mixOmics::pls",
            "language": "R",
            "versions": MISSING_VERSIONS,
            "missing_x": "NIPALS skips missing cells",
            "missing_y": "rows with a missing response are dropped",
            "solver": "regression mode, unscaled, tol=1e-14, max.iter=1000",
        }
        imputer = SimpleImputer(strategy="mean").fit(x)
        completed_y = SimpleImputer(strategy="mean").fit_transform(y)
        completed_query = imputer.transform(query)
        actual, elapsed = native("predict", query)
        related = SoftImputePrediction(case.parameters["n_components"])
        related.fit(x, completed_y)
        completed_by_svd = related.predict(completed_query)
        delta = reference_parity(completed_by_svd, expected, case.tolerance)
        diagnostics["rank_two_matrix_completion"] = {
            "status": "related_only",
            "rmse_rel": delta.rmse_rel,
            "versions": {
                "softImpute": SOFTIMPUTE_VERSION,
                "pls": MISSING_VERSIONS["pls"],
            },
            "rank_max": 2,
            "lambda": 0.0,
            "maxit": 500,
            "thresh": 1e-7,
            "output": store_array(out, completed_by_svd),
        }
    if case.method != ONPLS:
        try:
            native("predict", query[:, :-1])
            diagnostics["wrong_width_refusal"] = {"status": "fail"}
        except subprocess.CalledProcessError as error:
            reason = error.stderr.strip()
            diagnostics["wrong_width_refusal"] = {
                "status": "pass"
                if error.returncode == 1
                and reason.startswith("n4m_estimator_predict returned status 3:")
                else "fail",
                "returncode": error.returncode,
                "reason": reason,
                "query": store_array(out, query[:, :-1]),
            }
    metrics = reference_parity(actual, expected, case.tolerance)
    return {
        "method": case.method,
        "operation": case.operation,
        "source_kind": "independent_reference",
        "canonical_reference": "reference",
        "scenario": {
            "id": case.id,
            "seed": case.seed,
            "parameters": case.parameters,
            "inputs": {
                name: store_array(out, values) for name, values in case.inputs.items()
            },
        },
        "operands": {
            "native_c_abi": {
                "language": "C++",
                "kind": "standalone_c_abi",
                "status": "measured",
                "library_revision": revision,
                "library_sha256": sha,
                "symbols": case.symbols,
                "elapsed_ms": elapsed,
                "output": store_array(out, actual),
            },
            "reference": {
                **reference,
                "kind": "external",
                "status": "measured",
                "output": store_array(out, expected),
            },
        },
        "comparisons": [comparison(case, "pass" if metrics.ok else "divergence")],
        "status": "pass"
        if metrics.ok and all(row["status"] != "fail" for row in diagnostics.values())
        else "fail",
        "diagnostics": diagnostics,
        "rmse_rel": metrics.rmse_rel,
        "max_abs": float(np.max(np.abs(actual - expected))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    library = args.library.resolve()
    probe = find_probe(library)
    loaded, revision, build_version, *build = subprocess.check_output(
        [probe, "--identity"], text=True, timeout=30
    ).splitlines()
    git = ["git", "-C", str(REPO)]
    if (
        library != Path(loaded).resolve()
        or revision
        != subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    ):
        parser.error("The loaded build must identify the checkout revision")
    if (
        registry.R_PACKAGE_VERSIONS.get("base") != R_VERSIONS["R"]
        or registry.R_PACKAGE_VERSIONS.get("chemometrics") != R_VERSIONS["chemometrics"]
        or version("numpy") != "1.26.4"
        or version("scipy") != "1.11.4"
        or version("scikit-learn") != MISSING_VERSIONS["scikit-learn"]
        or registry.R_PACKAGE_VERSIONS.get("pls") != MISSING_VERSIONS["pls"]
        or registry.R_PACKAGE_VERSIONS.get("mixomics") != MISSING_VERSIONS["mixOmics"]
        or registry.R_PACKAGE_VERSIONS.get("softimpute") != SOFTIMPUTE_VERSION
    ):
        parser.error(
            "The installed reference environments do not match the declared versions"
        )
    sha = digest(library.read_bytes())
    rows = [
        run_case(case, args.out, probe, library, revision, build_version, sha)
        for case in cases()
    ]
    receipt = {
        "schema_version": 1,
        "profile": PROFILE,
        "release_sha": revision,
        "source_dirty": bool(subprocess.check_output([*git, "status", "--porcelain"])),
        "source_sha256": source_hashes(),
        "native_build": {
            "version": build_version,
            "build_info": "\n".join(build).strip(),
            "threads": 1,
            "library": str(library),
            "library_sha256": sha,
            "binary": str(probe),
            "binary_sha256": digest(probe.read_bytes()),
        },
        "cells": rows,
    }
    path = args.out / ARTIFACT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(path)
    return int(any(row["status"] != "pass" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
