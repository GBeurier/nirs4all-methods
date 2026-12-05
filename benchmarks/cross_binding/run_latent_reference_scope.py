# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Retest the standalone C++ operation of MIR-PLS, fused sparse PLS and kernel PLS against what their R references are.

For each matched twin scope of ``latent_reference_scope.SCOPES`` the runner reopens the sealed reference archive of the
staged preview (its dataset and its recipe) and refits, on exactly those calibration rows and held-out rows:

* the standalone C++ operation through the native probe of the recorded build (the route of the ``cpp-sdk-reference``
  archives), the canonical reference;
* the R program of the scope, run fresh by its registry adapter;
* for MIR-PLS and fused sparse PLS, the plain ``pls::simpls.fit`` prediction, which says how much of the operation the
  R primitive alone accounts for;
* for kernel PLS, the two NumPy estimators of ``kernel_pls_controls`` and the independent R implementation
  ``bigPLSR::pls_fit(algorithm = "rkhs")`` of Rosipal and Trejo (2001).

It writes one report and changes nothing: no archive, no tolerance, no output. An agreement between an alternative and
the canonical reference on a scenario is recorded as an observation of that scenario and never as an algorithm-level
claim; ``latent_reference_scope.CANDIDATES`` decides what may become the canonical reference.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.kernel_pls_controls import kernel_pls_predictions
from benchmarks.cross_binding.latent_reference_scope import (
    CANDIDATES,
    SCOPES,
    qualified_candidates,
    refusal,
)
from benchmarks.cross_binding.qualify_predict import REFERENCE_TOLERANCE

TWIN = "-matched-routes"
KERNEL_CODES = {"linear": 0, "rbf": 1, "polynomial": 2, "sigmoid": 3}
# The R package spells its polynomial kernel "poly". Its predict rejects "sigmoid" (checked in version 0.7.2).
BIGPLSR_KERNELS = {"linear": "linear", "rbf": "rbf", "polynomial": "poly"}
BIGPLSR_OPERATOR = 'bigPLSR::pls_fit(algorithm = "rkhs")'
# R 4.4 added this operator to base R; bigPLSR 0.7.2 uses it and declares R >= 4.0.0, so R 4.3.3 needs the definition.
NULL_COALESCE = "`%||%` <- function(x, y) if (is.null(x)) y else x"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def delta(left, right):
    """Relative RMSE (the scope metric) and the largest absolute difference between two prediction matrices."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(f"prediction shapes differ: {left.shape} and {right.shape}")
    scale = float(np.sqrt(np.mean(right**2)))
    rmse = float(np.sqrt(np.mean((left - right) ** 2)))
    return {"rmse_rel": rmse / scale if scale else rmse, "max_abs": float(np.max(np.abs(left - right)))}


def twin_cases(preview, method):
    """The matched twin cases of a method whose sealed reference is the declared R program."""
    scope = SCOPES[method]
    index = json.loads((preview / "index.json").read_bytes())
    for case in index[method]["cases"]:
        if not case["id"].endswith(TWIN):
            continue
        path = preview / case["reference"]
        with ZipFile(path) as archive:
            recipe, run = (json.loads(archive.read(name)) for name in ("recipe.json", "run.json"))
        if refusal(method, recipe, run["runtime"]) is None:
            yield case["id"], path, scope


def load_case(path):
    """Calibration rows, held-out rows, responses and learner parameters of a sealed reference archive."""
    with ZipFile(path) as archive:
        raw = archive.read("dataset.json")
        dataset, recipe = json.loads(raw), json.loads(archive.read("recipe.json"))
    node = recipe["pipeline"][-1]
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    x = np.asarray(fit["x"], dtype=np.float64)
    return {
        "x_fit": x, "y": np.asarray(fit["y"], dtype=np.float64).reshape(len(x), -1),
        "x_eval": np.asarray(evaluate["x"], dtype=np.float64), "params": dict(node["params"]),
        "dataset_sha256": digest(raw), "archive_sha256": digest(path.read_bytes()),
    }


def measure_case(method, case, runners):
    """Every comparison of one twin scope. ``runners`` supplies the executions so the logic is testable without R."""
    x, y, evaluate, params = case["x_fit"], case["y"], case["x_eval"], case["params"]
    canonical = runners.cpp(method, params, x, y, evaluate)
    program = runners.program(method, params, x, y, evaluate)
    result = {
        "params": params, "dataset_sha256": case["dataset_sha256"], "reference_archive_sha256": case["archive_sha256"],
        "fit_rows": len(x), "features": x.shape[1], "evaluation_rows": len(evaluate),
        "cpp_vs_r_program": {**delta(canonical, program), "tolerance": REFERENCE_TOLERANCE},
    }
    result["cpp_vs_r_program"]["pass"] = result["cpp_vs_r_program"]["rmse_rel"] <= REFERENCE_TOLERANCE
    if method == "models.pls.kernel":
        options = (params["kernel"], params["gamma"], params["coef0"], params["degree"], params["n_components"])
        trejo, design = kernel_pls_predictions(*options, x, y, evaluate)
        result["cpp_vs_numpy_rosipal_trejo"] = delta(canonical, trejo)
        result["cpp_vs_numpy_gram_design_pls"] = delta(canonical, design)
        if params["kernel"] in BIGPLSR_KERNELS:
            independent = runners.bigplsr(params, x, y, evaluate)
            result["cpp_vs_bigplsr_rkhs"] = delta(canonical, independent)
            result["numpy_rosipal_trejo_vs_bigplsr_rkhs"] = delta(trejo, independent)
        else:
            result["bigplsr_rkhs"] = f"not run: bigPLSR rejects the {params['kernel']} kernel at predict"
    else:
        result["cpp_vs_plain_simpls_fit"] = delta(canonical, runners.primitive(params, x, y, evaluate))
    return result


def summarize(method, cases):
    """What the retest decides about the canonical reference: nothing is promoted by an observation."""
    return {
        "canonical_reference": "portable n4m C++",
        "cpp_agrees_with_the_r_program_on_every_case": all(case["cpp_vs_r_program"]["pass"] for case in cases.values()),
        "candidates": [
            {"package": candidate.package, "version": candidate.version, "callable": candidate.callable,
             "scope": candidate.scope, "same_estimator": candidate.same_estimator, "verdict": candidate.verdict}
            for candidate in CANDIDATES[method]
        ],
        "qualified_replacements": [candidate.package for candidate in qualified_candidates(method)],
    }


def _write_csv(directory, **arrays):
    for name, values in arrays.items():
        np.savetxt(directory / f"{name}.csv", values, delimiter=",")


def _run_r(script, tmp, rscript, env):
    path = tmp / "script.R"
    path.write_text(script, encoding="utf-8")
    process = subprocess.run([rscript, "--vanilla", str(path)], capture_output=True, text=True, env=env, timeout=900, check=False)
    if process.returncode:
        raise RuntimeError(f"R script failed ({process.returncode}): {process.stderr.strip()[-500:]}")
    return np.loadtxt(tmp / "pred.csv", delimiter=",", ndmin=2)


def real_runners(build_root, revision, rscript, env):
    """The executions of the recorded build and the pinned R runtime."""
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
    from benchmarks.parity_timing import registry

    build = identify_build(build_root, "native_c_abi", "dev-release", revision)
    programs = {
        "models.multiblock.mir_pls": registry._MirPlsRReference,
        "models.sparse.fused_sparse_pls": registry._FusedPlsRReference,
        "models.pls.kernel": registry._KernelPlsKernlabReference,
    }

    def cpp(method, params, x, y, evaluate):
        values, _ = probe_transform(
            build["probe"], build["library_path"], revision, build["metadata"]["library_version"], method, params,
            x, evaluate, y, None, False, threads=1, role="predict", env=build["env"],
        )
        return np.asarray(values, dtype=np.float64).reshape(len(evaluate), -1)

    def program(method, params, x, y, evaluate):
        options = dict(params)
        if method == "models.pls.kernel":
            options["kernel_type"] = KERNEL_CODES[options.pop("kernel")]
        reference = programs[method](**options)
        reference.fit(x, y)
        return np.asarray(reference.predict(evaluate), dtype=np.float64).reshape(len(evaluate), -1)

    def primitive(params, x, y, evaluate):
        with tempfile.TemporaryDirectory(prefix="plain_simpls_") as name:
            tmp = Path(name)
            _write_csv(tmp, x=x, y=y, evaluate=evaluate)
            components = min(int(params["n_components"]), x.shape[1])
            return _run_r(
                f"""
x <- as.matrix(read.csv('{tmp / "x.csv"}', header=FALSE)); y <- as.matrix(read.csv('{tmp / "y.csv"}', header=FALSE))
query <- as.matrix(read.csv('{tmp / "evaluate.csv"}', header=FALSE))
fit <- pls::simpls.fit(x, y, ncomp={components}, center=TRUE, stripped=TRUE)
beta <- matrix(fit$coefficients[, , {components}], nrow=ncol(x))
pred <- sweep(sweep(query, 2L, fit$Xmeans) %*% beta, 2L, fit$Ymeans, '+')
write.table(pred, file='{tmp / "pred.csv"}', sep=',', row.names=FALSE, col.names=FALSE)
""", tmp, rscript, env).reshape(len(evaluate), -1)

    def bigplsr(params, x, y, evaluate):
        with tempfile.TemporaryDirectory(prefix="bigplsr_") as name:
            tmp = Path(name)
            _write_csv(tmp, x=x, y=y, evaluate=evaluate)
            return _run_r(
                f"""
{NULL_COALESCE}
suppressPackageStartupMessages(library(bigPLSR))
x <- as.matrix(read.csv('{tmp / "x.csv"}', header=FALSE)); y <- as.matrix(read.csv('{tmp / "y.csv"}', header=FALSE))
query <- as.matrix(read.csv('{tmp / "evaluate.csv"}', header=FALSE))
fit <- pls_fit(x, y, ncomp={int(params["n_components"])}, algorithm='rkhs', kernel='{BIGPLSR_KERNELS[params["kernel"]]}',
               gamma={float(params["gamma"])!r}, degree={int(params["degree"])}L, coef0={float(params["coef0"])!r},
               backend='arma')
write.table(matrix(predict(fit, query), nrow=nrow(query)), file='{tmp / "pred.csv"}', sep=',', row.names=FALSE, col.names=FALSE)
""", tmp, rscript, env).reshape(len(evaluate), -1)

    return SimpleNamespace(cpp=cpp, program=program, primitive=primitive, bigplsr=bigplsr, build=build)


def runtime_identity(runners, rscript, env, revision):
    versions = subprocess.run(
        [rscript, "--vanilla", "-e",
         ('cat(as.character(getRversion()), vapply(c("pls", "kernlab", "bigPLSR"), '
          'function(p) as.character(packageVersion(p)), ""), sep="\\n")')],
        capture_output=True, text=True, env=env, check=True,
    ).stdout.split()
    metadata = runners.build["metadata"]
    return {
        "r": versions[0], "pls": versions[1], "kernlab": versions[2], "bigPLSR": versions[3],
        "python": platform.python_version(), "numpy": np.__version__, "library_revision": revision,
        "library_sha256": metadata["library_sha256"], "native_probe_sha256": metadata["native_probe_sha256"],
        "library_version": metadata["library_version"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True, help="Staged SDK prediction preview with index.json")
    parser.add_argument("--build-root", type=Path, required=True, help="Directory holding dev-release/")
    parser.add_argument("--revision", required=True, help="Methods revision the native library records")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", action="append", choices=sorted(SCOPES))
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args(argv)
    env = dict(os.environ)
    runners = real_runners(args.build_root, args.revision, args.rscript, env)
    report = {"runtime": runtime_identity(runners, args.rscript, env, args.revision), "methods": {}}
    for method in args.method or sorted(SCOPES):
        cases = {}
        for identifier, path, _ in twin_cases(args.preview, method):
            cases[identifier] = measure_case(method, load_case(path), runners)
            print(f"{method}/{identifier}: C++ vs R program {cases[identifier]['cpp_vs_r_program']['rmse_rel']:.2e}",
                  flush=True)
        report["methods"][method] = {"cases": cases, **summarize(method, cases)}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return int(not all(entry["cpp_agrees_with_the_r_program_on_every_case"] for entry in report["methods"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
