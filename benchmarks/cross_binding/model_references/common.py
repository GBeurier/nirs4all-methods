# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Shared machinery of the published-reference adapters.

Every adapter calls the published implementation itself (an R package function,
a Python package or the authors' code) with parameters mapped from the native
method's declared parameters, runs the native method through the n4m C ABI
(``n4m.roles`` on libn4m) and compares the named outputs elementwise at the
equivalence budget ``|native - reference| <= atol + rtol * |reference|``
(atol 1e-12, rtol 1e-10, ``parity/reference_model.json``).

Arrays reach R as raw little-endian binary64 files, never as decimal text.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RSCRIPT = os.environ.get(
    "N4M_RSCRIPT", "/home/delete/miniconda3/envs/pls4all_r/bin/Rscript"
)
OCTAVE = os.environ.get(
    "N4M_OCTAVE", "/home/delete/miniconda3/envs/pls4all_r/bin/octave-cli"
)
ATOL, RTOL = 1e-12, 1e-10


class SkipCell(Exception):
    """A reference whose published sources or package are not available."""


def run_r(
    script: str, arrays: dict[str, np.ndarray], params: dict | None = None
) -> dict:
    """Run ``model_references/<script>`` and return its outputs and versions.

    The script reads the job with ``read_job`` and answers with ``write_result``
    (see ``common.R``). Arrays are written column-major so R reads them as is.
    """
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        shapes = {}
        for name, value in arrays.items():
            value = np.asarray(value, dtype="<f8")
            shapes[name] = list(value.shape)
            value.ravel(order="F").tofile(directory / f"{name}.f64")
        (directory / "in.json").write_text(
            json.dumps({"shapes": shapes, "params": params or {}})
        )
        completed = subprocess.run(
            [RSCRIPT, "--vanilla", str(HERE / script), str(directory)],
            capture_output=True,
            text=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            check=False,
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout)[-1500:]
            if "there is no package called" in tail:
                raise SkipCell(tail.strip().splitlines()[-1])
            raise RuntimeError(f"{script} failed:\n{tail}")
        meta = json.loads((directory / "out.json").read_text())
        outputs = {}
        for name, shape in meta["shapes"].items():
            shape = [int(s) for s in (shape if isinstance(shape, list) else [shape])]
            raw = np.fromfile(directory / f"out_{name}.f64", dtype="<f8")
            outputs[name] = raw.reshape(shape, order="F") if len(shape) > 1 else raw
        return {"outputs": outputs, "versions": meta["versions"]}


def py_version(distribution: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(distribution)
    except PackageNotFoundError as error:
        raise SkipCell(f"{distribution} is not installed") from error


def compare(reference, native) -> dict:
    """Elementwise comparison at the equivalence budget."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(native, dtype=float)
    if a.shape != b.shape:
        # (n,) against (n, 1) is the same vector; anything else is a mismatch.
        if (
            a.size == b.size
            and min(a.ndim, b.ndim) <= 1
            and max(a.shape + b.shape) == a.size
        ):
            a, b = a.reshape(-1), b.reshape(-1)
        else:
            return {
                "shape_reference": list(a.shape),
                "shape_native": list(b.shape),
                "within_budget": False,
                "max_abs_diff": None,
                "max_rel_diff": None,
            }
    if a.size == 0:
        return {"within_budget": True, "max_abs_diff": 0.0, "max_rel_diff": 0.0, "n": 0}
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    scale = np.where(both_nan, 0.0, np.abs(a))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(scale > 0, diff / scale, np.where(diff > 0, np.inf, 0.0))
    ok = bool(
        np.all(diff <= ATOL + RTOL * scale) and not np.any(np.isnan(a) ^ np.isnan(b))
    )
    return {
        "within_budget": ok,
        "max_abs_diff": float(np.max(diff)),
        "max_rel_diff": float(np.max(rel)),
        "n": int(a.size),
    }


def sign_align(reference, native):
    """Flip each native column to the sign of the reference column (loadings and
    scores are defined only up to sign; the convention is recorded in the cell)."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(native, dtype=float)
    if a.ndim != 2 or a.shape != b.shape:
        return b
    signs = np.sign(np.sum(a * b, axis=0))
    signs[signs == 0] = 1.0
    return b * signs


@dataclass
class Case:
    """One native-versus-reference comparison cell.

    ``reference`` and ``native`` return dicts of named arrays; ``compare_keys``
    maps a reference key to the native key it must equal. ``aligned`` lists the
    keys compared after per-column sign alignment.
    """

    method: str
    reference_id: str
    role: str  # "primary" | "secondary"
    implementation: str
    scenario: str
    reference: Callable[[], dict]
    native: Callable[[], dict]
    compare_keys: dict[str, str]
    parameters: dict = field(default_factory=dict)
    mapping: str = ""
    aligned: tuple[str, ...] = ()
    # Set when the reference only covers part of the native method's domain: an
    # outside result is then recorded as "outside-domain" with this explanation.
    domain_note: str = ""

    @property
    def id(self) -> str:
        return f"{self.method}/{self.reference_id}/{self.scenario}"


def run_case(case: Case) -> dict:
    cell = {
        "id": case.id,
        "method": case.method,
        "reference_id": case.reference_id,
        "role": case.role,
        "implementation": case.implementation,
        "scenario": case.scenario,
        "parameters": case.parameters,
        "parameter_mapping": case.mapping,
    }
    try:
        reference = case.reference()
        native = case.native()
    except SkipCell as skip:
        return {**cell, "status": "skipped", "reason": str(skip)}
    except Exception as error:  # noqa: BLE001 - a failed cell is recorded, never dropped
        return {
            **cell,
            "status": "error",
            "error": f"{type(error).__name__}: {error}"[-1200:],
        }
    outputs = reference.get("outputs", reference)
    if os.getenv("N4M_FAMILY_INPUTS") and case.role == "primary" and (
        (case.method == "models.sparse.sparse_pls_da" and "seed111-k2" in case.scenario)
        or (case.method == "models.transfer.di_pls" and "seed341" in case.scenario)
    ):
        from benchmarks.cross_binding.family_primaries import record

        if case.method == "models.sparse.sparse_pls_da":
            from benchmarks.cross_binding.model_references.sparse_local import (
                class_data,
            )
            from benchmarks.cross_binding.run_standalone_originals import mat

            x, labels, query = class_data(111, 3)
            record(case.method, outputs["classes"], {
                "method_id": case.method, "op": "fit", "params": case.parameters, "roles": ["predict_labels"],
                "inputs": {"X": mat(x), "labels": labels.astype(int).tolist()}, "eval": {"X": mat(query)},
            })
        else:
            record(case.method, outputs["predictions"])
    versions = reference.get("versions", {}) if "outputs" in reference else {}
    checks = {}
    for ref_key, nat_key in case.compare_keys.items():
        value = native[nat_key]
        if ref_key in case.aligned:
            value = sign_align(outputs[ref_key], value)
        checks[ref_key] = {"native_output": nat_key, **compare(outputs[ref_key], value)}
    ok = all(c["within_budget"] for c in checks.values())
    domain_note = reference.get("domain_note") or case.domain_note
    status = "within" if ok else ("outside-domain" if domain_note else "outside")
    if status == "outside" and case.method == "models.regularized.continuum_regression":
        from benchmarks.cross_binding import reference_model
        from benchmarks.cross_binding.qualification_validation import (
            budget,
            warning_justification,
        )

        identity = {
            "role": "reference", "implementation": case.implementation,
            "language": "R", "version": versions.get("JICO"),
        }
        if reference_model.classify_reference(case.method, identity) == ("primary", case.reference_id):
            failed = [key for key, check in checks.items() if not check["within_budget"]]
            for ref_key in failed:
                if checks[ref_key]["max_abs_diff"] is None:
                    continue
                try:
                    score = budget(native[case.compare_keys[ref_key]], outputs[ref_key])
                except ValueError:
                    continue  # Keep the failed structural comparison.
                warning = warning_justification(case.method, case.scenario, ref_key, score, case.reference_id)
                if warning:
                    checks[ref_key]["justified_warning"] = warning
            if all("justified_warning" in checks[key] for key in failed):
                status = "warning"
    # A mismatching cell can carry nan or inf differences; the artifact is strict
    # JSON, so those are stored as null and flagged, and the worst values are the
    # largest finite ones.
    nonfinite = False
    for check in checks.values():
        for key in ("max_abs_diff", "max_rel_diff"):
            if check.get(key) is not None and not np.isfinite(check[key]):
                check[key] = None
                nonfinite = True
    worst_abs = max((c["max_abs_diff"] or 0.0) for c in checks.values())
    worst_rel = max((c["max_rel_diff"] or 0.0) for c in checks.values())
    if nonfinite:
        cell["nonfinite_difference"] = True
    if domain_note:
        cell["domain_note"] = domain_note
    return {
        **cell,
        "status": status,
        "reference_versions": versions,
        "max_abs_diff": worst_abs,
        "max_rel_diff": worst_rel,
        "checks": checks,
    }


def native_model(role: str, params: dict, X, y=None, **fit_inputs):
    """Fit one n4m role through the C ABI and return the model."""
    from n4m import roles

    model = getattr(roles, role)(**params)
    return (
        model.fit(X, y, **fit_inputs) if y is not None else model.fit(X, **fit_inputs)
    )


def spectra(seed: int, n: int, p: int, k: int = 3, noise: float = 0.05):
    """Smooth NIR-like matrix of rank ~k with offsets, plus a linear response."""
    rng = np.random.default_rng(seed)
    wavelengths = np.linspace(0, 1, p)
    loadings = np.stack(
        [np.exp(-(((wavelengths - c) / 0.18) ** 2)) for c in np.linspace(0.2, 0.8, k)]
    )
    scores = rng.normal(size=(n, k))
    X = scores @ loadings + 2.0 + noise * rng.normal(size=(n, p))
    beta = rng.normal(size=k)
    y = scores @ beta + 0.05 * rng.normal(size=n)
    return X, y, scores
