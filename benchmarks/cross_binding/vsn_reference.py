# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the unchanged published MBA-GUI VSN with an Octave RNG recorder."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.qualification_validation import qualified_edge

METHOD = "preprocessing.scatter.vsn"
MBA_REV = "17e04f07a6a53e0600d41ae20a5c5f446b9e3aff"
FRUITNIR_REV = "98e984b3bff70610e4f96f8c7c6f0214ae470f71"
SOURCE_HASH = "2b9a2dbfd656e6757a6548522186c1d560764937baa5cad154a94cde4d328644"
ARCHIVES = {
    "mba": (
        "Multi-block",
        MBA_REV,
        "Toolbox.zip",
        "Toolbox/Preprocessing/vsn.m",
        "390604879d696834890201388a254f200d90be09c4da540408748f59fc7d61bb",
    ),
    "fruitnir": (
        "FRUITNIR",
        FRUITNIR_REV,
        "Fruitnir_functions.zip",
        "Fruitnir_functions/Preprocessing/vsn.m",
        "11f6c3f6f36c816e244d90c26cf366aee6f3ac47cfed4617eb45eab317fe4a60",
    ),
}
DRIVER = Path(__file__).with_name("vsn_octave").resolve() / "run_vsn.m"
ATOL, RTOL = reference_model.equivalence_budget()


def octave_path() -> str | None:
    return shutil.which(os.environ.get("N4M_VSN_OCTAVE", "octave"))


def pinned_source(distribution: str = "mba") -> Path:
    """Verify the archive and extracted function every time, then return its local directory."""
    repo, commit, archive_name, member, digest = ARCHIVES[distribution]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = (cache / "n4m-references" / "vsn").resolve()
    checkout = Path(__file__).resolve().parents[2]
    if cache.is_relative_to(checkout):
        raise ValueError("VSN reference cache must be outside the Methods checkout")
    cache.mkdir(parents=True, exist_ok=True)
    archive_path = cache / archive_name
    if not archive_path.exists():
        url = f"https://raw.githubusercontent.com/puneetmishra2/{repo}/{commit}/{archive_name}"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"{archive_name} SHA-256 mismatch")
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(archive_path)
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{archive_path} SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        source = archive.read(member)
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise ValueError(f"{member} SHA-256 mismatch")
    destination = cache / commit
    destination.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=destination, delete=False) as tmp:
        tmp.write(source)
    Path(tmp.name).replace(destination / "vsn.m")
    return destination


@dataclass(frozen=True)
class Case:
    name: str
    train_rows: int
    width: int
    parameters: int
    pairs: int
    iterations: int
    seed: int
    tolerance: float = 0.003

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed + 127)
        x = np.arange(1, self.width + 1)
        shape = np.sin(x * 0.42) + np.cos(x * 0.92) * 0.37 + 2.4
        n = self.train_rows + 3
        X = rng.uniform(0.6, 1.8, (n, 1)) * shape
        for degree in range((self.parameters or 4) - 1):
            X += rng.normal(0, 0.2, (n, 1)) * (x / self.width) ** degree
        X[:, self.width // 2 : self.width // 2 + self.width // 3] += rng.normal(
            0, 0.18, (n, self.width // 3)
        )
        X += rng.normal(0, 2e-5, X.shape)
        return X[: self.train_rows], X[self.train_rows :]

    def native_params(self) -> dict[str, int | float | str]:
        return {
            "n_parameters": self.parameters,
            "n_pairs": self.pairs,
            "n_iterations": self.iterations,
            "tolerance": self.tolerance,
            "preset": "matlab",
            **({"weight_power": 2} if self.parameters == 0 and self.tolerance == 0 else {}),
        }


CUBIC_CONDITIONING = Case("cubic-wide", 11, 33, 5, 28, 31, 28)
CASES = (
    Case("multiplicative", 6, 13, 1, 16, 20, 3),
    Case("affine", 7, 17, 2, 19, 23, 8),
    Case("linear", 10, 23, 3, 26, 31, 14),
    Case("quadratic", 9, 29, 4, 33, 37, 22),
    Case("cubic", 11, 13, 5, 28, 31, 28),
    Case("automatic", 7, 19, 0, 13, 17, 37, 0),
    CUBIC_CONDITIONING,
)


@dataclass(frozen=True)
class OctaveResult:
    records: list[list[int]]
    raw_weights: np.ndarray
    effective_weights: np.ndarray
    calibration: np.ndarray
    held_out: np.ndarray
    parameters: int
    tolerance: float
    runtime: str


def _index_records(path: Path, case: Case) -> list[list[int]]:
    log = iter(path.read_text().splitlines())
    records = []
    orders = [case.parameters] if case.parameters else list(range(1, 6)) * 9
    for order in orders:
        for _ in range(case.pairs):
            calls = [(case.train_rows, 2)] + [(case.width, order)] * case.iterations
            for population, size in calls:
                line = next(log, "")
                call, sep, values = line.partition(":")
                if not sep or call != f"randperm {population} {size}":
                    raise ValueError(f"Unexpected Octave RNG call: {line!r}")
                indices = [int(x) - 1 for x in values.split()]
                if (
                    len(indices) != size
                    or len(set(indices)) != size
                    or not all(0 <= j < population for j in indices)
                ):
                    raise ValueError(f"Invalid Octave RNG result: {line!r}")
                records.append(indices)
    if next(log, None) is not None:
        raise ValueError("Octave emitted surplus random draws")
    return records


def octave_reference(case: Case, distribution: str = "mba") -> OctaveResult:
    octave = octave_path()
    if not octave:
        raise FileNotFoundError("Set N4M_VSN_OCTAVE to GNU Octave")
    source = pinned_source(distribution)
    train, query = case.matrices()
    with TemporaryDirectory(prefix="n4m-vsn-") as directory:
        path = Path(directory)
        np.savetxt(path / "train.csv", train, fmt="%.17g", delimiter=",")
        np.savetxt(path / "held-out.csv", query, fmt="%.17g", delimiter=",")
        command = [
            octave,
            "--quiet",
            "--no-gui",
            "--no-init-file",
            str(DRIVER),
            str(source),
            str(case.parameters),
            str(case.tolerance),
            str(case.pairs),
            str(case.iterations),
            str(case.seed),
        ]
        run = subprocess.run(
            command, cwd=path, text=True, capture_output=True, timeout=120, check=False
        )
        if run.returncode:
            raise RuntimeError(f"Octave exited {run.returncode}: {run.stderr}")
        records = _index_records(path / "draws.txt", case)
        weights = np.loadtxt(path / "weights.csv", delimiter=",", ndmin=2)
        q, tolerance = np.loadtxt(path / "resolved.csv", delimiter=",")
        return OctaveResult(
            records,
            np.sqrt(weights) if case.parameters == 0 else weights,
            weights,
            np.loadtxt(path / "training-result.csv", delimiter=",", ndmin=2),
            np.loadtxt(path / "held-out-result.csv", delimiter=",", ndmin=2),
            int(q),
            float(tolerance),
            run.stdout.strip(),
        )


def errors(actual: np.ndarray, expected: np.ndarray) -> dict[str, float | bool]:
    delta = np.abs(actual - expected)
    nonzero = expected != 0
    return {
        "max_abs": float(delta.max()),
        "max_rel_nonzero": float(
            np.max(delta[nonzero] / np.abs(expected[nonzero]), initial=0)
        ),
        "within_budget": bool(np.all(delta <= ATOL + RTOL * np.abs(expected))),
    }


def correction_errors(
    spectra: np.ndarray,
    actual: np.ndarray,
    expected: np.ndarray,
    state: dict,
) -> dict:
    if state["n_parameters"] < 3:
        result = errors(actual, expected)
        return {**result, "status": "pass" if result["within_budget"] else "fail"}

    native = {
        "role": "native",
        "output": {"values": actual, "effective_weights": state["effective_weights"]},
        "conditioning_inputs": {
            "n_parameters": state["n_parameters"],
            "input_max_abs": float(np.max(np.abs(spectra))),
        },
    }
    reference = {
        "role": "reference",
        "reference_role": reference_model.PRIMARY,
        "output": {"values": expected},
    }
    edge = qualified_edge({"status": "pass"}, native, reference, method=METHOD)
    check = edge["validation"]
    return {
        **check,
        "max_abs": check.get("max_abs_diff"),
        "max_rel_nonzero": check.get("max_rel_diff"),
        "status": edge["status"],
    }


def compare_case(case: Case, distribution: str = "mba") -> dict:
    from n4m.roles import VariableSortingNormalization

    reference = octave_reference(case, distribution)
    train, query = case.matrices()
    fitted = VariableSortingNormalization(**case.native_params()).fit(
        train, draws=reference.records
    )
    state = fitted.fit_result_
    fit_checks = {
        "raw_weights": errors(state["raw_weights"], reference.raw_weights),
        "effective_weights": errors(
            state["effective_weights"], reference.effective_weights
        ),
        "tolerance": errors(
            np.array([state["tolerance"]]), np.array([reference.tolerance])
        ),
    }
    held_out = fitted.transform(query)
    if os.getenv("N4M_FAMILY_INPUTS") and case.name == "multiplicative":
        from benchmarks.cross_binding.family_primaries import record

        record("preprocessing.scatter.vsn", reference.held_out)
    spectrum_checks = {
        "calibration": correction_errors(
            train, fitted.transform(train), reference.calibration, state
        ),
        "held_out": correction_errors(query, held_out, reference.held_out, state),
    }
    measurements = {**fit_checks, **spectrum_checks}
    if case == CUBIC_CONDITIONING:
        pi = reference.effective_weights.ravel() / reference.effective_weights.sum()
        basis = np.vander(np.arange(1, case.width + 1, dtype=float), 4, increasing=True)
        design = basis * np.sqrt(pi[:, None])
        coeff = np.linalg.lstsq(design, np.sqrt(pi[:, None]) * query.T, rcond=None)[0]
        centered = query - coeff.T @ basis.T
        stable = centered / np.std(centered * pi, axis=1, ddof=1)[:, None]
        stable /= reference.effective_weights.sum()
        measurements["independent_stable_vs_octave"] = errors(
            stable, reference.held_out
        )
        measurements["native_vs_independent_stable"] = errors(held_out, stable)
    return {
        "name": case.name,
        "shape": list(train.shape),
        "resolved_parameters": reference.parameters,
        "native_parameters": state["n_parameters"],
        "resolved_tolerance": reference.tolerance,
        "records": len(reference.records),
        "runtime": reference.runtime,
        "measurements": measurements,
        "pass": state["n_parameters"] == reference.parameters
        and all(row["within_budget"] for row in fit_checks.values())
        and all(row["status"] == "pass" for row in spectrum_checks.values()),
    }


def nirapi_comparison(case: Case, *, include_operands: bool = False) -> dict:
    """Observe the secondary's own draws and returned frame without changing its code."""
    import sys
    from importlib.metadata import version
    from time import perf_counter
    from unittest.mock import patch

    from n4m.roles import VariableSortingNormalization
    from nirapi.preprocessing import VSN

    installed = version("nirapi")
    if installed != "1.0.0" or case.parameters != 2:
        raise ValueError("The secondary requires nirapi 1.0.0 and an affine case")
    train, query = case.matrices()
    draws: list[list[int]] = []
    choice = np.random.choice
    weights = None

    def record(*args, **kwargs):
        sample = choice(*args, **kwargs)
        draws.append(sample.tolist())
        return sample

    def observe(frame, event, _value):
        nonlocal weights
        if event == "return" and frame.f_code is VSN.__code__:
            weights = frame.f_locals["weighed_martix"].copy()

    profiler = sys.getprofile()
    rng = np.random.get_state()
    reference_started = perf_counter()
    try:
        np.random.seed(case.seed)
        with patch.object(np.random, "choice", record):
            sys.setprofile(observe)
            calibration = VSN(
                train,
                epsilon=case.tolerance,
                Ns_times=case.pairs,
                Nw_times=case.iterations,
            )
    finally:
        sys.setprofile(profiler)
        np.random.set_state(rng)

    if weights is None or len(draws) != case.pairs * (1 + case.iterations):
        raise ValueError(
            "The secondary fixture did not produce the expected sequence of draws"
        )
    held_out = VSN(query, weighed_martix=weights)
    reference_ms = (perf_counter() - reference_started) * 1000
    native_started = perf_counter()
    params = case.native_params()
    params["preset"] = "nirapi_1_0"
    fitted = VariableSortingNormalization(**params).fit(train, draws=draws)
    actual = {
        "raw_weights": fitted.fit_result_["raw_weights"],
        "calibration": fitted.transform(train),
        "held_out": fitted.transform(query),
    }
    reference = {
        "raw_weights": weights.reshape(1, -1),
        "calibration": calibration,
        "held_out": held_out,
    }
    result = {
        "name": case.name,
        "package": "nirapi",
        "version": installed,
        "records": len(draws),
        "secondary_weight_sum": float(weights.sum()),
        "native_weight_sum": float(fitted.fit_result_["raw_weights"].sum()),
        **{name: errors(values, reference[name]) for name, values in actual.items()},
    }
    if include_operands:
        result.update(
            operands={"native": actual, "reference": reference},
            elapsed_ms={
                "native": (perf_counter() - native_started) * 1000,
                "reference": reference_ms,
            },
            draws=draws,
        )
    return result


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", choices=ARCHIVES, default="mba")
    parser.add_argument(
        "--case",
        choices=[case.name for case in CASES],
        help="Select a named fixture or the wide cubic conditioning probe",
    )
    parser.add_argument(
        "--secondary", action="store_true", help="Run pinned nirapi 1.0.0 as well"
    )
    args = parser.parse_args()
    _, _, archive, _, digest = ARCHIVES[args.distribution]
    cases = (
        CASES
        if args.case is None
        else [case for case in CASES if case.name == args.case]
    )
    results = [compare_case(case, args.distribution) for case in cases]
    report = {
        "archive": archive,
        "archive_sha256": digest,
        "vsn_m_sha256": SOURCE_HASH,
        "atol": ATOL,
        "rtol": RTOL,
        "cases": results,
    }
    if args.secondary:
        report["secondary"] = nirapi_comparison(CASES[1])
    print(json.dumps(report, indent=2))
    return 0 if all(case["pass"] for case in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
