# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run published implementations (R packages, GNU Octave code, Python packages) on exact binary64 inputs.

An adapter calls the published function itself with the parameters mapped from the native method and returns its
binary64 output. Inputs and outputs cross the process boundary as raw little-endian binary64 files, so no decimal
round trip enters a comparison. Authors' code that is not on a package index is pinned by SHA-256 and refused when
the archive differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DRIVERS = (
    Path(__file__).resolve().parents[1]
    / "qualification_drivers"
    / "published_references"
)
REPO = Path(__file__).resolve().parents[3]


def qualification_root() -> Path:
    """The durable directory of the published-reference environments and authors' sources, outside any repository.

    ``N4M_QUALIFICATION_ENVS`` names it; the default is ``.qualification-envs`` beside the checkouts of the workspace.
    It holds ``published-sources/`` (the SHA-256 pinned authors' code, see ``sources.py``) and ``pycaltransfer/`` (a
    Python environment, see ``transfer.py``).
    """
    return Path(
        os.environ.get("N4M_QUALIFICATION_ENVS") or REPO.parent / ".qualification-envs"
    )


# The equivalence budget of the reference model (parity/reference_model.json).
ATOL = 1e-12
RTOL = 1e-10


def _environment_binary(name: str, variable: str, *fallback: str) -> str | None:
    """Resolve an executable from the declared environment prefix, then PATH."""
    for key in (variable, "N4M_R_ENV", "PLS4ALL_R_ENV"):
        prefix = os.environ.get(key)
        if prefix and (candidate := Path(prefix) / "bin" / name).exists():
            return str(candidate)
    for candidate in (name, *fallback):
        if found := shutil.which(candidate):
            return found
    return None


def rscript() -> str | None:
    return _environment_binary("Rscript", "N4M_R_ENV")


def octave() -> str | None:
    if explicit := os.environ.get("N4M_OCTAVE"):
        return explicit
    return _environment_binary("octave-cli", "N4M_R_ENV")


@dataclass
class Run:
    """The outputs of one reference run and what produced them."""

    outputs: dict[str, np.ndarray]
    versions: dict[str, str]
    notes: dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_file(variable: str, sha256: str, label: str) -> Path:
    """The authors' source named by ``variable``; any other bytes are refused before the interpreter starts."""
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable} to {label}")
    path = Path(value)
    if sha256_file(path) != sha256:
        raise ValueError(f"{label} has an unexpected SHA-256")
    return path


def _write(path: Path, matrix: np.ndarray) -> list[int]:
    array = np.atleast_2d(np.asarray(matrix, dtype=np.float64))
    np.ascontiguousarray(array).astype("<f8", copy=False).tofile(path)
    return [int(array.shape[0]), int(array.shape[1])]


def _read(path: Path, shape: list[int]) -> np.ndarray:
    return np.fromfile(path, dtype="<f8").reshape(shape)


def _exchange(
    command: list[str],
    work: Path,
    inputs: dict[str, np.ndarray],
    params: dict,
    timeout: float,
    env: dict | None = None,
) -> Run:
    shapes = {
        name: _write(work / f"{name}.f64", value) for name, value in inputs.items()
    }
    (work / "request.json").write_text(
        json.dumps({"params": params, "inputs": shapes}, allow_nan=False)
    )
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False, env=env
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} failed with status {done.returncode}: {done.stderr.strip()[-2000:]}"
        )
    response = json.loads((work / "response.json").read_text())
    return Run(
        {
            name: _read(work / f"{name}.f64", shape)
            for name, shape in response["outputs"].items()
        },
        {key: str(value) for key, value in response["versions"].items()},
        response.get("notes", {}),
    )


def _stage(work: Path, sources: Mapping[str, Path] | None) -> None:
    """Copy the pinned authors' files to ``WORKDIR/src`` so the interpreter sees those bytes and no other.

    A ``.zip`` source is unpacked there without its top-level folder (the authors' own layout, e.g. ``private/``).
    """
    (work / "src").mkdir()
    for name, path in (sources or {}).items():
        if not str(path).endswith(".zip"):
            shutil.copyfile(path, work / "src" / name)
            continue
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                parts = Path(member.filename).parts
                if member.is_dir() or "__MACOSX" in parts or parts[-1] == ".DS_Store":
                    continue
                target = work / "src" / Path(*parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))


def run_r(
    driver: str,
    operation: str,
    inputs: dict[str, np.ndarray],
    params: dict,
    *,
    sources: Mapping[str, Path] | None = None,
    timeout: float = 300,
) -> Run:
    """Run ``qualification_drivers/published_references/<driver>.R`` operation in a fresh ``Rscript --vanilla``."""
    binary = rscript()
    if binary is None:
        raise FileNotFoundError("Rscript is not available")
    with tempfile.TemporaryDirectory() as work:
        _stage(Path(work), sources)
        command = [binary, "--vanilla", str(DRIVERS / f"{driver}.R"), operation, work]
        return _exchange(command, Path(work), inputs, params, timeout)


def run_octave(
    script: str,
    operation: str,
    inputs: dict[str, np.ndarray],
    params: dict,
    *,
    sources: Mapping[str, Path] | None = None,
    timeout: float = 600,
) -> Run:
    """Run ``qualification_drivers/published_references/<script>.m`` in GNU Octave.

    ``sources`` maps file names to the authors' files, staged in ``WORKDIR/src`` and added to the path by the driver.
    """
    binary = octave()
    if binary is None:
        raise FileNotFoundError("octave-cli is not available")
    with tempfile.TemporaryDirectory() as work:
        _stage(Path(work), sources)
        call = f"addpath('{DRIVERS}'); {script}('{operation}', '{work}');"
        command = [
            binary,
            "--quiet",
            "--norc",
            "--no-history",
            "--no-gui",
            "--eval",
            call,
        ]
        # A relocatable (conda) Octave finds its own scripts only through OCTAVE_HOME.
        env = {"OCTAVE_HOME": str(Path(binary).resolve().parents[1]), **os.environ}
        return _exchange(command, Path(work), inputs, params, timeout, env)


def run_python(
    driver: str,
    operation: str,
    inputs: dict[str, np.ndarray],
    params: dict,
    *,
    interpreter: str | Path,
    env: dict[str, str] | None = None,
    timeout: float = 300,
) -> Run:
    """Run ``qualification_drivers/published_references/<driver>.py`` in another Python environment.

    For a published package whose supported dependency versions differ from the qualification environment's.
    """
    with tempfile.TemporaryDirectory() as work:
        _stage(Path(work), None)
        command = [
            str(interpreter),
            "-I",
            str(DRIVERS / f"{driver}.py"),
            operation,
            work,
        ]
        return _exchange(command, Path(work), inputs, params, timeout, env=env)


def r_package_available(*packages: str) -> bool:
    """Whether every named package loads in the declared R runtime."""
    binary = rscript()
    if binary is None:
        return False
    expression = " && ".join(
        f'requireNamespace("{name}", quietly = TRUE)' for name in packages
    )
    done = subprocess.run(
        [binary, "--vanilla", "-e", f"quit(status = !({expression}))"],
        capture_output=True,
        timeout=120,
        check=False,
    )
    return done.returncode == 0


def octave_available() -> bool:
    return octave() is not None


@dataclass(frozen=True)
class Agreement:
    """Elementwise comparison of a native result with a reference at the equivalence budget."""

    max_abs: float
    max_rel: float
    worst_ratio: (
        float  # max |d| / (atol + rtol |reference|); at most 1 is inside the budget
    )
    within_budget: bool
    shape: tuple[int, ...]

    def as_dict(self) -> dict:
        return {
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "worst_budget_ratio": self.worst_ratio,
            "within_budget": self.within_budget,
            "shape": list(self.shape),
        }


def compare(
    native: np.ndarray, reference: np.ndarray, *, atol: float = ATOL, rtol: float = RTOL
) -> Agreement:
    native = np.asarray(native, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if native.shape != reference.shape:
        raise ValueError(
            f"shape mismatch: native {native.shape}, reference {reference.shape}"
        )
    if not (np.isfinite(native).all() and np.isfinite(reference).all()):
        raise ValueError("a non-finite value reached the comparison")
    delta = np.abs(native - reference)
    scale = np.abs(reference)
    allowed = atol + rtol * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(scale > 0, delta / scale, np.where(delta > 0, np.inf, 0.0))
    ratio = float((delta / allowed).max()) if delta.size else 0.0
    return Agreement(
        float(delta.max()) if delta.size else 0.0,
        float(relative.max()) if delta.size else 0.0,
        ratio,
        ratio <= 1.0,
        native.shape,
    )
