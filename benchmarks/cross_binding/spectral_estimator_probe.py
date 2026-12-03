"""Build and drive the standalone C ABI spectral estimator probe on Linux."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_suffix(".cpp")
ROOT = SOURCE.parents[2]
SYMBOL = "n4m_estimator_fit + n4m_estimator_transform"
TIMING_SCOPE = "Native estimator construction, fit, transform and fitted-axis retrieval"


class UnsupportedProfile(RuntimeError):
    """The standalone probe does not implement this profile."""


def build_probe(directory: Path, library: Path) -> Path:
    """Link the probe against the same built library used by the Python binding."""
    if sys.platform != "linux":
        raise RuntimeError(
            "The spectral C ABI probe currently requires a Linux release build"
        )
    build = next(
        (
            parent
            for parent in library.parents
            if (parent / "generated/n4m/n4m_export.h").is_file()
        ),
        None,
    )
    if build is None:
        raise RuntimeError(
            f"No generated C API headers in the native build for {library}"
        )
    probe = directory / "spectral_estimator_probe"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O2",
            "-I",
            str(ROOT / "cpp/include"),
            "-I",
            str(build / "generated"),
            str(SOURCE),
            str(library),
            f"-Wl,-rpath,{library.parent}",
            "-ldl",
            "-o",
            str(probe),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    )
    return probe


def _scalar(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(float(value))
    if (
        isinstance(value, str)
        and value
        and not any(character.isspace() for character in value)
    ):
        return value
    raise UnsupportedProfile(f"Unsupported parameter value {value!r}")


def _matrix(values: np.ndarray | None) -> str:
    if values is None:
        return "0 0"
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    rows, cols = values.shape
    return f"{rows} {cols} " + " ".join(map(str, values.ravel()))


def probe_transform(
    probe: Path,
    library: Path,
    revision: str,
    version: str,
    method: str,
    parameters: dict,
    train: np.ndarray,
    evaluation: np.ndarray,
    target: np.ndarray | None,
    axis: np.ndarray | None,
    output_axis: bool,
) -> tuple[np.ndarray | tuple[np.ndarray, np.ndarray], float]:
    """Run one native measurement, returning values and in-process elapsed milliseconds."""
    axis_values = () if axis is None else axis
    lines = [
        _matrix(train),
        _matrix(evaluation),
        _matrix(target),
        f"{len(axis_values)} " + " ".join(map(str, axis_values)),
        str(int(output_axis)),
        str(len(parameters)),
    ]
    for name, value in parameters.items():
        if isinstance(value, (tuple, list, np.ndarray)):
            tokens = [str(len(value)), *map(_scalar, value)]
        else:
            tokens = [_scalar(value)]
        lines.append(" ".join([name, *tokens]))
    result = subprocess.run(
        [str(probe), method],
        check=False,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode == 2:
        raise UnsupportedProfile(result.stderr.strip())
    result.check_returncode()
    loaded_library, loaded_revision, loaded_version, metrics, *values = (
        result.stdout.splitlines()
    )
    if (Path(loaded_library).resolve(), loaded_revision, loaded_version) != (
        library.resolve(),
        revision,
        version,
    ):
        raise RuntimeError(
            "C ABI probe loaded a different library from the Python binding"
        )
    elapsed, rows, columns, axis_size = metrics.split()
    count = int(axis_size)
    if len(values) != int(rows) * int(columns) + count or bool(count) != output_axis:
        raise RuntimeError("C ABI probe returned an inconsistent result shape")
    output = np.asarray(values, dtype=np.float64)
    transformed = output[: output.size - count].reshape(int(rows), int(columns))
    data = (transformed, output[-count:]) if output_axis else transformed
    return data, float(elapsed)
