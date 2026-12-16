"""Reproduce the BEADS iteration, solver and precision comparisons."""

from __future__ import annotations

import argparse
import json
import os
import platform
from importlib.metadata import version
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from mpmath import __version__ as mpmath_version
from mpmath import mp

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualify_predict import digest
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.cross_binding.spectral_live_evidence import (
    BEADS,
    BEADS_PARAMS,
    BEADS_TOLERANCE,
    BEADS_TOOLBOX_SHA256,
    native_beads,
    octave_beads,
    pybaselines_beads,
)


def band_row(index, size, width):
    return range(max(0, index - width), min(size, index + width + 1))


def dot(left, right):
    return sum(value * right.get(j, 0) for j, value in left.items())


def product(matrix, vector):
    return [sum(value * vector[j] for j, value in row.items()) for row in matrix]


def cholesky(matrix, width):
    factor = []
    for i, row in enumerate(matrix):
        factor.append({})
        for j in range(max(0, i - width), i + 1):
            value = row[j] - dot(factor[i], factor[j])
            factor[i][j] = mp.sqrt(value) if i == j else value / factor[j][j]
    return factor


def solve(factor, vector, width):
    forward = []
    for i, row in enumerate(factor):
        residual = vector[i] - sum(
            value * forward[j] for j, value in row.items() if j < i
        )
        forward.append(residual / row[i])
    result = [0] * len(vector)
    for i in reversed(range(len(vector))):
        upper = range(i + 1, min(len(vector), i + width + 1))
        residual = forward[i] - sum(factor[j][i] * result[j] for j in upper)
        result[i] = residual / factor[i][i]
    return result


def corrected_spectra(spectra, digits, *, estimate_condition=False, trajectory=None):
    max_condition = None
    with mp.workdps(digits):
        size = spectra.shape[1]
        cutoff = mp.tan(mp.pi * mp.mpf("0.005")) ** 2
        a = [
            {j: 2 + 2 * cutoff if j == i else -1 + cutoff for j in band_row(i, size, 1)}
            for i in range(size)
        ]
        b = [
            {j: 2 if j == i else -1 for j in band_row(i, size, 1)} for i in range(size)
        ]
        a_factor = cholesky(a, 1)
        btb = [{j: dot(b[i], b[j]) for j in band_row(i, size, 2)} for i in range(size)]
        differences = [
            ({i + j: value for j, value in enumerate(stencil)}, weight)
            for stencil, weight in (
                ((-1, 1), BEADS_PARAMS["lam_1"]),
                ((1, -2, 1), BEADS_PARAMS["lam_2"]),
            )
            for i in range(size - len(stencil) + 1)
        ]
        peak_weight = mp.mpf(str(BEADS_PARAMS["lam_0"]))
        epsilon = mp.mpf("1e-6")
        asymmetry = 6

        def high_pass(signal):
            return product(b, solve(a_factor, signal, 1))

        penalty_offset = product(a, [peak_weight * (1 - asymmetry) / 2] * size)
        corrected = []
        coordinate = -1 + (2 / (size - 1)) * np.arange(size)
        for signal in spectra:
            ymin = signal.min()
            left, right = signal[0] - ymin, signal[-1] - ymin
            curvature = (right + left) / 2
            parabola = (
                ymin
                + (curvature - left) * coordinate
                + curvature * coordinate * coordinate
            )
            y = [mp.mpf(float(value)) for value in signal - parabola]
            peaks = y
            if trajectory is not None:
                trajectory.append([np.array(y, float)])
            rhs = [
                value - offset
                for value, offset in zip(
                    product(b, high_pass(y)), penalty_offset, strict=True
                )
            ]
            for _ in range(BEADS_PARAMS["max_iter"] + 1):
                m = [
                    {i: peak_weight * (1 + asymmetry) / (2 * max(abs(value), epsilon))}
                    for i, value in enumerate(peaks)
                ]
                for difference, weight in differences:
                    derivative = sum(
                        coefficient * peaks[j] for j, coefficient in difference.items()
                    )
                    reweight = weight / (abs(derivative) + epsilon)
                    for i, left_coefficient in difference.items():
                        for j, right_coefficient in difference.items():
                            m[i][j] = (
                                m[i].get(j, 0)
                                + reweight * left_coefficient * right_coefficient
                            )
                ma = [
                    {j: dot(m[i], a[j]) for j in band_row(i, size, 3)}
                    for i in range(size)
                ]
                normal = [
                    {
                        j: sum(value * ma[k].get(j, 0) for k, value in a[i].items())
                        + btb[i].get(j, 0)
                        for j in range(max(0, i - 4), i + 1)
                    }
                    for i in range(size)
                ]
                if estimate_condition:
                    matrix = np.zeros((size, size))
                    for i, row in enumerate(normal):
                        for j, value in row.items():
                            matrix[i, j] = matrix[j, i] = float(value)
                    max_condition = max(
                        max_condition or 0, float(np.linalg.cond(matrix))
                    )
                peaks = product(a, solve(cholesky(normal, 4), rhs, 4))
                if trajectory is not None:
                    trajectory[-1].append(np.array(peaks, float))
            residual = high_pass(
                [value - peak for value, peak in zip(y, peaks, strict=True)]
            )
            corrected.append(
                [
                    float(peak + noise)
                    for peak, noise in zip(peaks, residual, strict=True)
                ]
            )
    return np.array(corrected), max_condition


def baseline_control(spectra, native, stock):
    """Differentiate the 30 fixed BEADS updates along the high-precision path."""
    from benchmarks.campaign.rounding_controls import paired_control

    low, _ = corrected_spectra(spectra, 50)
    trajectory = []
    high, _ = corrected_spectra(spectra, 80, trajectory=trajectory)
    np.testing.assert_array_equal(low, high)
    width = spectra.shape[1]
    eye = np.eye(width)
    b = 2 * eye - np.eye(width, k=1) - np.eye(width, k=-1)
    a = b + np.tan(np.pi * 0.005) ** 2 * (4 * eye - b)
    high_pass = np.linalg.solve(a, b)
    gram = high_pass.T @ high_pass
    differences = np.vstack([np.diff(eye, n=i, axis=0) for i in (1, 2)])
    penalties = np.concatenate(
        [np.full(width - i, BEADS_PARAMS[f"lam_{i}"]) for i in (1, 2)]
    )
    amplitude = BEADS_PARAMS["lam_0"] * (1 + 6) / 2
    eps = 1e-6
    z = -1 + (2 / (width - 1)) * np.arange(width)
    jacobian = np.zeros((spectra.size, spectra.size))
    for row, (signal, steps) in enumerate(zip(spectra, trajectory, strict=True)):
        # Differentiate the endpoint parabola on the observed minimum branch.
        centered = eye - np.outer(1 - z**2, eye[signal.argmin()])
        centered[:, 0] -= (z**2 - z) / 2
        centered[:, -1] -= (z**2 + z) / 2
        derivative = centered
        for previous, peaks in pairwise(steps):
            # In signal coordinates each update solves (H' H + M) p = rhs.
            # Its derivative solves the same system with rhs' - M' p.
            values = differences @ previous
            denom = abs(values) + eps
            levels = np.maximum(abs(previous), eps)
            system = gram + np.diag(amplitude / levels)
            system += differences.T @ ((penalties / denom)[:, None] * differences)
            slope = amplitude * np.sign(previous) * (abs(previous) > eps) / levels**2
            weights = penalties * np.sign(values) * (differences @ peaks) / denom**2
            rhs = gram @ centered + (slope * peaks)[:, None] * derivative
            rhs += differences.T @ (weights[:, None] * (differences @ derivative))
            derivative = np.linalg.solve(system, rhs)
        block = slice(row * width, (row + 1) * width)
        jacobian[block, block] = eye - derivative - high_pass @ (centered - derivative)
    return paired_control(spectra, spectra - high, jacobian, native, stock)


def compare(left, right, outputs):
    reference = outputs[right]
    delta = np.abs(outputs[left] - reference)
    rtol, atol = BEADS_TOLERANCE
    return {
        "left": left,
        "right": right,
        "max_absolute_delta": float(delta.max()),
        "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(reference)),
        "outside_tolerance": int(
            np.count_nonzero(delta > atol + rtol * np.abs(reference))
        ),
        "values_compared": delta.size,
    }


def diagnose(directory, row):
    descriptor = row["scenario"]["inputs"]["X"]
    spectra = read_output(directory, descriptor)
    outputs = {}
    cases = []
    for iterations in (2, 3, 30):
        params = {**BEADS_PARAMS, "max_iter": iterations - 1}
        native, octave, python = (
            f"{name} ({iterations})" for name in ("n4m", "Octave", "pybaselines")
        )
        outputs[native] = native_beads(spectra, params)
        outputs[octave], octave_versions, _ = octave_beads(
            spectra, iterations=iterations
        )
        outputs[python] = pybaselines_beads(spectra, params)
        cases.extend(combinations((native, octave, python), 2))
    cases.extend(
        (f"{name} (2)", f"{name} (30)") for name in ("n4m", "Octave", "pybaselines")
    )
    outputs["Octave (30, QR)"], _, _ = octave_beads(spectra, solver="qr")
    cases.append(("Octave (30, QR)", "n4m (30)"))

    result = {
        "scenario": row["scenario"]["id"],
        "input": descriptor,
        "seed": row["scenario"]["seed"],
        "parameters": row["scenario"]["parameters"],
        "octave_versions": octave_versions,
    }
    if row["scenario"]["id"].endswith("/uniform/beads"):
        outputs["Octave (30, bandden=1)"], _, _ = octave_beads(
            spectra, solver="no_banded"
        )
        precision50, _ = corrected_spectra(spectra, 50)
        precision80, max_condition = corrected_spectra(
            spectra, 80, estimate_condition=True
        )
        if not np.array_equal(precision50, precision80):
            raise ValueError(
                "The 50- and 80-digit results disagree after rounding to float64"
            )
        outputs["mpmath (80 digits)"] = precision80
        result.update(
            precision_digits_agree_after_rounding=[50, 80],
            max_normal_condition_2=max_condition,
        )
        cases.append(("Octave (30, bandden=1)", "Octave (30)"))
        cases.extend(
            (name, "mpmath (80 digits)")
            for name in (
                "n4m (30)",
                "Octave (30)",
                "Octave (30, bandden=1)",
                "Octave (30, QR)",
                "pybaselines (30)",
            )
        )
    if any(
        output.shape != spectra.shape or not np.isfinite(output).all()
        for output in outputs.values()
    ):
        raise ValueError(
            "The implementations must return complete finite corrected spectra"
        )
    result["comparisons"] = [compare(left, right, outputs) for left, right in cases]
    return result


def main() -> None:
    from n4m._ffi import library_path
    from pybaselines.misc import _HAS_NUMBA

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "receipt", type=Path, help="Live spectral evidence JSON from the BEADS campaign"
    )
    parser.add_argument(
        "--json", type=Path, help="Write the diagnostic results and provenance to JSON"
    )
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    native_sha256 = digest(Path(library_path()).read_bytes())
    if receipt["native_library_sha256"] != native_sha256:
        parser.error("The loaded n4m library must match the receipt")
    rows = {
        cell["scenario"]["id"]: cell
        for cell in receipt["cells"]
        if cell["method"] == BEADS
    }
    expected_cases = [
        f"live-spectral/{BEADS}/{name}/beads"
        for name in ("gaussian", "laplace", "uniform")
    ]
    if any(
        case not in rows or rows[case]["scenario"]["parameters"] != BEADS_PARAMS
        for case in expected_cases
    ):
        parser.error(
            "The receipt must contain the three fixed-iteration BEADS scenarios"
        )
    report = {
        "source_revision": receipt["release_sha"],
        "diagnostic_source_sha256": digest(Path(__file__).read_bytes()),
        "native_library_sha256": native_sha256,
        "toolbox_sha256": BEADS_TOOLBOX_SHA256,
        "host": execution_host(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "python": platform.python_version(),
        "dependencies": {
            **{key: version(key) for key in ("numpy", "scipy", "pybaselines")},
            "mpmath": mpmath_version,
        },
        "pybaselines_solver": "banded" if _HAS_NUMBA else "sparse",
        "rtol": BEADS_TOLERANCE[0],
        "atol": BEADS_TOLERANCE[1],
        "scenarios": [
            diagnose(args.receipt.parent, rows[case]) for case in expected_cases
        ],
    }
    if args.json:
        args.json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    for scenario in report["scenarios"]:
        print(f"\n{scenario['scenario']}")
        print(
            "| Compared | Reference | Max absolute delta | Relative L2 | Outside tolerance |"
        )
        print("| --- | --- | ---: | ---: | ---: |")
        for check in scenario["comparisons"]:
            print(
                f"| {check['left']} | {check['right']} | {check['max_absolute_delta']:.6g} | "
                f"{check['relative_l2']:.3%} | {check['outside_tolerance']}/{check['values_compared']} |"
            )
        if condition := scenario.get("max_normal_condition_2"):
            print(
                f"\n50 and 80 decimal digits agree after rounding to binary64. Maximum normal-system condition estimate: {condition:.3g}."
            )


if __name__ == "__main__":
    main()
