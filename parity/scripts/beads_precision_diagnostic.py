"""Diagnose BEADS solver sensitivity using the paper's Table 3 recurrence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mpmath
import numpy as np
from mpmath import mp

from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.cross_binding.spectral_live_evidence import (
    BEADS,
    BEADS_PARAMS,
    BEADS_TOLERANCE,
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


def corrected_spectra(spectra, digits):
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
                peaks = product(a, solve(cholesky(normal, 4), rhs, 4))
            residual = high_pass(
                [value - peak for value, peak in zip(y, peaks, strict=True)]
            )
            corrected.append(
                [
                    float(peak + noise)
                    for peak, noise in zip(peaks, residual, strict=True)
                ]
            )
    return np.array(corrected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "receipt", type=Path, help="Live spectral evidence JSON from the BEADS campaign"
    )
    args = parser.parse_args()
    scenario = f"live-spectral/{BEADS}/uniform/beads"
    cells = json.loads(args.receipt.read_bytes())["cells"]
    row = next((cell for cell in cells if cell["scenario"]["id"] == scenario), None)
    if row is None or row["scenario"]["parameters"] != BEADS_PARAMS:
        parser.error(
            "The receipt must contain the fixed-iteration uniform BEADS scenario"
        )
    directory = args.receipt.parent
    spectra = read_output(directory, row["scenario"]["inputs"]["X"])
    precision50 = corrected_spectra(spectra, 50)
    precision80 = corrected_spectra(spectra, 80)
    if not np.array_equal(precision50, precision80):
        raise ValueError(
            "The 50- and 80-digit results disagree after rounding to float64"
        )
    print(
        f"mpmath {mpmath.__version__}: 50- and 80-digit solves agree after rounding to float64."
    )
    rtol, atol = BEADS_TOLERANCE
    for key in ("spectral_reference", "native_c_abi", "pybaselines"):
        operand = row["operands"][key]
        error = np.abs(read_output(directory, operand["output"]) - precision80)
        misses = np.count_nonzero(error > atol + rtol * np.abs(precision80))
        print(
            f"{operand['symbol']}: maximum absolute difference {error.max():.17g}, {misses} outside tolerance"
        )


if __name__ == "__main__":
    main()
