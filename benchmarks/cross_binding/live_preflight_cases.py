# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent NumPy and SciPy oracles for the Preflight qualification campaign."""

from itertools import permutations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency, f_oneway


def pca():
    for shape in ((17, 7), (9, 18)):
        x = (
            np.random.default_rng(413).normal(size=shape)
            * np.linspace(3, 0.6, shape[1])
            + 0.2
        )
        centered = x - x.mean(axis=0)
        _, singular, directions = np.linalg.svd(centered, full_matrices=False)
        spectrum = singular**2 / (len(x) - 1)
        expected = {
            "scores": centered @ directions[:3].T,
            "loadings": directions[:3],
            "eigenvalues": spectrum[:3],
            "moments": [spectrum.sum(), np.sum(spectrum**2)],
        }
        for entry in ("pca", "pca_resolved"):
            resolved = entry == "pca_resolved"
            yield (
                f"{shape[0]}x{shape[1]}-{entry}",
                entry,
                {"X": x},
                {"components": 3},
                {
                    **expected,
                    **(
                        {
                            "resolution": 16
                            * max(shape)
                            * np.finfo(float).eps
                            * spectrum[0],
                            "unresolved": [0, 0, 0],
                        }
                        if resolved
                        else {}
                    ),
                },
            )


def repeatability():
    codes = np.array([-12, 0, 7, 37, 61], dtype=np.int64)
    groups = np.repeat(codes, 3)
    cube = np.random.default_rng(951).normal(size=(5, 3, 4))
    cube += np.arange(5)[:, None, None] * [0.4, 1.3, 0.0, -0.5]
    x = cube.reshape(-1, 4)
    for masked in (False, True):
        valid = np.ones_like(x, dtype=np.uint8)
        valid[2, 1] = not masked
        sd, icc = [], []
        for j, band in enumerate(x.T):
            units = [band[(groups == code) & (valid[:, j] != 0)] for code in codes]
            ms_within = sum(((unit - unit.mean()) ** 2).sum() for unit in units)
            ms_within /= sum(len(unit) - 1 for unit in units)
            ms_between = 3 * np.var([unit.mean() for unit in units], ddof=1)
            sd.append(np.sqrt(ms_within))
            icc.append(
                np.nan
                if masked and j == 1
                else (ms_between - ms_within) / (ms_between + 2 * ms_within)
            )
        yield (
            "masked" if masked else "complete",
            "repeatability",
            {"X": x, "groups": groups, "valid": valid},
            {},
            {
                "sd": sd,
                "icc": icc,
                "counts": [5] * 4,
                "band_status": [0, 2 * masked, 0, 0],
            },
        )


def summary():
    x = np.array([2.0, -6.0, 9.0, 17.0, np.nan, -1.0, 2.0, 10.0, 4.0])
    valid = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1], dtype=np.uint8)
    values = x[valid.astype(bool)]
    yield (
        "masked-finite-moments",
        "summary",
        {"X": x, "valid": valid},
        {},
        {
            "summary": [
                len(values),
                values.min(),
                values.max(),
                values.mean(),
                values.std(ddof=1),
                *np.quantile(values, [0.25, 0.5, 0.75], method="linear"),
            ]
        },
    )


def neighbors_and_contrast():
    x = np.array([[0, 0], [1, 0], [0, 2], [1, 3], [3, 0], [-1, 0], [3, 4]], dtype=float)
    groups = np.array([10, 10, 12, 12, 12, 15, 15], dtype=np.int64)
    targets = np.array([0, 1, 0, 1, 2, 1, 2], dtype=float)
    distance = cdist(x, x)
    admissible = groups[:, None] != groups
    order = np.argsort(np.where(admissible, distance, np.inf), axis=1, kind="stable")[
        :, :5
    ]
    available = np.take_along_axis(admissible, order, axis=1)
    within = available.sum(axis=1)
    indices = np.where(available, order, -1)
    distances = np.where(available, np.take_along_axis(distance, order, axis=1), np.nan)
    for categorical in (False, True):
        if categorical:
            observed = (available & (targets[:, None] == targets[order])).sum(
                axis=1
            ) / within
            matches = targets[:, None] == targets
            baseline = (admissible & matches).sum(axis=1) / admissible.sum(axis=1)
            contrast = [
                1 - (1 - observed.mean()) / (1 - baseline.mean()),
                1,
                observed.mean(),
                baseline.mean(),
            ]
        else:
            observed = np.where(available, (targets[:, None] - targets[order]) ** 2, 0)
            contrast = [
                1 - (observed.sum(axis=1) / within).mean() / (2 * targets.var(ddof=1)),
                1,
                np.nan,
                np.nan,
            ]
        yield (
            "categorical" if categorical else "continuous",
            "neighbors_and_contrast",
            {"X": x, "groups": groups, "targets": targets},
            {"neighbors": 5, "categorical": int(categorical)},
            {"indices": indices, "distances": distances, "contrast": contrast},
        )


def noise_proxy():
    x = np.random.default_rng(414).normal(size=(6, 12)) + np.arange(12) * 0.04
    valid = np.ones_like(x, dtype=np.uint8)
    valid[0, 6] = valid[3, 8] = 0
    for width, degree in ((5, 2), (7, 3)):
        half = width // 2
        kernel = np.eye(width)[half] - savgol_coeffs(width, degree, use="dot")
        gain = np.linalg.norm(kernel)
        valid_windows = sliding_window_view(valid, width, axis=1).all(axis=2)
        residual = np.where(
            valid_windows, sliding_window_view(x, width, axis=1) @ kernel, np.nan
        )
        yield (
            f"width-{width}-degree-{degree}",
            "noise_proxy",
            {"X": x, "valid": valid},
            {"width": width, "degree": degree},
            {
                "noise": np.pad(
                    np.sqrt(np.nanmean(residual**2, axis=0)) / gain,
                    half,
                    constant_values=np.nan,
                ),
                "counts": np.pad(valid_windows.sum(axis=0), half),
                "pooled": [np.sqrt(np.nanmean(residual**2)) / gain, gain],
            },
        )


def grouped_snv():
    x = np.array(
        [[1.0, -3, 0, 1], [1, 1, 1, 1], [-1, 2, 3, 5], [-8, 7, 5, 1], [2, 3, 4, 9]]
    )
    groups = np.array([0, 2, 2, 0, 1], dtype=np.int64)
    scale = x.std(axis=1, keepdims=True)
    normalized = (x - x.mean(axis=1, keepdims=True)) / np.where(scale > 0, scale, 1)
    yield (
        "three-groups-constant-row",
        "grouped_snv",
        {"X": x, "groups": groups},
        {"n_groups": 3},
        {
            "normalized": np.stack(
                [normalized[groups == g].mean(axis=0) for g in range(3)]
            ),
            "rounding": np.zeros(3),
        },
    )


def tolerance_pairs():
    query = np.array([[0.0, 1, 3], [3, 0, -1], [2, 2, 3]])
    reference = np.array([[0.0, 1, 2], [3, 1, -2], [1, 2, 3], [5, 2, 5]])
    q_groups = np.array([0, 1, 0], dtype=np.int64)
    r_groups = np.array([2, 1, 2, 3], dtype=np.int64)
    eligible = q_groups[:, None] != r_groups
    distances = cdist(query, reference) / np.sqrt(query.shape[1])
    keep = eligible & (distances <= 0.9)
    yield (
        "group-excluding-cross-pairs",
        "tolerance_pairs",
        {
            "X": query,
            "reference": reference,
            "q_groups": q_groups,
            "r_groups": r_groups,
        },
        {"tolerance": 0.9},
        {
            "indices": np.argwhere(keep),
            "distances": distances[keep],
            "counts": [keep.sum(), eligible.sum()],
            "query_flags": keep.any(axis=1),
            "reference_flags": keep.any(axis=0),
        },
    )


def association(groups, target, categorical):
    levels = np.unique(groups)
    classes = np.unique(target)
    samples = [target[groups == level] for level in levels]
    if categorical:
        count = [
            [np.count_nonzero(sample == val) for val in classes] for sample in samples
        ]
        result = chi2_contingency(count, correction=False)
        return (
            result.statistic / (len(target) * (min(np.shape(count)) - 1)),
            result.statistic,
            result.dof,
            np.nan,
        )
    center = target.mean()
    between = sum(len(sample) * (sample.mean() - center) ** 2 for sample in samples)
    return (
        between / np.sum((target - center) ** 2),
        f_oneway(*samples).statistic,
        len(samples) - 1,
        len(target) - len(samples),
    )


def factor_association():
    groups = np.array([14, 14, 14, 9, 9, 9, -1, -1], dtype=np.int64)
    for categorical, target in (
        (False, np.array([1.0, 2, 3, 3, 4, 6, 4, 9])),
        (True, np.array([0.0, 0, 1, 0, 0, 1, 2, 2])),
    ):
        observed, statistic, df1, df2 = association(groups, target, categorical)
        seed, samples = 59, 31
        rng = np.random.default_rng(seed)
        permuted = np.array(
            [
                association(groups, rng.permutation(target), categorical)[0]
                for _ in range(samples)
            ]
        )
        exceed = np.count_nonzero(permuted >= observed - np.sqrt(np.finfo(float).eps))
        arrangements = min(
            len(set(permutations(groups))), len(set(permutations(target)))
        )
        yield (
            "categorical" if categorical else "continuous",
            "factor_association",
            {"X": target, "groups": groups},
            {"categorical": int(categorical), "permutations": samples, "seed": seed},
            {
                "statistics": [
                    np.sqrt(observed) if categorical else observed,
                    statistic,
                    df1,
                    df2,
                    len(np.unique(groups)),
                    len(np.unique(target)),
                    np.log10(arrangements),
                    (exceed + 1) / (samples + 1),
                ],
                "counts": [exceed, samples],
            },
        )


CASES = (
    pca,
    repeatability,
    summary,
    neighbors_and_contrast,
    noise_proxy,
    grouped_snv,
    tolerance_pairs,
    factor_association,
)
