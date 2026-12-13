# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published comparisons for supported spectral augmentation profiles."""

from __future__ import annotations

from functools import cache

import numpy as np

from benchmarks.cross_binding import published_spectral_augmentation as published
from benchmarks.cross_binding.model_references.common import Case, py_version


def spectra(seed, columns):
    return np.random.default_rng(seed).normal(size=(6, columns))


def case(
    method, reference_id, implementation, package, pin, params, mapping, stock, replay
):
    @cache
    def execute():
        version = py_version(package)
        published.require_pin(package, pin)
        return stock(), {package: version}

    def reference():
        result, versions = execute()
        return {"outputs": {"X": result[0]}, "versions": versions}

    def native():
        from n4m.roles._base import method_class

        (_, *draws), _ = execute()
        return {"X": replay(method_class(method), *draws)}

    return Case(
        method,
        reference_id,
        "primary",
        implementation,
        "-".join(map(str, params.values())),
        reference,
        native,
        {"X": "X"},
        params,
        mapping,
    )


def instrument_broaden_case(fwhm, spacing):
    x = spectra(7, 39)
    axis = 900 + np.arange(x.shape[1]) * spacing
    return case(
        "augmentation.scattering.instrument_broaden",
        "python-scipy-gaussian-filter1d-broadening",
        "scipy.ndimage.gaussian_filter1d",
        "scipy",
        "1.17.1",
        {"fwhm": fwhm, "spacing": spacing},
        "Regular axis, fixed FWHM converted to index-unit sigma, reflect padding and truncate=4.",
        lambda: (published.gaussian_broadening(x, fwhm, spacing),),
        lambda role: role(fwhm=fwhm, use_fwhm_range=False).augment(x, axis=axis),
    )


def unsharp_mask_case(sigma, amount):
    x = spectra(11, 37)
    return case(
        "augmentation.spectral.unsharp_mask",
        "python-skimage-unsharp-mask",
        "skimage.filters.unsharp_mask",
        "scikit-image",
        "0.25.2",
        {"sigma": sigma, "amount": amount},
        "Stock radius maps to sigma. Fixed amount and a four-sigma reflect kernel.",
        lambda: (published.fixed_unsharp(x, sigma, amount),),
        lambda role: role(
            amount_lo=amount,
            amount_hi=amount,
            sigma=sigma,
            kernel_width=2 * round(4 * sigma) + 1,
        ).augment(x),
    )


def scatter_shift_case(seed, columns, name, order, gain):
    x = spectra(seed, columns)

    def replay(role, gains, coefficients):
        actual = []
        for row, row_gain, coeff in zip(x, gains, coefficients, strict=True):
            if order == 0:
                [offset] = coeff
                operation = role(
                    a_low=offset, a_high=offset, b_low=row_gain, b_high=row_gain
                )
            elif order == 1:
                offset, slope = coeff
                slope *= 2 / (columns - 1)
                operation = role(
                    offset_min=offset,
                    offset_max=offset,
                    slope_min=slope,
                    slope_max=slope,
                )
            else:
                operation = role(coeff_min=coeff, coeff_max=coeff)
            actual.append(operation.augment(row[None, :])[0])
        return np.stack(actual)

    kind = {0: "affine", 1: "linear", 3: "polynomial"}[order]
    return case(
        f"augmentation.{name}",
        f"python-chemotools-scattershift-{kind}",
        "chemotools.augmentation.ScatterShift",
        "chemotools",
        "0.0.0+c7a53094c3",
        {"seed": seed, "columns": columns, "order": order},
        "Each recorded gain and coefficient is replayed with equal native bounds. "
        "The order-one slope converts from normalized axis to channel index units.",
        lambda: published.scatter_shift(x, order, 0.2, gain, seed),
        replay,
    )


def gauss_jitter_case(seed, width, bounds):
    x = spectra(seed, 31)

    def replay(role, sigmas):
        return np.vstack(
            [
                role(sigma_lo=sigma, sigma_hi=sigma, kernel_width=width).augment(
                    row[None, :]
                )
                for row, sigma in zip(x, sigmas, strict=True)
            ]
        )

    return case(
        "augmentation.spectral.gauss_jitter",
        "python-torchvision-gaussian-blur",
        "torchvision.transforms.v2.GaussianBlur",
        "torchvision",
        "0.25.0+cpu",
        {"seed": seed, "width": width, "bounds": bounds},
        "One horizontal blur per row. Replay the recorded sigma with equal native bounds.",
        lambda: published.gaussian_jitter(x, bounds, width, seed),
        replay,
    )


def channel_dropout_case(probability, seed):
    x = np.random.default_rng(seed + 1).integers(1, 256, size=(5, 42), dtype=np.uint8)
    return case(
        "augmentation.spectral.channel_dropout",
        "python-albumentations-pixel-dropout",
        "albumentations.PixelDropout",
        "albumentations",
        "2.0.8",
        {"dropout_prob": probability, "seed": seed},
        "Lossless uint8 input promotion, drop_value=0, p=1 and matching PCG64 seed.",
        lambda: (published.zero_dropout(x, probability, seed),),
        lambda role: role(dropout_prob=probability, mode="zero", seed=seed).augment(
            x.astype(np.float64)
        ),
    )


def random_x_op_case(seed, bounds):
    x = spectra(seed, 19).astype(np.float32)

    def replay(role, draws):
        return np.array(
            [
                role(
                    op_kind="add",
                    arithmetic="float32",
                    operator_range_min=draw,
                    operator_range_max=draw,
                ).augment(np.array([[value]], dtype=np.float64))[0, 0]
                for value, draw in zip(x.ravel(), draws.ravel(), strict=True)
            ]
        ).reshape(x.shape)

    return case(
        "augmentation.random.random_x_op",
        "python-imgaug-add-elementwise",
        "imgaug.augmenters.AddElementwise",
        "imgaug",
        "0.4.0",
        {"seed": seed, "bounds": bounds, "op_kind": "add", "arithmetic": "float32"},
        "Replay the captured float32 uniform samples with equal native bounds per cell. "
        "The native float32 arithmetic profile returns binary32 values in its F64 role output.",
        lambda: published.random_addition(x, bounds, seed),
        replay,
    )


def cases():
    for fwhm, spacing in ((1.7, 1.0), (4.2, 1.0), (6.2, 1.5)):
        yield instrument_broaden_case(fwhm, spacing)
    for sigma, amount in ((1.0, 0.75), (1.5, 1.3), (2.0, 0.4)):
        yield unsharp_mask_case(sigma, amount)
    for seed, columns in ((13, 23), (25, 16)):
        yield scatter_shift_case(seed, columns, "drift.linear_drift", 1, 0.0)
        yield scatter_shift_case(seed, columns, "drift.poly_drift", 3, 0.0)
        yield scatter_shift_case(seed, columns, "scattering.scatter_sim_msc", 0, 0.2)
    yield gauss_jitter_case(19, 5, (0.8, 1.7))
    yield gauss_jitter_case(42, 9, (0.6, 2.3))
    for probability, seed in ((0.01, 11), (0.3, 17), (0.85, 29)):
        yield channel_dropout_case(probability, seed)
    yield random_x_op_case(19, (-0.5, 0.5))
    yield random_x_op_case(42, (0.2, 1.3))
