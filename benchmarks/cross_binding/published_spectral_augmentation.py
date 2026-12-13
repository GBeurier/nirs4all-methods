# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stock spectral augmentation calls and parameter mappings for native replay."""

from __future__ import annotations

from importlib.metadata import version
from unittest.mock import patch

import numpy as np


def gaussian_broadening(x, fwhm, spacing):
    from scipy.ndimage import gaussian_filter1d

    sigma = fwhm / (spacing * 2 * np.sqrt(2 * np.log(2)))
    return gaussian_filter1d(x, sigma, axis=1, mode="reflect", truncate=4)


def fixed_unsharp(x, sigma, amount):
    from skimage.filters import unsharp_mask

    return np.stack(
        [
            unsharp_mask(row, radius=sigma, amount=amount, preserve_range=True)
            for row in x
        ]
    )


class _UniformRecorder:
    def __init__(self, source):
        self.source = source
        self.records = []

    def uniform(self, *args, **kwargs):
        sampled = self.source.uniform(*args, **kwargs)
        self.records.append(sampled.copy())
        return sampled


def scatter_shift(x, order, additive_scale, multiplicative_scale, seed):
    from chemotools.augmentation import ScatterShift

    fit = ScatterShift(
        order=order,
        additive_scale=additive_scale,
        multiplicative_scale=multiplicative_scale,
        random_state=seed,
    ).fit(x)
    recorder = _UniformRecorder(fit._rng)
    with patch.object(fit, "_rng", recorder):
        output = fit.transform(x)
    gain, coefficients = recorder.records
    return output, gain.ravel(), coefficients


def gaussian_jitter(x, sigma_bounds, width, seed):
    import torch
    from torchvision.transforms.v2 import GaussianBlur

    blur = GaussianBlur(kernel_size=(width, 1), sigma=sigma_bounds)
    sample = blur.make_params
    sigmas = []

    def record(*args, **kwargs):
        result = sample(*args, **kwargs)
        sigmas.append(result["sigma"][0])
        return result

    # torchvision documents kernel dimensions in (width, height) order.
    with torch.random.fork_rng(devices=[]), patch.object(blur, "make_params", record):
        torch.random.default_generator.manual_seed(seed)
        output = [blur(torch.from_numpy(row[None, None, :])).numpy()[0, 0] for row in x]
    return np.stack(output), sigmas


def zero_dropout(x, probability, seed):
    from albumentations import PixelDropout

    transform = PixelDropout(dropout_prob=probability, drop_value=0, p=1)
    transform.set_random_seed(seed)
    return transform(image=x)["image"]


def random_addition(x, bounds, seed):
    from imgaug.augmenters import AddElementwise
    from imgaug.parameters import Uniform

    add = AddElementwise(value=Uniform(*bounds), seed=seed)
    sample = add.value.draw_samples
    samples = []

    def record(*args, **kwargs):
        sampled = sample(*args, **kwargs)
        samples.append(sampled.copy())
        return sampled

    with patch.object(add.value, "draw_samples", record):
        output = add(image=x)
    [draw] = samples
    return output, draw.reshape(x.shape)


def require_pin(distribution: str, expected: str) -> None:
    installed = version(distribution)
    if installed != expected:
        msg = f"{distribution} reference requires {expected}, found {installed}"
        raise ValueError(msg)
