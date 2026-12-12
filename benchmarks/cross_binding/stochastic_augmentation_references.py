# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Adapters to published augmentation functions, with their original draws."""

import ast
import hashlib
import os
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

UCHIDA_REV = "656318d18c0945080c969ce2bf839760880b8d30"
ZHANG_REV = "eaff31ab397a90fbc0a4aac71fb5311144b3608b"


def _author_function(project, revision, path, digest, name, namespace):
    """Load the intact function without executing experiment or training code."""
    local = os.environ.get("N4M_AUG_REFERENCE_ROOT")
    if local:
        source = (Path(local) / project.split("/")[1] / path).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{project}/{revision}/{path}"
        with urlopen(url, timeout=30) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"{project}/{path}: pinned source digest differs")
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    code = compile(ast.Module(body=[function], type_ignores=[]), path, "exec")
    exec(code, namespace)  # noqa: S102 - digest-pinned upstream function
    return namespace[name]


def uchida_scaling(x, sigma, seed):
    from numpy.random import RandomState

    random = RandomState(seed)
    gains = []
    normal = random.normal

    def record(*args, **kwargs):
        sampled = normal(*args, **kwargs)
        gains.append(sampled.copy())
        return sampled

    source = _author_function(
        "uchidalab/time_series_augmentation",
        UCHIDA_REV,
        "utils/augmentation.py",
        "8049f6301353fa1e33354ef66725cd2eeb6a5ba58bb0cbf8872cab37b459dede",
        "scaling",
        {"np": np},
    )
    with patch.object(np.random, "normal", record):
        transformed = source(x[:, :, None], sigma=sigma)
    [gain] = gains
    return transformed[:, :, 0], [(gain.ravel() - 1.0) / sigma]


def keras_mixup(x, y, alpha, seed):
    import keras

    old_dtype = keras.config.floatx()
    keras.config.set_floatx("float64")
    try:
        layer = keras.layers.MixUp(alpha=alpha, seed=seed, dtype="float64")
        transforms = []
        sample = layer.get_random_transformation

        def record(*args, **kwargs):
            result = sample(*args, **kwargs)
            transforms.append(result)
            return result

        with patch.object(layer, "get_random_transformation", record):
            out = layer({"images": x[:, None, :, None], "labels": y}, training=True)
        [sampled] = transforms
        partner = keras.ops.convert_to_numpy(sampled["permutation_order"])
        weights = keras.ops.convert_to_numpy(sampled["mix_weight"])
        return {
            "X": keras.ops.convert_to_numpy(out["images"])[:, 0, :, 0],
            "Y": keras.ops.convert_to_numpy(out["labels"]),
            "partner_indices": partner,
            "primary_weights": weights,
        }, [partner, weights]
    finally:
        keras.config.set_floatx(old_dtype)


def authors_mixup(x, y, alpha, seed):
    import torch

    random = np.random.RandomState(seed)
    stream = torch.Generator().manual_seed(seed)
    records = []
    randperm = torch.randperm

    def beta(*args, **kwargs):
        result = random.beta(*args, **kwargs)
        records.append([result])
        return result

    def permutation(n):
        result = randperm(n, generator=stream)
        records.append(result.numpy())
        return result

    source = _author_function(
        "facebookresearch/mixup-cifar10",
        ZHANG_REV,
        "train.py",
        "0d7e84c44c98dab6f6993a07d502459eca7accf35875a9f9d6c5c287eb8ff432",
        "mixup_data",
        {"np": np, "torch": torch},
    )
    with (
        patch.object(np.random, "beta", beta),
        patch.object(torch, "randperm", permutation),
    ):
        mixed, target_a, target_b, lam = source(
            torch.from_numpy(x), torch.from_numpy(y), alpha, use_cuda=False
        )
    return {
        "X": mixed.numpy(),
        # mixup_data returns paired labels and the loss weight. Map these to
        # interpolated numeric targets using equations 2–3 of the paper.
        "Y": (lam * target_a + (1 - lam) * target_b).numpy(),
        "partner_indices": records[1],
        "primary_weights": np.full(len(x), lam),
    }, records
