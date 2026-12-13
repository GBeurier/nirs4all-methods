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
