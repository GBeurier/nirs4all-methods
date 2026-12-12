# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Seeded outputs of the `draws` exemplars are unchanged by the draw facade.

The digests were recorded with the library built before the random calls moved
behind the internal draw facade (cpp/src/core/common/draws.h), on Linux x86_64.
Without a `draws` input every exemplar must reproduce them bit for bit. The
second group of tests holds on every platform: records equal to the internal
seeded stream (numpy's PCG64 Generator) reproduce the seeded output exactly.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys

import numpy as np
import pytest
from n4m.roles._base import method_class

GOLDEN = {
    "bagging_pls/0": "8c361272e6e7a7c368acfa2240c5545c56cb432467b8b6b3846eec6ca856f696",
    "bagging_pls/123456789": "cb7c8f59e82525cbcd6ede9d68411d54ba54aa4f305a4a0b693568f43f6991f9",
    "bagging_pls/7": "d3444c176873d2854db577cd99b23d3b57b43ee2bb827b8d772db51b8584ac3f",
    "gaussian_noise/0": "8e212b118e04cdc9cce106b72b9e6c2d0ad9c82459f41bc482ee3c632c611de6",
    "gaussian_noise/123456789": "be327a14dcb9fac06f0507231500cbd09c887168de3ef48a68a53d40243c3839",
    "gaussian_noise/7": "4e1fe82f673bf2947892d4a6305937e018b017954bd7174be043ff8151c3625d",
    "permanova/freedman_lane/0": "65f07187f99b2e00937bc53ad37d30661721fd893c4dbb78de05c81d2fcebcb5",
    "permanova/freedman_lane/123456789": (
        "cf00fb188e892833d5c5cc30d6cd1a5b1e0802aaf3ca315c63a6c6581809953a"
    ),
    "permanova/freedman_lane/7": "23376b27c034886a36ce624691a993339697a0ed4ae48c68b836ba715b5e04f0",
    "permanova/stratified/0": "1502d6a1c423a1dc979e5a316ec3a765c0ce3bf900e8f57cb79e0c661020e818",
    "permanova/stratified/123456789": (
        "935333e9259228ad5810ec2429f811ae6d987f955f4f96985bee3e8adfd8cfb9"
    ),
    "permanova/stratified/7": "7c5b5bc088b05bac0475968e7df0239605b481a723ef675ad9bcd2f7f1a0fb3b",
    "permanova/unrestricted/0": "f74396548445a0d2127c11405b30b4e0639c26671234d170f57466d82d3b6bcd",
    "permanova/unrestricted/123456789": (
        "f74396548445a0d2127c11405b30b4e0639c26671234d170f57466d82d3b6bcd"
    ),
    "permanova/unrestricted/7": "a3e186887c86721735fe30c5161be55a87e250b7864f4a70f181f465f9af92e0",
}


def _hexes(values) -> list[str]:
    return [float(v).hex() for v in np.asarray(values, dtype=float).reshape(-1)]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _data():
    rng = np.random.default_rng(20261212)
    X = rng.normal(size=(13, 9)) + np.linspace(0, 1, 9)
    Xp = rng.normal(size=(24, 3))
    Xb = rng.normal(size=(30, 8))
    yb = Xb @ rng.normal(size=8) + 0.1 * rng.normal(size=30)
    return X, Xp, Xb, yb


LABELS = np.repeat([0, 1, 2], 8)
GROUPS = np.tile([0, 1], 12)


def _seeded_outputs() -> dict:
    X, Xp, Xb, yb = _data()
    out = {}
    for seed in (0, 7, 123456789):
        noise = method_class("augmentation.noise.gaussian_noise")(sigma=0.05, seed=seed)
        out[f"gaussian_noise/{seed}"] = _hexes(noise.augment(X))
        for scheme in ("unrestricted", "stratified", "freedman_lane"):
            inputs = {"labels": LABELS}
            if scheme != "unrestricted":
                inputs["groups"] = GROUPS
            test = method_class("diagnostics.permanova")(
                scheme=scheme, n_permutations=199, seed=seed
            )
            result = test.run(Xp, **inputs)
            out[f"permanova/{scheme}/{seed}"] = {
                k: _hexes(v) for k, v in sorted(result.items())
            }
        model = method_class("models.ensembles.bagging_pls")(
            n_components=3, n_estimators=7, seed=seed
        ).fit(Xb, yb)
        out[f"bagging_pls/{seed}"] = _hexes(model.predict(Xb))
    return out


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") and platform.machine() == "x86_64"),
    reason="digests recorded on Linux x86_64",
)
def test_seeded_outputs_are_bit_identical_to_the_pre_facade_library():
    outputs = _seeded_outputs()
    changed = sorted(k for k, digest in GOLDEN.items() if _digest(outputs[k]) != digest)
    assert changed == []


@pytest.mark.parametrize("seed", [0, 7, 123456789])
def test_gaussian_noise_records_of_the_seeded_stream_reproduce_it(seed):
    X, *_ = _data()
    method = method_class("augmentation.noise.gaussian_noise")
    seeded = method(sigma=0.05, seed=seed).augment(X)
    records = [np.random.default_rng(seed).normal(0.0, 1.0, X.size)]
    replayed = method(sigma=0.05).augment(X, draws=records)
    assert _hexes(replayed) == _hexes(seeded)


@pytest.mark.parametrize("seed", [0, 7, 123456789])
def test_permanova_records_of_the_seeded_stream_reproduce_it(seed):
    _, Xp, *_ = _data()
    method = method_class("diagnostics.permanova")
    seeded = method(n_permutations=199, seed=seed).run(Xp, labels=LABELS)
    rng = np.random.default_rng(seed)
    records = [rng.permutation(len(Xp)).astype(float) for _ in range(199)]
    replayed = method(n_permutations=199).run(Xp, labels=LABELS, draws=records)
    assert {k: _hexes(v) for k, v in replayed.items()} == {
        k: _hexes(v) for k, v in seeded.items()
    }


def test_draw_refusals_are_explicit():
    X, Xp, *_ = _data()
    noise = method_class("augmentation.noise.gaussian_noise")(sigma=0.05)
    with pytest.raises(Exception, match="values, expected"):
        noise.augment(X, draws=[np.zeros(X.size - 1)])
    with pytest.raises(Exception, match="records were consumed"):
        noise.augment(X, draws=[np.zeros(X.size), np.zeros(1)])
    test = method_class("diagnostics.permanova")(n_permutations=2)
    with pytest.raises(Exception, match="permutation"):
        test.run(Xp, labels=LABELS, draws=[np.zeros(len(Xp)), np.zeros(len(Xp))])
