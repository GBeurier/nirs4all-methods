"""Deterministic, versioned data design for independent held-out prediction profiles."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np


@cache
def geometric_scales(design: str, size: int) -> np.ndarray:
    """Keep archived scale vectors independent of platform vector math."""
    fixture = (
        Path(__file__).resolve().parents[2]
        / "parity"
        / "fixtures"
        / "qualification_geometric_scales_v1.json"
    )
    scales = np.array(json.loads(fixture.read_bytes())[design][str(size)], dtype=np.float64)
    scales.setflags(write=False)
    return scales


@dataclass(frozen=True)
class Scenario:
    id: str
    method: str
    train_rows: int
    features: int
    targets: int
    components: int
    distribution: str
    seed: int
    layout: str = "contiguous"
    refusal: str | None = None
    profiles: tuple[str, ...] = ("pr", "release")
    input_scale: float = 1.0
    input_offset: float = 0.0


ANCHOR_SCENARIOS = (
    Scenario("pls-normal-tall-v1", "pls", 100, 50, 1, 3, "normal", 1234567890),
    Scenario("pls-reflectance-wide-v1", "pls", 20, 220, 1, 2, "latent_reflectance", 21,
             "row-padded"),
    Scenario("pcr-heavy-square-v1", "pcr", 24, 24, 2, 4, "student_t", 31, "row-padded"),
    Scenario("pcr-normal-minimal-v1", "pcr", 2, 1, 1, 1, "normal", 41),
    Scenario("pcr-normal-invalid-component-v1", "pcr", 2, 1, 1, 0, "normal", 41,
             refusal="invalid_argument"),
    Scenario("pls-normal-wide-v1", "pls", 32, 256, 1, 3, "normal", 52,
             profiles=("release",)),
    Scenario("pcr-heavy-tall-v1", "pcr", 256, 64, 2, 4, "student_t", 63,
             profiles=("release",)),
    Scenario("pcr-collinear-wide-v1", "pcr", 32, 80, 2, 1, "rank_one", 74,
             profiles=("release",)),
)


def generate(scenario: Scenario) -> dict[str, np.ndarray]:
    """PCG64, disjoint rows with shared latent/loadings/target coefficients."""
    rng = np.random.Generator(np.random.PCG64(scenario.seed))
    n = scenario.train_rows
    p = scenario.features
    rows = n + max(2, n // 4)
    if scenario.distribution == "normal":
        x = rng.standard_normal((rows, p))
    elif scenario.distribution == "student_t":
        x = rng.standard_t(4, size=(rows, p)) + 2.0
    elif scenario.distribution == "bounded_uniform":
        x = rng.uniform(-1, 1, (rows, p))
    elif scenario.distribution == "rank_one":
        x = rng.standard_normal((rows, 1)) @ rng.standard_normal((1, p))
    elif scenario.distribution == "latent_reflectance":
        axis = np.linspace(0, 1, p)
        loadings = np.vstack([np.exp(-30 * (axis - shift) ** 2) for shift in (0.25, 0.6)])
        latent = rng.uniform(-0.2, 0.2, size=(rows, 2))
        x = 0.6 + latent @ loadings + rng.normal(0.0, 0.005, size=(rows, p))
    else:
        raise ValueError(f"unknown distribution {scenario.distribution}")
    y = x @ rng.standard_normal((p, scenario.targets)) + rng.normal(
        0.0, 0.02, size=(rows, scenario.targets))
    if scenario.input_scale != 1.0 or scenario.input_offset != 0.0:
        x = x * scenario.input_scale + scenario.input_offset
    return {"x_train": x[:n], "y_train": y[:n], "x_eval": x[n:], "y_eval": y[n:],
            "train_ids": np.arange(n), "evaluation_ids": np.arange(n, rows)}



# Cross each shape and distribution for both algorithms. Reuse seeds across
# algorithms and unit conventions so changes can be attributed to one factor.
SHAPES = {"tall": (48, 12), "square": (20, 20), "wide": (12, 48)}
DISTRIBUTIONS = ("normal", "bounded_uniform", "student_t", "latent_reflectance")
SEEDS = (612, 2953)


def _release_design():
    cases = []
    for method in ("pls", "pcr"):
        targets = 1 if method == "pls" else 2
        for shape, (rows, features) in SHAPES.items():
            for distribution in DISTRIBUTIONS:
                for seed in SEEDS:
                    cases.append(Scenario(
                        f"{method}-{shape}-{distribution}-seed{seed}-v1",
                        method, rows, features, targets, 2, distribution, seed,
                        profiles=("release",),
                    ))
        # Same underlying X and y as the tall, normal design cell. Only
        # input units change. The held-out responses stay identical.
        for units, scale, offset in (("small", 0.01, 0), ("large", 100, 0), ("offset", 1, 500)):
            for seed in SEEDS:
                cases.append(Scenario(
                    f"{method}-tall-normal-{units}-seed{seed}-v1", method,
                    *SHAPES["tall"], targets, 2, "normal", seed,
                    profiles=("release",), input_scale=scale, input_offset=offset,
                ))
    return tuple(cases)


SCENARIOS = ANCHOR_SCENARIOS + _release_design()
