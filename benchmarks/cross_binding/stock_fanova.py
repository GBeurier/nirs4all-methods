# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The authors' stock Python fANOVA as the independent reference of ``model_selection.fanova``.

``fanova.fANOVA`` (https://github.com/automl/fanova) trains a ``pyrfr`` fANOVA forest on the design and integrates it with its
own ``quantify_importance``. It is the third-party implementation of Hutter, Hoos and Leyton-Brown's method, so it tests the
training route as well as the integration. Methods measures it, unmodified, in the CLI receipt and inside ``nirs4all.run``
through the same function, hyperparameters, package versions and declared callables (``CALLABLES``).

The package is not vendored: it is licensed for non-commercial use only, so it lives in an optional target directory built from
``parity/environments/fanova-references.lock`` and named by ``N4M_FANOVA_REFERENCE_DIR``.

The training random stream is not shared. pyrfr fixes its engine at compile time as ``std::default_random_engine`` (libstdc++:
``minstd_rand0``) and exposes nothing else; the Methods adapter instantiates the same rfr headers with ``std::mt19937_64`` and
specified draws. The two forests therefore differ tree by tree, and ``RNG`` records that instead of claiming a match. The
comparison still holds on the qualification designs because they guarantee the result: a complete, noiseless categorical
factorial with many replicates per cell has every cell in every bootstrap sample (``design_guarantee``), so every complete tree
reproduces the same response surface whatever its splits are, and the exact tree integral of that surface is unique.

The NumPy finite factorial integration of the former reference is kept as ``theory`` (a control): it integrates the surface but
trains no forest and is not a third-party implementation of the method.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import os
import sys
from functools import cache
from importlib import metadata
from itertools import combinations
from pathlib import Path

import numpy as np

ENVIRONMENT = "N4M_FANOVA_REFERENCE_DIR"
LABEL = "automl/fanova stock Python package (fanova.fANOVA on a pyrfr fanova_forest)"
PINS = {"fanova": "2.0.20.dev0", "pyrfr": "0.9.0", "ConfigSpace": "0.7.1"}
SOURCES = {
    "fanova": {
        "repository": "https://github.com/automl/fanova",
        "commit": "46eb005320a0f67fc6b34ed74a91f702c2358c3f",
        "archive_sha256": "cf9bf7b1e01ad5dfe76624c273b98fd693fd537668ad188899144672a53c1acb",
        "difference_from_pypi_2_0_19": "one line: np.full(..., dtype=np.float) became dtype=float (np.float is removed from NumPy 1.24)",
    },
    "pyrfr": {
        "archive": "pyrfr-0.9.0.tar.gz (PyPI sdist)",
        "archive_sha256": "bc6e758317cf79579fe6b7ce5f01dd42f77c991bf707e33646e8c6a9112c186b",
        "built_with": "SWIG 3.0.12 (the version the fanova README documents), g++ 11.4, CPython 3.11; SWIG 4.2 shares no types between the pyrfr modules",
    },
    "ConfigSpace": {
        "wheel": "ConfigSpace-0.7.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "wheel_sha256": "41940de621cfb41aa16a329520b2d01db6587f8cafc77ad7cf81fef3d9f673e5",
    },
}
# The calls a run of the reference must make: the stock forest fit and integration, and the forest's own validation prediction.
CALLABLES = (
    "fanova.fanova.fANOVA.__init__",
    "fanova.fanova.fANOVA.quantify_importance",
    "pyrfr.regression.fanova_forest.fit",
    "pyrfr.regression.fanova_forest.predict",
)
# One explicit forest profile on both sides (n4m_fanova options of ``run_diagnostic_qualification.optional_analysis``).
N_TREES, MIN_SAMPLES_LEAF, MAX_DEPTH = 16, 1, 8
PROFILE = {
    "n_trees": N_TREES,
    "bootstrapping": True,
    "points_per_tree": "all rows",
    "max_features": "all features",
    "min_samples_leaf": MIN_SAMPLES_LEAF,
    "min_samples_split": 2 * MIN_SAMPLES_LEAF,
    "max_depth": MAX_DEPTH,
    "epsilon_purity": "1e-8 fixed by fanova.fANOVA; the Methods adapter uses 0. Equal here: distinct responses differ by far more",
}
RNG = {
    "same_training_stream": False,
    "stock": {
        "engine": "std::default_random_engine, fixed when pyrfr is compiled",
        "libstdcxx_type": "std::linear_congruential_engine<unsigned long, 16807, 0, 2147483647> (minstd_rand0)",
        "seed": "unsigned 32-bit",
        "draws": "the C++ library's own distributions and std::shuffle",
    },
    "methods": {
        "engine": "std::mt19937_64",
        "seed": "unsigned 64-bit",
        "draws": "specified in cpp/src/core/component_analysis/fanova_random.hpp (cpp/backends/rfr/README.md, patch 4)",
    },
    "why_no_match": "pyrfr exposes only default_random_engine(unsigned seed); the patched Methods headers reject every standard engine. "
    "Neither side can be given the other's engine or draws through its public interface, and the stock package is never patched.",
}
_STOCK_ENGINE_SYMBOL = b"St26linear_congruential_engineImLm16807ELm0ELm2147483647EE"
# A tree misses a design cell with probability at most this when the bootstrap sample holds this many rows.
_GUARANTEE_FLOOR = 1e-30


@cache
def load():
    """Import the stock package from ``N4M_FANOVA_REFERENCE_DIR`` and refuse any version but the pinned ones."""
    directory = os.environ.get(ENVIRONMENT)
    if directory and directory not in sys.path:
        sys.path.append(directory)
    try:
        import fanova.fanova as module
        import pyrfr.regression  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"The stock fANOVA reference is not installed: build the target from parity/environments/fanova-references.lock and set {ENVIRONMENT}"
        ) from error
    installed = {name: metadata.version(name) for name in PINS}
    if installed != PINS:
        raise ValueError(f"Pinned stock fANOVA packages differ: {installed}")
    return module


@contextlib.contextmanager
def _preserved_logging():
    """fanova.fANOVA calls logging.basicConfig(level=INFO) on every construction; keep the host's logging as it was."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    try:
        yield
    finally:
        for handler in list(root.handlers):
            if handler not in handlers:
                root.removeHandler(handler)
        root.setLevel(level)


def _space(sizes):
    import ConfigSpace
    from ConfigSpace.hyperparameters import CategoricalHyperparameter

    space = ConfigSpace.ConfigurationSpace()
    for i, size in enumerate(sizes):
        space.add_hyperparameter(CategoricalHyperparameter(f"x_{i:03d}", [str(k) for k in range(size)]))
    return space


def _design(data):
    """The categorical design of the case: integer codes, cardinalities, and the guarantee that complete trees are exact."""
    x, y = np.asarray(data["X"], dtype=float), np.asarray(data["Y"], dtype=float)
    sizes = tuple(int(k) for k in np.asarray(data["types"]))
    codes = x.astype(np.int64)
    if np.any(codes != x) or np.any(codes < 0) or np.any(codes >= np.asarray(sizes)) or x.shape[1] != len(sizes):
        raise ValueError("The stock fANOVA reference needs integer category codes 0..K-1 in every column")
    cell = np.ravel_multi_index(codes.T, sizes)
    replicates = np.bincount(cell, minlength=int(np.prod(sizes)))
    if np.any(replicates == 0):
        raise ValueError("The qualification design is not a complete factorial")
    low, high = np.full(len(replicates), np.inf), np.full(len(replicates), -np.inf)
    np.minimum.at(low, cell, y)
    np.maximum.at(high, cell, y)
    if np.any(low != high):
        raise ValueError("The qualification response is not constant within a design cell")
    surface = low
    distinct = np.unique(surface)
    gap = float(np.min(np.diff(distinct))) if len(distinct) > 1 else float("inf")
    if gap <= 1e-6:
        raise ValueError("Cell responses closer than 1e-6 would make the fixed epsilon_purity 1e-8 differ from the adapter's 0")
    rows, minimum = len(y), int(replicates.min())
    return {
        "sizes": sizes,
        "surface": surface.reshape(sizes),
        "guarantee": {
            "complete_noiseless_categorical_factorial": True,
            "cells": len(replicates),
            "rows": rows,
            "min_replicates_per_cell": minimum,
            "min_distinct_response_gap": gap,
            "tree_misses_a_cell_at_most": float(len(replicates) * (1 - minimum / rows) ** rows),
            "consequence": "every bootstrap sample holds every cell, so each complete tree equals the response on all cells and its "
            "exact integral is unique whatever the random stream",
        },
    }


def theory(data) -> dict:
    """NumPy finite factorial integration of the design's response surface: the control of the former reference."""
    surface = _design(data)["surface"]
    p = surface.ndim
    total = surface.var()
    main = [surface.mean(axis=tuple(j for j in range(p) if j != i)).var() for i in range(p)]
    pairs = [
        surface.mean(axis=tuple(k for k in range(p) if k not in (i, j))).var() - main[i] - main[j]
        for i, j in combinations(range(p), 2)
    ]
    return {
        "main_fractions": np.array(main) / total,
        "pair_fractions": np.array(pairs) / total,
        "informative_trees": N_TREES,
        "total_variance": total,
        "remaining_fraction": 1 - (sum(main) + sum(pairs)) / total,
        "validation_rmse": 0.0,
    }


def _fit(data, seed, bootstrapping):
    import pandas as pd

    module = load()
    x = np.asarray(data["X"], dtype=float)
    space = _space(_design(data)["sizes"])
    with _preserved_logging():
        return module.fANOVA(
            pd.DataFrame(x, columns=list(space.keys())),
            np.asarray(data["Y"], dtype=float),
            space,
            n_trees=N_TREES,
            seed=int(seed),
            bootstrapping=bootstrapping,
            points_per_tree=len(x),
            max_features=x.shape[1],
            min_samples_split=2 * MIN_SAMPLES_LEAF,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            max_depth=MAX_DEPTH,
        )


def _fields(fit, data) -> dict:
    p = np.asarray(data["X"]).shape[1]
    main = np.array([fit.quantify_importance((i,))[(i,)]["individual importance"] for i in range(p)])
    pairs = np.array(
        [fit.quantify_importance((i, j))[(i, j)]["individual importance"] for i, j in combinations(range(p), 2)]
    )
    totals = np.asarray(fit.trees_total_variance, dtype=float)
    informative = totals != 0
    forest = fit.the_forest
    predicted = np.array([forest.predict(row.tolist()) for row in np.asarray(data["validation_X"], dtype=float)])
    return {
        "main_fractions": main,
        "pair_fractions": pairs,
        "informative_trees": int(informative.sum()),
        "total_variance": float(totals[informative].mean()),
        "remaining_fraction": float(1 - main.sum() - pairs.sum()),
        "validation_rmse": float(np.sqrt(np.mean((predicted - np.asarray(data["validation_Y"], dtype=float)) ** 2))),
    }


def reference(data, params) -> dict:
    """The stock fANOVA result of the archived case: the matched stochastic profile (bootstrap, ``params['seed']``)."""
    return _fields(_fit(data, params["seed"], True), data)


def _delta(left, right) -> float:
    return float(
        max(
            np.max(np.abs(np.asarray(left[name], dtype=float) - np.asarray(right[name], dtype=float)))
            for name in ("main_fractions", "pair_fractions", "total_variance", "remaining_fraction")
        )
    )


def _plain(fields) -> dict:
    return {key: np.asarray(value).tolist() for key, value in fields.items()}


def controls(data, params, result) -> dict:
    """The two controls of one case, as plain JSON values: the deterministic stock profile and the NumPy theory."""
    deterministic = _fields(_fit(data, params["seed"], False), data)
    surface = theory(data)
    return {
        "design_guarantee": _design(data)["guarantee"],
        "stock_without_bootstrap": {
            "role": "deterministic common profile: every row in every tree, no bootstrap draw; stock integration",
            "fields": _plain(deterministic),
        },
        "numpy_finite_factorial_integration": {
            "role": "theoretical control: integrates the response surface, trains no forest, is not the third-party implementation",
            "fields": _plain(surface),
        },
        "max_abs_difference": {
            "reference_vs_stock_without_bootstrap": _delta(result, deterministic),
            "reference_vs_numpy_theory": _delta(result, surface),
            "stock_without_bootstrap_vs_numpy_theory": _delta(deterministic, surface),
        },
    }


def _record_hash(distribution, relative) -> dict:
    meta = metadata.distribution(distribution)
    entry = next(item for item in meta.files if str(item) == relative)
    path = Path(meta.locate_file(entry))
    digest = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, path.read_bytes()).digest()).rstrip(b"=").decode()
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "record_verified": digest == entry.hash.value}


def identity() -> dict:
    """What ran: pinned packages with their source identity, the code file of the callable, and the RNG comparison."""
    load()
    engine = next(Path(metadata.distribution("pyrfr").locate_file("pyrfr")).glob("_regression*.so"))
    return {
        "label": LABEL,
        "packages": {name: {"version": version, **SOURCES[name]} for name, version in PINS.items()},
        "code": {"fanova/fanova.py": _record_hash("fanova", "fanova/fanova.py")},
        "profile": PROFILE,
        "callables": list(CALLABLES),
        "rng": {**RNG, "stock_engine_in_pyrfr_binary": _STOCK_ENGINE_SYMBOL in engine.read_bytes()},
    }


def attested(data, params) -> tuple[dict, dict]:
    """Run the reference once more under the recorder: the result and the callables it called at their verified versions."""
    from benchmarks.cross_binding.sdk_execution_attestation import (
        attesting,
        observe_sdk_run,
    )

    recipe = {"pipeline": [{"id": "diagnostic", "operator": LABEL}]}
    with attesting({LABEL: CALLABLES}), observe_sdk_run(recipe) as observed:
        fields = reference(data, params)
    return fields, observed.attestation


def check_attestation(attestation) -> None:
    """Refuse an attestation that does not show every declared stock callable called at the pinned, record-verified versions."""
    calls = attestation["callables"]
    if set(calls) != set(CALLABLES) or any(not count >= 1 for count in calls.values()):
        raise ValueError(f"The stock fANOVA callables were not all called: {calls}")
    for name in ("fanova", "pyrfr"):
        record = attestation["packages"][name]
        if record["version"] != PINS[name] or record.get("record_verified") is not True:
            raise ValueError(f"{name} is not the pinned, install-record-verified stock package")


def check_controls(block, *, tolerance=2e-12) -> None:
    """Refuse a controls block whose stock results leave the theoretical integral or whose guarantee is not met."""
    if not block["design_guarantee"]["complete_noiseless_categorical_factorial"] or not block["design_guarantee"]["tree_misses_a_cell_at_most"] < _GUARANTEE_FLOOR:
        raise ValueError("The qualification design does not guarantee complete trees")
    if any(not value <= tolerance for value in block["max_abs_difference"].values()):
        raise ValueError(f"The stock fANOVA controls leave the theoretical integral: {block['max_abs_difference']}")
