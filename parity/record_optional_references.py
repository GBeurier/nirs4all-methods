# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record references that the current test environment cannot install.

``fanova``
    The authors' automl/fanova needs NumPy 1 and a compiled pyrfr. Build the target
    from ``parity/environments/fanova-references.lock``, set ``N4M_FANOVA_REFERENCE_DIR``
    and use a CPython 3.11 with NumPy 1.26.
``aom-chain``
    The code of the operator-adaptive PLS paper (https://github.com/GBeurier/nirs4all-aom).
    Put its checkout on ``PYTHONPATH``.

Usage: ``python -m parity.record_optional_references {fanova,aom-chain}``.
Only results are recorded, in ``parity/fixtures``.
"""

from __future__ import annotations

import json
import platform
import sys
from itertools import product
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CARDINALITIES = (2, 3, 2)


def factorial(higher_order: bool) -> dict:
    """A noiseless 2x3x2 factorial, 128 times."""
    grid = np.array(list(product(*(range(n) for n in CARDINALITIES))), dtype=float)
    a, b, c = grid.T
    a, b, c = 2 * a - 1, b - 1, 2 * c - 1
    response = 2 * a + b - 0.75 * c + 1.25 * a * b - 0.5 * b * c
    if higher_order:
        response += 0.65 * a * b * c
    return {
        "X": np.tile(grid, (128, 1)),
        "Y": np.tile(response, 128),
        "validation_X": grid,
        "validation_Y": response,
        "types": np.array(CARDINALITIES, dtype=np.uint32),
    }


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray | np.generic) else value


def fanova() -> dict:
    from benchmarks.cross_binding import stock_fanova

    cases = [
        {
            "seed": seed,
            "higher_order": higher_order,
            "result": {
                key: _plain(value)
                for key, value in stock_fanova.reference(
                    factorial(higher_order), {"seed": seed}
                ).items()
            },
        }
        for seed in (31, 227)
        for higher_order in (False, True)
    ]
    identity = stock_fanova.identity()
    return {
        "packages": {k: v["version"] for k, v in identity["packages"].items()},
        "same_training_stream": identity["rng"]["same_training_stream"],
        "cases": cases,
    }


def aom_chain() -> dict:
    from aom_nirs.fast.bases import RawBase
    from aom_nirs.fast.lowrank import fit_lowrank_bases
    from aom_nirs.fast.models.hard_aom_chain_pls_ridge import HardAOMChainPLSRidge
    from aom_nirs.fast.models.soft_aom_chain_pls_ridge import SoftAOMChainPLSRidge
    from aom_nirs.fast.operator_chain import OperatorChain
    from aom_nirs.fast.screening import fast_covariance_screen
    from aom_nirs.pls.operators import DetrendProjectionOperator, IdentityOperator

    rng = np.random.default_rng(16)
    x = rng.normal(size=(42, 8))
    y = x[:, 2] + rng.normal(size=len(x))
    z = rng.normal(size=(8, 8))
    raw = [RawBase()]
    lr = fit_lowrank_bases(raw, x, y, rank=3)
    chains = [
        OperatorChain([op])
        for op in [IdentityOperator(8), DetrendProjectionOperator(1, 8)]
    ]
    scores = fast_covariance_screen(lr, chains)
    predictions = {}
    for policy, stock, options in (
        ("hard", HardAOMChainPLSRidge, {}),
        ("soft", SoftAOMChainPLSRidge, {"rho": 0.01}),
    ):
        model = stock(
            raw,
            lr,
            [(0, c.chain) for c in scores],
            n_components=2,
            lambdas=[0.3],
            component_shrinkage_gamma=0.5,
            **options,
        ).fit(x, y)
        predictions[policy] = model.predict(z).ravel().tolist()
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "query": z.tolist(),
        "screen_scores": [float(c.score) for c in scores],
        "predictions": predictions,
    }


def main() -> None:
    name = sys.argv[1]
    record = {"fanova": fanova, "aom-chain": aom_chain}[name]()
    record["recorded_with"] = (
        f"parity/record_optional_references.py {name}, CPython "
        f"{platform.python_version()}, NumPy {np.__version__}"
    )
    target = FIXTURES / f"{name.replace('-', '_')}_recorded_v1.json"
    target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
