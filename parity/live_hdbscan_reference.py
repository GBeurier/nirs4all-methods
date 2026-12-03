# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare live HDBSCAN references to the public C ABI in a separate environment."""

import ctypes as ct
import json
from importlib.metadata import version
from struct import unpack

import numpy as np
from n4m._ffi import lib
from n4m._matrix import numpy_to_view
from pls4all import Context
from sklearn.metrics import adjusted_rand_score

from parity.generators.hdbscan_v1 import SEED, datasets, reference


def measure(name, spectra, minimum_size, minimum_samples, selection, single):
    want = reference(spectra, minimum_size, minimum_samples, selection, single)
    n = len(spectra)
    labels, parent, size, selected = np.empty((4, n), dtype=np.int64)
    membership, outlier, persistence, birth, death, stability = np.empty((6, n))
    clusters, nodes = ct.c_int64(), ct.c_int64()
    integer = ct.POINTER(ct.c_int64)
    double = ct.POINTER(ct.c_double)

    with Context() as ctx:
        status = lib.n4m_cluster_hdbscan(
            ctx.handle,
            ct.byref(numpy_to_view(spectra)),
            minimum_size,
            minimum_samples,
            int(selection == "leaf"),
            int(single),
            labels.ctypes.data_as(integer),
            membership.ctypes.data_as(double),
            outlier.ctypes.data_as(double),
            ct.byref(clusters),
            persistence.ctypes.data_as(double),
            ct.byref(nodes),
            parent.ctypes.data_as(integer),
            size.ctypes.data_as(integer),
            selected.ctypes.data_as(integer),
            birth.ctypes.data_as(double),
            death.ctypes.data_as(double),
            stability.ctypes.data_as(double),
        )
    if status != 0:
        raise RuntimeError(f"HDBSCAN C ABI failed for {name} with status {status}")

    expected_labels = np.asarray(want["labels"])
    metrics = [
        {
            "name": "partition error (1 − adjusted Rand index)",
            "value": 1 - adjusted_rand_score(expected_labels, labels),
            "tolerance": 0,
        },
        {
            "name": "noise membership mismatches",
            "value": int(np.count_nonzero((labels == -1) != (expected_labels == -1))),
            "tolerance": 0,
        },
        {
            "name": "sample label domain violations",
            "value": int(np.count_nonzero((labels < -1) | (labels >= clusters.value))),
            "tolerance": 0,
        },
        {
            "name": "cluster count error",
            "value": abs(clusters.value - want["n_clusters"]),
            "tolerance": 0,
        },
        {
            "name": "tree size error",
            "value": abs(nodes.value - len(want["tree_parent"])),
            "tolerance": 0,
        },
    ]
    label_map = {
        int(got): int(expected)
        for got, expected in zip(labels, expected_labels, strict=True)
        if got >= 0
    }

    def compare(field, actual, expected):
        if len(actual) != len(expected):
            metrics.append(
                {
                    "name": f"{field} length error",
                    "value": abs(len(actual) - len(expected)),
                    "tolerance": 0,
                }
            )
            return
        expected = np.asarray(expected)
        same = (actual == expected) | (np.isnan(actual) & np.isnan(expected))
        if field in {"tree parents", "tree sizes", "tree selection"}:
            metrics.append(
                {
                    "name": f"{field} mismatches",
                    "value": int(np.count_nonzero(~same)),
                    "tolerance": 0,
                }
            )
            return
        finite = np.isfinite(actual) & np.isfinite(expected)
        metrics.append(
            {
                "name": f"{field} nonfinite mismatches",
                "value": int(np.count_nonzero(~finite & ~same)),
                "tolerance": 0,
            }
        )
        if finite.any():
            scaled = np.abs(actual[finite] - expected[finite]) / np.maximum(
                1, np.abs(expected[finite])
            )
            metrics.append(
                {
                    "name": f"{field} max. scaled error",
                    "value": float(scaled.max()),
                    "tolerance": 1e-12,
                }
            )

    def decode(field):
        return np.array(
            [unpack(">d", bytes.fromhex(x))[0] for x in want[field + "_hex"]]
        )

    node_count = nodes.value
    compare("tree parents", parent[:node_count], want["tree_parent"])
    compare("tree sizes", size[:node_count], want["tree_size"])
    tree_labels = selected[:node_count]
    metrics.append({
        "name": "tree label domain violations",
        "value": int(np.count_nonzero((tree_labels < -1) | (tree_labels >= clusters.value))),
        "tolerance": 0,
    })
    compare(
        "tree selection",
        np.array([-1 if i == -1 else label_map.get(int(i), -2) for i in tree_labels]),
        want["tree_label"],
    )
    for field, actual in (
        ("membership", membership),
        ("outlier_scores", outlier),
        ("tree_lambda_birth", birth[:node_count]),
        ("tree_lambda_death", death[:node_count]),
        ("tree_stability", stability[:node_count]),
    ):
        compare(field, actual, decode(field))
    expected_persistence = decode("persistence")
    if len(label_map) == clusters.value and set(label_map.values()) == set(
        range(len(expected_persistence))
    ):
        compare(
            "persistence",
            persistence[sorted(label_map, key=label_map.get)],
            expected_persistence,
        )

    else:
        metrics.append({"name": "cluster label alignment error", "value": 1, "tolerance": 0})

    return {
        "label": f"Native C ABI / {name}",
        "route": "native_c_abi",
        "parameters": {
            "min_cluster_size": minimum_size, "min_samples": minimum_samples,
            "selection": selection, "allow_single_cluster": single,
        },
        "seed": SEED,
        "shape": list(spectra.shape),
        "reference": {
            "name": "scikit-learn HDBSCAN stable MST and hdbscan condensed tree",
            "language": "Python",
            "version": ", ".join(
                f"{package} {version(package)}"
                for package in ("scikit-learn", "hdbscan", "numpy", "scipy")
            ),
        },
        "metrics": metrics,
    }


def main():
    from pathlib import Path

    lock = Path(__file__).with_name("environments") / "hdbscan-references.lock"
    pins = dict(
        line.split("==") for line in lock.read_text().splitlines() if "==" in line
    )
    actual = {name: version(name) for name in pins}
    if actual != pins:
        raise SystemExit(f"HDBSCAN reference versions must match the lock: {actual}")
    rng = np.random.default_rng(SEED)
    print(json.dumps([measure(*case) for case in datasets(rng)], allow_nan=False))


if __name__ == "__main__":
    main()
