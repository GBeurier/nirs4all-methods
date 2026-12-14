"""Run the pinned stock fANOVA packages in their NumPy 1 runtime."""

import json
import sys
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import stock_fanova


def main():
    request = json.load(sys.stdin)
    if np.__version__ != "1.26.4":
        raise ValueError(f"Expected NumPy 1.26.4, found {np.__version__}")
    arrays = {
        name: np.asarray(block["values"], dtype=block["dtype"]).reshape(block["shape"])
        for name, block in request["inputs"].items()
    }
    identity = stock_fanova.identity()
    if not identity["code"]["fanova/fanova.py"]["record_verified"]:
        raise ValueError("The installed fANOVA callable does not match its RECORD")
    started = perf_counter()
    outputs = stock_fanova.reference(arrays, request["parameters"])
    elapsed_ms = (perf_counter() - started) * 1000
    controls = stock_fanova.controls(arrays, request["parameters"], outputs)
    stock_fanova.check_controls(controls)
    json.dump(
        {
            "fields": {
                name: np.asarray(array).tolist() for name, array in outputs.items()
            },
            "controls": controls,
            "elapsed_ms": elapsed_ms,
            "versions": {"numpy": np.__version__, **stock_fanova.PINS},
            "reference_identity": identity,
        },
        sys.stdout,
        allow_nan=False,
    )


if __name__ == "__main__":
    main()
