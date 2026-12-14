"""Run pinned NumPy qualification functions without importing the SDK."""

import json
import sys
from time import perf_counter

import numpy as np


def main():
    request = json.load(sys.stdin)
    x, params = np.asarray(request["x"], dtype=np.float64), request["params"]
    started = perf_counter()
    if request["call"] == "numpy.gradient":
        if params["order"] != 1:
            raise ValueError("The archived first derivative requires order one")
        result = np.gradient(
            x, params["delta"], axis=1, edge_order=params["edge_order"]
        )
    elif request["call"] == "numpy.digitize":
        result = np.digitize(x, params["edges"], right=False)
    else:
        raise ValueError(f"Unknown standalone NumPy call {request['call']}")
    json.dump(
        {
            "version": np.__version__,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "values": result.tolist(),
        },
        sys.stdout,
        allow_nan=False,
    )


if __name__ == "__main__":
    main()
