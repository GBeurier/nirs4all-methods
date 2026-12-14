"""Run the stock fastPLS kernel predictor in a separate CBLAS runtime."""

import importlib.metadata
import json
import sys

import numpy as np
from fastpls import PLS


def main():
    request = json.load(sys.stdin)
    x, y, query = (np.asarray(request[name]) for name in ("x", "y", "query"))
    result = PLS(method="kernelpls", scaling="none", **request["params"]).fit(x, y)
    output = np.asarray(result.predict(query)).reshape(len(query), -1)
    json.dump(
        {"version": importlib.metadata.version("fastPLS"), "values": output.tolist()},
        sys.stdout,
        allow_nan=False,
    )


if __name__ == "__main__":
    main()
