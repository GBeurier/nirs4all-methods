# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Fit and predict from attested Core records through the direct Methods binding."""

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from n4m._ffi import lib, library_path
from n4m.roles import RolePipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    revision = ctypes.string_at(lib.n4m_get_git_revision()).decode()
    if (
        revision != os.environ["N4M_EXPECTED_REVISION"]
        or Path(library_path()).resolve() != Path(os.environ["N4M_LIB_PATH"]).resolve()
    ):
        raise ValueError("The binding did not load the attested Methods library")
    if "nirs4all" in sys.modules:
        raise ValueError("Direct Methods execution must be independent of nirs4all")
    args.output.mkdir(parents=True)
    cases = json.loads((args.fixtures / "cases.json").read_bytes())
    for i, case in enumerate(cases):
        label = f"{i:03}"
        train, query, recipe = [
            json.loads((args.fixtures / f"{label}-{suffix}.json").read_bytes())
            for suffix in ("train", "test", "recipe")
        ]
        train, query = train["dataset"], query["dataset"]
        [step] = recipe["steps"]
        params = dict(step["params"])
        inputs = params.pop("fit_inputs_v1", {})
        params.pop("unsafe_flags", None)
        x = np.asarray(train["sources"][0]["array"]["values"], dtype=np.float64)
        y = np.asarray(train["y"]["values"], dtype=np.float64)
        test = np.asarray(query["sources"][0]["array"]["values"], dtype=np.float64)
        started = perf_counter()
        model = RolePipeline.from_steps(
            [{"class": "n4m:" + step["method_id"], "params": params}]
        )
        model.fit(x, y, **inputs)
        values = np.asarray(model.predict(test))
        elapsed = (perf_counter() - started) * 1000
        result = {
            **case,
            "sample_ids": query["sample_ids"],
            "target_names": train["target_names"],
            "values": values.tolist(),
            "elapsed_ms": elapsed,
        }
        (args.output / f"{label}-result.json").write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
