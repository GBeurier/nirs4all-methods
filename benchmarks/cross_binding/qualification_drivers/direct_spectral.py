# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run typed spectral, prediction or affine stack requests through the Python binding."""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from n4m import roles
from n4m._errors import N4MError


def params_of(entries: list[dict]) -> dict:
    def unpack(bits: str) -> float:
        return struct.unpack(">d", bytes.fromhex(bits))[0]

    values = {}
    for entry in entries:
        kind = entry["type"]
        if kind == "double":
            value = unpack(entry["bits"])
        elif kind == "double_array":
            value = [unpack(bits) for bits in entry["list"]]
        else:
            value = entry[{"enum": "text", "int_array": "integers"}.get(kind, kind)]
        values[entry["name"]] = value
    return values


def typed_outputs(result: dict) -> list[dict]:
    outputs = []
    for name, value in result.items():
        array = np.asarray(value)
        if array.ndim == 2:
            outputs.append(
                {"name": name, "kind": "double_matrix", "values": array.tolist()}
            )
        elif array.ndim == 0:
            outputs.append({"name": name, "kind": "scalar", "value": array.item()})
        elif array.dtype.kind in "iu":
            outputs.append(
                {"name": name, "kind": "int64_vector", "values": array.tolist()}
            )
        else:
            outputs.append(
                {"name": name, "kind": "string_vector", "values": array.tolist()}
            )
    return outputs


def run(request: dict) -> dict:
    def read(name: str, width: int | None = None):
        path = request["files"].get(name)
        if not path:
            return None
        values = np.fromfile(path, dtype="<f8")
        return values if width is None else values.reshape(-1, width)

    x = read("x", request["x_cols"])
    evaluation = read("x_eval", request.get("eval_cols", request["x_cols"]))
    if evaluation is None:
        evaluation = x
    method = roles.method_class(request["method_id"])(**params_of(request["params"]))
    op = request.get("operation", "transform")
    if op == "split":
        groups = [int(value) for value in request.get("groups_decimal", ())] or None
        y = read("y", request["y_cols"])
        folds = [
            {"train": train.tolist(), "test": test.tolist()}
            for train, test in method.split(x, y, groups)
        ]
        return {"status": "ok", "folds": folds}
    filename = request["output"]
    result = {}
    if op == "affine_stack_prediction":
        affine = method.run(x)
        output = evaluation @ affine["coefficients"] + affine["intercept"]
    elif op == "augment":
        output = method.augment(x, axis=read("axis"))
    else:
        inputs = dict(request.get("fit_inputs", {}))
        inputs.update(
            {
                name: [int(value) for value in values]
                for name, values in request.get("category_inputs", {}).items()
            }
        )
        if "draws" in inputs:
            inputs["draws"] = [record["values"] for record in inputs["draws"]]
        for key in ("axis", "sample_weight"):
            if (value := read(key)) is not None:
                inputs[key] = value
        if (target := read("x_target", request["x_cols"])) is not None:
            inputs["X_target"] = target
        y = read("y", request["y_cols"])
        if op in ("predict_labels", "decision_scores", "predict_probabilities"):
            y = y.ravel()
        if op == "procedure":
            return {
                "status": "ok",
                "outputs": typed_outputs(method.run(x, y, **inputs)),
            }
        method.fit(x, y, **inputs)
        if op == "selector_fit":
            return {
                "status": "ok",
                "selected_indices": method.selected_indices_.tolist(),
                "outputs": typed_outputs(method.fit_result_ or {}),
            }
        if op == "retention":
            output = method.get_mask(evaluation, y)
        else:
            operation = {
                "predict_labels": "predict",
                "decision_scores": "decision_function",
                "predict_probabilities": "predict_proba",
            }.get(op, op)
            output = getattr(method, operation)(evaluation)
        if request.get("observe_axis"):
            fit_result = method.fit_result_
            np.asarray(fit_result["axis"], dtype="<f8").tofile(filename + ".axis")
            result["axis_unit"] = fit_result["axis_unit"]
    values = np.asarray(output, dtype="<f8").reshape(len(evaluation), -1)
    values.tofile(filename)
    return {**result, "status": "ok", "rows": values.shape[0], "cols": values.shape[1]}


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_bytes())
    cases = []
    for case in request["cases"]:
        started = time.perf_counter()
        try:
            result = run(case)
        except (N4MError, TypeError, ValueError, OSError) as exc:
            result = {"status": "refused", "reason": str(exc)}
        cases.append(
            {
                "id": case["id"],
                "elapsed_ms": 1000 * (time.perf_counter() - started),
                **result,
            }
        )
    mapped = {
        str(Path(line.split()[-1]).resolve())
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libn4m.so" in line
    }
    Path(sys.argv[2]).write_text(
        json.dumps({"runtime": {"mapped_libn4m": sorted(mapped)}, "cases": cases})
    )


if __name__ == "__main__":
    main()
