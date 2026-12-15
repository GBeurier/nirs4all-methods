"""Pytest plugin: capture exact C ABI inputs and binding outputs inside owning tests.

Load it with ``-p benchmarks.cross_binding.standalone_originals_capture`` and set
``N4M_STANDALONE_CAPTURE`` to the output JSON Lines path and
``N4M_STANDALONE_METHODS`` to a comma-separated list of catalog IDs. The plugin
wraps only the generic manifest entry points (estimator create/fit/import and
matrix roles, ``n4m_procedure_run``) and the dedicated
``n4m_component_normalize_loss_v1`` on the binding's ``ctypes`` handle. Each
wrapper calls the original function unchanged, then copies its exact inputs
(resolved parameter values read back through ``n4m_params_get_*``), its status
and its outputs. Every event names the owning test, whose outcome is recorded
at the end of the session. Nothing here computes or alters a result.
"""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

EVENTS: list[dict] = []
OUTCOMES: dict[str, str] = {}
STATE = {"test": None, "seq": 0}
ESTIMATORS: dict[int, dict] = {}
ROLE_SYMBOLS = {
    "n4m_estimator_transform": "transform",
    "n4m_estimator_predict": "predict",
    "n4m_estimator_decision_function": "decision_function",
    "n4m_estimator_predict_proba": "predict_proba",
}


def _targets() -> set[str]:
    return {item for item in os.environ.get("N4M_STANDALONE_METHODS", "").split(",") if item}


def _view(address: int | None) -> dict | None:
    from n4m._types import MatrixView

    if not address:
        return None
    view = MatrixView.from_address(address)
    rows, cols = int(view.rows), int(view.cols)
    if view.dtype != 1:  # Dtype.F64
        raise RuntimeError(f"Capture expects F64 views, got dtype {view.dtype}")
    data = np.empty((rows, cols))
    if rows and cols:
        base = ctypes.cast(view.data, ctypes.POINTER(ctypes.c_double))
        span = (rows - 1) * view.row_stride + (cols - 1) * view.col_stride + 1
        flat = np.ctypeslib.as_array(base, (span,))
        for i in range(rows):
            data[i] = flat[i * view.row_stride : i * view.row_stride + cols * view.col_stride : view.col_stride]
    return _matrix(data)


def _matrix(data: np.ndarray) -> dict:
    data = np.asarray(data, dtype=np.float64)
    return {"rows": int(data.shape[0]), "cols": int(data.shape[1]), "data": data.ravel().tolist()}


def _vector(address: int | None, count: int, ctype) -> list | None:
    if not address or count <= 0:
        return None
    values = np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(ctype)), (int(count),))
    return values.tolist()


def _fit_inputs(address: int) -> dict:
    from n4m._types import FitInputsV1

    inputs = FitInputsV1.from_address(address)
    out: dict[str, Any] = {"X": _view(inputs.X)}
    if inputs.Y:
        out["Y"] = _view(inputs.Y)
    if inputs.X_target:
        out["X_target"] = _view(inputs.X_target)
    for name, pointer, count, ctype in (
        ("labels", inputs.labels, inputs.n_labels, ctypes.c_int64),
        ("sample_weight", inputs.sample_weight, inputs.n_sample_weight, ctypes.c_double),
        ("groups", inputs.groups, inputs.n_groups, ctypes.c_int64),
        ("feature_groups", inputs.feature_groups, inputs.n_feature_groups, ctypes.c_int64),
        ("blocks", inputs.block_sizes, inputs.n_blocks, ctypes.c_int64),
        ("axis", inputs.axis, inputs.n_axis, ctypes.c_double),
        ("fold_ids", inputs.fold_ids, inputs.n_fold_ids, ctypes.c_int64),
    ):
        value = _vector(pointer, count, ctype)
        if value is not None:
            out[name] = value
    if inputs.n_draw_calls:
        lengths = _vector(inputs.draw_lengths, inputs.n_draw_calls, ctypes.c_int64)
        values = _vector(inputs.draws, inputs.n_draws, ctypes.c_double) or []
        records = []
        offset = 0
        for size in lengths:
            records.append(values[offset:offset + size])
            offset += size
        out["draws"] = records
    return out


class Manifest:
    def __init__(self, lib) -> None:
        size = ctypes.c_size_t()
        lib.n4m_method_manifest_json(None, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value + 1)
        lib.n4m_method_manifest_json(buffer, size.value + 1, ctypes.byref(size))
        self.methods = {entry["method_id"]: entry for entry in json.loads(buffer.value)["methods"]}
        self.by_index = {}
        for method_id in self.methods:
            index = ctypes.c_int32()
            if lib.n4m_method_find(method_id.encode(), ctypes.byref(index)) == 0:
                self.by_index[index.value] = method_id


def _same(value, default) -> bool:
    if isinstance(value, list) or isinstance(default, list):
        return isinstance(value, list) and isinstance(default, list) and len(value) == len(default) and all(
            _same(a, b) for a, b in zip(value, default)
        )
    if isinstance(value, float) and isinstance(default, (int, float)) and np.isnan(value):
        return isinstance(default, float) and np.isnan(default)
    return value == default


def _params(lib, manifest: Manifest, method_id: str, handle) -> dict:
    """Read back resolved values and keep those that differ from the manifest default."""
    resolved = {}
    for param in manifest.methods[method_id]["params"]:
        name, kind = param["name"], param["type"]
        key = name.encode()
        count = ctypes.c_int64()
        getter, ctype = (
            (lib.n4m_params_get_double, ctypes.c_double)
            if kind in {"double", "double_array"}
            else (lib.n4m_params_get_int, ctypes.c_int64)
        )
        if getter(handle, key, None, 0, ctypes.byref(count)) != 0:
            raise RuntimeError(f"Cannot read parameter {name} of {method_id}")
        values = (ctype * max(count.value, 1))()
        if count.value and getter(handle, key, values, count.value, ctypes.byref(count)) != 0:
            raise RuntimeError(f"Cannot read parameter {name} of {method_id}")
        items = list(values[: count.value])
        if kind == "enum":
            value = param["choices"][int(items[0])]
        elif kind == "bool":
            value = bool(items[0])
        elif kind in {"int", "double"}:
            value = items[0] if items else None
        else:
            value = items
        if param["required"] or not _same(value, param["default"]):
            resolved[name] = value
    return resolved


def _record(event: dict) -> None:
    STATE["seq"] += 1
    EVENTS.append({"test": STATE["test"], "seq": STATE["seq"], **event})


def install(lib, targets: set[str]) -> Callable[[], None]:
    manifest = Manifest(lib)
    original = {name: getattr(lib, name) for name in (
        "n4m_estimator_create", "n4m_estimator_fit", "n4m_estimator_import_from_buffer",
        "n4m_procedure_run", "n4m_component_normalize_loss_v1", *ROLE_SYMBOLS,
    )}

    def create(ctx, method_id, params, out):
        status = original["n4m_estimator_create"](ctx, method_id, params, out)
        name = method_id.decode() if isinstance(method_id, bytes) else str(method_id)
        if status != 0:
            return status
        # Allocators can reuse an observed handle for an unobserved estimator.
        handle = _pointer(out)
        ESTIMATORS.pop(handle, None)
        if name in targets:
            ESTIMATORS[handle] = {
                "method_id": name,
                "op": "fit",
                "params": _params(lib, manifest, name, params) if params else {},
            }
        return status

    def fit(ctx, handle, inputs):
        key = handle.value if isinstance(handle, ctypes.c_void_p) else handle
        record = ESTIMATORS.get(key)
        snapshot = _fit_inputs(inputs) if record else None
        status = original["n4m_estimator_fit"](ctx, handle, inputs)
        if record:
            if status == 0:
                record["inputs"] = snapshot
            else:
                _record({"kind": "estimator_fit", "method_id": record["method_id"],
                         "params": record["params"], "inputs": snapshot, "status": status})
        return status

    def imported(ctx, buffer, size, out):
        payload = ctypes.string_at(buffer, size)
        status = original["n4m_estimator_import_from_buffer"](ctx, buffer, size, out)
        if status == 0:
            handle = _pointer(out)
            ESTIMATORS.pop(handle, None)
            index, caps = ctypes.c_int32(), ctypes.c_uint64()
            lib.n4m_estimator_info(handle, ctypes.byref(index), ctypes.byref(caps))
            name = manifest.by_index.get(index.value)
            if name in targets:
                ESTIMATORS[handle] = {"method_id": name, "op": "import", "n4me_hex": payload.hex()}
        return status

    def role(symbol):
        def call(ctx, handle, X, out):
            key = handle.value if isinstance(handle, ctypes.c_void_p) else handle
            record = ESTIMATORS.get(key)
            status = original[symbol](ctx, handle, X, out)
            if record:
                x_address = ctypes.addressof(X._obj) if hasattr(X, "_obj") else ctypes.addressof(X.contents)
                o_address = ctypes.addressof(out._obj) if hasattr(out, "_obj") else ctypes.addressof(out.contents)
                _record({
                    "kind": "estimator_role", **{k: v for k, v in record.items()},
                    "role": ROLE_SYMBOLS[symbol], "eval": {"X": _view(x_address)},
                    "status": status, "output": _view(o_address) if status == 0 else None,
                })
            return status
        return call

    def procedure(ctx, index, params, inputs, out):
        name = manifest.by_index.get(int(index.value if hasattr(index, "value") else index))
        capture = name in targets
        snapshot = _fit_inputs(inputs) if capture else None
        resolved = _params(lib, manifest, name, params) if capture and params else {}
        status = original["n4m_procedure_run"](ctx, index, params, inputs, out)
        if capture:
            event = {"kind": "procedure", "method_id": name, "params": resolved,
                     "inputs": snapshot, "status": status}
            if status == 0:
                result = ctypes.c_void_p(_pointer(out))
                event["result"] = _entries(lib, result)
                folds = ctypes.c_int32()
                if "splitter" in manifest.methods[name]["roles"]:
                    lib.n4m_method_result_get_n_folds(result, ctypes.byref(folds))
                    event["folds"] = []
                    for fold in range(folds.value):
                        tr, te = ctypes.POINTER(ctypes.c_int64)(), ctypes.POINTER(ctypes.c_int64)()
                        ntr, nte = ctypes.c_int64(), ctypes.c_int64()
                        lib.n4m_method_result_get_fold(result, fold, ctypes.byref(tr), ctypes.byref(ntr),
                                                       ctypes.byref(te), ctypes.byref(nte))
                        event["folds"].append([tr[: ntr.value], te[: nte.value]])
            _record(event)
        return status

    def normalize(values, baselines, n, output):
        count = int(n)
        capture = "model_selection.normalize_loss" in targets and count > 0
        before = {
            "values": np.ctypeslib.as_array(values, (count,)).tolist(),
            "baselines": np.ctypeslib.as_array(baselines, (count,)).tolist(),
            "output_before": np.ctypeslib.as_array(output, (count,)).tolist(),
            "aliases": sorted(name for name, pointer in (("values", values), ("baselines", baselines))
                              if ctypes.cast(pointer, ctypes.c_void_p).value
                              == ctypes.cast(output, ctypes.c_void_p).value),
        } if capture else None
        status = original["n4m_component_normalize_loss_v1"](values, baselines, n, output)
        if capture:
            _record({"kind": "normalize_loss", "method_id": "model_selection.normalize_loss",
                     **before, "status": status,
                     "output": np.ctypeslib.as_array(output, (count,)).tolist()})
        return status

    replacements = {
        "n4m_estimator_create": create,
        "n4m_estimator_fit": fit,
        "n4m_estimator_import_from_buffer": imported,
        "n4m_procedure_run": procedure,
        "n4m_component_normalize_loss_v1": normalize,
        **{symbol: role(symbol) for symbol in ROLE_SYMBOLS},
    }
    for name, replacement in replacements.items():
        setattr(lib, name, replacement)

    def restore() -> None:
        for name, function in original.items():
            setattr(lib, name, function)

    return restore


KINDS = {0: "double_matrix", 1: "int_vector", 2: "int64_vector", 3: "scalar", 4: "string_vector"}


def _pointer(argument) -> int:
    """Handle written through a ``ctypes.byref`` (or pointer) output argument."""
    target = getattr(argument, "_obj", None)
    if target is None:
        target = argument.contents
    return target.value


def _entries(lib, result) -> dict:
    """Every named result entry, read with the binding's own typed getter."""
    from n4m.roles._base import _result_entry

    count = ctypes.c_int32()
    lib.n4m_method_result_entry_count(result, ctypes.byref(count))
    out = {}
    for index in range(count.value):
        name, kind = ctypes.c_char_p(), ctypes.c_int32()
        lib.n4m_method_result_entry(result, index, ctypes.byref(name), ctypes.byref(kind))
        value = _result_entry(result, name.value, kind.value)
        if kind.value == 0:
            value = _matrix(value)
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        out[name.value.decode()] = {"kind": KINDS[kind.value], "value": value}
    return out


def pytest_configure(config) -> None:
    if not os.environ.get("N4M_STANDALONE_CAPTURE"):
        return
    from n4m import _ffi

    install(_ffi.lib, _targets())


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    STATE["test"] = item.nodeid
    yield
    STATE["test"] = None


def pytest_runtest_logreport(report) -> None:
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        OUTCOMES[report.nodeid] = report.outcome


def pytest_unconfigure(config) -> None:
    path = os.environ.get("N4M_STANDALONE_CAPTURE")
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        for event in EVENTS:
            event["test_outcome"] = OUTCOMES.get(event["test"])
            handle.write(json.dumps(event, allow_nan=True) + "\n")
