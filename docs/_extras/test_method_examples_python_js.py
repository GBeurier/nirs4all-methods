"""Check the article calls against the public sources without loading native code."""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

from build_methods import parse_methods_catalog
from method_examples_python_js import examples

ROOT = Path(__file__).resolve().parents[2]


@cache
def _lines(path: str) -> list[str]:
    return (ROOT / path).read_text(encoding="utf-8").splitlines()


def test_python_js_examples_resolve_to_their_own_method() -> None:
    """Check all public imports, exact role IDs, source anchors and specialised functions."""
    python_only = set()
    for method in parse_methods_catalog(ROOT / "catalog/methods"):
        key = method["method_id"]
        py, *wasm = examples(method)
        assert py["language"] == "Python" and py["inputs"]
        tree = ast.parse(py["code"])
        assert isinstance(tree.body[0], ast.ImportFrom)
        name = tree.body[0].names[0].name
        path, line = py["source"].split("#L")
        declaration = _lines(path)[int(line) - 1]
        assert re.match(rf"(def|class) {name}\b", declaration), key
        if not wasm:
            python_only.add(key)
            continue
        (js,) = wasm
        assert js["language"] == "JavaScript / WASM" and js["inputs"]
        assert 'from "@nirs4all/methods";' in js["code"]
        assert "await n4m.loadModule();" in js["code"]
        if not method.get("estimator"):
            function = js["signature"].partition("(")[0]
            assert f"n4m.{function}(" in js["code"]
            assert any(
                f"function {function}(" in row for row in _lines(js["source"])
            ), key
            continue

        assert (
            f'    _method_id = "{key}"' in _lines(path)[int(line) : int(line) + 12]
        ), key
        path, line = js["source"].split("#L")
        assert _lines(path)[int(line) - 1].startswith(f"export class {name} "), key
        assert f"new n4m.{name}(" in js["code"]
        for param in method["estimator"].get("params", []):
            if "default" not in param:
                assert f"{param['name']}=" in py["code"], key
                assert param["name"] in js["code"], key
        if method["estimator"]["kind"] == "estimator":
            assert "model.dispose()" in js["code"]
            if method["estimator"].get("x_required") is False:
                assert 'model.query("predict"' in py["code"] and 'model.query("predict"' in js["code"]
                assert "factors=" in py["code"] and "factors:" in js["code"]
                continue
            for role, py_op, js_op in (
                ("regressor", "predict", "predict"),
                ("classifier", "predict", "predictLabels"),
                ("transformer", "transform", "transform"),
                ("selector", "transform", "transform"),
                ("sample_filter", "get_mask", "getMask"),
            ):
                if role in method["estimator"]["roles"]:
                    assert f"model.{py_op}(" in py["code"], key
                    assert f"model.{js_op}(" in js["code"], key
    assert python_only == {
        "aom_pop.linear_ridge_stack",
        "models.ensembles.moment_stack",
    }


def test_examples_explain_distinct_inputs() -> None:
    """Keep procedure arguments and sample alignment explicit for the reader."""
    calls = {
        row["method_id"]: examples(row)
        for row in parse_methods_catalog(ROOT / "catalog/methods")
    }
    for example in calls["diagnostics.regression_scores"]:
        assert ".run(predictions, observed)" in example["code"]
    for example in calls["models.transfer.pds"]:
        assert "Pair each row" in example["inputs"]
    for example in calls["utilities.transfer_metrics"]:
        assert "X_train" not in example["inputs"]
    for example in calls["preprocessing.orthogonalization.epo"]:
        assert "model.fit(X_train, external_parameter)" in example["code"]
    for example in calls["models.heads.pls_cox"]:
        assert "event indicator" in example["inputs"]
