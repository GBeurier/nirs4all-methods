"""Check Rust calls against the catalogue and public crate without compiling bindings."""

from pathlib import Path

from build_methods import parse_methods_catalog
from method_examples_rust import examples

ROOT = Path(__file__).resolve().parents[2]


def test_rust_example_coverage() -> None:
    """Every documented Rust call names the public declaration and required data."""
    missing = set()
    for method in parse_methods_catalog(ROOT / "catalog/methods"):
        identifier = method["method_id"]
        calls = examples(method)
        if not calls:
            missing.add(identifier)
            continue
        (example,) = calls
        assert (example["language"], example["lexer"]) == ("Rust", "rust")
        assert example["inputs"]
        source = (ROOT / example["source"]).read_text(encoding="utf-8")
        symbol = example["signature"].split("::")[-1]
        assert f"pub fn {symbol}(" in source, identifier
        code = example["code"]
        assert code.startswith("use n4m::") and f"{symbol}(" in code
        role = method.get("estimator")
        if not role:
            continue
        assert f'let id = "{identifier}";' in code
        for key, status in role.get("inputs", {}).items():
            if status == "required":
                setter = "x_target" if key == "target_domain" else key
                assert f".{setter}(" in code, identifier
        for parameter in role.get("params", []):
            if "default" not in parameter:
                assert (
                    f'params.set_{parameter["type"]}("{parameter["name"]}",' in code
                ), identifier
        if role["kind"] == "procedure":
            assert "run_procedure(&ctx, id," in code and "result." in code
        else:
            assert "model.fit(&ctx, &inputs)" in code
            if role.get("x_required") is False:
                assert "FitInputs::without_x()" in code and 'model.query(&ctx, "predict"' in code
                continue
            for capability, operation in {
                "regressor": "predict",
                "classifier": "predict_labels",
                "selector": "selected_indices",
                "transformer": "transform",
                "sample_filter": "apply_mask",
            }.items():
                if capability in role["roles"]:
                    assert f"model.{operation}(" in code, identifier
    assert missing == {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}


def test_rust_examples_explain_distinct_data_requirements() -> None:
    """Cover paired rows, non-standard responses and named diagnostic results."""
    calls = {
        row["method_id"]: example
        for row in parse_methods_catalog(ROOT / "catalog/methods")
        for example in examples(row)
    }
    assert "Pair each row" in calls["models.transfer.pds"]["inputs"]
    assert "event indicator" in calls["models.heads.pls_cox"]["inputs"]
    assert ".y(external_parameter)" in calls["preprocessing.orthogonalization.epo"]["code"]
    assert 'result.scalar("rmse")' in calls["diagnostics.regression_metrics"]["code"]
    assert 'result.double_matrix("adjusted")' in calls["diagnostics.bh_adjust"]["code"]
