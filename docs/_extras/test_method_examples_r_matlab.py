"""Check the article examples against public source on documentation-only builds."""

from pathlib import Path

from build_methods import parse_methods_catalog
from method_examples_r_matlab import examples

ROOT = Path(__file__).resolve().parents[2]
METHODS = {m["method_id"]: m for m in parse_methods_catalog(ROOT / "catalog/methods")}


def test_examples_match_public_bindings():
    """Every documented entry point must be present in its linked source."""
    missing = set()
    for mid, method in METHODS.items():
        snippets = examples(method)
        if not snippets:
            missing.add(mid)
            continue
        r, matlab = snippets
        assert (r["language"], matlab["language"]) == ("R", "MATLAB / Octave")
        assert r["code"].startswith("library(n4m)\n")
        assert matlab["code"].startswith("addpath('bindings/matlab');\n")
        for example in snippets:
            assert example["inputs"]
            symbol = example["signature"].partition("(")[0]
            assert symbol + "(" in example["code"], mid
            filename, _, line = example["source"].partition("#L")
            path = ROOT / filename
            assert path.is_file()
            if line:
                declaration = path.read_text(encoding="utf-8").splitlines()[
                    int(line) - 1
                ]
                assert declaration.startswith(symbol + " <- function("), mid
        if method.get("estimator"):
            assert f"'{mid}'" in matlab["code"]
            for param in method["estimator"].get("params", []):
                if "default" not in param:
                    name = param["name"]
                    assert f"{name} = " in r["code"], mid
                    assert f"'{name}', " in matlab["code"], mid

    assert missing == {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}


def test_fit_and_apply_preserve_role_and_training_scope():
    """Fitting uses training rows, and classifiers send labels through each host's API."""
    for method in METHODS.values():
        estimator = method.get("estimator")
        if not estimator or estimator["kind"] != "estimator":
            continue
        r, matlab = (snippet["code"] for snippet in examples(method))
        if estimator.get("x_required") is False:
            assert "data = plots" in r and "classify" in r
            assert "model.fit([]," in matlab and "model.query('predict'" in matlab
            continue
        assert "n4m_estimator_fit(spec, X_train" in r
        assert "model.fit(X_train," in matlab
        if "classifier" in estimator["roles"]:
            assert "y = labels" in r and "'labels', labels" in matlab
        if "sample_filter" in estimator["roles"]:
            assert (
                "n4m_sample_mask(fit, X_train" in r and "model.fitKeepMask()" in matlab
            )
        elif "regressor" in estimator["roles"] or "classifier" in estimator["roles"]:
            assert "predict(fit, X_new)" in r and "model.predict(X_new)" in matlab
        else:
            assert (
                "n4m_estimator_transform(fit, X_new)" in r
                and "model.transform(X_new)" in matlab
            )


def test_procedures_and_dedicated_functions():
    """Distinguish generic procedures, focused operations and similarly named helpers."""
    r, matlab = examples(METHODS["model_selection.relative_gain"])
    assert "n4m_run(spec, loss_pairs)" in r["code"]
    assert (
        "n4m.procedure('model_selection.relative_gain', loss_pairs)" in matlab["code"]
    )
    for snippet in examples(METHODS["diagnostics.preflight_qualification"]):
        assert "preflight_pca(X, 2)" in snippet["code"]
        assert "PCA check" in snippet["inputs"]
    for snippet in examples(METHODS["augmentation.mixup.mixup"]):
        assert "X_train" in snippet["code"] and "y_train" in snippet["code"]
