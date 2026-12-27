"""Native role pipeline (ABI 2.14): Python facade over n4m_role_pipeline_*."""

from __future__ import annotations

import base64
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from _n4me_compat import assert_n4me_reexport_equivalent
from n4m import N4MError
from n4m._types import Status
from n4m.roles import (
    PLSLDA,
    SNV,
    PLSRegression,
    Ridge,
    Composite,
    HighLeverageFilter,
    RolePipeline,
    YOutlierFilter,
)


class _Named(np.ndarray):
    """A 2-D float table with column names (the facade reads ``.columns``)."""

    columns: list[str]


def frame(values, columns) -> _Named:
    table = np.asarray(values, dtype=np.float64).view(_Named)
    table.columns = list(columns)
    return table


FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "parity"
    / "fixtures"
    / "role_pipeline_negative.json"
)
# Fixture outputs come from Linux x86-64; kernels drift by a few ulps on other
# platforms, so replays compare at 1e-9. Reexports preserve the complete learned
# payload; only the current writer ABI header and its checksum can change.
REPLAY_TOL = 1e-9
REFIT_TOL = 1e-9


@pytest.fixture(scope="module")
def doc() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def data(seed: int = 3, n: int = 40, p: int = 8):
    rng = np.random.default_rng(seed)
    X = 2.0 + rng.normal(size=(n, p))
    y = X @ rng.normal(size=p)
    return X, y


def test_recipe_is_validated_natively():
    with pytest.raises(N4MError, match="at least one step"):
        RolePipeline.from_steps([])
    with pytest.raises(N4MError, match="only the last step"):
        RolePipeline.from_steps(
            ["models.regularized.ridge", "models.regularized.ridge"]
        )
    with pytest.raises(TypeError):
        RolePipeline.from_steps([("models.regularized.ridge", {"no_such_param": 1})])


def test_matches_the_chain_run_by_hand():
    X, y = data()
    y[4] = 80.0
    steps = [
        "filters.y_outlier",
        "n4m:preprocessing.scatter.snv",
        ("models.pls.pls_regression", {"n_components": 3}),
        {"class": "n4m:models.regularized.ridge", "params": {}},
    ]
    pipeline = RolePipeline.from_steps(steps).fit(X, y)
    keep = YOutlierFilter().fit(X, y).get_mask(X, y)
    assert not keep[4]
    snv = SNV().fit(X[keep])
    pls = PLSRegression(n_components=3).fit(snv.transform(X[keep]), y[keep])
    scores = pls.transform(snv.transform(X[keep]))
    ridge = Ridge().fit(scores, y[keep])
    expected = ridge.predict(pls.transform(snv.transform(X)))
    np.testing.assert_array_equal(pipeline.predict(X), expected)
    np.testing.assert_array_equal(
        pipeline.transform(X), pls.transform(snv.transform(X))
    )
    info = pipeline.steps_info_
    assert [s["role"] for s in info] == [
        "sample_filter",
        "transformer",
        "transformer",
        "regressor",
    ]
    assert [s["state_index"] for s in info] == [-1, 0, 1, 2]
    assert info[2]["n_features_out"] == 3


def test_input_affine_coefficients_include_all_predictive_steps():
    X, y = data()
    steps = [
        ("preprocessing.baselines.detrend", {"polyorder": 1}),
        "models.regularized.ridge",
    ]
    model = RolePipeline.from_steps(steps)
    with pytest.raises(N4MError, match="NOT_FITTED"):
        model.input_affine_coefficients()
    targets = np.column_stack([y, 2 * y + X[:, 0]])
    model.fit(X[:-5], targets[:-5])
    coefficients, intercept = model.input_affine_coefficients()
    assert coefficients.shape == (X.shape[1], 2)
    assert intercept.shape == (2,)
    expected = model.predict(X[-5:])
    model.close()
    np.testing.assert_allclose(X[-5:] @ coefficients + intercept, expected, atol=1e-10)
    nonaffine = RolePipeline.from_steps(["preprocessing.scatter.snv", steps[-1]])
    try:
        nonaffine.fit(X, y)
        with pytest.raises(N4MError, match="step 0.*snv"):
            nonaffine.input_affine_coefficients()
    finally:
        nonaffine.close()


def test_multi_target_reaches_the_supervised_transformer():
    X, _ = data()
    Y = np.column_stack([X[:, 0] - X[:, 1], X[:, 2] + 0.5 * X[:, 3]])
    step = ("models.pls.pls_regression", {"n_components": 2})
    pipeline = RolePipeline.from_steps([step, step]).fit(X, Y)
    first = PLSRegression(n_components=2).fit(X, Y)
    last = PLSRegression(n_components=2).fit(first.transform(X), Y)
    np.testing.assert_array_equal(pipeline.predict(X), last.predict(first.transform(X)))
    assert pipeline.predict(X).shape == (X.shape[0], 2)


def test_classifier_labels_stay_facade_level():
    X, y = data()
    labels = np.where(y > np.median(y), "high", "low")
    pipeline = RolePipeline(
        [
            "preprocessing.scatter.snv",
            "models.pls.pls_regression",
            "models.classification.pls_lda",
        ]
    ).fit(X, labels)
    assert list(pipeline.classes_) == ["high", "low"]
    assert list(pipeline.label_names_) == ["high", "low"]
    assert RolePipeline(["models.regularized.ridge"]).fit(X, y).label_names_ is None
    assert set(pipeline.predict(X)) <= {"high", "low"}
    assert pipeline.decision_function(X).shape == (X.shape[0], 2)
    restored = RolePipeline.from_states(
        pipeline.steps, pipeline.export_states(), class_names=pipeline.classes_
    )
    np.testing.assert_array_equal(restored.predict(X), pipeline.predict(X))
    with pytest.raises(N4MError, match="step 2 \\(models.classification.pls_lda\\)"):
        pipeline._matrix("n4m_role_pipeline_predict", "n4m_role_pipeline_n_outputs", X)


def test_dataframe_column_identity_is_checked():
    X, y = data()
    table = frame(X, [f"w{j}" for j in range(X.shape[1])])
    pipeline = RolePipeline(
        ["preprocessing.scatter.snv", "models.regularized.ridge"]
    ).fit(table, y)
    assert list(pipeline.feature_names_in_) == list(table.columns)
    np.testing.assert_array_equal(
        pipeline.predict(table), pipeline.predict(X)
    )  # arrays are positional
    with pytest.raises(N4MError, match="the columns are reordered"):
        pipeline.predict(frame(np.asarray(X)[:, ::-1], table.columns[::-1]))
    with pytest.raises(N4MError, match="fitted with 'w0' there"):
        pipeline.predict(frame(X, ["other", *table.columns[1:]]))
    with pytest.raises(N4MError, match="7 columns; the pipeline was fitted on 8"):
        pipeline.predict(frame(np.asarray(X)[:, :-1], table.columns[:-1]))
    with pytest.raises(N4MError, match="duplicate feature name"):
        RolePipeline(["models.regularized.ridge"]).fit(frame(X, ["a"] * X.shape[1]), y)


def test_unused_input_is_refused():
    X, y = data()
    with pytest.raises(N4MError, match="not used by any step of the pipeline 'groups'"):
        RolePipeline(["models.regularized.ridge"]).fit(
            X, y, groups=np.arange(X.shape[0])
        )


def test_training_rows_export_needs_opt_in_and_states_round_trip():
    X, y = data()
    pipeline = RolePipeline(["preprocessing.scatter.snv", "models.pls.kernel"]).fit(
        X, y
    )
    assert [s["contains_training_rows"] for s in pipeline.steps_info_] == [False, True]
    with pytest.raises(N4MError, match="state retains training rows"):
        pipeline.export_states()
    states = pipeline.export_states(allow_training_rows=True)
    assert [(m, rows) for m, _, rows in states] == [
        ("preprocessing.scatter.snv", False),
        ("models.pls.kernel", True),
    ]
    restored = RolePipeline.from_states(pipeline.steps, states)
    np.testing.assert_array_equal(restored.predict(X), pipeline.predict(X))
    clone = pickle.loads(pickle.dumps(pipeline))
    np.testing.assert_array_equal(clone.predict(X), pipeline.predict(X))


# RobustPLS fitted by the published 1.10.0 with its own defaults, on 12 rows of 4 columns.
ROBUST_1_10 = base64.b64decode(
    "TjRNRQEAAAACAAAAHwAAAAAAAAAdAAAAbW9kZWxzLnJlZ3VsYXJpemVkLnJvYnVzdF9wbHMHAAAADAAAAG5f"
    "Y29tcG9uZW50cwEAAAABAAAAAAAAAAIAAAAAAAAABwAAAGh1YmVyX2sCAAAAAQAAAAAAAACF61G4HoX1Pw0A"
    "AABtYXhfaXJsc19pdGVyAQAAAAEAAAAAAAAABQAAAAAAAAAIAAAAY2VudGVyX3gDAAAAAQAAAAAAAAABAAAA"
    "AAAAAAcAAABzY2FsZV94AwAAAAEAAAAAAAAAAAAAAAAAAAAIAAAAY2VudGVyX3kDAAAAAQAAAAAAAAABAAAA"
    "AAAAAAcAAABzY2FsZV95AwAAAAEAAAAAAAAAAAAAAAAAAACCAQAAAAAAAAQAAAAAAAAAAQAAAAAAAAABAAAA"
    "TjRNTTABAAAAAAAATjRNTQEAAAACAAAAHwAAAAAAAAALAAAAAAAAAAAAAAAMAAAAAAAAAAQAAAAAAAAAAQAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAje21oPfGsD4BAAAABAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAPA/AAAAAAAA8D8B"
    "AAAAAAAAAG93cfPrqvI/AQAAAAAAAAAAAAAAAADwPwQAAAAAAAAAXAeI2KDNwr/in1SJCP6yP4PljS0KsrE/"
    "FSlsByE1wD8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA1xqU0vqbQ"
    "5FOUMi1mzOmu"
)


def test_a_state_of_1_10_loads_in_a_recipe_that_left_the_defaults_unset():
    robust = "models.regularized.robust_pls"
    given = [{"class": f"n4m:{robust}", "params": {"n_components": 2}}]
    pipeline = RolePipeline.from_states(given, [ROBUST_1_10])
    X = [[2.198, 0.874, 0.625, 1.046], [3.203, 1.471, 1.387, 0.224]]
    expected = [1.084330853443128, 0.9295756533001746]  # from 1.10.0
    np.testing.assert_allclose(pipeline.predict(X), expected, rtol=REPLAY_TOL)
    # The steps name the values in use, and the recipe of the caller is not changed.
    former = {
        "n_components": 2,
        "huber_k": 1.345,
        "max_irls_iter": 5,
        "preset": "chemometrics_1_4_4",
        "centring": "column_median",
    }
    assert pipeline.steps == [{"class": f"n4m:{robust}", "params": former}]
    assert given[0]["params"] == {"n_components": 2}
    assert pickle.loads(pickle.dumps(pipeline)).steps == pipeline.steps
    with pytest.raises(N4MError, match="'max_irls_iter' is 5 in the state but 30 in"):
        RolePipeline.from_states([(robust, {"max_irls_iter": 30})], [ROBUST_1_10])


def test_failed_refit_keeps_the_fitted_pipeline():
    X, y = data()
    pipeline = RolePipeline(["models.regularized.ridge"]).fit(X, y)
    before = pipeline.predict(X)
    with pytest.raises(N4MError):
        pipeline.fit(X, y, groups=np.arange(X.shape[0]))
    np.testing.assert_array_equal(pipeline.predict(X), before)


@pytest.mark.parametrize(
    "state", ["fitted", "hydrated", "failed_refit", "failed_fit", "unfitted"]
)
def test_close_releases_owned_state_once_and_refuses_prediction(state, monkeypatch):
    X, y = data()
    steps = ["models.regularized.ridge"]
    pipeline = RolePipeline.from_steps(steps)
    if state in {"fitted", "hydrated", "failed_refit"}:
        pipeline.fit(X, y)
    if state == "hydrated":
        fitted = pipeline
        pipeline = RolePipeline.from_states(steps, fitted.export_states())
        np.testing.assert_array_equal(pipeline.predict(X), fitted.predict(X))
        fitted.close()
    if state in {"failed_fit", "failed_refit"}:
        with pytest.raises(N4MError):
            pipeline.fit(X, y, groups=np.arange(X.shape[0]))

    owned = pipeline.__dict__.get("_handle_")
    released = []
    release = RolePipeline._release

    def record_release(handle):
        if handle is not None and handle.value is not None:
            released.append(handle.value)
        release(handle)

    monkeypatch.setattr(RolePipeline, "_release", staticmethod(record_release))
    pipeline.close()
    pipeline.close()
    pipeline.__del__()
    assert pipeline._handle_ is None
    assert released == ([] if owned is None else [owned.value])
    with pytest.raises(N4MError, match="RolePipeline is not fitted") as error:
        pipeline.predict(X)
    assert error.value.status == Status.ERR_NOT_FITTED


def test_destructor_releases_fitted_state_once(monkeypatch):
    X, y = data()
    pipeline = RolePipeline(["models.regularized.ridge"]).fit(X, y)
    owned = pipeline._handle_.value
    released = []
    release = RolePipeline._release

    def record_release(handle):
        if handle is not None and handle.value is not None:
            released.append(handle.value)
        release(handle)

    monkeypatch.setattr(RolePipeline, "_release", staticmethod(record_release))
    pipeline.__del__()
    pipeline.close()
    assert pipeline._handle_ is None
    assert released == [owned]


def _payloads(states: list) -> list[bytes]:
    return [
        base64.b64decode(s["n4me_base64"] if isinstance(s, dict) else s) for s in states
    ]


def test_shared_fixture_positive_pipelines_replay(doc):
    names = doc["feature_names"]
    X, X_test = np.asarray(doc["x_train"]), np.asarray(doc["x_test"])
    reg = doc["regression"]
    pipeline = RolePipeline.from_states(
        reg["steps"], _payloads(reg["states"]), feature_names=names
    )
    np.testing.assert_allclose(
        pipeline.predict(X_test), reg["predict"], rtol=REPLAY_TOL, atol=REPLAY_TOL
    )
    np.testing.assert_allclose(
        pipeline.transform(X_test), reg["transform"], rtol=REPLAY_TOL, atol=REPLAY_TOL
    )
    assert [m for m, _, _ in pipeline.export_states()] == [
        s["method_id"] for s in reg["states"]
    ]
    for original, (_, current, _) in zip(
        _payloads(reg["states"]), pipeline.export_states(), strict=True
    ):
        assert_n4me_reexport_equivalent(original, current)
    refit = RolePipeline(reg["steps"]).fit(frame(X, names), np.asarray(doc["y_train"]))
    np.testing.assert_allclose(
        refit.predict(X_test), reg["predict"], rtol=REFIT_TOL, atol=REFIT_TOL
    )

    cls = doc["classification"]
    pipeline = RolePipeline.from_states(
        cls["steps"],
        _payloads(cls["states"]),
        feature_names=names,
        class_names=cls["class_names"],
    )
    assert pipeline.predict(X_test).tolist() == cls["predict"]
    np.testing.assert_allclose(
        pipeline.decision_function(X_test),
        cls["decision_function"],
        rtol=REPLAY_TOL,
        atol=REPLAY_TOL,
    )
    refit = RolePipeline(cls["steps"]).fit(X, np.asarray(doc["labels_train"]))
    assert refit.predict(X_test).tolist() == cls["predict"]


def test_shared_fixture_negative_cases(doc):
    names = doc["feature_names"]
    X, X_test = np.asarray(doc["x_train"]), np.asarray(doc["x_test"])
    reg = doc["regression"]
    fitted = RolePipeline.from_states(
        reg["steps"], _payloads(reg["states"]), feature_names=names
    )
    for case in doc["cases"]:
        stage = case["stage"]
        if stage == "fit":
            pipeline = RolePipeline(case["steps"]).fit(X, np.asarray(doc[case["y"]]))
            np.testing.assert_allclose(
                pipeline.predict(X_test),
                case["predict"],
                rtol=REFIT_TOL,
                atol=REFIT_TOL,
            )
            continue
        with pytest.raises(N4MError) as error:
            if stage == "create":
                RolePipeline.from_steps(case["steps"])
            elif stage == "import":
                RolePipeline.from_states(case["steps"], _payloads(case["states"]))
            elif stage == "predict":
                columns = (
                    names[:-1]
                    if case.get("drop_last_column")
                    else case["feature_names"]
                )
                fitted.predict(frame(X_test[:, : len(columns)], columns))
            else:
                RolePipeline(case["steps"]).fit(
                    X, np.asarray(doc[case["y"]])
                ).export_states()
        assert error.value.status == case["status"], case["name"]
        assert case["message"] in str(error.value), case["name"]


def _inject(values: list, case: dict) -> list:
    """The case's labels / class_names with its non-finite value (JSON has none)."""
    values = list(values)
    if "inject" in case:
        values[case["inject"]["at"]] = float(case["inject"]["value"])
    return values


def test_shared_fixture_label_cases(doc):
    X, X_test = np.asarray(doc["x_train"]), np.asarray(doc["x_test"])
    for case in doc["label_cases"]:
        if case["stage"] == "import":
            source = doc[case["pipeline"]]
            class_names = _inject(case["class_names"], case)

            def load(source=source, class_names=class_names):
                return RolePipeline.from_states(
                    source["steps"],
                    _payloads(source["states"]),
                    class_names=class_names,
                )

            if case.get("accept"):
                assert load().predict(X_test).tolist() == source["predict"], case[
                    "name"
                ]
                continue
            with pytest.raises(ValueError, match=re.escape(case["message"])):
                load()
            continue
        labels = _inject(case["labels"], case)
        steps = doc["classification"]["steps"]
        with pytest.raises(ValueError, match=re.escape(case["message"])):
            RolePipeline(steps).fit(X, labels)
        # The estimator-level classifiers encode labels the same way.
        with pytest.raises(ValueError, match=re.escape(case["message"])):
            PLSLDA().fit(X, labels)


def test_shared_fixture_name_cases(doc):
    names = doc["feature_names"]
    X, X_test = np.asarray(doc["x_train"]), np.asarray(doc["x_test"])
    reg = doc["regression"]
    fitted = RolePipeline.from_states(
        reg["steps"], _payloads(reg["states"]), feature_names=names
    )
    for case in doc["name_cases"]:
        columns = case["feature_names"]
        with pytest.raises(ValueError, match=case["message"]):
            if case["stage"] == "fit":
                RolePipeline(case["steps"]).fit(
                    frame(X, columns), np.asarray(doc[case["y"]])
                )
            elif case["stage"] == "import":
                RolePipeline.from_states(
                    reg["steps"], _payloads(reg["states"]), feature_names=columns
                )
            else:
                fitted.predict(frame(X_test, columns))


def test_label_tables_round_trip_numbers_and_pickles():
    X, y = data()
    labels = np.where(y > np.median(y), 2.5, 0.5)
    steps = ["models.classification.pls_lda"]
    pipeline = RolePipeline(steps).fit(X, labels)
    assert pipeline.label_names_.tolist() == [0.5, 2.5]
    restored = RolePipeline.from_states(
        steps, pipeline.export_states(), class_names=pipeline.label_names_.tolist()
    )
    np.testing.assert_array_equal(restored.predict(X), pipeline.predict(X))
    clone = pickle.loads(pickle.dumps(pipeline))
    np.testing.assert_array_equal(clone.predict(X), pipeline.predict(X))
    # Integer labels are the class ids: no table, and uint64 beyond int64 is
    # refused instead of wrapping to a negative id.
    ids = np.where(y > np.median(y), 7, 3)
    assert RolePipeline(steps).fit(X, ids).label_names_ is None
    with pytest.raises(ValueError, match="class labels must fit int64"):
        RolePipeline(steps).fit(X, ids.astype(np.uint64) + np.uint64(2**63))
    # Beside a fraction, an integer beyond 2^53 would round and merge labels.
    mixed = [2**53 + 1 if v > np.median(y) else 0.5 for v in y]
    mixed[0] = 2**53
    with pytest.raises(ValueError, match="exactly representable as float64"):
        RolePipeline(steps).fit(X, np.asarray(mixed, dtype=object))
    with pytest.raises(
        ValueError, match="class labels must be integers, finite numbers"
    ):
        RolePipeline(steps).fit(X, ids > 5)


def test_integer_fit_inputs_must_fit_int64():
    X, y = data()
    groups = np.full(X.shape[0], 2**63, dtype=np.uint64)
    with pytest.raises(ValueError, match="groups must fit int64"):
        RolePipeline(["models.regularized.ridge"]).fit(X, y, groups=groups)


def test_zero_rows_give_empty_outputs_whatever_the_steps():
    X, y = data()
    for steps in (
        ["models.regularized.ridge"],
        ["preprocessing.scatter.snv", "models.regularized.ridge"],
        [
            "preprocessing.scatter.snv",
            "models.pls.pls_regression",
            "models.regularized.ridge",
        ],
    ):
        pipeline = RolePipeline(steps).fit(X, y)
        assert pipeline.predict(X[:0]).shape == (0,)
        assert pipeline.transform(X[:0]).shape == (0, pipeline.transform(X).shape[1])
        with pytest.raises(N4MError, match="fitted on 8"):
            pipeline.predict(X[:0, :-1])
    labels = np.where(y > np.median(y), "high", "low")
    classifier = RolePipeline(
        ["preprocessing.scatter.snv", "models.classification.pls_lda"]
    ).fit(X, labels)
    assert classifier.predict(X[:0]).shape == (0,)
    assert classifier.decision_function(X[:0]).shape == (0, 2)


def test_fit_keep_mask_composes_the_filters_and_retention_recipes_have_no_model():
    X, y = data()
    y[[4, 17]] += 60.0
    lev = ("filters.high_leverage", {"threshold_multiplier": 1.2})
    fit = RolePipeline(["filters.y_outlier", lev, "models.regularized.ridge"]).fit(X, y)
    # The same filters run by hand: each one sees the rows the previous kept.
    first = YOutlierFilter().fit(X, y).get_mask(X, y)
    rows = np.flatnonzero(first)
    second = HighLeverageFilter(threshold_multiplier=1.2).fit(X[rows]).get_mask(X[rows])
    expected = np.zeros(len(X), dtype=bool)
    expected[rows[second]] = True
    assert fit.fit_keep_mask_.dtype == bool
    np.testing.assert_array_equal(fit.fit_keep_mask_, expected)
    assert not expected[4] and not expected[17] and not second.all()

    only = RolePipeline(["filters.y_outlier", lev]).fit(X, y)
    np.testing.assert_array_equal(only.fit_keep_mask_, expected)
    assert only.export_states() == []
    for call in (only.predict, only.transform):
        with pytest.raises(N4MError, match="sample filters only"):
            call(X)
    with pytest.raises(N4MError, match="refit"):
        RolePipeline.from_states(["filters.y_outlier", lev], [])
    restored = pickle.loads(pickle.dumps(only))
    np.testing.assert_array_equal(restored.fit_keep_mask_, expected)
    # The mask is a fit fact: a pipeline built from states has none.
    imported = RolePipeline.from_states(
        ["filters.y_outlier", lev, "models.regularized.ridge"],
        [s[1] for s in fit.export_states()],
    )
    assert not hasattr(imported, "fit_keep_mask_")


def test_composite_filter_with_one_kernel_is_that_kernel():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 6))
    X[7] *= 9.0
    lev = HighLeverageFilter(threshold_multiplier=1.5).fit(X).get_mask(X)
    for mode in ("any", "all"):
        comp = Composite(
            mode=mode, with_quality=False, leverage_threshold_multiplier=1.5
        ).fit(X)
        np.testing.assert_array_equal(comp.get_mask(X), lev)


def test_transform_only_pipeline_accepts_row_inputs():
    x, y = data()
    fit_values = np.sin(np.arange(x.shape[0]))
    query = x[:5]
    eval_values = np.arange(5, dtype=np.float64)
    steps = ["preprocessing.orthogonalization.epo", "preprocessing.scatter.snv"]
    model = RolePipeline.from_steps(steps).fit(x, y, external_parameter=fit_values)
    expected = model.transform(query)
    np.testing.assert_array_equal(model.transform(query, external_parameter=eval_values), expected)
    restored = RolePipeline.from_states(steps, model.export_states())
    np.testing.assert_array_equal(restored.transform(query, external_parameter=eval_values), expected)
    with pytest.raises(N4MError, match="terminal regressor or classifier"):
        model.predict(query)


def test_external_parameter_reaches_epo_at_fit_and_transform():
    """EPO fits with the measured d and projects with or without new values of d."""
    from n4m.domain_adaptation.orthogonalization import EPO

    rng = np.random.default_rng(7)
    X, Xn = rng.normal(size=(30, 6)), rng.normal(size=(5, 6))
    y, d, dn = rng.normal(size=30), rng.uniform(-0.2, 1.1, 30), rng.uniform(-0.2, 1.1, 5)
    for scale in (False, True):
        pipe = RolePipeline(
            [("preprocessing.orthogonalization.epo", {"scale": scale}), "models.regularized.ridge"]
        ).fit(X, y, external_parameter=d)
        reference = EPO(scale=scale).fit(X, d)
        np.testing.assert_array_equal(
            pipe.transform(Xn, external_parameter=dn), pipe.transform(Xn)
        )
        np.testing.assert_array_equal(pipe.transform(Xn), reference.transform(Xn))
        with pytest.raises(ValueError, match="external_parameter"):
            pipe.transform(Xn, external_parameter=dn[:4])
    with pytest.raises(N4MError, match="not used by any step"):
        RolePipeline(["preprocessing.scatter.snv", "models.regularized.ridge"]).fit(
            X, y, external_parameter=d
        )


def test_draws_replay_a_recorded_permutation():
    """ABI 2.29: BVE consumes one recorded permutation of the rows; a short record is refused."""
    from n4m.roles import BVE

    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 8))
    y = X[:, 0] - 0.5 * X[:, 3] + 0.1 * rng.normal(size=20)
    params = {"n_components": 2, "ratio": 0.75, "vip_threshold": 1.0}
    fitted = BVE(**params).fit(X, y, draws=[np.arange(20.0)])
    assert fitted.selected_indices_.size > 0
    piped = RolePipeline([("selection.bve", params), "models.regularized.ridge"]).fit(
        X, y, draws=[np.arange(20.0)]
    )
    assert piped.predict(X).shape == (20,)
    with pytest.raises(N4MError, match="draws.*record 0"):
        BVE(**params).fit(X, y, draws=[np.arange(19.0)])


@pytest.mark.parametrize(
    ("params", "encoder"),
    [
        ({"kind": "lvse", "width": 4, "rank": 2}, ("LVSE", {"width": 4, "rank": 2})),
        (
            {"kind": "gcu", "rank": 1, "max_iter": 100, "tol": 1e-8},
            ("GCU", {"rank": 1, "max_iter": 100, "tol": 1e-8}),
        ),
    ],
)
def test_spectral_encoding_role_equals_the_standalone_encoder(params, encoder):
    """ABI 2.28: the transformer role of spectral_encoding scores like LVSE / GCU."""
    import n4m.decomposition as decomposition

    rng = np.random.default_rng(11)
    X, Xn, y = rng.normal(size=(25, 10)), rng.normal(size=(4, 10)), rng.normal(size=25)
    pipe = RolePipeline(
        [("preprocessing.feature_selection.spectral_encoding", params), "models.regularized.ridge"]
    ).fit(X, y)
    name, kwargs = encoder
    standalone = getattr(decomposition, name)(**kwargs)
    standalone.fit(X)
    try:
        np.testing.assert_array_equal(pipe.transform(Xn), standalone.transform(Xn))
    finally:
        standalone.close()


PUBLISHED = json.loads(
    FIXTURE.with_name("role_pipeline_1_10.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    ("name", "former", "changed"),
    [
        ("robust_pls", {"huber_k": 1.345, "max_irls_iter": 5}, {"max_irls_iter": 30}),
        ("sparse_pls_da", {"classifier": "indicator"}, {"classifier": "lda"}),
        (
            "random_subspace_pls",
            {"n_estimators": 3, "features_per_subspace": 10},
            {"features_per_subspace": 0},
        ),
        ("aom_pls", {"max_components": 3, "cv": 3}, {"cv": 5}),
        (
            "lw_pls",
            {"n_neighbors": 12, "lambda_in_similarity": 0.0},
            {"lambda_in_similarity": 1.0},
        ),
        ("rep", {"vip_threshold": 1.0}, {"vip_threshold": 0.5}),
        ("bipls", {"n_intervals": 4, "n_components": 2}, {"n_components": 10}),
    ],
)
def test_a_pipeline_of_release_1_10_keeps_its_defaults_and_predictions(
    name, former, changed
):
    """The recipe leaves out a parameter whose default changed since. The state holds its value."""
    case = PUBLISHED["cases"][name]
    steps = case["envelope"]["recipe"]["pipeline"]
    saved = case["envelope"]["states"]
    names = saved[-1].get("class_names")
    states = [base64.b64decode(state["n4me_base64"]) for state in saved]
    loaded = RolePipeline.from_states(steps, states, class_names=names)
    predicted = loaded.predict(np.array(PUBLISHED["x_test"]))
    if name == "sparse_pls_da":
        assert predicted.tolist() == case["predictions"]
    else:
        np.testing.assert_allclose(
            np.ravel(predicted), case["predictions"], rtol=0, atol=REPLAY_TOL
        )
    first = loaded.steps[0]
    assert former.items() <= first["params"].items()
    # A value that the recipe writes must still be the one of the state.
    other = [{**first, "params": {**first["params"], **changed}}, *steps[1:]]
    with pytest.raises(
        N4MError, match=f"parameter '{next(iter(changed))}' is .* in the state but"
    ):
        RolePipeline.from_states(other, states, class_names=names)


def test_random_frog_with_a_seed_keeps_the_columns_of_release_1_10():
    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    params = {"n_components": 2, "top_k": 5, "seed": 7, "n_iterations": 8, "initial_size": 6}
    fitted = RolePipeline(
        [
            ("selection.random_frog", params),
            ("models.pls.pls_regression", {"n_components": 1}),
        ]
    ).fit(X[:28], y[:28])
    columns = [7, 11, 2, 10, 4]
    # One component of PLS1 on these columns, scaled to unit variance.
    train, new = X[:28][:, columns], X[28:][:, columns]
    scale = train.std(axis=0, ddof=1)
    z, target = (train - train.mean(axis=0)) / scale, y[:28] - y[:28].mean()
    weights = z.T @ target
    weights /= np.linalg.norm(weights)
    scores = z @ weights
    slope = (scores @ target) / (scores @ scores)
    expected = y[:28].mean() + (new - train.mean(axis=0)) / scale @ weights * slope
    np.testing.assert_allclose(np.ravel(fitted.predict(X[28:])), expected, rtol=1e-10)
