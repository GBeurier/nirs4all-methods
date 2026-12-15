# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Ensure raw portable AOM evidence cannot claim mismatched or incomplete coverage."""

from copy import deepcopy

import pytest

from benchmarks.cross_binding.qualify_portable_aom import (
    SCOPES,
    by_scope,
    compare,
    verify_artifact,
)


@pytest.fixture
def output():
    first = {"candidate_id": "identity.ridge.0.125", "loss": 0.1}
    second = {"candidate_id": "identity.pls.1", "loss": 0.2}
    third = {"candidate_id": "detrend.pls.1", "loss": 0.3}
    return {
        "fold_set_fingerprint": "a" * 64,
        "screens": [
            {
                "stage_id": "only",
                "global": [first, second],
                "groups": {"ridge": [first], "pls": [second, third]},
            }
        ],
        "exact_scores": [first, second],
        "winner": first,
        "predictions": [0.25, 0.75],
    }


def test_reports_measured_deltas(output):
    observed = deepcopy(output)
    observed["predictions"][0] += 1e-12
    assert compare(observed, output) == {
        "screen_loss_max_abs": 0,
        "exact_loss_max_abs": 0,
        "heldout_prediction_max_abs": pytest.approx(1e-12),
    }


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row["screens"][0]["groups"]["pls"].reverse(), "Ordered candidate"),
        (lambda row: row["screens"][0]["groups"].pop("pls"), "retained groups"),
        (lambda row: row["exact_scores"].reverse(), "Winner differs"),
        (lambda row: row["exact_scores"][0].update(loss=0.11), "exceeds"),
        (lambda row: row["predictions"].reverse(), "exceeds"),
        (lambda row: row["predictions"].pop(), "prediction shape"),
        (lambda row: row["predictions"].__setitem__(0, float("nan")), "Nonfinite"),
        (lambda row: row.update(fold_set_fingerprint="b" * 64), "fold-set identity"),
    ],
)
def test_refuses_changed_observation(output, mutate, message):
    observed = deepcopy(output)
    mutate(observed)
    with pytest.raises(ValueError, match=message):
        compare(observed, output)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (SCOPES[:-1], "missing"),
        (SCOPES + SCOPES[:1], "duplicate"),
        ((*SCOPES, ("other", (1, 1, "cv"))), "unexpected"),
    ],
)
def test_scope_coverage_is_exact(rows, message):
    with pytest.raises(ValueError, match=message):
        by_scope(rows, lambda row: row, "test route")


def test_runtime_digest_uses_actual_bytes(tmp_path):
    path = tmp_path / "artifact"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Artifact digest differs"):
        verify_artifact(tmp_path, {"path": "artifact", "sha256": "a" * 64})


def test_cpp_receipt_requires_the_request_emitted_by_core(tmp_path):
    from benchmarks.cross_binding.qualify_portable_aom import cpp_cases

    case = tmp_path / "c-cases" / "case-0"
    case.mkdir(parents=True)
    (case / "request.json").write_text('{"bank": []}')
    with pytest.raises(ValueError, match="C\\+\\+ request differs"):
        cpp_cases(tmp_path, [{"request": {"bank": [{"id": "candidate"}]}}])


def test_core_dispatch_preserves_named_recipe_and_data(monkeypatch):
    from benchmarks.cross_binding import core_aom

    public = {"request": {"method_id": "aom_pop.aom_chain_screen_refit"}, "x": [[1.0]]}
    monkeypatch.setattr(core_aom, "lower", lambda payload, environment: '{"bank": []}')
    (host,) = core_aom.host_fixtures([public], {})
    assert host["recipe"] == public["request"]
    assert host["request"] == {"bank": []}
    assert host["x"] == public["x"]


def test_strict_model_preserves_permuted_calibration_ids(monkeypatch):
    from benchmarks.cross_binding import staged_aom_estimator as host

    ids = ["c", "a", "b"]
    request = {"fold_set": {"sample_ids": ["a", "b", "c"]}}
    x, y = [[3], [1], [2]], [30, 10, 20]
    observed = []

    def fit(sample_ids, features, targets, recipe):
        observed.append((sample_ids, features.tolist(), targets.tolist(), recipe))
        return {}, None

    monkeypatch.setattr(host, "fit_campaign", fit)
    model = host.StagedCampaign(
        request, ids, host.raw_f64le_sha256(x), host.raw_f64le_sha256(y)
    )
    model.fit(x, y)
    with pytest.raises(ValueError, match="calibration rows"):
        model.fit(x[::-1], y)
    with pytest.raises(ValueError, match="calibration rows"):
        model.fit(x, y[::-1])
    assert observed == [(ids, x, y, request)]
