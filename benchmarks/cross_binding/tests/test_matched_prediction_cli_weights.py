"""Check that the weighted direct route replays the SDK refit one worker at a time."""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding import run_matched_prediction_cli as cli


def record(influence):
    return {"recipe": {"fit_influence": influence}, "dataset": {}, "run": {"scenario": "s"}}


def test_a_scenario_without_fit_influence_needs_no_replay():
    assert cli._sample_weight(record(None), record(None)) == (None, {})


def test_different_fit_influence_policies_are_refused():
    with pytest.raises(ValueError, match="different fit-influence"):
        cli._sample_weight(record({"kind": "a"}), record({"kind": "b"}))


def test_concurrent_weight_replays_never_overlap(monkeypatch):
    active, overlaps, weights = 0, [], np.arange(3, dtype="<f8")
    gate = threading.Lock()

    def enter():
        nonlocal active
        with gate:
            active += 1
            overlaps.append(active)
        time.sleep(0.02)
        with gate:
            active -= 1

    def archived(source, data):
        enter()
        return weights.tolist(), {"sample_weight_sha256": "digest"}

    def replay(*args, **kwargs):
        enter()
        return {"effective_refit_sample_weight": weights.tolist(), "effective_input_sha256": "x",
                "outputs": "o"}

    monkeypatch.setattr(cli, "archived_refit_sample_weight", archived)
    monkeypatch.setattr(cli, "sdk_predictions", replay)
    reference = {"recipe": {"fit_influence": {"kind": "w"}}, "dataset": {}, "run": {"scenario": "s", "runtime": {
        "effective_input_sha256": "x"}}, "result": {"outputs": "o"}}
    native = {"recipe": {"fit_influence": {"kind": "w"}}, "dataset": {}}
    monkeypatch.setattr(cli.hashlib, "sha256", lambda data: type("h", (), {"hexdigest": lambda self: "digest"})())
    threads = [threading.Thread(target=lambda: cli._sample_weight(native, reference)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert max(overlaps) == 1, "SDK replays overlapped"


def test_direct_comparisons_require_a_declared_reference_or_control(monkeypatch):
    monkeypatch.setattr(cli, "_ENVIRONMENTS", {})
    monkeypatch.setattr(cli, "version", lambda package: {"numpy": "2.4.6", "scikit-learn": "1.9.1", "diPLSlib": "2.5.0"}[package])
    monkeypatch.setattr(cli, "r_latent_runtime", lambda packages: {"r": "4.3.3", **dict.fromkeys(packages, "9.9")})
    monkeypatch.setattr(cli, "octave_runtime", lambda: "10.3.0")
    base = {"numpy": "2.4.6", "scikit_learn": "1.9.1"}
    assert cli._reference_environment("sklearn_reference.WeightedPLS") == base
    assert cli._reference_environment("r_reference.PLSGLM") == {**base, "r_latent_reference": {"r": "4.3.3", "plsRglm": "9.9"}}
    assert cli._reference_environment("octave_reference.ECR") == {**base, "octave": "10.3.0"}
    assert cli._reference_environment("diplslib.DIPLS") == {**base, "diplslib": "2.5.0"}
    # ROSA's NumPy control supplies the matched C++ operand for the separately verified R stock reference.
    assert cli._reference_environment("numpy_reference.ROSA") == {"numpy": "2.4.6"}
    assert cli._reference_environment("numpy_reference.Undeclared") is None
    assert cli._reference_environment("r_reference.NotARegisteredReference") is None
    # The caller may edit its copy without changing what the next case sees.
    cli._reference_environment("r_reference.PLSGLM")["r_latent_reference"]["r"] = "other"
    assert cli._reference_environment("r_reference.PLSGLM")["r_latent_reference"]["r"] == "4.3.3"
