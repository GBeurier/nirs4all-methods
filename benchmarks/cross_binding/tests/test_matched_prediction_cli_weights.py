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
