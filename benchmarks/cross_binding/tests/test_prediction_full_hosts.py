"""Check how the full-host prediction driver groups staged scenarios and resumes matched runs."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding import run_prediction_full_hosts as driver

ENTRY = {"inputs": {"y": "required"}, "capabilities": ["predict"]}
BLOCKS = {"inputs": {"y": "required", "blocks": "required"}, "capabilities": ["predict"]}
ROWS = {"inputs": {"y": "required"}, "capabilities": ["predict", "retains_training_rows"]}


def test_group_key_separates_host_inputs():
    plain = driver.group_key("m", {}, ENTRY, 1)
    assert plain == "fit=X,y|unweighted|finite|single-response|state-only"
    assert driver.group_key("m", {}, BLOCKS, 1).startswith("fit=X+y+blocks|")
    assert driver.group_key("m", {"fit_influence": {"kind": "w"}}, ENTRY, 1).split("|")[1] == "weights"
    assert driver.group_key("m", {"na_policy": "keep"}, ENTRY, 1).split("|")[2] == "missing"
    assert driver.group_key("m", {}, ENTRY, 3).split("|")[3] == "multi-response"
    assert driver.group_key("m", {}, ROWS, 1).endswith("|retains-rows")


def test_matched_resumes_only_clean_scenarios(tmp_path, monkeypatch):
    plan = {"scenarios": [
        {"scenario": "ok", "group": "g", "matched_cohort": True, "causes": {}},
        {"scenario": "outside", "group": "g", "matched_cohort": False, "causes": {"matched_cohort": "x"}},
        {"scenario": "other-build", "group": "g", "matched_cohort": True, "causes": {"source_build": "x"}},
    ]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[command.index("--scenario") + 1])
        out = command[command.index("--out") + 1]
        (tmp_path / "out" / "scenarios" / "ok").mkdir(parents=True, exist_ok=True)
        (tmp_path / "out" / "scenarios" / "ok" / "routes.json").write_text("{}")
        assert out.endswith("scenarios/ok")
        return Namespace(returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    args = Namespace(plan=tmp_path / "plan.json", out=tmp_path / "out", preview=tmp_path, core_sdk=tmp_path,
                     methods_sdk=tmp_path, node="node", revision="r" * 40, probe=tmp_path, library=tmp_path,
                     jobs=1, group=None, scenario=None, profile=None)
    assert driver.matched(args) == 0
    assert calls == ["ok"]
    assert driver.matched(args) == 0
    assert calls == ["ok"], "a scenario with routes.json and exit 0 is resumed, not rerun"
    summary = json.loads((tmp_path / "out" / "matched-summary.json").read_text())
    assert summary["selected"] == 1 and summary["resumed"] == 1


def test_extra_profiles_extend_the_matched_table():
    base = driver.scenario_table()
    assert base == driver.PREDICTION_SCENARIOS
    extended = driver.scenario_table(["third-party"])
    assert set(base) < set(extended)
    assert all("third-party" in extended[name].profiles for name in set(extended) - set(base))


def test_replay_cases_get_a_derived_scenario_with_their_own_id():
    base = next(iter(driver.PREDICTION_SCENARIOS.values()))
    replay = f"{base.id}-builds-e1168a37-device-0"
    table = driver.scenario_table(replays=[replay, "unknown-v1-builds-e1168a37-device-0", f"{base.id}-builds-e1168a37"])
    derived = table[replay]
    assert derived.id == replay and derived.profiles == ("cpu-replay",)
    assert derived.method == base.method and derived.seed == base.seed and derived.features == base.features
    assert set(table) == set(driver.PREDICTION_SCENARIOS) | {replay}, "no scenario for an unknown base or a replay without a device"


def test_plan_reads_only_the_named_cases(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({
        "m.a": {"cases": [{"id": "x"}, {"id": "y"}, {"id": "spectra", "kind": "spectra"}]},
        "m.b": {"cases": [{"id": "z", "kind": "prediction"}]},
    }))
    assert [case["id"] for _, case in driver.staged_scenarios(tmp_path)] == ["x", "y", "z"]
    assert [(method, case["id"]) for method, case in driver.staged_scenarios(tmp_path, {"y", "z", "spectra"})] == [
        ("m.a", "y"), ("m.b", "z"),
    ]


def test_matched_replay_rows_run_through_run_one_with_the_replay_flag(tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text(json.dumps({"scenarios": [
        {"scenario": "s-builds-e1168a37-device-0", "group": "g", "matched_cohort": True, "replay": True, "causes": {}},
        {"scenario": "t", "group": "g", "matched_cohort": True, "causes": {}}]}))
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return Namespace(returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    args = Namespace(plan=tmp_path / "plan.json", out=tmp_path / "out", preview=tmp_path, core_sdk=tmp_path,
                     methods_sdk=tmp_path, node="node", revision="r" * 40, probe=tmp_path, library=tmp_path,
                     jobs=1, group=None, scenario=None, profile=None)
    driver.matched(args)
    replay, ordinary = seen
    assert "--replay=s-builds-e1168a37-device-0" in replay
    assert not any(part.startswith("--replay") for part in ordinary)


def test_matched_runs_through_run_one_with_profiles(tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text(json.dumps({"scenarios": [
        {"scenario": "ok", "group": "g", "matched_cohort": True, "causes": {}}]}))
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return Namespace(returncode=1)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    args = Namespace(plan=tmp_path / "plan.json", out=tmp_path / "out", preview=tmp_path, core_sdk=tmp_path,
                     methods_sdk=tmp_path, node="node", revision="r" * 40, probe=tmp_path, library=tmp_path,
                     jobs=1, group=None, scenario=None, profile=["third-party"])
    assert driver.matched(args) == 1
    (command,) = seen
    assert command[3] == "run-one" and "--profile=third-party" in command
    assert command[command.index("--") + 1] == "--preview"


def test_octave_shards_resume_and_retry_a_stalled_worker(tmp_path, monkeypatch):
    index = {"m.a": {"cases": [{"kind": "prediction", "matchedReceipt": "r"}]},
             "m.b": {"cases": [{"kind": "prediction"}]},
             "m.c": {"cases": [{"kind": "prediction", "matchedReceipt": "r"}]}}
    (tmp_path / "index.json").write_text(json.dumps(index))
    runs = []

    def fake_run(command, stdout=None, **kwargs):
        method = command[command.index("--method") + 1]
        out = Path(command[command.index("--out") + 1])
        runs.append(method)
        if method == "m.a" and runs.count("m.a") == 1:
            stdout.write("TimeoutError: Octave frame timed out: ")
            return Namespace(returncode=1)
        out.mkdir(parents=True)
        (out / "summary.json").write_text("{}")
        return Namespace(returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    args = Namespace(preview=tmp_path, out=tmp_path / "shards", retries=1, runner_args=["--", "--octave", "o"])
    assert driver.octave(args) == 0
    assert runs == ["m.a", "m.a", "m.c"], "m.b has no matched case, m.a is retried once"
    assert driver.octave(args) == 0
    assert runs == ["m.a", "m.a", "m.c"], "finished shards are resumed"
