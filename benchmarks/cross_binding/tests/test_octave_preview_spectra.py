"""Check the matrix-free planning, resuming and reporting of the real Octave spectral replays.

The numerical route needs real GNU Octave and is covered by ``test_octave_dag_transform_cohort``; here the
runner is replaced by a small script that writes a runner-shaped summary, so the tests decide only what
this module owns: which preview cases are selected or withheld, the manifests, when a shard is kept or
redone, and the honest aggregation of what was measured, refused, not run or failed.
"""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nirs4all")
pytest.importorskip("dag_ml")

from benchmarks.cross_binding import run_octave_dag_transform_cohort as cohort
from benchmarks.cross_binding import run_octave_preview_spectra as campaign

REVISION = "f9822fe0e4f247488d1344c0e6b1f95662684fef"
PINS = {key: f"{key}-pin" for key in campaign.PIN_KEYS}
ENVIRONMENT = {key: f"/pinned/{key}" for key in campaign.ENVIRONMENT_KEYS}
FAKE_RUNNER = """
import json, os, pathlib, sys
folder, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
result = folder / "result"
result.mkdir()
if mode != "crash":
    counts = {"cases": 3, "measured": 1, "refused_by_octave_controller": 1, "failed": int(mode == "fail"),
              "not_run": 1, "comparisons": {"pass": 1}}
    (result / "summary.json").write_text(json.dumps({
        "counts": counts, "max_abs_error": 0.0, "seal_failure": None, "unexpected_outcomes": [],
        "groups": {"measured": ["m/a"],
                   "refused_by_octave_controller": [{"reason": "error: bad window", "cases": ["m/b"]}],
                   "failed": [{"case": "m/c", "message": "differs"}] if mode == "fail" else [],
                   "not_run": [{"gap": "owner_not_column_aligned", "reason": "not aligned",
                                "cases": [{"case": "m/c"}]}]}}))
(result / "marker.txt").write_text(mode)
(result / "niceness.txt").write_text(str(os.nice(0)))
sys.exit(0 if mode == "ok" else 1)
"""


def write_case(root: Path, method: str, case_id: str, outputs: list[str]) -> tuple[dict, dict]:
    directory = root / method / case_id
    directory.mkdir(parents=True)
    archive = directory / "python-binding.n4a"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("result.json", json.dumps({"outputs": [{"name": name} for name in outputs]}))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (directory / "python-binding.receipt.json").write_text(json.dumps({"container_sha256": digest}))
    indexed = {"id": case_id, "kind": "spectra", "language": "Python", "native": f"{method}/{case_id}/python-binding.n4a"}
    compared = {"id": case_id, "runs": [{"id": "python-binding", "archive": f"{case_id}/python-binding.n4a"}]}
    return indexed, compared


def stage_preview(root: Path, methods: dict[str, dict[str, list[str]]]) -> Path:
    index = {}
    for method, cases in methods.items():
        staged = [write_case(root, method, case_id, outputs) for case_id, outputs in cases.items()]
        index[method] = {"cases": [row for row, _ in staged]}
        (root / method / "comparison-index.json").write_text(
            json.dumps({"method_id": method, "cases": [row for _, row in staged]}))
    (root / "index.json").write_text(json.dumps(index))
    return root.resolve()


def test_selection_groups_cases_by_method_and_names_withheld_outputs(tmp_path):
    preview = stage_preview(tmp_path, {
        "preprocessing.scatter.snv": {"a": ["spectra"], "b": ["spectra"]},
        "preprocessing.wavelets.wavelet": {"c": ["wavelet_coefficients"], "d": ["spectra"]},
        "preprocessing.derivatives.derivate": {"e": ["positional_features"]},
    })
    selected, withheld = campaign.select_cases(preview, REVISION, None)
    assert selected == {"preprocessing.scatter.snv": ["a", "b"], "preprocessing.wavelets.wavelet": ["d"]}
    assert sorted((row["method"], row["case"], tuple(row["outputs"])) for row in withheld) == [
        ("preprocessing.derivatives.derivate", "e", ("positional_features",)),
        ("preprocessing.wavelets.wavelet", "c", ("wavelet_coefficients",))]
    assert campaign.select_cases(preview, REVISION, ["preprocessing.wavelets.wavelet"])[0] == {
        "preprocessing.wavelets.wavelet": ["d"]}


def test_selection_refuses_an_archive_that_differs_from_its_receipt(tmp_path):
    preview = stage_preview(tmp_path, {"preprocessing.scatter.snv": {"a": ["spectra"]}})
    receipt = preview / "preprocessing.scatter.snv" / "a" / "python-binding.receipt.json"
    receipt.write_text(json.dumps({"container_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="archive differs"):
        campaign.select_cases(preview, REVISION, None)
    with pytest.raises(ValueError, match="40-hex"):
        campaign.select_cases(preview, "f9822fe0", None)


def test_manifest_is_a_valid_typed_cohort_that_expects_observed_outcomes(tmp_path):
    manifest = campaign.manifest_of(tmp_path, "i" * 64, REVISION, ENVIRONMENT, PINS, "preprocessing.scatter.snv",
                                    ["a", "b"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    loaded = cohort.load_manifest(path)
    assert [(row["method"], row["case"], row["expect"]) for row in loaded["cases"]] == [
        ("preprocessing.scatter.snv", "a", "observed"), ("preprocessing.scatter.snv", "b", "observed")]
    assert loaded["typed_port"] == {"name": "x_transformed", "representation": "tabular_numeric"}


def plan_of(root: Path, methods=("m",)) -> tuple[dict, dict]:
    shards = [{"id": f"octave_spectra/{method}", "method": method, "cases": ["a", "b", "c"]} for method in methods]
    plan = {"schema": campaign.SCHEMA, "plan_sha256": "plan-1", "revision": REVISION, "preview": {"path": "p"},
            "environment": ENVIRONMENT, "pins": PINS, "withheld": [
                {"method": "m", "case": "w", "outputs": ["component_scores"], "reason": "not spectra"}],
            "shards": shards}
    manifests = {method: campaign.manifest_of(root, "i" * 64, REVISION, ENVIRONMENT, PINS, method, ["a", "b", "c"])
                 for method in methods}
    return plan, manifests


def test_init_root_refuses_another_plan_and_a_manifest_changed_under_an_outcome(tmp_path):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    campaign.init_root(root, plan, manifests)  # idempotent
    with pytest.raises(ValueError, match="another plan"):
        campaign.init_root(root, {**plan, "plan_sha256": "plan-2"}, manifests)
    (root / "shards" / "m" / "outcome.json").write_text("{}")
    changed = {"m": {**manifests["m"], "cases": manifests["m"]["cases"][:1]}}
    with pytest.raises(ValueError, match="manifest changed"):
        campaign.init_root(root, plan, changed)
    with pytest.raises(FileExistsError):
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "stray").write_text("x")
        campaign.init_root(tmp_path / "other", plan, manifests)


@pytest.fixture
def fake_runner(monkeypatch):
    mode = {"value": "ok"}
    monkeypatch.setattr(campaign, "command_of", lambda folder: ["-c", FAKE_RUNNER, str(folder), mode["value"]])
    return mode


def options(**extra):
    return SimpleNamespace(python=sys.executable, timeout=60, nice=0, retry_failed=False, **extra)


def test_shard_is_kept_only_while_everything_it_depends_on_is_intact(tmp_path, fake_runner):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    shard = plan["shards"][0]
    first = campaign.run_shard(plan, shard, root, options())
    assert (first["status"], first["reused"], first["counts"]["measured"]) == ("done", False, 1)
    assert campaign.run_shard(plan, shard, root, options())["reused"] is True
    # A changed result file, plan or pin invalidates it.
    (root / "shards" / "m" / "result" / "marker.txt").write_text("edited")
    assert campaign.run_shard(plan, shard, root, options())["reused"] is False
    assert campaign.run_shard({**plan, "plan_sha256": "plan-2"}, shard, root, options())["reused"] is False
    assert campaign.run_shard({**plan, "plan_sha256": "plan-2", "pins": {**PINS, "dag_wheel_sha256": "x"}},
                              shard, root, options())["reused"] is False


def test_runner_is_started_under_nice_without_a_fork_callback(tmp_path, fake_runner):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    base = os.nice(0)
    args = SimpleNamespace(**{**vars(options()), "nice": 3})
    outcome = campaign.run_shard(plan, plan["shards"][0], root, args)
    assert outcome["command"][:4] == ["nice", "-n", "3", sys.executable]
    assert int((root / "shards" / "m" / "result" / "niceness.txt").read_text()) == min(base + 3, 19)


def test_identity_follows_what_selects_the_result_but_not_how_it_is_scheduled(tmp_path, fake_runner, monkeypatch):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    shard = plan["shards"][0]
    monkeypatch.setenv("N4M_LIB_PATH", "/pinned/libn4m.so")
    first = campaign.run_shard(plan, shard, root, options())
    identity = first["identity"]
    assert identity["python"] == campaign.interpreter(sys.executable)
    assert identity["environment"]["N4M_LIB_PATH"] == "/pinned/libn4m.so"
    scheduling = SimpleNamespace(**{**vars(options()), "nice": 4, "timeout": 5, "jobs": 9})
    assert campaign.run_shard(plan, shard, root, scheduling)["reused"] is True
    monkeypatch.setenv("N4M_LIB_PATH", "/another/libn4m.so")
    assert campaign.run_shard(plan, shard, root, options())["reused"] is False
    assert campaign.run_shard(plan, shard, root, options())["reused"] is True
    monkeypatch.setattr(campaign, "interpreter", lambda python: {"path": "/another/python", "sha256": "0" * 64})
    assert campaign.run_shard(plan, shard, root, options())["reused"] is False


def test_failed_shard_is_kept_unless_retried_and_never_counts_as_done(tmp_path, fake_runner):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    shard = plan["shards"][0]
    fake_runner["value"] = "fail"
    failed = campaign.run_shard(plan, shard, root, options())
    assert (failed["status"], failed["returncode"], failed["counts"]["failed"]) == ("failed", 1, 1)
    assert campaign.run_shard(plan, shard, root, options())["reused"] is True
    fake_runner["value"] = "ok"
    retry = SimpleNamespace(**{**vars(options()), "retry_failed": True})
    retried = campaign.run_shard(plan, shard, root, retry)
    assert (retried["status"], retried["reused"]) == ("done", False)


def test_report_accounts_for_every_case_and_stages_only_verified_shards(tmp_path, fake_runner):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path, ("m", "n", "p"))
    campaign.init_root(root, plan, manifests)
    fake_runner["value"] = "ok"
    campaign.run_shard(plan, plan["shards"][0], root, options())
    fake_runner["value"] = "fail"
    campaign.run_shard(plan, plan["shards"][1], root, options())
    data = campaign.report(plan, root)
    assert data["shards"]["p"] == {"status": "pending", "cases": 3}
    assert data["totals"]["measured"] == 2 and data["totals"]["failed"] == 1 and data["totals"]["pending_cases"] == 3
    assert data["comparisons"] == {"pass": 2} and data["max_abs_error"] == 0.0
    assert data["failed"] == [{"case": "m/c", "message": "differs"}]
    assert data["refused_by_octave_controller"] == [{"reason": "error: bad window", "cases": ["m/b", "m/b"]}]
    assert data["not_run"][0]["gap"] == "owner_not_column_aligned"
    assert data["withheld_not_spectra"] == {"cases": 1, "by_outputs": [{"outputs": ["component_scores"], "cases": 1}]}
    assert data["stage_spectral_host_replays"] == ["--spectral-host-replays", str(root / "shards" / "m" / "result")]


def test_report_names_a_shard_whose_runner_produced_no_summary(tmp_path, fake_runner):
    root = tmp_path / "campaign"
    plan, manifests = plan_of(tmp_path)
    campaign.init_root(root, plan, manifests)
    fake_runner["value"] = "crash"
    campaign.run_shard(plan, plan["shards"][0], root, options())
    data = campaign.report(plan, root)
    assert data["totals"]["unproduced_cases"] == 3 and data["totals"]["measured"] == 0
    assert data["unproduced_shards"][0]["method"] == "m" and data["stage_spectral_host_replays"] == []
