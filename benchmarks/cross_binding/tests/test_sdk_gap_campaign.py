"""Check the SDK matrix gap campaign: planning, filtered views, shard outcomes, resume and staging."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from benchmarks.cross_binding import run_sdk_gap_campaign as campaign

# A stand-in runner. It reads the view's index and seals one comparison per case that names the
# source archive digest, like the owner runners do. The mode comes from the shard's method suffix.
FAKE_RUNNER = """
import hashlib, json, sys
from pathlib import Path
view, result, counter = (Path(value) for value in sys.argv[1:4])
with counter.open("a") as stream:
    stream.write("run\\n")
(index,) = json.loads((view / "index.json").read_text()).items()
method, entry = index
if method.endswith("fails"):
    sys.exit("Traceback: runner exploded")
cases, rows = [], []
for case in entry["cases"]:
    source = hashlib.sha256((view / case["native"]).read_bytes()).hexdigest()
    if method.endswith("refuses"):
        rows.append({"method": method, "case": case["id"], "reason": "owner refusal"})
        continue
    status = "fail" if method.endswith("mismatch") else "pass"
    archive = Path(case["id"]) / "host.n4a"
    (result / method / archive).parent.mkdir(parents=True, exist_ok=True)
    (result / method / archive).write_bytes(b"fixture archive")
    runs = [{"id": "host-blas-on", "mode": "in-n4a", "role": "binding", "archive": str(archive)}]
    cases.append({"id": case["id"] + "-host", "runs": runs, "comparisons": [
        {"left": "host-" + "blas-on", "right_archive_sha256": source, "status": status}]})
(result / method).mkdir(parents=True, exist_ok=True)
(result / method / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": cases}))
(result / "summary.json").write_text(json.dumps({"refusals": rows}))
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_command(args, view, result, shard):
    return ["-c", FAKE_RUNNER, str(view), str(result), str(args.counter)], {}


def fake_family(requires=()):
    return campaign.Family("fake", (("binding", "js_wasm"),), requires, campaign._spectral_python, fake_command,
                           "--spectral-host-replays", "test runner")


def scope(name, archive, host="Python"):
    return {"id": name, "host": host, "primary": {"path": archive, "sha256": None},
            "reference": {"archive": None}, "bindings": {"js_wasm": {"matched_binding_check": None,
                                                                    "primary_sdk_run": None}}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    evidence, methods, matrix_methods = tmp_path / "evidence", {}, {}
    for method in ("preprocessing.ok", "preprocessing.refuses", "preprocessing.fails", "preprocessing.mismatch"):
        cases, scopes, gaps = [], [], []
        for name in ("one", "two"):
            archive = f"{method}/{name}/python-binding.n4a"
            (evidence / method / name).mkdir(parents=True)
            (evidence / archive).write_bytes(f"{method}{name}".encode())
            cases.append({"id": name, "kind": "spectra", "language": "Python", "native": archive})
            row = scope(name, archive)
            row["primary"]["sha256"] = digest(evidence / archive)
            scopes.append(row)
            gaps.append({"kind": "binding", "scope": name, "route": "js_wasm", "status": "missing"})
        (evidence / method / "comparison-index.json").write_text(json.dumps(
            {"method_id": method, "cases": [{"id": name, "runs": []} for name in ("one", "two")]}))
        methods[method] = {"name": method, "scenarios": [{"id": c["id"]} for c in cases], "cases": cases}
        matrix_methods[method] = {"scopes": scopes, "gaps": gaps}
    # Cases the family cannot take: a prediction case and a method without any scope.
    prediction = "models.pred/p/python-dev-release.n4a"
    (evidence / "models.pred" / "p").mkdir(parents=True)
    (evidence / prediction).write_bytes(b"p")
    methods["models.pred"] = {"name": "p", "scenarios": [{"id": "p"}], "cases": [
        {"id": "p", "kind": "prediction", "language": "Python", "native": prediction}]}
    row = scope("p", prediction)
    row["primary"]["sha256"] = digest(evidence / prediction)
    matrix_methods["models.pred"] = {"scopes": [row], "gaps": [
        {"kind": "binding", "scope": "p", "route": "js_wasm", "status": "missing"},
        {"kind": "binding", "scope": "p", "route": "rust_linked", "status": "missing"},
        {"kind": "portable", "scope": None, "route": None, "status": "no qualifying SDK scope"}]}
    index = evidence / "index.json"
    index.write_text(json.dumps(methods))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"schema": campaign.MATRIX_SCHEMA, "release_sha": "abc", "summary": {},
                                  "errors": [], "sdk_index_sha256": digest(index), "methods": matrix_methods}))
    family = fake_family()
    monkeypatch.setattr(campaign, "FAMILIES", {"fake": family})
    monkeypatch.setattr(campaign, "ANSWERS", {route: family for route in family.routes})
    return tmp_path


def cli(world, command, *extra):
    return campaign.main([command, "--matrix", str(world / "matrix.json"), "--evidence", str(world / "evidence"),
                          "--out", str(world / "out"), "--node", sys.executable, *extra])


@pytest.fixture
def counted(monkeypatch, world):
    """Count runner invocations through the stand-in's own side effect."""
    counter = world / "counter"
    original = campaign.parser

    def parser():
        cli = original()
        cli.set_defaults(counter=counter)
        return cli

    monkeypatch.setattr(campaign, "parser", parser)
    return lambda: len(counter.read_text().split()) if counter.exists() else 0


def test_plan_is_deterministic_and_groups_unanswered(world, capsys):
    assert cli(world, "plan") == 0
    first = (world / "out" / "plan.json").read_bytes()
    assert cli(world, "plan") == 0
    assert (world / "out" / "plan.json").read_bytes() == first
    plan = json.loads(first)
    assert len(plan["jobs"]) == 8 and len(plan["shards"]) == 4
    assert {job["id"] for job in plan["jobs"]} >= {"preprocessing.ok/one/binding:js_wasm"}
    reasons = {(g["kind"], g["route"], g["reason"]) for g in plan["unanswered"]}
    assert ("binding", "rust_linked", "no executable runner family measures this route") in reasons
    assert any(reason.endswith("not 'spectra'") for _, _, reason in reasons)
    assert ("portable", "None", "method has no qualifying SDK scope") in reasons
    assert not (world / "out" / "shards").exists()


def test_inputs_are_checked_strictly(world):
    index = world / "evidence" / "index.json"
    index.write_text(index.read_text() + " ")
    with pytest.raises(ValueError, match="not the SDK index"):
        cli(world, "plan")
    index.write_text(index.read_text().rstrip())
    matrix = json.loads((world / "matrix.json").read_text())
    (world / "evidence" / "preprocessing.ok" / "one" / "python-binding.n4a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the matrix digest"):
        cli(world, "plan")
    (world / "matrix.json").write_text(json.dumps({**matrix, "errors": ["broken"]}))
    with pytest.raises(ValueError, match="audit errors"):
        cli(world, "plan")
    (world / "matrix.json").write_text('{"schema": "x", "schema": "y"}')
    with pytest.raises(ValueError, match="duplicate"):
        cli(world, "plan")


def test_output_may_not_overlap_the_input(world):
    with pytest.raises(SystemExit):
        campaign.main(["plan", "--matrix", str(world / "matrix.json"), "--evidence", str(world / "evidence"),
                       "--out", str(world / "evidence" / "out")])


def test_view_holds_only_planned_cases_and_links_originals(world):
    cli(world, "plan")
    plan = json.loads((world / "out" / "plan.json").read_text())
    index = json.loads((world / "evidence" / "index.json").read_text())
    shard = dict(plan["shards"][0], scopes=["one"], cases=["one"])
    view = campaign.make_view(world / "view", world / "evidence", index, shard)
    method = shard["method"]
    assert [row["id"] for row in json.loads((view / "index.json").read_text())[method]["cases"]] == ["one"]
    assert [row["id"] for row in json.loads((view / method / "comparison-index.json").read_text())["cases"]] == ["one"]
    assert not (view / method / "two").exists()
    assert (view / method / "one").resolve() == (world / "evidence" / method / "one").resolve()


def test_run_records_outcomes_and_never_counts_unknown_as_success(world, counted):
    assert cli(world, "run") == 1
    report = json.loads((world / "out" / "report.json").read_text())
    assert report["jobs"] == {"pass": 2, "refused": 2, "unaccounted": 2, "fail": 2, "not_selected": 0}
    statuses = {(group["status"], group["reason"]) for group in report["groups"]}
    assert statuses == {("refused", "owner refusal"), ("unaccounted", "Traceback: runner exploded"),
                        ("fail", "a sealed comparison did not pass")}
    assert all(group["paths"] for group in report["groups"])
    ok = json.loads((world / "out/shards/fake/preprocessing.ok/outcome.json").read_text())
    assert ok["status"] == "done" and all(row["status"] == "pass" for row in ok["jobs"].values())
    assert counted() == 4


def test_resume_keeps_intact_shards_and_redoes_tampered_ones(world, counted):
    cli(world, "run")
    with pytest.raises(FileExistsError):
        cli(world, "run")
    cli(world, "run", "--resume")
    assert counted() == 4
    sealed = world / "out/shards/fake/preprocessing.ok/result/preprocessing.ok/comparison-index.json"
    sealed.write_text(sealed.read_text() + " ")
    cli(world, "run", "--resume")
    assert counted() == 5
    cli(world, "run", "--resume", "--retry-failed")
    assert counted() == 6  # only the shard whose runner failed is redone
    (world / "evidence" / "preprocessing.ok" / "two" / "python-binding.n4a").write_bytes(b"x")
    with pytest.raises(ValueError):
        cli(world, "run", "--resume")


def test_receipt_requires_a_local_archive_and_a_completed_replay(world, counted):
    cli(world, "run")
    root = world / "out"
    plan = json.loads((root / "plan.json").read_text())
    job = next(job for job in plan["jobs"] if job["method"] == "preprocessing.ok")
    result = root / "shards/fake/preprocessing.ok/result"
    assert campaign.classify([job], result, [], "replay failed")[job["id"]]["status"] == "unaccounted"
    output = result / job["method"] / job["scope"] / "host.n4a"
    output.unlink()
    assert campaign.classify([job], result, [], None)[job["id"]]["status"] == "unaccounted"


def test_resume_invalidates_changed_wasm_binary(world, counted):
    methods = world / "index.js"
    methods.write_text("// Methods")
    wasm = world / "n4m.wasm"
    wasm.write_bytes(b"first build")
    args = ("--shard", "fake/preprocessing.ok", "--methods-sdk", str(methods))
    assert cli(world, "run", *args) == 0
    assert cli(world, "run", "--resume", *args) == 0 and counted() == 1
    wasm.write_bytes(b"second build")
    assert cli(world, "run", "--resume", *args) == 0 and counted() == 2


def test_resume_refuses_a_different_matrix(world, counted):
    cli(world, "plan")
    matrix = json.loads((world / "matrix.json").read_text())
    matrix["release_sha"] = "def"
    (world / "matrix.json").write_text(json.dumps(matrix))
    with pytest.raises(ValueError, match="matrix identity"):
        cli(world, "run", "--resume")


def test_unmet_requirements_stay_pending_without_running(world, counted, monkeypatch):
    family = fake_family(requires=("core_sdk",))
    monkeypatch.setattr(campaign, "FAMILIES", {"fake": family})
    monkeypatch.setattr(campaign, "ANSWERS", {route: family for route in family.routes})
    assert cli(world, "run") == 0
    report = json.loads((world / "out" / "report.json").read_text())
    assert report["jobs"]["pending"] == 8 and counted() == 0
    assert report["groups"][0]["reason"] == "--core-sdk not supplied"


@pytest.fixture
def stager(monkeypatch):
    """Intercept the stager command; every other subprocess runs for real."""
    commands, real = [], campaign.subprocess.run

    def run(argv, **kwargs):
        if "benchmarks.cross_binding.stage_spectral_sdk_preview" not in argv:
            return real(argv, **kwargs)
        commands.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "index.json").write_text("{}")
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(campaign.subprocess, "run", run)
    return commands


def test_stage_waits_when_the_preview_copy_does_not_fit(world, counted, stager, monkeypatch):
    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 1})())
    assert cli(world, "stage", "--core-sdk", str(world / "core.js")) == 0
    staged = json.loads((world / "out" / "stage-report.json").read_text())
    assert staged["status"] == "pending" and "bytes needed" in staged["reason"] and not stager


def test_stage_publishes_only_verified_shards_on_a_separate_root(world, counted, stager):
    core = world / "core.js"
    core.write_text("//")
    assert cli(world, "stage", "--core-sdk", str(core)) == 0
    (argv,) = stager
    assert argv.count("--spectral-host-replays") == 1 and "--refresh-hosts" not in argv
    assert "preprocessing.ok" in argv[argv.index("--spectral-host-replays") + 1]
    assert argv[argv.index("--out") + 1] == str(world / "out" / "stage" / "preview")
    staged = json.loads((world / "out" / "stage-report.json").read_text())
    assert staged["status"] == "staged"
    assert {row["shard"] for row in staged["withheld"]} == {
        "fake/preprocessing.fails", "fake/preprocessing.refuses", "fake/preprocessing.mismatch"}
    assert cli(world, "stage", "--resume", "--core-sdk", str(core)) == 0 and len(stager) == 1  # reused
    runs = counted()
    (world / "out/shards/fake/preprocessing.ok/result/summary.json").write_text("{}")
    assert cli(world, "stage", "--resume", "--core-sdk", str(core)) == 0
    assert counted() == runs + 1 and len(stager) == 1  # the experiment is redone and reproduces the staged inputs
    (world / "out/stage/preview/index.json").write_text('{"changed": true}')
    assert cli(world, "stage", "--resume", "--core-sdk", str(core)) == 0 and len(stager) == 2  # stage redone
    with pytest.raises(ValueError, match="overlaps"):
        cli(world, "stage", "--resume", "--core-sdk", str(core), "--stage-root", str(world / "evidence" / "stage"))


REQUIRED_FLAGS = {  # the required options of each runner's own argument parser
    "wasm_transforms": {"--evidence", "--revision", "--core-sdk", "--methods-sdk", "--output"},
    "cpu_transforms": {"--preview", "--build-root", "--core-sdk", "--out", "--revision"},
    "r_predictions": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--native-library", "--core-sdk", "--out"},
    "octave_predictions": {"--preview", "--dag-source", "--dag-adapter-revision", "--octave", "--methods-octave",
                           "--native-library", "--core-sdk", "--out"},
    "r_libraries": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--r-sdk-version", "--native-library",
                    "--core-sdk", "--rscript", "--node", "--method", "--out", "--case"},
    "rust_linked_predictions": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--out",
                                "--revision"},
    "rust_dynamic_predictions": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--out",
                                 "--revision", "--linkage"},
}
MODULES = {"wasm_transforms": "run_archived_wasm_transforms", "cpu_transforms": "replay_transform_builds",
           "r_predictions": "run_r_matched_predictions", "octave_predictions": "run_octave_matched_predictions",
           "r_libraries": "run_r_matched_libraries", "rust_linked_predictions": "rust_pls_qualification.replay_preview",
           "rust_dynamic_predictions": "rust_pls_qualification.replay_preview"}


@pytest.mark.parametrize("name", sorted(REQUIRED_FLAGS))
def test_family_commands_pass_every_required_runner_option(name):
    values = {option: f"/x/{option}" for option in campaign.PATH_OPTIONS}
    args = campaign.parser().parse_args(["plan", "--matrix", "m", "--evidence", "e", "--out", "o"])
    for option in ("r_sdk_revision", "r_sdk_version", "dag_adapter_revision"):
        values[option] = option
    args.__dict__.update(values, revision="abc")
    shard = {"family": name, "method": "m.x", "cases": ["c1", "c2"]}
    argv, environment = campaign.FAMILIES[name].command(args, Path("/v"), Path("/r"), shard)
    assert argv[:2] == ["-m", f"benchmarks.cross_binding.{MODULES[name]}"]
    assert REQUIRED_FLAGS[name] <= set(argv)
    assert ("measure" in argv) == (name == "r_libraries") and argv.count("--method") == 1
    assert ("PYTHONPATH" in environment) == (name == "octave_predictions")
    if name.startswith("rust_"):
        linkage = "dynamic" if name == "rust_dynamic_predictions" else "linked"
        assert argv[argv.index("--linkage") + 1] == linkage
        expected = args.rust_dynamic_executable if linkage == "dynamic" else args.rust_executable
        assert argv[argv.index("--rust-executable") + 1] == expected
