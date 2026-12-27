"""Check the SDK matrix gap campaign: planning, filtered views, shard outcomes, resume and staging."""

import ast
import dataclasses
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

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


# A stand-in for the matched collector. It reads the cohort root as the collector does (summary.json, the
# method's comparison-index.json and each case's python-binding-dev-release.n4a) and seals one comparison per
# case that names the source archive digest.
FAKE_MATCHED_RUNNER = """
import hashlib, json, sys
from pathlib import Path
view, result, counter = (Path(value) for value in sys.argv[1:4])
with counter.open("a") as stream:
    stream.write("run\\n")
((method, _),) = json.loads((view / "summary.json").read_text())["methods"].items()
root, cases = view / "evidence" / method, []
for case in json.loads((root / "comparison-index.json").read_text())["cases"]:
    source = hashlib.sha256((root / case["id"] / "python-binding-dev-release.n4a").read_bytes()).hexdigest()
    archive = Path(case["id"]) / "rust-core-linked-dev-release.n4a"
    (result / "evidence" / method / archive).parent.mkdir(parents=True, exist_ok=True)
    (result / "evidence" / method / archive).write_bytes(b"fixture archive")
    cases.append({"id": case["id"], "runs": [{"id": "rust-core-linked-dev-release", "mode": "in-n4a",
                                              "role": "binding", "archive": str(archive)}],
                  "comparisons": [{"left": "python-binding-dev-release", "right": "rust-core-linked-dev-release",
                                   "left_archive_sha256": source, "status": "pass"}]})
(result / "evidence" / method / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": cases}))
(result / "summary.json").write_text(json.dumps({"failures": []}))
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_command(args, view, result, shard):
    return ["-c", FAKE_RUNNER, str(view), str(result), str(args.counter)], {}


def fake_matched_command(args, view, result, shard):
    return ["-c", FAKE_MATCHED_RUNNER, str(view), str(result), str(args.counter)], {}


def fake_family(requires=()):
    return campaign.Family("fake", (("binding", "js_wasm"),), requires, campaign._spectral_python, fake_command,
                           "--spectral-host-replays", "test runner")


def install(monkeypatch, *families):
    """Make these families the whole registry, with the route table derived from them."""
    monkeypatch.setattr(campaign, "FAMILIES", {family.name: family for family in families})
    monkeypatch.setattr(campaign, "ANSWERS", {route: tuple(family for family in families if route in family.routes)
                                               for family in families for route in family.routes})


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
    install(monkeypatch, fake_family())
    return tmp_path


def cli(world, command, *extra):
    return campaign.main([command, "--matrix", str(world / "matrix.json"), "--evidence", str(world / "evidence"),
                          "--out", str(world / "out"), "--node", sys.executable, *extra])


@pytest.fixture
def counted(monkeypatch, tmp_path):
    """Count runner invocations through the stand-in's own side effect."""
    counter = tmp_path / "counter"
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


def test_view_holds_only_planned_cases_with_archives_inside_its_root(world):
    cli(world, "plan")
    plan = json.loads((world / "out" / "plan.json").read_text())
    index = json.loads((world / "evidence" / "index.json").read_text())
    shard = dict(plan["shards"][0], scopes=["one"], cases=["one"])
    view = campaign.make_view(world / "view", world / "evidence", index, shard)
    method = shard["method"]
    assert [row["id"] for row in json.loads((view / "index.json").read_text())[method]["cases"]] == ["one"]
    assert [row["id"] for row in json.loads((view / method / "comparison-index.json").read_text())["cases"]] == ["one"]
    assert not (view / method / "two").exists()
    original = world / "evidence" / method / "one"
    placed = view / method / "one"
    assert placed.resolve().is_relative_to(view)
    assert {file.name: file.read_bytes() for file in placed.iterdir()} == {
        file.name: file.read_bytes() for file in original.iterdir()
    }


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
    install(monkeypatch, fake_family(requires=("core_sdk",)))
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


def test_staging_accepts_a_raw_preview_with_the_same_archives(world, counted, stager):
    raw = world / "raw-preview"
    shutil.copytree(world / "evidence", raw)
    index = json.loads((raw / "index.json").read_text())
    index["preprocessing.ok"]["scenarios"][0]["label"] = "Measured scope"
    (raw / "index.json").write_text(json.dumps(index))
    options = ("--core-sdk", str(world / "core.js"), "--stage-preview", str(raw))
    assert cli(world, "stage", *options) == 0
    [argv] = stager
    assert argv[argv.index("--preview") + 1] == str(raw)

    (raw / "preprocessing.ok/one/python-binding.n4a").write_bytes(b"another measurement")
    with pytest.raises(ValueError, match="different native archive"):
        cli(world, "stage", "--resume", *options)


REQUIRED_FLAGS = {  # the required options of each runner's own argument parser
    "wasm_transforms": {"--evidence", "--revision", "--core-sdk", "--methods-sdk", "--output"},
    "cpu_transforms": {"--preview", "--build-root", "--core-sdk", "--out", "--revision"},
    "r_predictions": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--native-library", "--core-sdk", "--out"},
    "r_spectra": {"--preview", "--methods-sdk", "--r-sdk-source", "--r-sdk-revision", "--native-library",
                  "--core-sdk", "--out", "--revision"},
    "octave_predictions": {"--preview", "--dag-source", "--dag-adapter-revision", "--octave", "--methods-octave",
                           "--native-library", "--core-sdk", "--out"},
    "octave_spectra": {"--manifest", "--out"},
    "r_libraries": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--r-sdk-version", "--native-library",
                    "--core-sdk", "--rscript", "--node", "--method", "--out", "--case"},
    "r_mixomics_libraries": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--r-sdk-version", "--native-library",
                             "--core-sdk", "--rscript", "--node", "--method", "--out", "--case", "--library"},
    "r_rosa_library": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--r-sdk-version", "--native-library",
                       "--core-sdk", "--rscript", "--node", "--method", "--out", "--case", "--library"},
    "r_sgpls_library": {"--preview", "--r-sdk-source", "--r-sdk-revision", "--r-sdk-version", "--native-library",
                        "--core-sdk", "--rscript", "--node", "--method", "--out", "--case", "--library"},
    "rust_linked_predictions": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--out",
                                "--revision"},
    "rust_dynamic_predictions": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--out",
                                 "--revision", "--linkage"},
    "rust_linked_spectra": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--output",
                            "--revision", "--node", "--linkage"},
    "rust_dynamic_spectra": {"--preview", "--native-library", "--rust-executable", "--core-sdk", "--output",
                             "--revision", "--node", "--linkage"},
    "rust_linked_matched_spectra": {"--evidence", "--native-library", "--rust-executable", "--core-sdk", "--output",
                                    "--revision", "--node", "--linkage"},
    "rust_dynamic_matched_spectra": {"--evidence", "--native-library", "--rust-executable", "--core-sdk", "--output",
                                     "--revision", "--node", "--linkage"},
}
MODULES = {"wasm_transforms": "run_archived_wasm_transforms", "cpu_transforms": "replay_transform_builds",
           "r_predictions": "run_r_matched_predictions", "r_spectra": "run_archived_r_transforms",
           "octave_predictions": "run_octave_matched_predictions",
           "octave_spectra": "run_octave_dag_transform_cohort",
           "r_libraries": "run_r_matched_libraries", "r_mixomics_libraries": "run_r_matched_libraries",
           "r_rosa_library": "run_r_matched_libraries",
           "r_sgpls_library": "run_r_matched_libraries",
           "rust_linked_predictions": "rust_pls_qualification.replay_preview",
           "rust_dynamic_predictions": "rust_pls_qualification.replay_preview",
           "rust_linked_spectra": "rust_pls_qualification.collect_rust_transforms",
           "rust_dynamic_spectra": "rust_pls_qualification.collect_rust_transforms",
           "rust_linked_matched_spectra": "rust_pls_qualification.collect_rust_transforms",
           "rust_dynamic_matched_spectra": "rust_pls_qualification.collect_rust_transforms"}


def command_args():
    """Parsed options with every runtime option set."""
    values = {option: f"/x/{option}" for option in campaign.PATH_OPTIONS}
    args = campaign.parser().parse_args(["plan", "--matrix", "m", "--evidence", "e", "--out", "o"])
    for option in ("r_sdk_revision", "r_sdk_version", "dag_adapter_revision"):
        values[option] = option
    args.__dict__.update(values, revision="abc")
    return args


@pytest.mark.parametrize("name", sorted(REQUIRED_FLAGS))
def test_family_commands_pass_every_required_runner_option(name):
    args = command_args()
    shard = {"family": name, "method": "m.x", "cases": ["c1", "c2"]}
    argv, environment = campaign.FAMILIES[name].command(args, Path("/v"), Path("/r"), shard)
    assert argv[:2] == ["-m", f"benchmarks.cross_binding.{MODULES[name]}"]
    assert REQUIRED_FLAGS[name] <= set(argv)
    # the typed Octave runner takes its method and cases from the manifest that ``prepare`` writes
    assert ("measure" in argv) == (name in {"r_libraries", "r_mixomics_libraries", "r_rosa_library", "r_sgpls_library"})
    assert argv.count("--method") == int(name != "octave_spectra")
    library = {"r_mixomics_libraries": "mixOmics", "r_rosa_library": "multiblock", "r_sgpls_library": "sgPLS"}.get(name)
    if library:
        assert argv[argv.index("--library") + 1] == library
    else:
        assert "--library" not in argv
    if name == "r_mixomics_libraries":
        assert argv[argv.index("--library") + 1] == "mixOmics"
    assert ("PYTHONPATH" in environment) == (name == "octave_predictions")
    if name.startswith("rust_"):
        linkage = "dynamic" if name.startswith("rust_dynamic_") else "linked"
        assert argv[argv.index("--linkage") + 1] == linkage
        expected = args.rust_dynamic_executable if linkage == "dynamic" else args.rust_executable
        assert argv[argv.index("--rust-executable") + 1] == expected


# --- Rust spectra and prediction families on the same routes -----------------------------------------------

METHOD = "preprocessing.rust"
RUST = ("rust_linked_predictions", "rust_linked_spectra", "rust_linked_matched_spectra",
        "rust_dynamic_predictions", "rust_dynamic_spectra", "rust_dynamic_matched_spectra")
RUST_ROUTES = (("binding", "rust_linked"), ("binding", "rust_dynamic"))
MATCHED = f"{METHOD}/matched-receipt.json"
COHORT = f"{METHOD}/cohort/matched-receipt.json"
HOSTS = [{"label": "other host", "path": f"{METHOD}/augmented/other-host.n4a"}]
# (case id, source archive, index fields, archived output names, family kind that takes it)
RUST_CASES = (
    ("plain", "python-binding", {"kind": "spectra"}, ("spectra",), "spectra"),
    ("augmented", "python-binding", {"kind": "spectra", "variantArchives": HOSTS,
                                     "spectralHostReceipt": f"{METHOD}/augmented/spectral-hosts.json"},
     ("spectra",), "spectra"),
    ("variants", "python-binding", {"kind": "spectra", "variantArchives": HOSTS}, ("spectra",), None),
    ("cohort", "python-binding-dev-release", {"kind": "spectra", "matchedReceipt": COHORT}, ("spectra",),
     "matched_spectra"),
    ("typed", "python-sdk-methods", {"kind": "spectra", "matchedReceipt": MATCHED}, ("spectra",), None),
    ("auxiliary", "python-binding", {"kind": "spectra"}, ("spectra", "scores"), "spectra"),
    ("regression", "python-dev-release", {"kind": "prediction", "matchedReceipt": MATCHED},
     ("prediction",), "predictions"),
    ("classes", "python-dev-release", {"kind": "classification", "matchedReceipt": MATCHED},
     ("labels",), "predictions"),
    ("unmatched", "python-dev-release", {"kind": "prediction"}, ("prediction",), None),
)


def zipped(*outputs, recording=""):
    """A source archive reduced to the member that the plan reads; another recording has other bytes."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as package:
        package.writestr("result.json", json.dumps({"outputs": [{"name": name} for name in outputs]}))
        package.writestr("recording", recording)
    return buffer.getvalue()


def receipt(case_id, folder):
    """A matched receipt as the stager writes it. Its case entry holds the recorded runs and comparators."""
    runs = [{"id": "python-binding-dev-release", "mode": "in-n4a", "role": "binding",
             "archive": f"{folder}/python-binding-dev-release.n4a"},
            {"id": "cpp-dev-release", "mode": "out-n4a", "role": "direct", "outputs": [{"name": "spectra"}]},
            {"id": "python-reference-direct", "mode": "out-n4a", "role": "reference", "outputs": [{"name": "spectra"}]}]
    comparisons = [{"left": "cpp-dev-release", "right": "python-reference-direct",
                    "comparison_kind": "direct_vs_live_reference", "status": "pass"},
                   {"left": "python-binding-dev-release", "right": "cpp-dev-release",
                    "comparison_kind": "sdk_binding_vs_standalone", "status": "pass"}]
    return {"schema": "nirs4all-methods.matched-route-case.v1", "case": {"id": case_id, "runs": runs,
            "comparisons": comparisons}, "hosts": [], "replays": [], "hardware": None}


@pytest.fixture
def rust_world(tmp_path):
    """One method with a case of each profile a Rust family may meet, and a gap on both Rust routes."""
    evidence, cases, scopes, receipts, gaps = tmp_path / "evidence", [], [], [], []
    for name, stem, fields, outputs, _ in RUST_CASES:
        archive = f"{METHOD}/{name}/{stem}.n4a"
        (evidence / METHOD / name).mkdir(parents=True)
        (evidence / archive).write_bytes(zipped(*outputs))
        cases.append({"id": name, "language": "Python", "native": archive, **fields})
        row = scope(name, archive)
        row["primary"]["sha256"], row["bindings"] = digest(evidence / archive), {}
        scopes.append(row)
        receipts.append({"id": name, "runs": [
            {"id": stem, "mode": "in-n4a", "role": "binding", "archive": f"{name}/{stem}.n4a"},
            {"id": "python-reference", "mode": "in-n4a", "role": "reference", "archive": f"{name}/python-reference.n4a"}]})
        gaps += [{"kind": "binding", "scope": name, "route": route, "status": "missing"}
                 for _, route in RUST_ROUTES]
    (evidence / COHORT).write_text(json.dumps(receipt("cohort", "cohort")))
    return write_inputs(tmp_path, cases, scopes, gaps, receipts)


def write_inputs(tmp_path, cases, scopes, gaps, receipts):
    """The method's comparison index, the SDK index and a matrix that audits it."""
    evidence = tmp_path / "evidence"
    (evidence / METHOD / "comparison-index.json").write_text(json.dumps({"method_id": METHOD, "cases": receipts}))
    index = evidence / "index.json"
    index.write_text(json.dumps({METHOD: {"name": METHOD, "scenarios": [{"id": case["id"]} for case in cases],
                                          "cases": cases}}))
    (tmp_path / "matrix.json").write_text(json.dumps({
        "schema": campaign.MATRIX_SCHEMA, "release_sha": "abc", "summary": {}, "errors": [],
        "sdk_index_sha256": digest(index), "methods": {METHOD: {"scopes": scopes, "gaps": gaps}}}))
    return tmp_path


def plan_of(world, *extra):
    assert cli(world, "plan", *extra) == 0
    return json.loads((world / "out" / "plan.json").read_text())


def test_rust_families_take_a_case_by_its_profile(rust_world):
    plan = plan_of(rust_world)
    taken = {}
    for job in plan["jobs"]:
        taken.setdefault(job["family"], []).append(job["scope"])
    spectra, matched, predictions = ["augmented", "plain"], ["cohort"], ["classes", "regression"]
    assert {family: sorted(scopes) for family, scopes in taken.items()} == {
        "rust_linked_spectra": spectra, "rust_dynamic_spectra": spectra,
        "rust_linked_matched_spectra": matched, "rust_dynamic_matched_spectra": matched,
        "rust_linked_predictions": predictions, "rust_dynamic_predictions": predictions}
    assert [shard["id"] for shard in plan["shards"]] == sorted(f"{family}/{METHOD}" for family in RUST)
    assert {name: row["jobs"] for name, row in plan["families"].items() if name in RUST} == {
        **dict.fromkeys(RUST, 2), "rust_linked_matched_spectra": 1, "rust_dynamic_matched_spectra": 1}
    # Each refused case reports the reason of the family of its own profile only.
    expected = {}
    for route in ("rust_linked", "rust_dynamic"):
        expected[route, f"{route}_spectra: case already carries matched or variant host archives"] = ["variants"]
        expected[route, (f"{route}_matched_spectra: source archive is 'python-sdk-methods', "
                         "not 'python-binding-dev-release'")] = ["typed"]
        expected[route, "the Rust spectra runner cannot compare outputs ['spectra', 'scores']"] = ["auxiliary"]
        expected[route, (f"{route}_predictions: the Rust host needs a matched portable prediction "
                         "or classification archive")] = ["unmatched"]
    assert {(group["route"], group["reason"]): group["by_method"][METHOD]
            for group in plan["unanswered"]} == expected


@pytest.mark.parametrize("name,stem,fields,outputs,taker", RUST_CASES)
def test_at_most_one_rust_family_takes_a_case(name, stem, fields, outputs, taker):
    case = {"id": name, "language": "Python", "native": f"{METHOD}/{name}/{stem}.n4a", **fields}
    for _, route in RUST_ROUTES:
        taking = [family.name for family in campaign.ANSWERS[("binding", route)]
                  if family.accepts(METHOD, case, {}) is None]
        assert taking == ([f"{route}_{taker}"] if taker else [])


def test_family_choice_does_not_depend_on_registry_order(rust_world, monkeypatch):
    first = plan_of(rust_world)
    monkeypatch.setattr(campaign, "ANSWERS", {route: families[::-1] for route, families in campaign.ANSWERS.items()})
    again = plan_of(rust_world)  # the campaign root records the first plan's identity
    assert again == first


def test_family_and_shard_options_select_rust_spectra_shards(rust_world):
    plan = plan_of(rust_world)
    shards = [f"{family}/{METHOD}" for family in sorted(RUST)]
    parse = campaign.parser().parse_args
    base = ["plan", "--matrix", "m", "--evidence", "e", "--out", "o"]
    assert [shard["id"] for shard in campaign.selected(plan, parse([*base, "--family", "rust_dynamic_spectra"]))] == [
        "rust_dynamic_spectra/" + METHOD]
    assert [shard["id"] for shard in campaign.selected(plan, parse([*base, "--family", "rust_linked_matched_spectra"]))] == [
        "rust_linked_matched_spectra/" + METHOD]
    assert [shard["id"] for shard in campaign.selected(plan, parse([*base, "--shard", shards[2]]))] == [shards[2]]
    assert len(campaign.selected(plan, parse(base))) == len(RUST)
    with pytest.raises(SystemExit):
        parse([*base, "--family", "rust_spectra"])


def test_rust_spectra_families_wait_for_their_own_executable(rust_world):
    executable = rust_world / "examiner"
    executable.write_bytes(b"linked")
    plan = plan_of(rust_world, "--rust-executable", str(executable))
    pending = {name: row["pending"] for name, row in plan["families"].items() if name.startswith("rust_")}
    assert pending["rust_linked_spectra"] == ["--core-sdk not supplied", "--native-library not supplied"]
    assert pending["rust_dynamic_spectra"] == ["--core-sdk not supplied", "--native-library not supplied",
                                               "--rust-dynamic-executable not supplied"]
    assert pending["rust_linked_matched_spectra"] == pending["rust_linked_spectra"]
    assert pending["rust_dynamic_matched_spectra"] == pending["rust_dynamic_spectra"]
    assert cli(rust_world, "run", "--resume") == 0  # nothing runs without the runtime options
    report = json.loads((rust_world / "out" / "report.json").read_text())
    assert report["jobs"] == {"pending": 10, "not_selected": 0} and not (rust_world / "out" / "shards").exists()


def parser_flags(source):
    """The options that a runner's argument parser declares, and those it requires."""
    declared, required = set(), set()
    for call in ast.walk(ast.parse(source.read_text())):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "add_argument":
            flag = next(item.value for item in call.args if str(item.value).startswith("--"))
            declared.add(flag)
            if any(keyword.arg == "required" and ast.literal_eval(keyword.value) for keyword in call.keywords):
                required.add(flag)
    return declared, required


def test_rust_spectra_commands_use_the_options_of_the_collector_parser():
    declared, required = parser_flags(
        campaign.REPO / "benchmarks/cross_binding/rust_pls_qualification/collect_rust_transforms.py")
    for name in ("rust_linked_spectra", "rust_dynamic_spectra", "rust_linked_matched_spectra",
                 "rust_dynamic_matched_spectra"):
        shard = {"family": name, "method": METHOD, "cases": []}
        argv, _ = campaign.FAMILIES[name].command(command_args(), Path("/v"), Path("/r"), shard)
        flags = {item for item in argv if item.startswith("--")}
        assert flags <= declared and required <= flags
        # a staged preview takes the preview mode; the matched cohort root takes the --evidence mode
        mode, other = ("--evidence", "--preview") if "matched" in name else ("--preview", "--evidence")
        assert mode in flags and other not in flags
        assert argv[argv.index(mode) + 1] == "/v" and argv[argv.index("--output") + 1] == "/r"


def view_sources(view):
    """The archive that each archived-spectra runner opens: the python-binding run of every
    comparison-index case, as ``run_archived_wasm_transforms.source_cases`` reads it."""
    sources = {}
    for receipt in sorted(view.glob("*/comparison-index.json")):
        for case in json.loads(receipt.read_bytes())["cases"]:
            run = next((run for run in case["runs"] if run["id"] == "python-binding"), None)
            if run is not None:
                sources[case["id"]] = receipt.parent / run["archive"]
    return sources


def test_view_gives_the_spectra_runner_the_original_python_binding_cases(rust_world):
    plan = plan_of(rust_world)
    evidence = rust_world / "evidence"
    index = json.loads((evidence / "index.json").read_text())
    original = json.loads((evidence / METHOD / "comparison-index.json").read_text())
    shard = next(shard for shard in plan["shards"] if shard["id"] == f"rust_linked_spectra/{METHOD}")
    assert shard["scopes"] == shard["cases"] == ["augmented", "plain"]
    view = campaign.make_view(rust_world / "view", evidence, index, shard)
    # The rows are the originals, filtered, not rebuilt.
    kept = json.loads((view / "index.json").read_text())[METHOD]
    assert kept["cases"] == [row for row in index[METHOD]["cases"] if row["id"] in shard["scopes"]]
    assert all((view / row["native"]).is_file() for row in kept["cases"])
    assert json.loads((view / METHOD / "comparison-index.json").read_text())["cases"] == [
        row for row in original["cases"] if row["id"] in shard["scopes"]]
    # The runner's python-binding archives are the planned jobs' own archives.
    jobs = {job["scope"]: job for job in plan["jobs"] if job["family"] == shard["family"]}
    opened = view_sources(view)
    assert opened.keys() == jobs.keys()
    for scope_id, path in opened.items():
        assert path.resolve() == (view / jobs[scope_id]["archive"]).resolve()
        assert path.resolve().is_relative_to(view)
        assert campaign.sha256_file(path) == jobs[scope_id]["sources"][0]
    assert sorted(item.name for item in (view / METHOD).iterdir()) == [
        "augmented", "comparison-index.json", "plain"]


@pytest.fixture
def rust_runs(rust_world, counted, monkeypatch):
    """The Rust families with the stand-in runner, so campaigns run without a Rust build."""
    install(monkeypatch, *(dataclasses.replace(
        campaign.FAMILIES[name], requires=(),
        command=fake_matched_command if name in campaign.MATCHED_RUNNERS else fake_command) for name in RUST))
    return rust_world


def test_rust_shards_run_resume_and_stage_with_their_own_flags(rust_runs, counted, stager):
    core, library = rust_runs / "core.js", rust_runs / "libn4m.so"
    core.write_text("//")
    library.write_bytes(b"library")
    options = ("--core-sdk", str(core), "--native-library", str(library))
    assert cli(rust_runs, "stage", *options) == 0
    report = json.loads((rust_runs / "out" / "report.json").read_text())
    assert report["jobs"] == {"pass": 10, "not_selected": 0} and counted() == 6
    (argv,) = stager

    def families(flag):
        return sorted(Path(argv[at + 1]).parts[-3] for at, item in enumerate(argv) if item == flag)

    assert families("--spectral-host-replays") == ["rust_dynamic_spectra", "rust_linked_spectra"]
    assert families("--matched-hosts") == ["rust_dynamic_matched_spectra", "rust_dynamic_predictions",
                                           "rust_linked_matched_spectra", "rust_linked_predictions"]
    assert "--refresh-hosts" in argv
    assert cli(rust_runs, "stage", "--resume", *options) == 0
    assert counted() == 6 and len(stager) == 1  # shards and stage kept


def test_resume_redoes_a_rust_shard_when_its_executable_changes(rust_runs, counted):
    executable = rust_runs / "examiner-dynamic"
    executable.write_bytes(b"first build")
    args = ("--shard", f"rust_dynamic_spectra/{METHOD}", "--rust-dynamic-executable", str(executable))
    assert cli(rust_runs, "run", *args) == 0 and counted() == 1
    assert cli(rust_runs, "run", "--resume", *args) == 0 and counted() == 1
    executable.write_bytes(b"second build")
    assert cli(rust_runs, "run", "--resume", *args) == 0 and counted() == 2


# --- matched spectral cohort on both Rust linkages ---------------------------------------------------------

MATCHED_SOURCE = "python-binding-dev-release"


@pytest.fixture
def cohort_world(tmp_path):
    """An older campaign case named like a matched case, which a renamed matched case reuses, and a matched
    case whose receipt records another recording of its portable archive."""
    evidence, cases, scopes, gaps = tmp_path / "evidence", [], [], []

    def case(folder, stem, recording, recorded_in=None):
        archive = f"{METHOD}/{folder}/{stem}.n4a"
        (evidence / METHOD / folder).mkdir(parents=True)
        (evidence / archive).write_bytes(zipped("spectra", recording=recording))
        fields = {}
        if recorded_in:
            # The receipt keeps the original case ID, as the stager does when it renames a staged case.
            fields["matchedReceipt"] = f"{METHOD}/{folder}/matched-receipt.json"
            (evidence / fields["matchedReceipt"]).write_text(
                json.dumps(receipt(folder.removesuffix("-matched-routes"), recorded_in)))
        cases.append({"id": folder, "kind": "spectra", "language": "Python", "native": archive, **fields})
        row = scope(folder, archive)
        row["primary"]["sha256"], row["bindings"] = digest(evidence / archive), {}
        scopes.append(row)
        gaps.extend({"kind": "binding", "scope": folder, "route": route, "status": "missing"} for _, route in RUST_ROUTES)

    case("X", "python-binding", "older campaign")
    case("X-matched-routes", MATCHED_SOURCE, "matched cohort", "X-matched-routes")
    case("Z-matched-routes", MATCHED_SOURCE, "this recording", "Z-elsewhere")
    (evidence / METHOD / "Z-elsewhere").mkdir()
    (evidence / METHOD / "Z-elsewhere" / f"{MATCHED_SOURCE}.n4a").write_bytes(zipped("spectra", recording="another"))
    older = {"id": "X", "runs": [{"id": "python-binding", "mode": "in-n4a", "role": "binding",
                                  "archive": "X/python-binding.n4a"}], "comparisons": []}
    return write_inputs(tmp_path, cases, scopes, gaps, [older])


def test_matched_cases_are_planned_only_for_their_own_recording(cohort_world):
    plan = plan_of(cohort_world)
    evidence = cohort_world / "evidence" / METHOD
    jobs = {(job["family"], job["scope"]): job for job in plan["jobs"]}
    assert set(jobs) == {("rust_linked_spectra", "X"), ("rust_dynamic_spectra", "X"),
                         ("rust_linked_matched_spectra", "X-matched-routes"),
                         ("rust_dynamic_matched_spectra", "X-matched-routes")}
    # The matched job is bound to the matched archive, not to the older campaign case with the same name.
    for family in ("rust_linked_matched_spectra", "rust_dynamic_matched_spectra"):
        assert jobs[family, "X-matched-routes"]["sources"] == [
            campaign.sha256_file(evidence / "X-matched-routes" / f"{MATCHED_SOURCE}.n4a")]
    assert jobs["rust_linked_spectra", "X"]["sources"] == [campaign.sha256_file(evidence / "X" / "python-binding.n4a")]
    refusal = f"the matched receipt records another {MATCHED_SOURCE} archive than the planned one"
    assert {(group["route"], group["reason"]): group["by_method"][METHOD] for group in plan["unanswered"]} == {
        ("rust_linked", refusal): ["Z-matched-routes"], ("rust_dynamic", refusal): ["Z-matched-routes"]}


def test_matched_view_is_the_cohort_input_of_the_collector(cohort_world):
    plan = plan_of(cohort_world)
    evidence = cohort_world / "evidence"
    index = json.loads((evidence / "index.json").read_text())
    shard = next(shard for shard in plan["shards"] if shard["id"] == f"rust_linked_matched_spectra/{METHOD}")
    assert shard["scopes"] == ["X-matched-routes"]
    view = campaign.make_matched_view(cohort_world / "view", evidence, index, shard, "release", "library")
    root = view / "evidence" / METHOD
    stored = json.loads((evidence / METHOD / "X-matched-routes" / "matched-receipt.json").read_text())["case"]
    older = json.loads((evidence / METHOD / "comparison-index.json").read_text())["cases"][0]
    assert older["id"] == stored["id"] == "X" and older != stored
    # The receipt's own case entry keeps every run and comparator; the older campaign's case is not used.
    assert json.loads((root / "comparison-index.json").read_text()) == {"method_id": METHOD, "cases": [stored]}
    assert len(stored["runs"]) == 3 and len(stored["comparisons"]) == 2
    # The case ID names the folder that holds the planned archive, not the older campaign's folder of that name.
    source = root / "X" / f"{MATCHED_SOURCE}.n4a"
    assert source.resolve() == (evidence / METHOD / "X-matched-routes" / source.name).resolve()
    (job,) = (job for job in plan["jobs"] if job["family"] == shard["family"])
    assert campaign.sha256_file(source) == job["sources"][0]
    assert sorted(item.name for item in root.iterdir()) == ["X", "comparison-index.json"]
    assert json.loads((view / "summary.json").read_text()) == {
        "revision": "release", "environment": {"builds": {"dev-release": {"library_sha256": "library"}}},
        "methods": {METHOD: {"cases": ["X"]}}}


def test_a_result_that_names_another_recording_does_not_pass(cohort_world):
    plan = plan_of(cohort_world)
    evidence = cohort_world / "evidence" / METHOD
    (job,) = (job for job in plan["jobs"] if job["family"] == "rust_linked_matched_spectra")
    result = cohort_world / "result"

    def seal(source):
        """The collector's result for case X, with a comparison that names this source archive."""
        directory = result / "evidence" / METHOD
        (directory / "X").mkdir(parents=True, exist_ok=True)
        (directory / "X" / "rust-core-linked-dev-release.n4a").write_bytes(b"sealed")
        run = {"id": "rust-core-linked-dev-release", "mode": "in-n4a", "role": "binding",
               "archive": "X/rust-core-linked-dev-release.n4a"}
        comparison = {"left": MATCHED_SOURCE, "right": run["id"], "left_archive_sha256": source, "status": "pass"}
        (directory / "comparison-index.json").write_text(json.dumps(
            {"method_id": METHOD, "cases": [{"id": "X", "runs": [run], "comparisons": [comparison]}]}))
        return campaign.classify([job], result, [], None)[job["id"]]["status"]

    assert seal(campaign.sha256_file(evidence / "X" / "python-binding.n4a")) == "unaccounted"  # the older campaign
    assert seal(campaign.sha256_file(evidence / "X-matched-routes" / f"{MATCHED_SOURCE}.n4a")) == "pass"


def test_matched_constants_are_those_of_their_producers():
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager
    from benchmarks.cross_binding.rust_pls_qualification import (
        collect_rust_transforms as collector,
    )

    assert (campaign.MATCHED_SOURCE, campaign.PORTABLE) == (collector.SOURCE, collector.PORTABLE)
    assert campaign.MATCHED_SCHEMA == stager.MATCHED_SCHEMA


# --- typed Octave spectra family ---------------------------------------------------------------------------

EXAMPLE_PROFILE = campaign.REPO / "benchmarks/cross_binding/octave_dag_transform_cohort.example.json"
OCTAVE_DIRECTORIES = {"octave_home", "methods_octave", "dag_python", "dag_source"}
# (case id, source archive, index fields, archived output names, family that takes it)
OCTAVE_CASES = (
    ("plain", "python-binding", {"kind": "spectra"}, ("spectra",), "octave_spectra"),
    ("augmented", "python-binding", {"kind": "spectra", "variantArchives": HOSTS,
                                     "spectralHostReceipt": f"{METHOD}/augmented/spectral-hosts.json"},
     ("spectra",), "octave_spectra"),
    ("variants", "python-binding", {"kind": "spectra", "variantArchives": HOSTS}, ("spectra",), None),
    ("cohort", "python-binding-dev-release", {"kind": "spectra", "matchedReceipt": COHORT}, ("spectra",), None),
    ("auxiliary", "python-binding", {"kind": "spectra"}, ("spectra", "scores"), "octave_spectra"),
    ("regression", "python-dev-release", {"kind": "prediction", "matchedReceipt": MATCHED},
     ("prediction",), "octave_predictions"),
)


def write_profile(root, revision="abc"):
    """The public example profile, with an environment of files that exist and the revision of the matrix."""
    profile = json.loads(EXAMPLE_PROFILE.read_bytes())
    for key in profile["environment"]:
        path = root / "runtime" / key
        if key in OCTAVE_DIRECTORIES:
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.encode())
        profile["environment"][key] = str(path)
    profile["source"]["methods_revision"] = revision
    (root / "profile.json").write_text(json.dumps(profile))
    return root / "profile.json"


def octave_options(root):
    return ("--octave-spectral-manifest", str(root / "profile.json"))


@pytest.fixture
def octave_world(tmp_path):
    """One method with a case of each profile that an Octave family may meet, and a gap on the Octave route."""
    evidence, cases, scopes, receipts, gaps = tmp_path / "evidence", [], [], [], []
    for name, stem, fields, outputs, _ in OCTAVE_CASES:
        archive = f"{METHOD}/{name}/{stem}.n4a"
        (evidence / METHOD / name).mkdir(parents=True)
        (evidence / archive).write_bytes(zipped(*outputs))
        cases.append({"id": name, "language": "Python", "native": archive, **fields})
        row = scope(name, archive)
        row["primary"]["sha256"], row["bindings"] = digest(evidence / archive), {}
        scopes.append(row)
        receipts.append({"id": name, "runs": [
            {"id": stem, "mode": "in-n4a", "role": "binding", "archive": f"{name}/{stem}.n4a"}]})
        gaps.append({"kind": "binding", "scope": name, "route": "octave", "status": "missing"})
    write_profile(tmp_path)
    return write_inputs(tmp_path, cases, scopes, gaps, receipts)


def test_octave_spectra_family_takes_archived_python_spectra_by_profile(octave_world):
    plan = plan_of(octave_world, *octave_options(octave_world))
    taken = {}
    for job in plan["jobs"]:
        taken.setdefault(job["family"], []).append(job["scope"])
    assert {family: sorted(scopes) for family, scopes in taken.items()} == {
        "octave_spectra": ["augmented", "plain"], "octave_predictions": ["regression"]}
    assert [shard["id"] for shard in plan["shards"]] == [f"octave_predictions/{METHOD}", f"octave_spectra/{METHOD}"]
    assert plan["families"]["octave_spectra"]["pending"] == []
    # Each refusal names its own family; a matched cohort case, which the collector cannot find, names both.
    assert {group["reason"]: group["by_method"][METHOD] for group in plan["unanswered"]} == {
        "octave_spectra: case already carries matched or variant host archives": ["variants"],
        "the Octave spectra runner cannot compare outputs ['spectra', 'scores']": ["auxiliary"],
        "octave_predictions: case kind is 'spectra', not 'prediction'; octave_spectra: the typed Octave "
        "collector reads archived python-binding spectra, not matched cohort receipts": ["cohort"]}


@pytest.mark.parametrize("name,stem,fields,outputs,taker", OCTAVE_CASES)
def test_at_most_one_octave_family_takes_a_case(name, stem, fields, outputs, taker):
    case = {"id": name, "language": "Python", "native": f"{METHOD}/{name}/{stem}.n4a", **fields}
    taking = [family.name for family in campaign.ANSWERS[("binding", "octave")]
              if family.accepts(METHOD, case, {}) is None]
    assert taking == ([taker] if taker else [])


def test_octave_spectra_family_waits_for_a_profile_that_serves_the_campaign(octave_world):
    def pending(*extra):
        return plan_of(octave_world, *extra)["families"]["octave_spectra"]["pending"]

    assert pending() == ["--octave-spectral-manifest not supplied"]
    profile = json.loads((octave_world / "profile.json").read_text())
    other = octave_world / "other-profile.json"
    other.write_text(json.dumps({**profile, "source": {**profile["source"], "methods_revision": "def"}}))
    assert pending("--octave-spectral-manifest", str(other)) == [
        "the profile pins Methods revision def, not the campaign revision abc"]
    other.write_text("{}")
    assert pending("--octave-spectral-manifest", str(other)) == [
        "--octave-spectral-manifest is not a typed Octave profile (KeyError: 'environment')"]
    environment = {key: value for key, value in profile["environment"].items() if key != "dag_python"}
    other.write_text(json.dumps({**profile, "environment": environment}))
    assert pending("--octave-spectral-manifest", str(other)) == [
        "--octave-spectral-manifest is not a typed Octave profile (environment lacks ['dag_python'])"]
    Path(profile["environment"]["octave"]).unlink()
    (reason,) = pending(*octave_options(octave_world))
    assert reason.startswith("profile environment octave ") and reason.endswith(" does not exist")


def octave_manifest(world):
    """Prepare the first Octave shard of the world as ``run`` does: its view, its manifest and its environment."""
    plan = plan_of(world, *octave_options(world))
    shard = next(shard for shard in plan["shards"] if shard["family"] == campaign.OCTAVE_SPECTRA)
    evidence = world / "evidence"
    view = campaign.make_view(world / "shard" / "view", evidence, json.loads((evidence / "index.json").read_text()), shard)
    args = campaign.parser().parse_args(["run", "--matrix", "m", "--evidence", "e", "--out", "o", *octave_options(world)])
    environment = campaign.FAMILIES[campaign.OCTAVE_SPECTRA].prepare(args, view, shard)
    return view, view.parent / "manifest.json", environment


def test_octave_runtime_uses_the_profile_when_core_is_supplied_for_staging(octave_world):
    parser = campaign.parser()
    options = ["--matrix", "m", "--evidence", "e", "--out", "o", *octave_options(octave_world)]
    run = parser.parse_args(["run", *options])
    staging_core = octave_world / "staging-core.js"
    staging_core.write_text("export {};\n")
    stage = parser.parse_args(["stage", *options, "--core-sdk", str(staging_core)])
    replay_digests = campaign.runtime_digests(run, campaign.OCTAVE_SPECTRA)
    assert campaign.runtime_digests(stage, campaign.OCTAVE_SPECTRA) == replay_digests
    assert replay_digests["profile_core_sdk"] != campaign.runtime_digests(stage, "stage")["core_sdk"]


def test_octave_manifest_is_the_profile_over_the_view_of_its_shard(octave_world):
    view, path, environment = octave_manifest(octave_world)
    manifest, profile = (json.loads(item.read_text()) for item in (path, octave_world / "profile.json"))
    # Environment, pins and typed port are the profile's own; the source and the cases are the shard's.
    assert {key: manifest[key] for key in profile if key not in {"source", "cases"}} == {
        key: profile[key] for key in profile if key not in {"source", "cases"}}
    assert manifest["source"] == {"preview": str(view), "index_sha256": campaign.sha256_file(view / "index.json"),
                                  "methods_revision": "abc"}
    assert manifest["cases"] == [{"method": METHOD, "case": name, "expect": "observed"}
                                 for name in ("augmented", "plain")]
    assert sorted(view_sources(view)) == ["augmented", "plain"]  # the runner's reader finds exactly these cases
    assert environment == {
        "PYTHONPATH": os.pathsep.join((profile["environment"]["dag_python"],
                                       str(campaign.REPO / "bindings/python/src"))),
        "N4M_LIB_PATH": profile["environment"]["native_library"]}


def test_octave_manifest_is_valid_for_the_runner_and_names_its_constants(octave_world):
    pytest.importorskip("nirs4all")
    pytest.importorskip("dag_ml")
    from benchmarks.cross_binding import run_octave_dag_transform_cohort as runner

    _, path, _ = octave_manifest(octave_world)
    manifest = runner.load_manifest(path)  # strict keys, no duplicate cases, known expectations
    assert {case["expect"] for case in manifest["cases"]} == {runner.OBSERVED} == {campaign.OBSERVED}


def test_octave_command_uses_the_options_of_the_runner_parser():
    declared, required = parser_flags(campaign.REPO / "benchmarks/cross_binding/run_octave_dag_transform_cohort.py")
    shard = {"family": campaign.OCTAVE_SPECTRA, "method": METHOD, "cases": []}
    argv, _ = campaign.FAMILIES[campaign.OCTAVE_SPECTRA].command(command_args(), Path("/s/view"), Path("/s/result"), shard)
    flags = {item for item in argv if item.startswith("--")}
    assert flags <= declared and required <= flags
    assert argv[argv.index("--manifest") + 1] == "/s/manifest.json" and argv[argv.index("--out") + 1] == "/s/result"


# A stand-in for the typed Octave runner. It reads the shard's manifest as the runner does, answers each case by the
# prefix of its name and writes the runner's own layout: summary outcomes, and sealed archives that name the source.
FAKE_OCTAVE_RUNNER = """
import hashlib, json, sys
from pathlib import Path
manifest, result, counter = (Path(value) for value in sys.argv[1:4])
with counter.open("a") as stream:
    stream.write("run\\n")
manifest = json.loads(manifest.read_text())
view = Path(manifest["source"]["preview"])
assert hashlib.sha256((view / "index.json").read_bytes()).hexdigest() == manifest["source"]["index_sha256"]
assert {case["expect"] for case in manifest["cases"]} == {"observed"}
outcomes, sealed = [], {}
for entry in manifest["cases"]:
    method, name = entry["method"], entry["case"]
    status = name.split("-")[0]
    source = hashlib.sha256((view / method / name / "python-binding.n4a").read_bytes()).hexdigest()
    row = {"method": method, "case": name, "source_archive_sha256": source,
           "status": "measured" if status in {"foreign", "silent"} else status}
    if status == "refused":
        row["message"] = "RuntimeError: error: owner refusal"
    elif status == "owner_not_column_aligned":
        row["message"] = "owner_not_column_aligned: the manifest does not declare column_aligned"
    elif status == "failed":
        row["message"] = "held-out spectra differ from the archive by 0.5"
    if status in {"measured", "foreign"}:  # a foreign case seals a comparison that names another recording
        sealed[name] = source if status == "measured" else "0" * 64
    outcomes.append(row)
cases = []
for name, left in sealed.items():
    archive = Path(name) / "octave-dag-typed-transform-dev-release.n4a"
    (result / "evidence" / method / archive).parent.mkdir(parents=True, exist_ok=True)
    (result / "evidence" / method / archive).write_bytes(b"sealed")
    cases.append({"id": name, "runs": [{"id": "octave-dag-typed-transform-dev-release", "mode": "in-n4a",
                                        "role": "binding", "archive": str(archive)}],
                  "comparisons": [{"left": "python-binding", "right": "octave-dag-typed-transform-dev-release",
                                   "left_archive_sha256": left, "status": "pass"}]})
result.mkdir(parents=True, exist_ok=True)
if cases:
    (result / "evidence" / method / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": cases}))
(result / "summary.json").write_text(json.dumps({"outcomes": outcomes}))
sys.exit(1 if any(row["status"] == "failed" for row in outcomes) else 0)
"""
OCTAVE_LAYOUT = {  # method -> its cases; the prefix of a case name is what the stand-in runner does with it
    "preprocessing.mixed": ("measured-1", "refused-1", "owner_not_column_aligned-1"),
    "preprocessing.failing": ("measured-1", "failed-1"),
    "preprocessing.unaccounted": ("foreign-1", "silent-1"),
    "preprocessing.clean": ("measured-1", "measured-2"),
}


def fake_octave_command(args, view, result, shard):
    return ["-c", FAKE_OCTAVE_RUNNER, str(view.parent / "manifest.json"), str(result), str(args.counter)], {}


@pytest.fixture
def octave_runs(tmp_path, monkeypatch):
    """The typed Octave family, with the stand-in runner, over methods that each end differently."""
    evidence, index, methods = tmp_path / "evidence", {}, {}
    for method, names in OCTAVE_LAYOUT.items():
        cases, scopes = [], []
        for name in names:
            archive = f"{method}/{name}/python-binding.n4a"
            (evidence / method / name).mkdir(parents=True)
            (evidence / archive).write_bytes(zipped("spectra", recording=archive))
            cases.append({"id": name, "kind": "spectra", "language": "Python", "native": archive})
            row = scope(name, archive)
            row["primary"]["sha256"], row["bindings"] = digest(evidence / archive), {}
            scopes.append(row)
        index[method] = {"name": method, "scenarios": [{"id": name} for name in names], "cases": cases}
        methods[method] = {"scopes": scopes, "gaps": [{"kind": "binding", "scope": name, "route": "octave",
                                                       "status": "missing"} for name in names]}
    (evidence / "index.json").write_text(json.dumps(index))
    (tmp_path / "matrix.json").write_text(json.dumps({
        "schema": campaign.MATRIX_SCHEMA, "release_sha": "abc", "summary": {}, "errors": [],
        "sdk_index_sha256": digest(evidence / "index.json"), "methods": methods}))
    write_profile(tmp_path)
    install(monkeypatch, dataclasses.replace(campaign.FAMILIES[campaign.OCTAVE_SPECTRA], command=fake_octave_command))
    return tmp_path


def test_octave_shards_report_every_outcome_and_count_only_sealed_measurements(octave_runs, counted):
    assert cli(octave_runs, "run", *octave_options(octave_runs)) == 1
    assert counted() == 4
    report = json.loads((octave_runs / "out" / "report.json").read_text())
    assert report["jobs"] == {"pass": 3, "refused": 2, "fail": 1, "unaccounted": 3, "not_selected": 0}
    reasons = {(group["status"], group["reason"]) for group in report["groups"]}
    assert reasons == {
        ("refused", "RuntimeError: error: owner refusal"),
        ("refused", "owner_not_column_aligned: the manifest does not declare column_aligned"),
        ("fail", "held-out spectra differ from the archive by 0.5"),
        ("unaccounted", "the runner produced and reported nothing for this job"),  # another recording, no seal
        ("unaccounted", "runner exited with status 1")}  # the measured case of a shard whose runner failed
    outcome = json.loads((octave_runs / "out/shards/octave_spectra/preprocessing.mixed/outcome.json").read_text())
    assert outcome["status"] == "done"
    assert {job.split("/")[1]: row["status"] for job, row in outcome["jobs"].items()} == {
        "measured-1": "pass", "refused-1": "refused", "owner_not_column_aligned-1": "refused"}


def test_octave_stage_passes_completed_scopes_to_the_spectral_host_replays(octave_runs, counted, stager):
    core = octave_runs / "core.js"
    core.write_text("//")
    assert cli(octave_runs, "stage", "--core-sdk", str(core), *octave_options(octave_runs)) == 0
    (argv,) = stager
    roots = [Path(argv[at + 1]) for at, item in enumerate(argv) if item == "--spectral-host-replays"]
    assert sorted(root.parts[-2] for root in roots) == ["preprocessing.clean", "preprocessing.mixed"]
    assert "--matched-hosts" not in argv
    staged = json.loads((octave_runs / "out" / "stage-report.json").read_text())
    assert {row["shard"] for row in staged["withheld"]} == {
        "octave_spectra/preprocessing.failing", "octave_spectra/preprocessing.unaccounted"}


def test_resume_redoes_octave_shards_when_the_profile_changes(octave_runs, counted):
    cli(octave_runs, "run", *octave_options(octave_runs))
    cli(octave_runs, "run", "--resume", *octave_options(octave_runs))
    assert counted() == 4  # every shard is intact
    profile = json.loads((octave_runs / "profile.json").read_text())
    profile["pins"]["dag_wheel_sha256"] = "another wheel"
    (octave_runs / "profile.json").write_text(json.dumps(profile))
    cli(octave_runs, "run", "--resume", *octave_options(octave_runs))
    assert counted() == 8


def test_octave_shards_stay_pending_without_a_profile(octave_runs, counted):
    assert cli(octave_runs, "run") == 0
    report = json.loads((octave_runs / "out" / "report.json").read_text())
    assert report["jobs"] == {"pending": 9, "not_selected": 0} and counted() == 0
    assert report["groups"][0]["reason"] == "--octave-spectral-manifest not supplied"


# --- positional outputs of the Python SDK: planned on every spectra host, never by output name alone ---------------

POSITIONAL_ROUTES = ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
POSITIONAL_FAMILIES = ("wasm_transforms", "r_spectra", campaign.OCTAVE_SPECTRA, "rust_linked_spectra",
                       "rust_dynamic_spectra")


def positional_output(name="component_scores", width=3, **changes):
    """An archived output as the Python SDK records a positional output: its unit, provenance and axis 1..width."""
    from benchmarks.cross_binding.spectral_replay_evidence import (
        POSITIONAL_OUTPUT_UNITS,
        POSITIONAL_PROVENANCE,
    )

    return {"name": name, "axis": list(range(1, width + 1)), "shape": [4, width],
            "axis_unit": POSITIONAL_OUTPUT_UNITS.get(name, "feature index"),
            "axis_provenance": POSITIONAL_PROVENANCE, **changes}


def zipped_outputs(*outputs):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as package:
        package.writestr("result.json", json.dumps({"outputs": list(outputs)}))
    return buffer.getvalue()


STAGED_HOSTS = {"kind": "spectra", "variantArchives": HOSTS, "spectralHostReceipt": f"{METHOD}/staged/spectral-hosts.json"}
POSITIONAL_CASES = (  # case id, index fields, archived outputs
    ("scores", {"kind": "spectra"}, [positional_output()]),
    ("coefficients", {"kind": "spectra"}, [positional_output("wavelet_coefficients", 8)]),
    ("staged_scores", STAGED_HOSTS, [positional_output("wavelet_features", 5)]),
    ("staged_spectra", STAGED_HOSTS, [{"name": "spectra"}]),
    ("shifted_axis", {"kind": "spectra"}, [positional_output(axis=[0, 1, 2])]),
    ("other_unit", {"kind": "spectra"}, [positional_output(axis_unit="nm")]),
    ("unknown_kind", {"kind": "spectra"}, [positional_output("scores")]),
    ("with_spectra", {"kind": "spectra"}, [{"name": "spectra"}, positional_output()]),
)


@pytest.fixture
def positional_world(tmp_path):
    """One method whose archived outputs are positional, staged, malformed or mixed, with a gap on each binding route."""
    evidence, cases, scopes, receipts, gaps = tmp_path / "evidence", [], [], [], []
    for name, fields, outputs in POSITIONAL_CASES:
        archive = f"{METHOD}/{name}/python-binding.n4a"
        (evidence / METHOD / name).mkdir(parents=True)
        (evidence / archive).write_bytes(zipped_outputs(*outputs))
        cases.append({"id": name, "language": "Python", "native": archive, **fields})
        row = scope(name, archive)
        row["primary"]["sha256"], row["bindings"] = digest(evidence / archive), {}
        scopes.append(row)
        receipts.append({"id": name, "runs": [
            {"id": "python-binding", "mode": "in-n4a", "role": "binding", "archive": f"{name}/python-binding.n4a"}]})
        gaps += [{"kind": "binding", "scope": name, "route": route, "status": "missing"} for route in POSITIONAL_ROUTES]
    write_profile(tmp_path)
    return write_inputs(tmp_path, cases, scopes, gaps, receipts)


def planned(plan):
    taken = {}
    for job in plan["jobs"]:
        taken.setdefault(job["family"], set()).add(job["scope"])
    return taken


def refused(plan):
    scopes = {}
    for group in plan["unanswered"]:
        scopes.setdefault(group["route"], set()).update(group["by_method"][METHOD])
    return scopes


def test_positional_outputs_are_planned_only_when_asked_on_every_spectra_host(positional_world):
    extra = octave_options(positional_world)
    plan = plan_of(positional_world, *extra)
    # Cases that already carry other hosts' receipts are enumerated, and so are the same-axis spectra.
    assert planned(plan) == {family: {"staged_spectra"} for family in POSITIONAL_FAMILIES}
    assert all(refused(plan)[route] == {name for name, *_ in POSITIONAL_CASES} - {"staged_spectra"}
               for route in POSITIONAL_ROUTES)
    shutil.rmtree(positional_world / "out")  # the campaign root records the identity of its plan
    again = plan_of(positional_world, *extra, "--positional-outputs")
    assert planned(again) == {family: {"scores", "coefficients", "staged_scores", "staged_spectra"}
                              for family in POSITIONAL_FAMILIES}
    # An output that does not state the SDK's own kind, unit, provenance and axis 1..width is never taken.
    assert all(refused(again)[route] == {"shifted_axis", "other_unit", "unknown_kind", "with_spectra"}
               for route in POSITIONAL_ROUTES)
    assert {job["route"] for job in again["jobs"]} == set(POSITIONAL_ROUTES)


def test_archived_spectra_runners_enable_named_axes_and_explicit_positional_outputs():
    args = command_args()
    shard = {"family": "x", "method": METHOD, "cases": ["c1"]}
    for positional in (False, True):
        args.positional_outputs = positional
        for name in ("wasm_transforms", "r_spectra", "rust_linked_spectra", "rust_dynamic_spectra"):
            argv, _ = campaign.FAMILIES[name].command(args, Path("/v"), Path("/r"), shard)
            assert ("--named-axis" in argv) is (name != "r_spectra"), name
            assert ("--positional-outputs" in argv) is positional, name
        # The matched cohort collector measures the cohort's own archives and takes no positional option.
        argv, _ = campaign.FAMILIES["rust_linked_matched_spectra"].command(args, Path("/v"), Path("/r"), shard)
        assert "--positional-outputs" not in argv


def test_octave_manifest_names_the_positional_profile_only_when_asked(octave_world):
    plan = plan_of(octave_world, *octave_options(octave_world))
    shard = next(shard for shard in plan["shards"] if shard["family"] == campaign.OCTAVE_SPECTRA)
    evidence, runner = octave_world / "evidence", None
    index = json.loads((evidence / "index.json").read_text())
    try:
        from benchmarks.cross_binding import run_octave_dag_transform_cohort as runner
    except ImportError:  # the typed controller needs nirs4all and dag_ml
        pass
    for at, (extra, expected) in enumerate((((), None), (("--positional-outputs",), ["positional"]))):
        view = campaign.make_view(octave_world / f"shard{at}" / "view", evidence, index, shard)
        args = campaign.parser().parse_args(["run", "--matrix", "m", "--evidence", "e", "--out", "o",
                                             *octave_options(octave_world), *extra])
        campaign.FAMILIES[campaign.OCTAVE_SPECTRA].prepare(args, view, shard)
        manifest = json.loads((view.parent / "manifest.json").read_text())
        assert manifest.get("output_profiles") == expected
        if runner is not None:
            assert runner.load_manifest(view.parent / "manifest.json")["cases"]
