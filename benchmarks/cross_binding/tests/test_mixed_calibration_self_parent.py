"""A global Mixup permutation may map a row to itself; no other mixture may.

The Methods owner draws the second parent of every Mixup row from a full
Fisher-Yates permutation of the batch (``cpp/src/core/augmentation/mixup/mixup.c``),
so its fixed points are legitimate output: that row is mixed with itself and keeps
its own spectrum and target. LocalMixup draws its partner from the k nearest
neighbours *excluding the row itself*, so a self-pair there is a contract violation.
The checks below keep both statements, and every other safeguard of the mixed
calibration contract, executable in Python and in the browser verifier.
"""

import inspect
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cross_binding import pipeline_qualification, stage_spectral_sdk_preview
from benchmarks.cross_binding.pipeline_qualification import (
    FULL_PERMUTATION_MIXTURES,
    MIXED_CALIBRATION,
    collect,
    validate_mixed_calibration,
    verify_case,
)

ROOT = Path(__file__).resolve().parents[1]
MIXUP = "augmentation.mixup.mixup"
LOCAL_MIXUP = "augmentation.mixup.local_mixup"
CALIBRATION_ROWS = 17
# The rows the owner's seed-107 draw maps to themselves on the declared design.
FIXED_ROWS = (7, 8, 15)
WEIGHTS = np.linspace(0.1, 0.9, CALIBRATION_ROWS)
FIT_IDS = [f"cal-{i}" for i in range(CALIBRATION_ROWS)]


def design():
    """The Methods-declared SDK joint-mixture design: 17 calibration and 7 held-out rows."""
    rng = np.random.default_rng(128870)
    x = rng.normal(size=(24, 7))
    y = (rng.normal(size=(len(x), 1)) + x[:, [0]]) / 3
    axis = np.linspace(1120, 1132, x.shape[1]).tolist()

    def block(rows, ids):
        return {"sample_ids": ids, "x": x[rows].tolist(), "y": y[rows, 0].tolist(),
                "axis": axis, "axis_unit": "nm"}

    return {"fit": block(slice(0, CALIBRATION_ROWS), FIT_IDS),
            "evaluate": block(slice(CALIBRATION_ROWS, 24), [f"held-{i}" for i in range(7)])}


def fixed_point_permutation(fixed=FIXED_ROWS):
    """A full permutation whose only fixed points are ``fixed``."""
    moved = [i for i in range(CALIBRATION_ROWS) if i not in fixed]
    partners = list(range(CALIBRATION_ROWS))
    for row, partner in zip(moved, moved[1:] + moved[:1], strict=True):
        partners[row] = partner
    return partners


def mixture(inputs, partners, weights=WEIGHTS):
    """The SDK's record of one draw: binary32 spectra, convex weights, mixed targets."""
    fit = inputs["fit"]
    x, y = np.asarray(fit["x"]), np.asarray(fit["y"])
    w = np.asarray(weights)
    partners = np.asarray(partners)
    return {
        "name": "spectra", "partition": MIXED_CALIBRATION, "axis": fit["axis"], "axis_unit": "nm",
        "sample_ids": [f"mixture-{i + 1}" for i in range(len(x))],
        "values": (w[:, None] * x + (1 - w[:, None]) * x[partners]).astype(np.float32).astype(float).tolist(),
        "parent_ids": [[FIT_IDS[i], FIT_IDS[p]] for i, p in enumerate(partners)],
        "parent_weights": [[float(a), float(1 - a)] for a in w],
        "y": (w * y + (1 - w) * y[partners]).tolist(),
    }


def test_the_fixture_is_a_full_permutation_with_exactly_the_declared_fixed_points():
    partners = fixed_point_permutation()
    assert sorted(partners) == list(range(CALIBRATION_ROWS))
    assert tuple(np.flatnonzero(np.asarray(partners) == np.arange(CALIBRATION_ROWS))) == FIXED_ROWS


def test_the_owner_seed_107_draw_has_the_fixed_points_the_sdk_recorded():
    try:
        from n4m import roles

        if "return_lineage" not in inspect.signature(roles.Mixup).parameters:
            pytest.skip("the installed n4m binding predates Mixup return_lineage")
        inputs = design()
        draw = roles.Mixup(alpha=0.65, seed=107, return_lineage=True).run(
            np.asarray(inputs["fit"]["x"], dtype=np.float32).astype(np.float64),
            np.asarray(inputs["fit"]["y"])[:, None])
    except (ImportError, FileNotFoundError) as error:
        pytest.skip(f"native Methods library unavailable: {error}")
    partners = draw["partner_indices"]
    assert sorted(partners) == list(range(CALIBRATION_ROWS))
    assert tuple(np.flatnonzero(partners == np.arange(CALIBRATION_ROWS))) == FIXED_ROWS
    # The owner's own record is a valid mixed calibration, exactly as the SDK stores it.
    output = mixture(inputs, partners, draw["primary_weights"].ravel())
    validate_mixed_calibration(output, inputs, method_id=MIXUP)


def test_global_mixup_accepts_a_row_mixed_with_itself_and_keeps_its_exact_record():
    inputs = design()
    output = mixture(inputs, fixed_point_permutation())
    validate_mixed_calibration(output, inputs, method_id=MIXUP)
    for row in FIXED_ROWS:
        weight = float(WEIGHTS[row])
        assert output["parent_ids"][row] == [FIT_IDS[row], FIT_IDS[row]]
        assert output["parent_weights"][row] == [weight, 1 - weight]
        np.testing.assert_allclose(output["y"][row], inputs["fit"]["y"][row], atol=1e-15, rtol=0)
        np.testing.assert_allclose(output["values"][row], inputs["fit"]["x"][row], atol=5e-7, rtol=0)


@pytest.mark.parametrize("method_id", [MIXUP, LOCAL_MIXUP, None])
def test_a_mixture_without_fixed_points_is_unchanged_for_every_role(method_id):
    inputs = design()
    partners = fixed_point_permutation(fixed=())
    assert not (np.asarray(partners) == np.arange(CALIBRATION_ROWS)).any()
    validate_mixed_calibration(mixture(inputs, partners), inputs, method_id=method_id)


@pytest.mark.parametrize("method_id", [LOCAL_MIXUP, None, "augmentation.mixup.unknown"])
def test_a_self_parent_stays_refused_unless_the_role_draws_a_full_permutation(method_id):
    inputs = design()
    with pytest.raises(ValueError, match="invalid mixture parents"):
        validate_mixed_calibration(mixture(inputs, fixed_point_permutation()), inputs, method_id=method_id)


def test_only_global_mixup_is_declared_to_draw_a_full_permutation():
    assert FULL_PERMUTATION_MIXTURES == {MIXUP}


def corrupt_value(output):
    output["values"][FIXED_ROWS[0]][0] += 1e-3


def corrupt_target(output):
    output["y"][FIXED_ROWS[0]] += 1e-3


def weights_off_the_open_interval(output):
    output["parent_weights"][FIXED_ROWS[0]] = [1.0, 0.0]


def weights_not_summing_to_one(output):
    output["parent_weights"][FIXED_ROWS[0]] = [0.4, 0.4]


def held_out_parent(output):
    output["parent_ids"][FIXED_ROWS[0]][1] = "held-0"


def unknown_parent(output):
    output["parent_ids"][FIXED_ROWS[0]][1] = "not-a-row"


def repeated_primary_parent(output):
    output["parent_ids"][FIXED_ROWS[0]][0] = FIT_IDS[0]


def partner_reused_by_two_rows(output):
    # Row 0 borrows row 1's partner; its spectrum, weights and target are recomputed to match,
    # so only the full-permutation requirement can reject it.
    inputs = design()
    partners = fixed_point_permutation()
    partners[0] = partners[1]
    output.update(mixture(inputs, partners))


@pytest.mark.parametrize("corrupt, message", [
    (corrupt_value, "mixed values disagree"),
    (corrupt_target, "mixed values disagree"),
    (weights_off_the_open_interval, "invalid mixture parents or convex weights"),
    (weights_not_summing_to_one, "invalid mixture parents or convex weights"),
    (held_out_parent, "invalid mixture parents or convex weights"),
    (unknown_parent, "invalid mixture parents or convex weights"),
    (repeated_primary_parent, "Invalid generated mixture partition or anchor identities"),
    (partner_reused_by_two_rows, "full permutation"),
])
def test_a_self_parent_row_is_still_checked_like_every_other_mixture(corrupt, message):
    inputs = design()
    output = mixture(inputs, fixed_point_permutation())
    corrupt(output)
    with pytest.raises(ValueError, match=message):
        validate_mixed_calibration(output, inputs, method_id=MIXUP)


def run_record(role, mode, output):
    return {"id": f"python-{role}", "role": role, "mode": mode, "runtime": {},
            "recipe": {"language": "Python", "engine": "legacy", "pipeline": [
                {"id": "sample-control", "operator": "sample_augmentation"},
                {"id": "augmenter", "operator": f"{role}.Mixup"}]},
            "outputs": [output]}


def sealing_plan(method_id, partners):
    inputs = design()
    output = mixture(inputs, partners)
    return {"method_id": method_id, "cases": [{
        "id": "joint-global-seed107-v1", "inputs": inputs, "comparisons": [],
        "runs": [run_record("binding", "in-n4a", output), run_record("reference", "out-n4a", output)],
    }]}


def seal_with_a_stub_core(monkeypatch, plan, out):
    """Run ``collect`` up to the Core seal, which is replaced by a stub that records its jobs."""
    sealed = []

    def core(command, check):
        jobs = json.loads(Path(command[3]).read_text())
        for job in jobs:
            Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
            Path(job["output"]).write_bytes(b"stub")
            # collect removes its staging directory, so read the members while they exist.
            records = {member["path"]: json.loads(Path(member["file"]).read_text()) for member in job["members"]}
            sealed.append({**job, "records": records})

    monkeypatch.setattr(pipeline_qualification, "subprocess", SimpleNamespace(run=core))
    collect(plan, "augmenter", out, Path("core.js"), "node")
    return sealed


def test_collect_seals_a_global_mixup_case_with_fixed_points(monkeypatch, tmp_path):
    sealed = seal_with_a_stub_core(monkeypatch, sealing_plan(MIXUP, fixed_point_permutation()),
                                   tmp_path / "archives")
    assert [Path(job["output"]).name for job in sealed] == ["python-binding.n4a"]
    # Results only: the four typed members, with the recorded self-parent rows intact.
    assert sorted(sealed[0]["records"]) == ["dataset.json", "recipe.json", "result.json", "run.json"]
    (result,) = sealed[0]["records"]["result.json"]["outputs"]
    assert [result["parent_ids"][row] for row in FIXED_ROWS] == [[FIT_IDS[row]] * 2 for row in FIXED_ROWS]
    assert [result["parent_weights"][row] for row in FIXED_ROWS] == [
        [float(WEIGHTS[row]), 1 - float(WEIGHTS[row])] for row in FIXED_ROWS]


def test_collect_refuses_a_local_mixup_self_parent_and_publishes_nothing(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="invalid mixture parents"):
        seal_with_a_stub_core(monkeypatch, sealing_plan(LOCAL_MIXUP, fixed_point_permutation()),
                              tmp_path / "archives")
    assert not (tmp_path / "archives").exists()


def test_verify_case_needs_the_declared_method_to_accept_a_self_parent():
    (case,) = sealing_plan(MIXUP, fixed_point_permutation())["cases"]
    verify_case(case, "augmenter", method_id=MIXUP)
    with pytest.raises(ValueError, match="invalid mixture parents"):
        verify_case(case, "augmenter")


class _Stop(Exception):
    pass


def test_the_stager_hands_the_method_to_the_mixture_contract(monkeypatch, tmp_path):
    inputs = design()
    output = mixture(inputs, fixed_point_permutation())
    recipe = {"language": "Python", "pipeline": [{"id": "augmenter", "operator": "n4m.roles.Mixup"}]}
    case = {"id": "joint-global-seed107-v1", "runs": [], "comparisons": []}

    def record(role):
        return {"run": {"method": MIXUP, "scenario": case["id"], "role": role, "runtime": {}},
                "result": {"outputs": [output]}, "dataset": inputs, "recipe": recipe, "datasetSha256": "0"}

    opened = {(tmp_path / case["id"] / f"python-{role}.n4a").resolve(): record(role)
              for role in ("reference", "binding")}
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        raise _Stop

    monkeypatch.setattr(stage_spectral_sdk_preview, "validate_mixed_calibration", spy)
    with pytest.raises(_Stop):
        stage_spectral_sdk_preview.spectral_pair(tmp_path, MIXUP, case, Path("core.js"), "node", opened)
    assert seen == [{"method_id": MIXUP}]


def modern_node():
    node = os.environ.get("N4M_NODE") or shutil.which("node")
    if node is None:
        return None
    version = subprocess.run([node, "--version"], capture_output=True, text=True, check=False).stdout
    major = version.lstrip("v").split(".")[0]
    return node if major.isdigit() and int(major) >= 18 else None


NODE = modern_node()
BROWSER_VERIFIER = r"""
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [root, path] = process.argv.slice(1);
const evidence = await import(pathToFileURL(`${root}/pipeline_archive_evidence.mjs`));
const cases = JSON.parse(readFileSync(path, "utf8"));
const verdicts = cases.map(({ output, dataset, method }) => {
  try { evidence.verifyMixedCalibration(output, dataset, method); return "accepted"; }
  catch (error) { return error.message; }
});
console.log(JSON.stringify({ declared: [...evidence.FULL_PERMUTATION_MIXTURES].sort(), verdicts }));
"""


@pytest.mark.skipif(NODE is None, reason="Node.js 18 or newer is required")
def test_the_browser_verifier_reaches_the_same_verdicts_as_the_python_contract(tmp_path):
    inputs = design()
    valid = mixture(inputs, fixed_point_permutation())
    no_fixed = mixture(inputs, fixed_point_permutation(fixed=()))
    reused = mixture(inputs, [*fixed_point_permutation()[:-1], fixed_point_permutation()[0]])
    tampered = mixture(inputs, fixed_point_permutation())
    corrupt_value(tampered)
    scenarios = [(valid, MIXUP), (valid, LOCAL_MIXUP), (valid, None), (no_fixed, MIXUP), (no_fixed, LOCAL_MIXUP),
                 (reused, MIXUP), (tampered, MIXUP)]
    expected = []
    for output, method in scenarios:
        try:
            validate_mixed_calibration(output, inputs, method_id=method)
            expected.append(True)
        except ValueError:
            expected.append(False)
    assert expected == [True, False, False, True, True, False, False]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"output": output, "dataset": inputs, "method": method}
                                for output, method in scenarios]))
    report = json.loads(subprocess.check_output([NODE, "--input-type=module", "-e", BROWSER_VERIFIER,
                                                  str(ROOT), str(path)], text=True))
    assert report["declared"] == sorted(FULL_PERMUTATION_MIXTURES)
    assert [verdict == "accepted" for verdict in report["verdicts"]] == expected
