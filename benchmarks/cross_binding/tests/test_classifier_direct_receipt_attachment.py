import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.cross_binding import run_matched_classification_cpp as direct
from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

METHOD = "models.classification.pls_lda"
SCENARIO = "multiclass_holdout_v1-1735"
IDENTIFIER = f"{SCENARIO}-matched-routes"


def test_attaching_direct_receipts_never_rewrites_the_preview_it_copies(tmp_path):
    preview, measured, out = tmp_path / "preview", tmp_path / "measured", tmp_path / "out"
    (preview / METHOD / IDENTIFIER).mkdir(parents=True)
    (preview / METHOD / IDENTIFIER / "python-dev-release.n4a").write_bytes(b"archive")
    reference = Path(METHOD) / IDENTIFIER / "reference.n4a"
    (preview / reference).write_bytes(b"reference archive")
    index = {METHOD: {"cases": [{"id": IDENTIFIER, "kind": "classification",
                                "matchedReceipt": "receipt.json", "reference": reference.as_posix()}]}}
    (preview / "index.json").write_text(json.dumps(index))
    before = (preview / "index.json").read_bytes()
    case = measured / "case"
    (case / "evidence").mkdir(parents=True)
    (case / "native-cpp.json").write_text(json.dumps({"method_id": METHOD, "scenario": SCENARIO}))
    (case / "evidence" / "comparison-index.json").write_text(json.dumps({"cases": [{"comparisons": [
        {"comparison_kind": "direct_vs_same_build_sdk", "left": "cli-cpp-dev-release", "right": "python-dev-release",
         "status": "pass", "tolerance": 0.0},
        {"comparison_kind": "other", "left": "python-binding", "right": "python-dev-release", "status": "pass"}]}]}))

    assert direct.attach(preview, measured, out) == 0

    assert (preview / "index.json").read_bytes() == before
    assert not os.path.samefile(preview / "index.json", out / "index.json")
    attached = json.loads((out / "index.json").read_bytes())[METHOD]["cases"][0]["directControls"]
    assert [row["left"] for row in attached["comparisons"]] == ["cli-cpp-dev-release"]
    assert attached["sha256"] == sha256((out / attached["receipt"]).read_bytes()).hexdigest()
    assert attached["referenceArchiveSha256"] == sha256((preview / reference).read_bytes()).hexdigest()
    assert os.path.samefile(preview / METHOD / IDENTIFIER / "python-dev-release.n4a",
                            out / METHOD / IDENTIFIER / "python-dev-release.n4a")


@pytest.fixture
def staged(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    folder = stage / METHOD / IDENTIFIER
    (folder / "native-cpp").mkdir(parents=True)
    (folder / stager.MATCHED_RECEIPT).write_text(json.dumps({
        "schema": stager.MATCHED_SCHEMA, "type": "classification", "case": {"id": IDENTIFIER},
        "hosts": [], "replays": [], "hardware": None}))
    receipt = folder / "native-cpp" / "direct-receipt.json"
    receipt.write_bytes(b"direct receipt")
    case = {"id": IDENTIFIER, "kind": "classification", "native": "n", "matchedReceipt": f"{METHOD}/{IDENTIFIER}/{stager.MATCHED_RECEIPT}",
            "hostChecks": []}
    scenario = {"id": IDENTIFIER, "status": "pass"}
    monkeypatch.setitem(stager.TYPED_CASES, "classification", (lambda *args: {"verified": True}, None))
    monkeypatch.setattr(stager, "project_matched", lambda verified, method, identifier, hardware: (dict(scenario), dict(case)))
    attached = {"receipt": f"{METHOD}/{IDENTIFIER}/native-cpp/direct-receipt.json", "sha256": sha256(b"direct receipt").hexdigest(),
                "comparisons": []}
    return stage, {**case, "directControls": attached}, scenario, receipt


def verify(stage, case, scenario):
    stager.verify_staged_matched(stage, METHOD, case, scenario, Path("sdk"), "node")


def test_a_staged_case_keeps_the_direct_cpp_receipt_attached_by_its_own_producer(staged):
    stage, case, scenario, _ = staged
    verify(stage, case, scenario)


def test_the_attached_direct_cpp_receipt_must_still_be_the_recorded_file(staged):
    stage, case, scenario, receipt = staged
    receipt.write_bytes(b"changed")
    with pytest.raises(ValueError, match="direct C\\+\\+ receipt changed"):
        verify(stage, case, scenario)


def test_only_the_attached_direct_receipt_is_exempt_from_the_staged_row_comparison(staged):
    stage, case, scenario, _ = staged
    with pytest.raises(ValueError, match="staged matched rows differ"):
        verify(stage, {**case, "hostChecks": [{"left": "r-dag-binding"}]}, scenario)
    # A case without the producer's receipt still carries no unexplained extra field.
    with pytest.raises(ValueError, match="staged matched rows differ"):
        verify(stage, {**case, "directControls": {"operands": [], "comparisons": []}}, scenario)


def test_a_routed_wasm_runtime_is_left_to_its_own_verifier(staged):
    stage, case, scenario, _ = staged
    verify(stage, {**case, stager.wasm_replay_runtimes.FIELD: "core-0.5.0-sealing"}, scenario)
