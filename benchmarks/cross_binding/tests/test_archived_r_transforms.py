"""Check the direct preview selection of the archived R SDK spectra route."""

import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_archived_r_transforms import preview_sources

REVISION = "f9822fe0e4f247488d1344c0e6b1f95662684fef"
METHOD = "preprocessing.scatter.snv"


def write_case(root: Path, case_id: str, outputs: list[str]) -> tuple[dict, dict]:
    """Stage one python-binding archive, its receipt, and the index records that name it."""
    directory = root / METHOD / case_id
    directory.mkdir(parents=True)
    archive = directory / "python-binding.n4a"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("result.json", json.dumps({"outputs": [{"name": name} for name in outputs]}))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (directory / "python-binding.receipt.json").write_text(json.dumps({"container_sha256": digest}))
    native = f"{METHOD}/{case_id}/python-binding.n4a"
    indexed = {"id": case_id, "kind": "spectra", "language": "Python", "native": native}
    compared = {"id": case_id, "runs": [{"id": "python-binding", "archive": f"{case_id}/python-binding.n4a"}]}
    return indexed, compared


def preview(root: Path, cases: dict[str, list[str]]) -> SimpleNamespace:
    staged = [write_case(root, case_id, outputs) for case_id, outputs in cases.items()]
    (root / "index.json").write_text(json.dumps({METHOD: {"cases": [row for row, _ in staged]}}))
    (root / METHOD / "comparison-index.json").write_text(
        json.dumps({"method_id": METHOD, "cases": [row for _, row in staged]})
    )
    return SimpleNamespace(preview=root.resolve(), revision=REVISION, method=None)


def test_selection_uses_the_staged_receipt_digest_without_a_matrix(tmp_path):
    args = preview(tmp_path, {"spectra-case": ["spectra"], "scores-case": ["component_scores"]})
    withheld = []
    selected = list(preview_sources(args, withheld))
    (method, case, digest), = selected
    archive = tmp_path / case["native"]
    assert (method, case["id"]) == (METHOD, "spectra-case")
    assert digest == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert withheld == [{"method": METHOD, "case": "scores-case", "outputs": ["component_scores"],
                         "reason": "the python-binding archive does not hold one spectra output"}]


def test_selection_refuses_an_archive_that_differs_from_its_receipt(tmp_path):
    args = preview(tmp_path, {"spectra-case": ["spectra"]})
    receipt = tmp_path / METHOD / "spectra-case" / "python-binding.receipt.json"
    receipt.write_text(json.dumps({"container_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="differs from the index or its staged receipt"):
        list(preview_sources(args, []))


def test_selection_ignores_other_kinds_in_the_staged_catalogue(tmp_path):
    args = preview(tmp_path, {"spectra-case": ["spectra"]})
    path = tmp_path / "index.json"
    index = json.loads(path.read_bytes())
    index[METHOD]["cases"].append({"id": "native-control", "kind": "diagnostics", "language": "C++"})
    path.write_text(json.dumps(index))
    withheld = []
    assert [case["id"] for _, case, _ in preview_sources(args, withheld)] == ["spectra-case"]
    assert withheld == []


def test_selection_refuses_comparison_cases_missing_from_the_index(tmp_path):
    args = preview(tmp_path, {"one": ["spectra"], "two": ["spectra"]})
    index = json.loads((tmp_path / "index.json").read_bytes())
    index[METHOD]["cases"].pop()
    (tmp_path / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="absent from index.json"):
        list(preview_sources(args, []))


def test_selection_needs_the_full_revision(tmp_path):
    args = preview(tmp_path, {"spectra-case": ["spectra"]})
    args.revision = REVISION[:12]
    with pytest.raises(ValueError, match="40-hex"):
        list(preview_sources(args, []))


def test_method_filter_limits_the_selection(tmp_path):
    args = preview(tmp_path, {"spectra-case": ["spectra"]})
    args.method = ["preprocessing.scatter.msc"]
    withheld = []
    assert list(preview_sources(args, withheld)) == [] and withheld == []
