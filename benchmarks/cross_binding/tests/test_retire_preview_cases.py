"""Check that retiring cases from a staged preview keeps the rest byte for byte and leaves the source alone."""

import json

import pytest

from benchmarks.cross_binding.retire_preview_cases import retire


def make_preview(root):
    index = {}
    for method, ids in {"m.a": ["x", "y"], "m.b": ["z"]}.items():
        (root / method).mkdir(parents=True)
        for case in ids:
            (root / method / case).mkdir()
            (root / method / case / "python-binding.n4a").write_bytes(f"{method}/{case}".encode())
        index[method] = {"name": method, "cases": [{"id": c, "kind": "prediction"} for c in ids],
                         "scenarios": [{"id": c} for c in ids]}
    (root / "index.json").write_text(json.dumps(index))
    (root / "runtime").mkdir()
    (root / "runtime" / "core.js").write_text("core")


def test_retire_drops_only_the_named_cases(tmp_path):
    source = tmp_path / "src"
    make_preview(source)
    before = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    report = retire(source, {"y"}, tmp_path / "out")
    out = tmp_path / "out"
    assert not (out / "m.a" / "y").exists() and (out / "m.a" / "x" / "python-binding.n4a").read_bytes() == b"m.a/x"
    assert (out / "runtime" / "core.js").read_text() == "core"
    index = json.loads((out / "index.json").read_text())
    assert [c["id"] for c in index["m.a"]["cases"]] == ["x"] and [s["id"] for s in index["m.a"]["scenarios"]] == ["x"]
    assert report["kept_cases"] == 2 and report["retired"] == ["y"]
    assert before == {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}


def test_retire_removes_a_method_left_without_cases(tmp_path):
    make_preview(tmp_path / "src")
    report = retire(tmp_path / "src", {"z"}, tmp_path / "out")
    assert "m.b" not in json.loads((tmp_path / "out" / "index.json").read_text())
    assert not (tmp_path / "out" / "m.b").exists() and report["methods_without_cases"] == ["m.b"]


def test_retire_refuses_unknown_cases_and_an_existing_output(tmp_path):
    make_preview(tmp_path / "src")
    with pytest.raises(ValueError, match="not in the preview"):
        retire(tmp_path / "src", {"nope"}, tmp_path / "out")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        retire(tmp_path / "src", {"x"}, tmp_path / "out")
