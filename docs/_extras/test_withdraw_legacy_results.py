"""Exercise the publication filter against mixed SDK evidence."""

import json
from zipfile import ZipFile

from withdraw_legacy_results import filter_pipeline, is_legacy


def test_engine_provenance(tmp_path):
    path = tmp_path / "run.n4a"
    with ZipFile(path, "w") as archive:
        archive.writestr("run.json", json.dumps({"runtime": {"route": {"engine": "legacy"}}}))
    with ZipFile(path) as archive:
        assert is_legacy(archive)
    with ZipFile(path, "w") as archive:
        archive.writestr("recipe.json", json.dumps({"engine": "dag-ml"}))
    with ZipFile(path) as archive:
        assert not is_legacy(archive)


def test_removes_legacy_comparisons_and_builds_from_both_public_indexes():
    cases = [
        {"id": "retired", "native": "legacy.n4a", "reference": "reference.n4a"},
        {"id": "dag", "native": "dag.n4a", "reference": "dag-reference.n4a",
         "variantArchives": [{"path": "legacy-build.n4a"}, {"path": "dag-build.n4a", "sourcePath": "legacy.n4a"}]},
    ]
    rows = [{"id": "retired"}, {"id": "dag", "variants": [{"name": "legacy"}, {"name": "DAG"}]}]
    index = {"method": {"cases": cases, "scenarios": rows}}
    composition = {"caption": "Evidence", "methods": [
        {"id": "method", "scenarios": [{"id": "cli"}], "pipelineScenarios": json.loads(json.dumps(rows))},
    ]}
    assert filter_pipeline(index, composition, {"legacy.n4a", "legacy-build.n4a"}) == 1
    assert index["method"]["cases"][0]["variantArchives"] == [{"path": "dag-build.n4a"}]
    assert index["method"]["scenarios"] == [{"id": "dag", "variants": [{"name": "DAG"}], "libraries": []}]
    assert composition["methods"][0]["pipelineScenarios"] == index["method"]["scenarios"]
    assert composition["methods"][0]["scenarios"] == [{"id": "cli"}]
