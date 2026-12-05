"""Check that gap scopes come from the strict matrix and map to cases that can carry them."""

from pathlib import Path

from benchmarks.cross_binding.select_matrix_gaps import select

METHOD = "models.pls.pls_regression"


def scope(identifier, status, members=None):
    row = {
        "id": identifier,
        "dataset_sha256": "d",
        "third_parties": {"python:ikpls": {"status": status}},
    }
    if members:
        row["analysis_scope"] = {"id": members[0], "members": members}
    return row


def test_gap_scopes_map_to_the_plain_case_of_their_group(tmp_path: Path):
    for name, matched in (
        ("base", False),
        ("base-matched-routes", True),
        ("builds", False),
        ("done", False),
    ):
        folder = tmp_path / METHOD / name
        folder.mkdir(parents=True)
        (folder / "python-reference.n4a").write_bytes(b"")
        if matched:
            (folder / "matched-receipt.json").write_text("{}")
    matrix = {
        "sdk_index_sha256": "m",
        "release_sha": "r",
        "methods": {
            METHOD: {
                "gaps": [
                    {
                        "kind": "third_party",
                        "route": "python:ikpls",
                        "scope": "base-matched-routes",
                    },
                    {"kind": "third_party", "route": "python:ikpls", "scope": "builds"},
                    {"kind": "compute", "route": "python:ikpls", "scope": "done"},
                ],
                "scopes": [
                    scope("base", "missing", ["base", "base-matched-routes"]),
                    scope(
                        "base-matched-routes",
                        "missing",
                        ["base", "base-matched-routes"],
                    ),
                    scope("builds", "missing"),
                    scope("done", "covered"),
                ],
            }
        },
    }
    body = select(matrix, tmp_path, [f"{METHOD}=python:ikpls"])["targets"][
        f"{METHOD}=python:ikpls"
    ]
    assert body["gap_scopes"] == ["base-matched-routes", "builds"]
    assert body["carried_by_group_member"] == ["base"]
    assert body["carriers"] == ["base-matched-routes"]
    assert body["slot_cases"] == ["base", "builds"]
    assert body["slot_cases_without_receipt"] == ["builds"]
    assert body["cell_statuses"] == {"missing": 3, "covered": 1}
