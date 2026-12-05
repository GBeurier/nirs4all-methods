"""Check the bookkeeping of the spectral bulk refresh: stager roots, design identity and the archive audit.

The numerical work belongs to the official runners; these tests only decide what this module owns.
"""

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding import spectral_bulk_refresh as bulk

REVISION = "e" * 40
LIBRARY = "a" * 64


def write_index(directory: Path, method: str, cases: list[str]) -> None:
    directory.mkdir(parents=True)
    (directory / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": [{"id": case} for case in cases]}))


def make_cohorts(root: Path) -> None:
    write_index(root / "baselines" / "m.one", "m.one", ["a", "b"])
    write_index(root / "baseline-windows" / "m.one", "m.one", ["c"])  # shared with another profile
    write_index(root / "spectral" / "m.two", "m.two", ["a"])
    # sub-cohorts and a root-level index (the resampler layout)
    write_index(root / "icoshift-short-tail" / "exploratory" / "m.three", "m.three", ["x"])
    write_index(root / "icoshift-short-tail" / "matched" / "m.three", "m.three", ["y"])
    write_index(root / "resampler", "m.resampled", ["r1", "r2"])


def test_methods_shared_between_profiles_land_in_successive_roots(tmp_path):
    make_cohorts(tmp_path / "cohorts")
    manifest = bulk.build_sources(tmp_path / "cohorts", tmp_path / "sources", set(), None)
    assert manifest["methods"] == 4 and manifest["cases"] == 8
    per_root = {}
    for entry in manifest["entries"]:
        per_root.setdefault(entry["root"], []).append(entry["method"])
    # a stager root holds one comparison index per method
    assert all(len(methods) == len(set(methods)) for methods in per_root.values())
    for root in per_root:
        for link in (tmp_path / "sources" / root).iterdir():
            assert (link / "comparison-index.json").is_file()
    labels = {entry["profile"] for entry in manifest["entries"]}
    assert {"icoshift-short-tail/exploratory", "icoshift-short-tail/matched", "resampler"} <= labels


def test_declared_axis_methods_are_left_out_and_listed(tmp_path):
    make_cohorts(tmp_path / "cohorts")
    manifest = bulk.build_sources(tmp_path / "cohorts", tmp_path / "sources", {"m.resampled"}, None)
    assert manifest["methods"] == 3 and manifest["excluded"] == [
        {"profile": "resampler", "method": "m.resampled", "cases": ["r1", "r2"]}]


def test_design_difference_with_the_previous_candidate_is_reported(tmp_path):
    make_cohorts(tmp_path / "now")
    make_cohorts(tmp_path / "before")
    write_index(tmp_path / "now" / "scaling" / "m.new", "m.new", ["n"])
    (tmp_path / "now" / "spectral" / "m.two" / "comparison-index.json").write_text(
        json.dumps({"method_id": "m.two", "cases": [{"id": "a"}, {"id": "extra"}]}))
    manifest = bulk.build_sources(tmp_path / "now", tmp_path / "sources", set(), tmp_path / "before")
    differences = {(row["profile"], row["method"]): row for row in manifest["design_differences"]}
    assert differences[("scaling", "m.new")]["difference"] == "not in previous cohorts"
    assert differences[("spectral", "m.two")]["only_current"] == ["extra"]


def test_previous_profile_names_map_to_the_current_options(tmp_path):
    write_index(tmp_path / "now" / "splice-slope" / "m.s", "m.s", ["a"])
    write_index(tmp_path / "before" / "splice-slope-verified" / "m.s", "m.s", ["a"])
    manifest = bulk.build_sources(tmp_path / "now", tmp_path / "sources", set(), tmp_path / "before")
    assert manifest["design_differences"] == [] and manifest["previous_design_not_rerun"] == []


def test_a_previous_cohort_that_was_not_rerun_is_listed(tmp_path):
    make_cohorts(tmp_path / "before")
    write_index(tmp_path / "now" / "baselines" / "m.one", "m.one", ["a", "b"])
    manifest = bulk.build_sources(tmp_path / "now", tmp_path / "sources", set(), tmp_path / "before")
    assert {(row["profile"], row["method"]) for row in manifest["previous_design_not_rerun"]} >= {("spectral", "m.two")}


def seal(path: Path, runtime: dict, mode="in-n4a", role="binding") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("run.json", json.dumps({"mode": mode, "role": role, "runtime": runtime}))


def test_audit_accepts_exact_archives_and_flags_everything_else(tmp_path):
    good = {"library_revision": REVISION, "native_library_sha256": LIBRARY, "sdk_git_commit": "s1"}
    seal(tmp_path / "m" / "c" / "python-binding.n4a", good)
    seal(tmp_path / "m" / "c" / "python-reference.n4a", {"python": "3.11"}, role="reference")
    assert bulk.audit_archives(tmp_path, REVISION, {"portable": LIBRARY}, "s1")["not_the_exact_candidate"] == []
    seal(tmp_path / "m" / "old" / "python-binding.n4a", {**good, "library_revision": "f" * 40})
    seal(tmp_path / "m" / "lib" / "python-binding.n4a", {**good, "native_library_sha256": "b" * 64})
    seal(tmp_path / "m" / "sdk" / "python-binding.n4a", {**good, "sdk_git_commit": "s0"})
    seal(tmp_path / "m" / "dirty" / "python-binding.n4a", {**good, "qualification_source_dirty": True})
    result = bulk.audit_archives(tmp_path, REVISION, {"portable": LIBRARY}, "s1")
    bad = {row["archive"].split("/")[1]: row["problems"] for row in result["not_the_exact_candidate"]}
    assert set(bad) == {"old", "lib", "sdk", "dirty"}
    assert result["archives"] == 6 and result["archives_without_library_revision"] == {"library_revision": 1}
