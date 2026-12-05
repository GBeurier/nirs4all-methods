"""The attach of the Core Rust and GNU Octave fold archives must add three routes per case and change nothing else."""

import copy
import json
import os
import subprocess
import sys

import pytest

from benchmarks.cross_binding.fold_host_evidence import HOSTS
from benchmarks.cross_binding.run_sdk_fold_hosts import (
    ADDED_FILES,
    captured_stderr,
    refusal_text,
    strict_difference,
)

METHOD, CASES = "splitters.kennard_stone", ("a", "b")
ROUTES = [host.binding for host in HOSTS.values()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode())


def preview(root, attached=()):
    """A staged preview with two cases, each holding its owner and reference archives and a matched receipt."""
    entry = {"name": "Kennard-Stone", "cases": [], "scenarios": []}
    for case in CASES:
        links = [{"path": f"{METHOD}/{case}/r-sdk-native-split.n4a", "label": "R archive"}]
        variants = [{"name": "R", "bindingRoute": "r"}]
        runs, comparisons = [{"id": "r-sdk-native-split"}], [{"route": "r-sdk-native-split"}]
        for name in (ADDED_FILES if case in attached else ()):
            links.append({"path": f"{METHOD}/{case}/{name}", "label": f"{name} archive"})
            runs.append({"id": name.removesuffix(".n4a")})
            comparisons.append({"route": name.removesuffix(".n4a")})
            write(root / METHOD / case / name, name.encode())
        variants += [{"name": route, "bindingRoute": route} for route in (ROUTES if case in attached else ())]
        entry["cases"].append({"id": case, "native": f"{METHOD}/{case}/native.n4a", "variantArchives": links})
        entry["scenarios"].append({"id": case, "status": "pass", "variants": variants})
        write(root / METHOD / case / "native.n4a", b"native-" + case.encode())
        write(root / METHOD / case / "r-sdk-native-split.n4a", b"r-" + case.encode())
        write(root / METHOD / case / "matched-receipt.json", {"schema": "s", "hosts": [], "case": {
            "id": case, "runs": runs, "comparisons": comparisons, "note": "kept"}})
    write(root / "index.json", {METHOD: entry})
    return root


@pytest.fixture
def stages(tmp_path):
    return preview(tmp_path / "before"), preview(tmp_path / "after", attached=CASES)


def test_an_attach_that_adds_only_the_three_routes_is_proved_strict(stages):
    before, after = stages
    assert strict_difference(before, after, [METHOD]) == {"cases": 2, "files_unchanged": 4, "files_added": 6}


def test_a_partial_attach_proves_the_selected_case_and_keeps_the_others_byte_for_byte(tmp_path):
    before, after = preview(tmp_path / "before"), preview(tmp_path / "after", attached=("a",))
    assert strict_difference(before, after, [METHOD], {(METHOD, "a")}) == {"cases": 1, "files_unchanged": 2, "files_added": 3}
    write(after / METHOD / "b" / "native.n4a", b"other")
    with pytest.raises(ValueError, match="b: an unselected case changed"):
        strict_difference(before, after, [METHOD], {(METHOD, "a")})


@pytest.mark.parametrize(("name", "edit", "message"), [
    ("a staged archive changed", lambda root: write(root / METHOD / "a" / "native.n4a", b"other"), "a staged file changed"),
    ("a file was added", lambda root: write(root / METHOD / "a" / "extra.json", {}), "do not gain exactly the three archives"),
    ("an archive is missing", lambda root: (root / METHOD / "a" / ADDED_FILES[0]).unlink(), "do not gain exactly"),
    ("another receipt field changed",
     lambda root: write(root / METHOD / "a" / "matched-receipt.json", {"schema": "s", "hosts": [], "case": {
         "id": "a", "runs": [{"id": "r-sdk-native-split"}] + [{"id": n.removesuffix(".n4a")} for n in ADDED_FILES],
         "comparisons": [{"route": "r-sdk-native-split"}] + [{"route": n.removesuffix(".n4a")} for n in ADDED_FILES],
         "note": "changed"}}), "a receipt case field other than runs and comparisons changed"),
    ("an earlier receipt run was rewritten",
     lambda root: write(root / METHOD / "a" / "matched-receipt.json", {"schema": "s", "hosts": [], "case": {
         "id": "a", "runs": [{"id": "r-sdk-native-split", "x": 1}] + [{"id": n.removesuffix(".n4a")} for n in ADDED_FILES],
         "comparisons": [{"route": "r-sdk-native-split"}] + [{"route": n.removesuffix(".n4a")} for n in ADDED_FILES],
         "note": "kept"}}), "do not keep every earlier entry"),
])
def test_any_change_beyond_the_three_routes_is_refused(stages, name, edit, message):
    before, after = stages
    edit(after)
    with pytest.raises(ValueError, match=message):
        strict_difference(before, after, [METHOD])


def test_a_changed_index_row_is_refused(stages):
    before, after = stages
    index = json.loads((after / "index.json").read_bytes())
    index[METHOD]["scenarios"][0]["status"] = "fail"
    write(after / "index.json", index)
    with pytest.raises(ValueError, match="a scenario field other than variants changed"):
        strict_difference(before, after, [METHOD])
    index = json.loads((after / "index.json").read_bytes())
    index[METHOD]["scenarios"][0]["status"] = "pass"
    index[METHOD]["cases"][1]["native"] = "elsewhere"
    write(after / "index.json", index)
    with pytest.raises(ValueError, match="b: a case field other than variantArchives changed"):
        strict_difference(before, after, [METHOD])


def test_variants_that_gain_another_route_than_the_three_are_refused(stages):
    before, after = stages
    index = json.loads((after / "index.json").read_bytes())
    scenario = index[METHOD]["scenarios"][0]
    scenario["variants"][-1] = {**copy.deepcopy(scenario["variants"][-1]), "bindingRoute": "js_wasm"}
    write(after / "index.json", index)
    with pytest.raises(ValueError, match="variants did not gain exactly the three SDK fold routes"):
        strict_difference(before, after, [METHOD])


def test_the_refusal_of_a_failed_reader_process_is_the_text_it_wrote_to_stderr():
    with captured_stderr() as stderr:
        subprocess.run([sys.executable, "-c", "import sys; print('Error: Unsupported archived record dataset.', file=sys.stderr)"],
                       check=False)
        os.write(2, b"noise\n")
    assert refusal_text(RuntimeError("boom"), stderr[0]) == "Error: Unsupported archived record dataset."
    assert refusal_text(RuntimeError("boom"), "nothing relevant") == "boom"
