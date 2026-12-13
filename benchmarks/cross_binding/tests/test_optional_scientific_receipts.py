"""Optional scientific evidence is tied to executed nodes and frozen inputs."""

from __future__ import annotations

import json
import os
import sys
from xml.etree import ElementTree

import pytest

from benchmarks.cross_binding import qualify_dedicated_bindings as dedicated
from benchmarks.cross_binding.qualify_binding_roles import (
    artifact,
    run_route,
    verify_artifact,
)


def test_qualification_logs_use_portable_filenames(tmp_path):
    command = [sys.executable, "-c", "print('witness')"]
    receipt, stdout = run_route(tmp_path, "rust_linked_hdbscan::native_witness", command, os.environ)

    assert receipt["command"] == command
    assert stdout.strip() == "witness"
    for kind in ("log", "stderr"):
        path = verify_artifact(tmp_path, receipt[kind])
        assert path.name.startswith("rust_linked_hdbscan%3A%3Anative_witness.")


@pytest.mark.parametrize(
    ("method", "cases"),
    [
        (
            "model_selection.fanova",
            [
                ["False-31", "False-227", "True-31", "True-227"],
                ["False-31", "False-227", "True-31", "True-227"],
            ],
        ),
        (
            "model_selection.mixed_effects",
            [
                ["crossed_ml", "crossed_reml", "nested_ml", "nested_reml"],
                ["ml-crossed", "ml-nested", "reml-crossed", "reml-nested"],
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "case", ["passing", "skipped", "subset", "duplicate", "extra", "wrong_command"]
)
def test_enabled_profiles_require_every_case_once(tmp_path, method, cases, case):
    enabled = [dedicated.OPTIONAL_BACKENDS[method]]
    profiles = dedicated.optional_scientific_profiles(enabled)
    nodes = [profile["test"].replace(":", "::", 1) for profile in profiles[method]]
    results = [[(case_id, "PASSED") for case_id in group] for group in cases]
    tested = results[-1]
    if case == "subset":
        tested.pop()
    elif case == "duplicate":
        tested.append(tested[0])
    elif case == "extra":
        tested.append(("not_registered", "PASSED"))
    elif case == "skipped":
        tested[0] = (cases[-1][0], "SKIPPED")
    log = tmp_path / "execution.log"
    log.write_text(
        "".join(
            f"{node}[{node_id}] {status} [100%]\n"
            for node, rows in zip(nodes, results, strict=True)
            for node_id, status in rows
        )
    )
    data = {
        "scientific_profiles": profiles,
        "scientific_fixtures": {
            fixture: artifact(tmp_path, dedicated.ROOT / fixture)
            for profile in profiles[method]
            for fixture in profile["fixtures"]
        },
        "receipts": {
            f"python_{method}": {
                "command": [
                    "python",
                    "-m",
                    "pytest",
                    "-vv",
                    *nodes[:-1],
                    "test_other.py" if case == "wrong_command" else nodes[-1],
                ],
                "log": artifact(tmp_path, log),
            },
        },
    }
    if method == "model_selection.mixed_effects":
        profile = profiles[method][-1]
        filename, function = profile["test"].split(":")
        suite = ElementTree.Element("testsuite")
        for case_id in cases[-1]:
            test = ElementTree.SubElement(
                suite, "testcase", file=filename, name=f"{function}[{case_id}]"
            )
            props = ElementTree.SubElement(test, "properties")
            ElementTree.SubElement(props, "property", name="n4m_case", value=json.dumps({
                "label": case_id,
                "reference": {"name": "R lme4 lmer (bobyqa), vcov and summary", "language": "R", "version": "2.0.1"},
                "metrics": [{"name": "Absolute error", "value": 0.0, "tolerance": 1e-10}],
            }))
        xml = tmp_path / "measured.xml"
        ElementTree.ElementTree(suite).write(xml)
        data["receipts"][f"python_{method}"]["scientific_results"] = artifact(tmp_path, xml)
        data["scientific_measurements"] = {method: {
            profile["id"]: [
                item for measured in dedicated._witness_cases(xml)[profile["test"]]
                for item in measured["measurements"]
            ],
        }}
    if case == "passing":
        dedicated.verify_optional_scientific_profiles(tmp_path, data, enabled)
    else:
        with pytest.raises(ValueError, match="execution of scientific profile"):
            dedicated.verify_optional_scientific_profiles(tmp_path, data, enabled)


def test_enabled_profile_rejects_replaced_frozen_input(tmp_path):
    method = "model_selection.mixed_effects"
    enabled = [dedicated.OPTIONAL_BACKENDS[method]]
    profiles = dedicated.optional_scientific_profiles(enabled)
    fixture = profiles[method][0]["fixtures"][0]
    altered = tmp_path / "altered-reference.json"
    altered.write_bytes(b"[]\n")
    data = {
        "scientific_profiles": profiles,
        "scientific_fixtures": {fixture: artifact(tmp_path, altered)},
    }
    with pytest.raises(ValueError, match="fixture bytes differ"):
        dedicated.verify_optional_scientific_profiles(tmp_path, data, enabled)
