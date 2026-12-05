"""The staged selector rows publish the R or Octave identity the archive's receipt proves, and refuse an unproven one."""

import copy

import pytest

from benchmarks.cross_binding import stage_spectral_sdk_preview as stager
from benchmarks.cross_binding.tests.test_hosted_reference import (
    ALTERNATIVE,
    ALTERNATIVE_RUNTIME,
    REFERENCE,
    REFERENCE_RUNTIME,
    runtime,
)

METHOD, SCENARIO = "selection.spa", "spa_select-48x16-1089"
AXIS = [1000.0, 1007.0, 1014.0, 1021.0]
EVALUATE = {"sample_ids": ["e0", "e1"], "axis": AXIS, "axis_unit": "cm-1", "x": [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]}


def output(columns):
    return {
        "name": "selected-spectra", "sample_ids": EVALUATE["sample_ids"], "selected_columns": columns,
        "selected_axis": [AXIS[column] for column in columns], "selected_axis_unit": "cm-1",
        "values": [[row[column] for column in columns] for row in EVALUATE["x"]],
    }


def record(role, recipe, runtime_value, columns):
    return {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": role, "mode": "in-n4a", "runtime": runtime_value},
        "recipe": recipe, "dataset": {"evaluate": EVALUATE}, "datasetSha256": "d" * 64,
        "result": {"outputs": [output(columns)]}, "sha256": f"{role:0<64}"[:64],
    }


BINDING_RECIPE = copy.deepcopy(REFERENCE)
BINDING_RECIPE["pipeline"][0].update(operator="n4m.roles.SPA", operand="binding")
BINDING_RUNTIME = runtime({}, methods_version="1.6.0+abi.2.26.0")
del BINDING_RUNTIME["reference_versions"]


def stage(monkeypatch, tmp_path, reference_runtime=REFERENCE_RUNTIME, alternative_runtime=ALTERNATIVE_RUNTIME,
          alternative_columns=(0, 3)):
    records = {
        "python-binding.n4a": record("binding", BINDING_RECIPE, BINDING_RUNTIME, [0, 2]),
        "python-reference.n4a": record("reference", REFERENCE, reference_runtime, [0, 2]),
        "python-third-party-plsvarsel.n4a": record("third_party", ALTERNATIVE, alternative_runtime, list(alternative_columns)),
    }
    monkeypatch.setattr(stager, "read_archive", lambda path, sdk, node: records[path.name])
    case = {
        "id": SCENARIO,
        "runs": [{"id": "python-third-party-plsvarsel", "role": "third_party", "mode": "in-n4a",
                  "archive": f"{SCENARIO}/python-third-party-plsvarsel.n4a", "runtime": alternative_runtime}],
        "comparisons": [{"different_columns": [], "membership_differences": 0, "passed": True},
                        {"route": "python-third-party-plsvarsel", "status": "informational",
                         "different_columns": sorted(set(alternative_columns) ^ {0, 2})}],
    }
    return stager.selection_pair(tmp_path, METHOD, case, None, "node")


def test_the_staged_reference_is_the_r_package_the_receipt_proves(monkeypatch, tmp_path):
    scenario, case = stage(monkeypatch, tmp_path)
    reference = scenario["reference"]
    assert (reference["name"], reference["language"], reference["version"]) == ("pls", "R", "2.8-5")
    # The harness class is the selection policy; the external callable is the pls primitive it calls.
    assert (reference["symbol"], reference["displaySymbol"]) == ("_SpaPathPlsReference", "pls::simpls.fit")
    assert reference["note"].startswith("nirs4all 1.4.15 · R 4.3.3 via Python 3.11.15. pls::simpls.fit is the fit primitive")
    assert (reference["implementationScope"], reference["adaptedPolicy"]) == ("adapted-primitive", "_SpaPathPlsReference")
    assert "statement" not in reference and "not a raw R implementation of the selector" in reference["note"]
    # The binding is the Python SDK's own owner call and keeps its Python identity.
    assert (scenario["native"]["language"], scenario["native"]["name"]) == ("Python", "n4m (Python SDK)")
    assert scenario["status"] == "pass" and case["comparison"]["value"] == 0


def test_the_staged_alternative_keeps_its_callable_language_version_warning_and_delta(monkeypatch, tmp_path):
    scenario, case = stage(monkeypatch, tmp_path)
    (library,) = scenario["libraries"]
    assert (library["name"], library["symbol"], library["language"], library["version"]) == (
        "plsVarSel", "plsVarSel::spa_pls", "R", "0.10.0")
    assert library["externalWarning"] is True and library["referenceCheck"] == "informational"
    assert library["referenceDelta"] == {"metric": "Different selected columns", "value": 2}
    assert "canonical R pls procedure" in library["note"]
    assert case["libraryArchives"][0]["label"] == "plsVarSel SDK archive"


def test_a_scenario_with_the_same_columns_stays_a_measured_zero_and_an_unqualified_algorithm(monkeypatch, tmp_path):
    scenario, _ = stage(monkeypatch, tmp_path, alternative_columns=(0, 2))
    (library,) = scenario["libraries"]
    assert library["referenceDelta"] == {"metric": "Different selected columns", "value": 0}
    assert (library["referenceCheck"], library["externalWarning"]) == ("informational", True)
    assert (library["implementationScope"], library["algorithmEquivalence"]) == ("whole-method", "not qualified")
    assert "Observed on this scenario: the same selected columns as the canonical procedure (0 differ)" in library["note"]
    assert "Stock SPA uses Monte Carlo subsampling" in library["note"]
    # The same alternative on a scenario where columns differ keeps exactly the declared message and no observation.
    differing, _ = stage(monkeypatch, tmp_path)
    assert "Observed on this scenario" not in differing["libraries"][0]["note"]
    assert differing["libraries"][0]["algorithmEquivalence"] == "not qualified"


@pytest.mark.parametrize("versions,reason", [
    ({"scipy": "1.17.1", "pls": "2.8-5"}, "does not record R and pls"),
    ({"R": "4.3.3", "mdatools": "0.15.0"}, "does not record R and pls"),
])
def test_a_reference_receipt_that_does_not_prove_r_pls_is_refused(monkeypatch, tmp_path, versions, reason):
    with pytest.raises(ValueError, match=reason):
        stage(monkeypatch, tmp_path, reference_runtime=runtime(versions))


@pytest.mark.parametrize("versions", [{"R": "4.3.3", "plsVarSel": "0.11.0"}, {"Octave": "10.3.0", "plsVarSel": "0.10.0"}])
def test_an_alternative_receipt_that_differs_from_the_declared_runtime_is_refused(monkeypatch, tmp_path, versions):
    with pytest.raises(ValueError, match="selection.spa/spa_select-48x16-1089"):
        stage(monkeypatch, tmp_path, alternative_runtime=runtime(versions, alternative="plsvarsel"))
