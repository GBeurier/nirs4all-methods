"""The operation declarations of ``selection.interval`` agree with the catalog, the role generator, the selector runner,
the stager and the real executed archives."""

import os
import re
from pathlib import Path

import pytest

from benchmarks.cross_binding.method_operations import (
    AREA_NORMALIZATION,
    COMPARATORS,
    DIAGNOSTIC_PROTOCOL,
    ENCODING,
    FEATURE_PROTOCOL,
    NORMALIZE,
    OPERATIONS,
    PREFLIGHT,
    SELECTION_PROTOCOL,
    SO_PLS,
    SPECTRAL_PROTOCOL,
    describe,
    excused,
    proven_operation,
    role_method,
)

REPO = Path(__file__).resolve().parents[3]
METHOD = "selection.interval"
GENERATOR, SELECT = OPERATIONS[METHOD]["interval_generator"], OPERATIONS[METHOD]["interval_select"]
PRIMARY = {"execution": "sdk_pipeline", "role": "binding", "method": METHOD, "path": "p.n4a", "sha256": "0" * 64}
ARCHIVE_ROOT = os.environ.get("N4M_INTERVAL_ARCHIVES")
ARCHIVES = Path(ARCHIVE_ROOT) if ARCHIVE_ROOT else None


def test_the_two_operations_partition_the_catalog_abi_of_the_method():
    yaml = pytest.importorskip("yaml")
    catalog = yaml.safe_load((REPO / "catalog" / "methods" / "selection.interval.yaml").read_text())
    declared = set(GENERATOR["abi"]) | set(SELECT["abi"])
    assert catalog["method_id"] == METHOD
    assert declared == set(catalog["abi_symbols"]) == set(catalog["c_surface"])
    assert len(declared) == len(GENERATOR["abi"]) + len(SELECT["abi"])  # disjoint
    assert all(symbol.startswith("n4m_feature_selection_interval_generator_") for symbol in GENERATOR["abi"])
    assert SELECT["abi"] == ("n4m_feature_selection_interval_select",)


def test_preflight_svd_applies_only_to_a_proven_pca_scope():
    primary = {**PRIMARY, "method": PREFLIGHT}

    def evidence(entry):
        return {"profile": DIAGNOSTIC_PROTOCOL, "pipeline": [OPERATIONS[PREFLIGHT][entry]["step"]]}

    pca = proven_operation(PREFLIGHT, DIAGNOSTIC_PROTOCOL, primary, evidence("pca_resolved"))
    assert pca["name"] == "pca_resolved" and excused(PREFLIGHT, "python:numpy", pca) is None

    repeatability = proven_operation(PREFLIGHT, DIAGNOSTIC_PROTOCOL, primary, evidence("repeatability"))
    boundary = excused(PREFLIGHT, "python:numpy", repeatability)
    assert boundary["comparator"] == "numpy.linalg.svd" and boundary["reason"] == "not_applicable"
    assert boundary["proof"]["step"]["entry"] == "repeatability"
    unproven = proven_operation(PREFLIGHT, FEATURE_PROTOCOL, primary, evidence("repeatability"))
    assert excused(PREFLIGHT, "python:numpy", unproven) is None


def test_scipy_trapezoid_does_not_count_as_an_alternative_for_either_area_sum():
    primary = {**PRIMARY, "method": AREA_NORMALIZATION}
    step = {"id": "transform", "operator": "n4m.roles.AreaNormalization"}
    for mode in ("sum", "abs_sum", "trapz", "unknown"):
        recipe = {"pipeline": [{**step, "params": {"method": mode}}]}
        operation = proven_operation(AREA_NORMALIZATION, SPECTRAL_PROTOCOL, primary, recipe)
        excuse = excused(AREA_NORMALIZATION, "python:scipy", operation)
        assert bool(excuse) == (mode in ("sum", "abs_sum"))
        if excuse:
            assert excuse["proof"]["step"]["params"] == {"method": mode}
        assert excused(AREA_NORMALIZATION, "python:numpy", operation) is None


@pytest.mark.parametrize(("method", "yes", "no", "party"), [
    (NORMALIZE, "calibration_minmax", "calibration_column_l2", "python:scikit-learn"),
    (ENCODING, "gcu", "lvse", "python:scikit-learn"),
    (ENCODING, "lvse", "gcu", "python:numpy"),
    (SO_PLS, "heldout_predict", "calibration_fitted", "python:numpy"),
])
def test_distinct_observables_have_their_own_third_party_obligations(method, yes, no, party):
    primary = {**PRIMARY, "method": method}
    for name in (yes, no):
        declaration = OPERATIONS[method][name]
        recipe = {"pipeline": [declaration["step"]]}
        operation = proven_operation(method, declaration["protocol"], primary, recipe)
        assert operation["name"] == name
        assert bool(excused(method, party, operation)) == (name == no)
        unknown = proven_operation(method, "unrecognized-protocol", primary, recipe)
        assert excused(method, party, unknown) is None


def test_the_generator_recipe_step_is_the_python_role_the_catalog_method_generates():
    from scripts.generate_python_roles import CLASS_NAMES

    assert GENERATOR["step"]["operator"] == f"n4m.roles.{CLASS_NAMES[METHOD]}"
    roles = (REPO / "bindings" / "python" / "src" / "n4m" / "roles" / "_generated.py").read_text()
    assert re.search(rf"^class {CLASS_NAMES[METHOD]}\b", roles, re.MULTILINE)


def test_the_select_recipe_step_and_profile_are_the_selector_runners():
    runner = pytest.importorskip("benchmarks.cross_binding.run_selector_qualification")
    hosted = pytest.importorskip("benchmarks.cross_binding.hosted_reference")
    assert SELECT["step"]["operator"] == runner.INTERVAL_OPERATOR
    assert SELECT["step"]["method"] == runner.INTERVAL_METHOD == METHOD
    assert SELECT["profile"] == SELECT["protocol"] == runner.PROFILE == hosted.PROFILE == SELECTION_PROTOCOL


def test_each_operation_names_the_generic_role_that_runs_it_and_the_catalog_declares_that_role():
    yaml = pytest.importorskip("yaml")
    cards = {name: yaml.safe_load((REPO / "catalog" / "methods" / f"{name}.yaml").read_text())
             for name in ("selection.interval", "selection.interval_select")}
    assert GENERATOR["role_method"] == "selection.interval" and SELECT["role_method"] == "selection.interval_select"
    generator, selector = (cards[GENERATOR["role_method"]]["estimator"], cards[SELECT["role_method"]]["estimator"])
    assert generator["roles"] == "[transformer]" and selector["roles"] == "[selector]"
    # The operation's own parameters are the role's parameters, so the archived operands go to it verbatim.
    assert {"interval_width", "interval_step", "n_components"} <= {param["name"] for param in selector["params"]}
    assert selector["inputs"]["y"] == "required" and selector["inputs"]["fold_ids"] == "optional"
    # Only the card of the generator owns the symbols; the selector role is role-only and declares none.
    assert cards["selection.interval_select"]["abi_symbols"] == [] and cards["selection.interval_select"]["c_surface"] == "none"
    assert set(SELECT["abi"]) <= set(cards["selection.interval"]["abi_symbols"])


def test_the_role_of_an_archived_step_is_that_of_its_exact_operation():
    assert role_method(METHOD, dict(SELECT["step"])) == "selection.interval_select"
    assert role_method(METHOD, {**SELECT["step"], "params": {"interval_width": 4}}) == "selection.interval_select"
    assert role_method(METHOD, dict(GENERATOR["step"])) == "selection.interval"
    # A step that is the exact step of no operation, or a Method id with no operations, keeps the Method id.
    assert role_method(METHOD, {**SELECT["step"], "operator": "n4m.feature_selection.Selector(other)"}) == METHOD
    assert role_method(METHOD, {}) == METHOD
    assert role_method("selection.cars", dict(SELECT["step"])) == "selection.cars"
    assert {role["role_method"] for role in describe()[METHOD]["operations"].values()} == {
        "selection.interval", "selection.interval_select"}


def test_the_rust_harness_maps_each_grouped_operation_to_the_same_generic_role():
    source = (REPO / "benchmarks" / "cross_binding" / "rust_pls_qualification" / "src" / "main.rs").read_text()
    table = re.search(r"const OPERATION_ROLES: [^=]*= &\[(.*?)\];", source, re.DOTALL).group(1)
    rows = set(re.findall(r'"([^"]+)",\s*"([^"]+)",\s*"([^"]+)",?', table))
    expected = {(method, operation["step"]["operator"], operation["role_method"])
                for method, operations in OPERATIONS.items() for operation in operations.values()
                if operation["role_method"] != method}
    assert rows == expected == {(METHOD, SELECT["step"]["operator"], "selection.interval_select")}


def test_the_feature_output_protocol_is_the_one_the_stager_gives_a_feature_output_scope():
    source = (REPO / "benchmarks" / "cross_binding" / "stage_spectral_sdk_preview.py").read_text()
    assert f'protocol = "{FEATURE_PROTOCOL}"' in source


def test_each_comparator_is_a_native_obligation_of_the_method_and_names_a_declared_operation():
    from scripts.sdk_release_matrix import package_id

    selector = pytest.importorskip("benchmarks.cross_binding.selector_library_evidence")
    _, stock_callable, host, _ = selector.ALTERNATIVES[METHOD]["mdatools"]
    assert (package_id(stock_callable, host), stock_callable) == ("r:mdatools", COMPARATORS[METHOD]["r:mdatools"]["callable"])
    assert package_id(COMPARATORS[METHOD]["r:pls"]["callable"], "R") == "r:pls"
    for key, row in COMPARATORS[METHOD].items():
        assert package_id(row["callable"], key.split(":", 1)[0]) == key
        assert set(row["operations"]) <= set(OPERATIONS[METHOD])
    assert {key for key, row in COMPARATORS[METHOD].items() if "interval_generator" in row["operations"]} == {
        "python:numpy",
    }


def test_the_generator_scope_is_proven_by_its_exact_step_and_its_own_protocol_only():
    step = {"id": "transform", "operator": "n4m.roles.IntervalGenerator", "params": {"interval_size": 7, "step": 0}}
    proven = proven_operation(METHOD, FEATURE_PROTOCOL, PRIMARY, {"pipeline": [step]})
    assert proven["name"] == "interval_generator" and proven["proof"]["step"] == GENERATOR["step"]
    assert excused(METHOD, "r:mdatools", proven)["supported_operations"] == ["interval_select"]
    for recipe, protocol in (({"pipeline": [{**step, "operator": "n4m.roles.IntervalGenerator "}]}, FEATURE_PROTOCOL),
                             ({"pipeline": [{**step, "id": "x"}]}, FEATURE_PROTOCOL),
                             ({"pipeline": "transform"}, FEATURE_PROTOCOL),
                             ({"pipeline": [step]}, SELECTION_PROTOCOL),
                             ({"pipeline": [step]}, None),
                             ({}, FEATURE_PROTOCOL), (None, FEATURE_PROTOCOL)):
        assert proven_operation(METHOD, protocol, PRIMARY, recipe)["name"] is None, (recipe, protocol)
    assert proven_operation(METHOD, FEATURE_PROTOCOL, None, {"pipeline": [step]})["name"] is None
    for change in ({"execution": "archive_only"}, {"role": "reference"}, {"method": "selection.bipls"}):
        assert proven_operation(METHOD, FEATURE_PROTOCOL, {**PRIMARY, **change}, {"pipeline": [step]})["name"] is None


def test_the_select_scope_needs_its_profile_beside_the_exact_step():
    recipe = {"language": "python", "profile": SELECTION_PROTOCOL, "pipeline": [dict(SELECT["step"])]}
    assert proven_operation(METHOD, SELECTION_PROTOCOL, PRIMARY, recipe)["name"] == "interval_select"
    assert proven_operation(METHOD, SELECTION_PROTOCOL, PRIMARY, {**recipe, "profile": None})["name"] is None
    assert proven_operation(METHOD, SELECTION_PROTOCOL, PRIMARY, {"pipeline": recipe["pipeline"]})["name"] is None
    assert proven_operation(METHOD, FEATURE_PROTOCOL, PRIMARY, recipe)["name"] is None
    both = {**recipe, "pipeline": [*recipe["pipeline"], dict(GENERATOR["step"])]}
    assert proven_operation(METHOD, SELECTION_PROTOCOL, PRIMARY, both)["name"] is None
    # The selector keeps every comparator it owes.
    selector = proven_operation(METHOD, SELECTION_PROTOCOL, PRIMARY, recipe)
    assert {key for key in COMPARATORS[METHOD] if excused(METHOD, key, selector)} == {"python:numpy"}


def test_the_published_boundary_and_the_protocol_document_describe_both_operations_and_each_comparator():
    boundary = describe()[METHOD]
    document = (REPO / "parity" / "SCIENTIFIC_QUALIFICATION.md").read_text()
    section = document[document.index("#### Operations of one Method id"):]
    section = section[:section.index("\n### ")] if "\n### " in section else section
    for name, operation in boundary["operations"].items():
        assert f"`{name}`" in section and operation["protocol"] in section
    for row in boundary["comparators"].values():
        assert f"`{row['callable']}`" in section
    assert "n4m_feature_selection_interval_select" in section and "n4m_feature_selection_interval_generator_*" in section
    assert "n4m.roles.IntervalGenerator" in section and "missing_not_applicable" in section


def read_real(scope, role):
    """Read a real executed archive through the matrix's own reader, with its manifest digests verified."""
    from scripts.sdk_release_matrix import Archives

    assert ARCHIVES is not None and ARCHIVES.is_dir()
    archives = Archives(ARCHIVES.parent, {}, None)
    path = f"{METHOD}/{scope}/{role}.n4a"
    record = archives.read(path, METHOD)
    assert archives.errors == [] and record is not None
    return record, archives.recipe(path)


TRANSFORM_SCOPES = [f"{base}-v1-{variant}" for variant in ("interval7-step0", "interval9-step5")
                    for base in ("pls-normal-tall", "pls-reflectance-wide", "pcr-heavy-square")]
SELECTOR_SCOPES = ["interval_select-48x16-1089", "interval_select-58x20-1193"]


@pytest.mark.skipif(ARCHIVES is None, reason="N4M_INTERVAL_ARCHIVES is unset")
def test_the_six_real_transform_scopes_prove_the_generator_and_the_two_selector_scopes_prove_the_selector():
    for scope in TRANSFORM_SCOPES:
        record, recipe = read_real(scope, "python-binding")
        proven = proven_operation(METHOD, FEATURE_PROTOCOL, record, recipe)
        assert proven["name"] == "interval_generator", (scope, proven)
        assert proven["proof"]["archive_sha256"] == record["sha256"]
        assert all(excused(METHOD, key, proven) for key in COMPARATORS[METHOD]), scope
    for scope in SELECTOR_SCOPES:
        record, recipe = read_real(scope, "python-binding")
        proven = proven_operation(METHOD, SELECTION_PROTOCOL, record, recipe)
        assert proven["name"] == "interval_select", (scope, proven)
        assert not any(excused(METHOD, key, proven) for key in COMPARATORS[METHOD]), scope


@pytest.mark.skipif(ARCHIVES is None, reason="N4M_INTERVAL_ARCHIVES is unset")
def test_a_real_archive_is_not_taken_for_the_other_operation_or_for_a_comparator_archive():
    """The same real archives under the other operation's protocol, and the reference archives, prove nothing."""
    for scope in TRANSFORM_SCOPES:
        record, recipe = read_real(scope, "python-binding")
        assert proven_operation(METHOD, SELECTION_PROTOCOL, record, recipe)["name"] is None
        reference, reference_recipe = read_real(scope, "python-reference")
        assert proven_operation(METHOD, FEATURE_PROTOCOL, reference, reference_recipe)["name"] is None
    for scope in SELECTOR_SCOPES:
        record, recipe = read_real(scope, "python-binding")
        assert proven_operation(METHOD, FEATURE_PROTOCOL, record, recipe)["name"] is None
        reference, reference_recipe = read_real(scope, "python-reference")
        assert proven_operation(METHOD, SELECTION_PROTOCOL, reference, reference_recipe)["name"] is None
