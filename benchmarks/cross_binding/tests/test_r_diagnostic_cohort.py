"""Check the R SDK diagnostic cohort protocol without running SDK hosts."""

import re

import numpy as np
import pytest

from benchmarks.cross_binding import sdk_diagnostic_profiles
from benchmarks.cross_binding.run_r_diagnostic_cohort import (
    DRIVER,
    EXCLUDED,
    ROUTED,
    effective_input_audit,
    r_values,
    tensor,
    typed_output,
)

PREFLIGHT = {
    "summary", "repeatability", "noise_proxy", "grouped_snv", "neighbors_and_contrast",
    "tolerance_pairs", "factor_association", "pca_resolved", "tree_shap",
}


def driver_branches(function: str) -> set[str]:
    """Quoted switch labels of one R adapter function."""
    source = DRIVER.read_text()
    body = re.search(rf"^{function} <- function.*?^}}$", source, re.DOTALL | re.MULTILINE)
    return set(re.findall(r'^\s+"([\w.]+)" = ', body.group(0), re.MULTILINE))


def test_every_routed_operation_has_an_r_adapter_and_declared_reference():
    source = DRIVER.read_text()
    table = re.search(r"^procedure_fields <- list\((.*?)\n\n", source, re.DOTALL | re.MULTILINE)
    procedures = set(re.findall(r'^\s+"([\w.]+)" = ', table.group(1), re.MULTILINE))
    binding = driver_branches("binding_packed") | procedures | {"diagnostics.local_density"}
    preflight = driver_branches("preflight_fields") | {"tree_shap"}
    references = driver_branches("reference_packed")
    for entry, (_, reference) in ROUTED.items():
        assert entry in (preflight if entry in PREFLIGHT else binding), entry
        assert (reference is not None) == (entry in references), entry
    assert not {entry for entry, _ in EXCLUDED} - set(ROUTED) - {
        "diagnostics.adjusted_rand_index", "diagnostics.cluster_jaccard_matrix",
        "diagnostics.factor_association_exact",
    }


def test_r_values_keep_missing_and_infinite_values_distinct():
    decoded = r_values([1.5, None, "inf", "-inf", 0, "-0.0"])
    assert decoded[0] == 1.5 and np.isnan(decoded[1])
    assert decoded[2] == np.inf and decoded[3] == -np.inf
    assert not np.signbit(decoded[4]) and np.signbit(decoded[5])


def test_extended_outputs_use_the_python_field_layout_and_integer_types():
    profile = sdk_diagnostic_profiles.profiles()[
        "diagnostics.pls_diagnostics", "rank-one-seed-314"
    ]
    n = len(profile.x)
    packed = [0.25] * (3 * n) + [1, 1, 5, 0]
    output = typed_output("extended", profile.method, profile.label, {"packed": packed})
    assert output["comparison_tolerance"] == profile.tolerance
    assert output["fields"]["t2"] == tensor(np.full(n, 0.25))
    assert output["fields"]["n_features"] == {"dtype": "int64", "shape": [], "values": [5]}
    with pytest.raises(AssertionError):
        typed_output("extended", profile.method, profile.label,
                     {"packed": packed[:-1] + [0.5]})


def inputs():
    return {
        "fit": {
            "sample_ids": ["a", "b", "c"],
            "x": tensor(np.array([[1.0, -0.0], [2.0, 3.0], [4.0, 5.0]]), input_data=True),
        },
        "auxiliary": {"target": tensor(np.array([0.1, 0.2, 0.3]), input_data=True)},
    }


def observed(**changes):
    return {
        "fit_ids": ["a", "b", "c"],
        "fit_feature_names": ["0", "1"],
        "fit_x": [[1.0, -0.0], [2.0, 3.0], [4.0, 5.0]],
        "fit_y": [0.1, 0.2, 0.3],
        "fitted_state_retained": False,
        **changes,
    }


def test_effective_input_audit_requires_exact_rows_identities_axis_and_target():
    assert effective_input_audit(inputs(), "target", observed())["passed"]
    failures = {
        "fit_identities_in_order": observed(fit_ids=["b", "a", "c"]),
        "fit_feature_axis_is_column_index": observed(fit_feature_names=["1", "2"]),
        "fit_rows_bitwise_equal": observed(fit_x=[[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]]),
        "sdk_target_bitwise_equal": observed(fit_y=[0.0, 1.0, 2.0]),
        "no_fitted_state_retained": observed(fitted_state_retained=True),
    }
    for check, observation in failures.items():
        audit = effective_input_audit(inputs(), "target", observation)
        assert not audit["passed"] and audit[check] is False, check
    placeholder = effective_input_audit(inputs(), "row_index", observed(fit_y=[0, 1, 2]))
    assert placeholder["passed"]
