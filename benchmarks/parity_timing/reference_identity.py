"""Identify owner implementations in comparison manifests and historical columns."""

import re

_OWNER_NAME = re.compile(r"(?<![a-z0-9])(?:nirs[-_]?4[-_]?all|(?:lib)?n4m|pls4all|n4a)(?![a-z0-9])", re.IGNORECASE)
PLS_COX_NUMPY_CONTROL = "NumPy PLS-Cox calibration-only control"
SPARSE_PLS_DA_NUMPY_CONTROL = "NumPy Chun–Keles sparse SIMPLS and class argmax"
_INTERNAL_PREDICTION_CONTROLS = {
    "models.multiblock.mb_pls": {"numpy"},
    "models.multiblock.o2pls": {"numpy"},
    "models.multiblock.rosa": {"numpy"},
    "models.regularized.continuum_regression": {"numpy", "stone-brooks-1990-py"},
    "models.specialized.tensor_pls": {"numpy"},
}


def internal_prediction_control(method: str, row: dict) -> bool:
    """Recognize the in-repository prediction reconstructions used as analytical controls."""
    package = (row.get("implementationName") or row.get("name") or "").casefold()
    return ((row.get("language") or "").casefold() == "python"
            and package in _INTERNAL_PREDICTION_CONTROLS.get(method, ()))


def pls_cox_numpy_control(method: str, row: dict) -> bool:
    """Recognize the in-tree Cox adapter, including before its callable was labelled."""
    return (
        method == "models.heads.pls_cox"
        and (row.get("name") or "").casefold() == "numpy"
        and (row.get("language") or "").casefold() == "python"
        and (row.get("symbol") == PLS_COX_NUMPY_CONTROL
             or "Historical NumPy implementation for comparison on tie-free datasets." in (row.get("note") or ""))
    )


def is_owner_reference(*identifiers: str | None) -> bool:
    """Match package names, qualified symbols and serialized backend IDs."""
    return any(identifier and _OWNER_NAME.search(identifier) for identifier in identifiers)


def independent_implementation(review: dict) -> str | None:
    """Return a reviewed implementation only if it is named and outside Methods."""
    implementation = review.get("implementation")
    if isinstance(implementation, str) and implementation.strip() and not is_owner_reference(implementation):
        return implementation
    return None
