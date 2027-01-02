# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Resolved parameters of conditionally active methods recreate them in every host.

A binding that copies every resolved parameter explicitly (``get_params`` after
an N4ME import, or a constructor that writes every default) must be accepted by
the owner: an inactive parameter at its default is valid. Python and R pass the
same explicit parameter sets to the C ABI.
"""

import json
import os
import shutil
import subprocess

import pytest
from n4m import roles
from n4m.roles._base import _Context, lib


def _validates(cls, values: dict) -> bool:
    estimator = cls()
    for name in cls._param_types:
        setattr(estimator, name, values.get(name))
    with _Context() as ctx:
        try:
            params = estimator._native_params(ctx)
        except Exception:  # noqa: BLE001 - the owner refusal is the observation
            return False
    lib.n4m_params_destroy(params)
    return True


def _cases() -> list[tuple[str, dict]]:
    """Explicit default parameter sets, one per enum choice that validates."""
    cases = []
    for method in roles.manifest()["methods"]:
        conditional = [p for p in method["params"] if p.get("active_when")]
        if not conditional:
            continue
        cls = roles.method_class(method["method_id"])
        # Required integers must respect the declared lower bound; a required array holds one value.
        required = {
            p["name"]: max(1, p.get("min") or 1) if p["type"] == "int" else [1.0]
            for p in method["params"]
            if p.get("default") is None and p["type"] in ("int", "double_array")
        }
        defaults = {
            p["name"]: p["default"] for p in method["params"] if p.get("default") is not None
        }
        for control in sorted({p["active_when"]["parameter"] for p in conditional}):
            spec = next(p for p in method["params"] if p["name"] == control)
            for choice in spec["choices"]:
                if not _validates(cls, {**required, control: choice}):
                    continue
                cases.append(
                    (method["method_id"], {**defaults, **required, control: choice})
                )
    return cases


CASES = _cases()


def test_every_conditional_method_and_choice_is_covered():
    methods = {method for method, _ in CASES}
    expected = {
        m["method_id"]
        for m in roles.manifest()["methods"]
        if any(p.get("active_when") for p in m["params"])
    }
    assert methods == expected
    assert methods


@pytest.mark.parametrize(("method", "values"), CASES, ids=lambda v: str(v)[:60])
def test_python_accepts_explicit_resolved_parameters(method, values):
    assert _validates(roles.method_class(method), values)


def test_r_accepts_the_same_explicit_parameters():
    r_libs = os.environ.get("N4M_R_LIBS")
    rscript = os.environ.get("N4M_RSCRIPT") or shutil.which("Rscript")
    if not r_libs or not rscript:
        pytest.skip("set N4M_R_LIBS and provide Rscript for the R host")
    script = r"""
cases <- jsonlite::fromJSON(paste(readLines("stdin", warn = FALSE), collapse = ""),
                            simplifyVector = FALSE)
refused <- character()
for (case in cases) {
  params <- lapply(case$values, function(value)
    if (is.list(value)) unlist(value) else value)
  ok <- tryCatch({
    # Procedures cannot be pipeline steps. The width query builds the same native
    # parameters and accepts all roles, including those with unknown output width.
    n4m::n4m_output_columns(list(method_id = case$method, params = params), 32L)
    TRUE
  }, error = function(e) {
    refused <<- c(refused, paste(case$method, conditionMessage(e)))
    FALSE
  })
}
cat(as.character(jsonlite::toJSON(refused)))
"""
    request = [{"method": method, "values": values} for method, values in CASES]
    result = subprocess.run(
        [rscript, "--vanilla", "-e", script],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, "R_LIBS": r_libs},
    )
    assert json.loads(result.stdout) == []
