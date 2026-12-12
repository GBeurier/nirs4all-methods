"""Reviewed numerical limits for specific qualification scenarios."""

BEADS_ID = "preprocessing.baselines.beads"
BEADS_NATIVE_SCENARIO = f"live-spectral/{BEADS_ID}/uniform/beads"
BEADS_INPUT_SHA256 = {
    "gaussian": "ce38d1bec6d5382f95fc72465c59d9ed3c12d1371c2342a894f7c0f4a2067dd0",
    "laplace": "c33355685cad47c0e4901d2b5386347c41043b34087d789741e4f6ab05d94259",
    "uniform": "411940730e2e6eacf2c4bbb51fadbeb90cd6b96f2cd4708f7778faa0eebb0f50",
}

# The configuration that docs/parity/beads_solver_sensitivity.md measured. A receipt is recognized as that limit
# only when its parameters, tolerance, reference and third-party environments all equal these values. The recognizers
# never relax a tolerance and never change a verdict: they only decide whether a *measured* failure may point to the
# study. Equality with spectral_live_evidence.BEADS_* is asserted by the unit tests (importing it here would be circular).
BEADS_LIMIT_NOTE = "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."
BEADS_PARAMS = {"lam_0": 0.15, "lam_1": 0.5, "lam_2": 0.5, "max_iter": 29, "tol": 0.0}
BEADS_TOLERANCE = (1e-7, 1e-6)
BEADS_TOOLBOX_SHA256 = "e4536acb5586e9874e17ad3254c4a5d278725669db4f8da84775ff83609cf8f5"
BEADS_REFERENCE_VERSIONS = {"Octave": "10.3.0", "BEADS toolbox": "2014-10-29"}
BEADS_PYBASELINES_VERSIONS = {"pybaselines": "1.2.1", "numpy": "2.5.5", "scipy": "1.18.1"}
BEADS_NATIVE_DELTA_LIMIT = 0.0014          # documented 1.31e-3
BEADS_PYBASELINES_DELTA_LIMIT = 0.0017     # documented 1.63e-3
BEADS_PYBASELINES_NOTE = (
    "External warning: pybaselines 1.2.1 solves the same weighted normal equations with SciPy spsolve. "
    "On this uniform spectrum their conditioning amplifies rounding, so the difference from the authors' "
    "Octave result is a documented numerical limit and leaves the n4m verdict unchanged. See the BEADS solver study."
)


def _beads_uniform_edges(row: dict) -> dict | None:
    """Return the comparison edges of the documented uniform BEADS cell, or None for any other cell."""
    scenario = row.get("scenario", {})
    reference = row.get("operands", {}).get("spectral_reference", {})
    if (row.get("method") != BEADS_ID or scenario.get("id") != BEADS_NATIVE_SCENARIO
            or scenario.get("inputs", {}).get("X", {}).get("sha256") != BEADS_INPUT_SHA256["uniform"]
            or scenario.get("parameters") != BEADS_PARAMS
            or reference.get("symbol") != "BEADS toolbox.beads" or reference.get("status") != "measured"
            or reference.get("source_sha256") != BEADS_TOOLBOX_SHA256
            or reference.get("versions") != BEADS_REFERENCE_VERSIONS):
        return None
    return {(edge["left"], edge["right"], edge["output"]): edge for edge in row.get("comparisons", ())}


def _documented_divergence(edge: dict | None, bound: float) -> bool:
    return bool(edge and edge["status"] == "divergence" and (edge["rtol"], edge["atol"]) == BEADS_TOLERANCE
                and 0 < edge["max_absolute_delta"] <= bound)


def native_numerical_limit(row: dict) -> str | None:
    """Recognize the measured instability in the authored BEADS normal-equation solve."""
    edges = _beads_uniform_edges(row)
    if edges is None or row.get("status") != "fail":
        return None
    failed = [edge for edge in row["comparisons"]
              if edge["left"] != "pybaselines" and edge["status"] != "pass"]
    if (len(failed) != 1
            or (failed[0]["left"], failed[0]["right"], failed[0]["output"])
            != ("native_c_abi", "spectral_reference", "output")
            or not _documented_divergence(failed[0], BEADS_NATIVE_DELTA_LIMIT)):
        return None
    return BEADS_LIMIT_NOTE


def pybaselines_numerical_limit(row: dict) -> str | None:
    """Recognize pybaselines' own departure from the authored solver on the documented uniform cell.

    The returned text equals the n4m note: the sensitivity is a property of the authored reference solve, and the
    release matrix accepts a library row only when its limit equals the scenario's.
    """
    edges = _beads_uniform_edges(row)
    third = row.get("operands", {}).get("pybaselines", {})
    if (edges is None or third.get("status") != "measured" or third.get("symbol") != "pybaselines.Baseline.beads"
            or third.get("versions") != BEADS_PYBASELINES_VERSIONS):
        return None
    if not _documented_divergence(edges.get(("pybaselines", "spectral_reference", "output")),
                                  BEADS_PYBASELINES_DELTA_LIMIT):
        return None
    return BEADS_LIMIT_NOTE


def library_numerical_limit(row: dict, operand: str) -> tuple[str, str] | None:
    """Return (reviewed limit, readable external warning) when a third-party operand matches a documented limit."""
    if operand == "pybaselines" and (limit := pybaselines_numerical_limit(row)):
        return limit, BEADS_PYBASELINES_NOTE
    return None

SDK_LIMITS = {
    (BEADS_ID, "authors-toolbox-uniform"): (
        "f6b33c10108aae632fa3b93a1d8f494096642ec8efecf7af282055aefe4cec90",
        "BEADS toolbox.beads", ({"octave": "10.3.0", "beads_toolbox": "2014-10-29"},),
        {"lam_0": 0.15, "lam_1": 0.5, "lam_2": 0.5, "max_iter": 29, "tol": 0},
        {}, 1e-6, 0.001, BEADS_LIMIT_NOTE,
    ),
    ("preprocessing.baselines.airpls", "pls-normal-tall-v1"): (
        "3992d48fd42e190aaa5bc8732f824b48854026350baa8f6917e0d7391f32cb1e",
        "pybaselines.Baseline.airpls", (
            {"pybaselines": "1.2.1", "scipy": "1.17.1"},
            {"pybaselines": "1.2.1", "scipy": "1.18.1", "numpy": "2.5.5", "python": "3.14.3"},
        ),
        # The native paper-rule option (no edge weights), as pybaselines.
        {"lam": 4000, "max_iter": 50, "tol": 0.001, "edge_fraction": 0.0, "edge_weight": 0.0},
        {"lam": 4000, "max_iter": 50, "tol": 0.001, "diff_order": 2, "normalize_weights": False},
        5e-7, 0.094,
        "Roundoff changes the reference stopping iteration on a spectrum with two zero residuals. See the AirPLS precision study.",
    ),
    ("preprocessing.signal_conversion.to_absorbance", "pls-normal-tall-v1-percent"): (
        "1832237f177638bbbf75a060c69b4c79e8bda7a3301d2887eb403602d00a9f01",
        "astropy.units dimensionless to dex", ({"astropy": "8.0.3", "numpy": "2.5.5", "python": "3.14.3"},),
        {"is_percent": True, "epsilon": 0.15, "clip_negative": True},
        {"is_percent": True, "epsilon": 0.15}, 5e-7, 0.086338,
        "The Methods transmittance floor affects four cells below 15%. Astropy Dex has no floor. "
        "Applying the same floor before the Astropy conversion reproduces every Methods value at the stored precision.",
    ),
}
