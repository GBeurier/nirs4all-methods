"""Reviewed numerical limits for specific qualification scenarios."""

BEADS_ID = "preprocessing.baselines.beads"
BEADS_NATIVE_SCENARIO = f"live-spectral/{BEADS_ID}/uniform/beads"
BEADS_INPUT_SHA256 = {
    "gaussian": "ce38d1bec6d5382f95fc72465c59d9ed3c12d1371c2342a894f7c0f4a2067dd0",
    "laplace": "c33355685cad47c0e4901d2b5386347c41043b34087d789741e4f6ab05d94259",
    "uniform": "411940730e2e6eacf2c4bbb51fadbeb90cd6b96f2cd4708f7778faa0eebb0f50",
}


def native_numerical_limit(row: dict) -> str | None:
    """Recognize the measured instability in the authored BEADS normal-equation solve."""
    scenario = row.get("scenario", {})
    if (row.get("method") != BEADS_ID or row.get("status") != "fail"
            or scenario.get("id") != BEADS_NATIVE_SCENARIO
            or scenario.get("inputs", {}).get("X", {}).get("sha256")
            != BEADS_INPUT_SHA256["uniform"]):
        return None
    failed = [edge for edge in row["comparisons"]
              if edge["left"] != "pybaselines" and edge["status"] != "pass"]
    if len(failed) != 1:
        return None
    edge = failed[0]
    if ((edge["left"], edge["right"], edge["output"], edge["status"])
            != ("native_c_abi", "spectral_reference", "output", "divergence")
            or not 0 < edge["max_absolute_delta"] <= 0.0014):
        return None
    return "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."

SDK_LIMITS = {
    (BEADS_ID, "authors-toolbox-uniform"): (
        "f6b33c10108aae632fa3b93a1d8f494096642ec8efecf7af282055aefe4cec90",
        "BEADS toolbox.beads", {"octave": "10.3.0", "beads_toolbox": "2014-10-29"},
        {"lam_0": 0.15, "lam_1": 0.5, "lam_2": 0.5, "max_iter": 29, "tol": 0},
        {}, 1e-6, 0.001,
        "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study.",
    ),
    ("preprocessing.baselines.airpls", "pls-normal-tall-v1"): (
        "3992d48fd42e190aaa5bc8732f824b48854026350baa8f6917e0d7391f32cb1e",
        "pybaselines.Baseline.airpls", {"pybaselines": "1.2.1", "scipy": "1.17.1"},
        {"lam": 4000, "max_iter": 50, "tol": 0.001},
        {"lam": 4000, "max_iter": 50, "tol": 0.001, "diff_order": 2, "normalize_weights": False},
        5e-7, 0.094,
        "Roundoff changes the reference stopping iteration on a spectrum with two zero residuals. See the AirPLS precision study.",
    ),
}
