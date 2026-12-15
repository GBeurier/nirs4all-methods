"""One published parity status per method, derived by a written rule from the campaign.

Rule, applied to every comparison between n4m and a declared external reference
(the primary and every secondary reference, through the native library and in the reference's language; the nirs4all
SDK and n4m itself are never references, and measurement-only probes outside the
qualified domain are ignored):

* A comparison **agrees** when the outputs differ by at most 1e-12, absolute or
  relative, or are identical for discrete outputs (selected variables, classes,
  splits, clusters).
* **Fail**: a comparison differs, the discrepancy register does not explain it, and
  the campaign verdict engine did not qualify the method as a warning.
* **Warning**: a difference remains that n4m does not reproduce exactly. This covers
  differences within the campaign's numerical budget but above 1e-12 (rounding
  growth, iterative tolerances), references the register shows to be numerically
  inaccurate, optimizers that stop before the optimum, different algorithms sold
  under the same name, and documented departures that n4m reproduces only on part
  of the domain.
* **Pass, reference deviates**: every difference is a documented departure of the
  package from the paper that n4m reproduces exactly with a documented preset
  (register compatibility ``reproducible``).
* **Pass**: every comparison agrees.

A method without any external reference is an original method; its status only
reflects the agreement of its bindings and builds with native C++.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

TOLERANCE = 1e-12
STATUSES = ("pass", "deviates", "warning", "fail")
LABELS = {
    "pass": "Pass",
    "deviates": "Pass, reference deviates",
    "warning": "Warning",
    "fail": "Fail",
}
MARKS = {"pass": "✓", "deviates": "✓", "warning": "!", "fail": "×"}

# One plain sentence per method whose status is not a plain pass: the size of the
# difference, its cause and which side is right. The build refuses a missing one.
NOTES = {
    "diagnostics.adjusted_rand_index": (
        "For trivial partitions (a single cluster, or every sample alone) the index is 0/0: scikit-learn "
        "reports 1 where n4m reports NaN, and trivial_partition=\"perfect_match\" gives scikit-learn's value; "
        "all other partitions agree exactly."
    ),
    "diagnostics.approximate_press": (
        "R pls orthogonalises its SIMPLS weights only once, so PRESS at a noise-level component carries a "
        "rounding error of about 1e-11; the components that carry signal agree and n4m is the more accurate."
    ),
    "diagnostics.explain.linear_shap": (
        "shap's conditional explainer estimates correlation-aware attributions by sampling, a different "
        "definition from the interventional formula n4m follows, so attributions differ by up to 30% on "
        "correlated data; expected values agree exactly and both definitions are valid."
    ),
    "diagnostics.hdbscan": (
        "hdbscan does not count a point as its own neighbour and orders equal-weight edges by an unstable "
        "sort; preset=\"hdbscan_generic\" reproduces its clusters, and the remaining outlier-score difference "
        "(up to about 5e-12) comes from hdbscan losing digits on short distances, which high-precision "
        "controls attribute to hdbscan."
    ),
    "diagnostics.variance_components": (
        "VCA stops its REML optimizer before the likelihood maximum while n4m reaches it (score norm 0.058 "
        "against 9e-10), so variance components differ by up to about 3e-7 relative; lme4 differs by up "
        "to 6e-10 for the same reason, and n4m is the closer to the optimum."
    ),
    "model_selection.mixed_effects": (
        "lme4 stops its optimizer before the likelihood maximum and reports the covariance of that fit, "
        "while n4m reaches the maximum (projected score 3e-6 for lme4 against 2e-13), so estimates differ "
        "by up to about 4e-7 relative; n4m is the closer to the optimum."
    ),
    "models.multiblock.mb_pls": (
        "multiblock's predict() re-centres new samples on their own means instead of the calibration means; "
        "n4m follows the paper, and preset=\"multiblock_0_8_10\" reproduces the package exactly."
    ),
    "models.multiblock.mb_pls_standardized_simpls": (
        "multiblock's predict() re-centres new samples on their own means instead of the calibration means, "
        "which moves held-out predictions by up to 0.46; n4m follows the paper, and "
        "preset=\"multiblock_0_8_10\" reproduces the package only on its tested domain."
    ),
    "models.multiblock.rosa": (
        "With several responses, multiblock's ROSA subtracts the response means in the wrong layout, which "
        "shifts predictions; preset=\"multiblock_0_8_10\" reproduces the package exactly."
    ),
    "models.multiblock.so_pls": (
        "multiblock's SO-PLS predict() returns values that differ from the model's own fitted values, even "
        "on the calibration samples; preset=\"multiblock_0_8_10\" reproduces the package exactly."
    ),
    "models.pls.kernel": (
        "With a linear kernel fastPLS fits ordinary PLS instead of kernel PLS, so its predictions differ by "
        "up to 0.54, and rchemo centres the kernel column by column, which differs from n4m by rounding "
        "only (about 1e-11) on saturated kernels; n4m follows the paper."
    ),
    "models.pls.pls_fit_simple": (
        "scikit-learn, ikpls and mixOmics deflate with NIPALS instead of the standardized SIMPLS of the "
        "paper, so with several responses their predictions differ by up to 5e-3; "
        "single-response results agree exactly."
    ),
    "models.pls.pls_regression": (
        "scikit-learn stops its multi-response iteration at tol=1e-6 and 500 iterations, before "
        "convergence, so its predictions differ by up to 9e-5; n4m converges fully and matches "
        "scikit-learn when both iterate to convergence."
    ),
    "models.regularized.continuum_regression": (
        "After the least-squares direction JICO keeps producing directions from rounding noise and accepts "
        "a loose root of the continuum equation, so later components differ by up to 0.43; the first "
        "direction agrees, and n4m follows the paper."
    ),
    "models.transfer.di_pls": (
        "diPLSlib skips a deflation step when the target matrix sums to exactly zero, which rounding "
        "triggered on one of four seeds and changed the predictions by up to 3e-4; the other seeds agree within "
        "4e-15, and n4m deflates as the paper does."
    ),
    "preprocessing.baselines.airpls": (
        "On ill-conditioned spectra (λ = 4000) the authors' MATLAB code loses digits in tiny residuals and "
        "accepts singular systems, so its baselines differ from n4m by up to 0.28; an 80-digit control "
        "agrees with n4m. pybaselines and the authors' R code differ by rounding only (below 1e-11)."
    ),
    "preprocessing.baselines.arpls": (
        "Baselines differ from pybaselines by about 2e-12 relative, rounding accumulated over the iterative "
        "reweighting; both are correct."
    ),
    "preprocessing.baselines.asls": (
        "Baselines differ from pybaselines by up to 9e-11 relative, rounding accumulated over the iterative "
        "reweighting; both are correct."
    ),
    "preprocessing.baselines.beads": (
        "pybaselines solves normal equations that square the condition number, so its rounding grows on "
        "smooth baselines to about 6e-5 relative; high-precision controls agree with n4m."
    ),
    "preprocessing.baselines.iasls": (
        "Baselines differ from pybaselines by up to 4e-10 relative, rounding accumulated over the iterative "
        "reweighting; both are correct."
    ),
    "preprocessing.baselines.rolling_ball": (
        "The printed Pascal listing of Kneen and Annegarn does not run as published (inverted comparisons, "
        "empty windows), so it cannot confirm the result; pybaselines extrapolates the ends with straight "
        "lines instead of shortening the windows, and edge_mode=\"linear_extrapolate\" reproduces it exactly."
    ),
    "preprocessing.scatter.vsn": (
        "nirapi's VSN has several defects (it regresses wavelengths instead of spectra, and its weights "
        "always sum to two), so its spectra differ by up to 2.8, which preset=\"nirapi_1_0\" reproduces; "
        "the MATLAB reference differs from n4m by rounding only (3e-10)."
    ),
    "preprocessing.transfer.piecewise_direct_standardization": (
        "specProc defaults to a window radius of five and two PLS components instead of local least "
        "squares; with matched settings the results differ by rounding only (about 6e-12), and n4m "
        "follows the paper."
    ),
    "selection.cars": (
        "enpls ranks variables by ensemble importance, a different procedure from the CARS elimination "
        "path, so its selection differs (four variables against three on the test design); n4m follows "
        "the paper."
    ),
    "selection.emcuve": (
        "plsVarSel adds unit-range noise and chooses the components per subset instead of the paper's small "
        "noise and fixed component count, so selections differ; with the documented options one plsVarSel "
        "stage matches exactly, and n4m follows the paper."
    ),
    "selection.enpls_fs": (
        "enpls accumulates coefficients in a different floating-point order; the selected variables are "
        "identical and coefficients differ by rounding only (about 1e-11 relative), so both are correct."
    ),
    "selection.ga": (
        "plsVarSel runs a plain genetic algorithm instead of Leardi's hybrid search, can score a mutated "
        "chromosome with its parent's error and returns the widest chromosome instead of the best one; "
        "preset=\"plsvarsel\" reproduces its trajectories, and n4m follows the paper."
    ),
    "selection.random_frog": (
        "auswahl changes several Random Frog steps and breaks ties at the selection cutoff arbitrarily, so "
        "equally frequent wavelengths can be swapped; with preset=\"auswahl_0_9\" three of four selections "
        "match exactly and the fourth differs only at tied frequencies."
    ),
    "selection.spa": (
        "plsVarSel's \"spa\" is sub-window permutation analysis, a different algorithm with the same "
        "acronym, and auswahl ranks SPA chains by PLS cross-validation instead of the authors' MLR "
        "criterion; with preset=\"auswahl_0_9\" auswahl's selections match exactly, and n4m follows the paper."
    ),
    "selection.stability": (
        "plsVarSel's stability function implements Centner's UVE with artificial noise, not Cai's Monte "
        "Carlo stability ranking, so its selections are not comparable (one variable differs on the test "
        "design); n4m follows the paper."
    ),
    "selection.swpa_pls": (
        "libPLS scores sub-window permutations by PLS-LDA misclassification for classification instead of "
        "regression error, so its selections differ; n4m follows the paper for regression."
    ),
    "selection.vissa": (
        "auswahl runs VISSA with fixed-size masks and PLS cross-validation and breaks ties arbitrarily, so "
        "equally frequent wavelengths can be swapped; with preset=\"auswahl_0_9\" two of four selections "
        "match exactly and the others differ only at ties."
    ),
    "selection.wvc": (
        "plsVarSel uses the uncentred response, which amplifies rounding in later components to about "
        "5e-12 relative; an 80-digit control agrees with n4m."
    ),
    "splitters.split_splitter": (
        "twinning only accepts an integer ratio (r = 2 holds out half the data), so at other holdout "
        "fractions it returns a different number of samples; n4m returns the requested fraction, and "
        "test_size = 1/r reproduces twinning exactly."
    ),
}


def _difference(row):
    """Displayed difference of one comparison, and whether it agrees within the rule."""
    validation = row.get("validation") or {}
    relative = validation.get("relative_error")
    absolute = validation.get("max_abs_diff", row.get("delta"))
    finite = [abs(value) for value in (absolute, relative) if isinstance(value, (int, float)) and math.isfinite(value)]
    if validation.get("rule") == "exact":
        # Discrete outputs record the mismatch fraction; the count is the fallback.
        recorded = relative if relative is not None else row.get("delta")
        value = abs(recorded) if isinstance(recorded, (int, float)) else None
        return value, value == 0 and not _outside_budget(row)
    value = min(finite) if finite else None
    return value, value is not None and value <= TOLERANCE and not _outside_budget(row)


def _outside_budget(row):
    """The campaign's own budget check: secondary rows carry no verdict, only the budget."""
    if row["status"] != "measured":
        return row["status"] == "fail"
    return (row.get("validation") or {}).get("within_budget") is False


def _run_mode(row, reference):
    other = row["left"] if row["right"] is reference else row["right"]
    return "cli" if row["mode"] == "cli" else other["id"].removeprefix("sdk-")


def method_status(card, rows, cells, register):
    """The status, reasons and per-reference checks of one method.

    ``rows`` are the method's published comparison rows, ``cells`` the campaign
    discrepancy cells indexed by (scenario, fixture digest, mode, metric, reference),
    and ``register`` the current discrepancy register by entry id.
    """
    checks = {}
    largest = {}
    campaign_warning = card["status"] == "warning"
    for row in rows:
        if row["relation"] not in {"primary", "secondary"} or (row.get("validation") or {}).get("rule") == "measurement-only":
            continue
        reference = row["right"] if row["right"].get("role") == "reference" else row["left"]
        identifier = reference.get("reference_id")
        if not identifier:
            continue
        check = checks.setdefault(identifier, {
            "id": identifier, "role": row["relation"], "comparisons": 0, "largest": 0.0,
            "metric": None, "within_budget": 0, "explained": set(), "unexplained": 0,
        })
        check["comparisons"] += 1
        value, agrees = _difference(row)
        mode = largest.setdefault(row["mode"], {"value": 0.0, "comparisons": 0, "outputs": set()})
        mode["comparisons"] += 1
        mode["outputs"].add(row["metric"])
        if value is not None:
            mode["value"] = max(mode["value"], value)
        if value is not None and value >= check["largest"]:
            check["largest"] = value
            check["metric"] = row["metric"]
        # Each row also carries its own state, so the run table never shows Pass beside a difference.
        if agrees:
            row["display_status"] = "pass"
            continue
        ids = cells.get((row["fixture"], row["fixture_sha256"], _run_mode(row, reference), row["metric"], identifier), ())
        if ids:
            check["explained"].update(ids)
            row["display_status"] = "deviates" if _exact(register.get(entry) for entry in ids) else "warning"
        elif not _outside_budget(row):
            check["within_budget"] += 1
            row["display_status"] = "warning"
        else:
            check["unexplained"] += 1
            row["display_status"] = "warning" if campaign_warning else "fail"
    for check in checks.values():
        entries = [register.get(identifier) for identifier in sorted(check["explained"])]
        if check["unexplained"] and not campaign_warning:
            state = "fail"
        elif check["unexplained"] or check["within_budget"]:
            state = "warning"
        elif entries:
            state = "deviates" if _exact(entries) else "warning"
        else:
            state = "pass"
        check["state"] = state
        check["explained"] = sorted(check["explained"])
        check["display"] = display(check["largest"])
    states = {check["state"] for check in checks.values()}
    if card["status"] == "fail":
        states.add("fail")
    if campaign_warning:
        states.add("warning")
    status = next((state for state in ("fail", "warning", "deviates") if state in states), "pass")
    if status != "pass" and card["id"] not in NOTES:
        raise ValueError(f"{card['id']} is published as {LABELS[status]} without a plain-language note")
    for mode in largest.values():
        mode["display"] = display(mode["value"])
        mode["outputs"] = sorted(mode["outputs"])
    return status, list(checks.values()), largest


def _exact(entries):
    """Register entries that an n4m package preset reproduces exactly."""
    return all(entry and entry["compatibility_status"] == "reproducible"
               and entry["nature"] != "reference-numerical-precision" for entry in entries)


def display(value):
    """Compact difference: 0, or three significant digits."""
    return "0" if not value else f"{value:.3g}"


def discrepancy_index(discrepancies):
    """Campaign discrepancy cells by comparison, as register entry ids."""
    index = defaultdict(set)
    for cell in discrepancies:
        index[cell["scenario"], cell["fixture_sha256"], cell["mode"], cell["metric"], cell["reference_id"]].update(
            cell["register_ids"]
        )
    return index


def _reference_label(reference):
    display = reference.get("display") or {}
    name = " · ".join(filter(None, (display.get("library"), display.get("callable") or display.get("description"))))
    return {
        "name": name or display.get("full") or reference.get("implementation") or reference["id"],
        "full": display.get("full") or reference.get("implementation") or reference["id"],
        "language": display.get("language") or reference.get("language") or "",
        "icon": display.get("icon"),
    }


def apply_statuses(cards, details, discrepancies, register):
    """Replace each card's campaign verdict with its published status and reference checks."""
    cells = discrepancy_index(discrepancies)
    for card in cards:
        status, checks, largest = method_status(card, details[card["id"]]["rows"], cells, register)
        card["largest"] = largest
        references = card.get("references") or {}
        declared = [references["primary"]] if references.get("primary") else []
        declared += [item for item in references.get("secondaries", ()) if item.get("role") != "unqualified"]
        found = {check["id"]: check for check in checks}
        card["reference_checks"] = [
            {**_reference_label(item), **found.get(item["id"], {"id": item["id"], "comparisons": 0, "state": "unmeasured"}),
             "role": "primary" if references.get("primary") is item else "secondary"}
            for item in declared
        ]
        for check in card["reference_checks"]:
            check["rank"] = STATE_RANK[check["state"]]
            check["text"] = " · ".join(filter(None, (
                check["full"],
                f"largest difference {check['display']} on {check['metric']}, over {check['comparisons']} "
                f"comparison{'s' if check['comparisons'] != 1 else ''}" if check["comparisons"] else None,
                CHECK_LABELS[check["state"]],
            )))
        card["campaign_status"] = card["status"]
        if not details[card["id"]]["rows"] and card["status"] in ("insufficient-evidence", "gap"):
            status = "insufficient-evidence"
        card["status"] = status
        card["status_label"] = "Insufficient evidence" if status == "insufficient-evidence" else LABELS[status]
        card["status_note"] = NOTES.get(card["id"]) if status != "pass" else None
        if status == "insufficient-evidence":
            card["status_note"] = "This method has no measurements in the published campaign."
        card["original"] = not declared
        card["sdk_checks"], card["build_checks"] = platform_checks(card)
        card["largest_value"] = max((mode["value"] for mode in card["largest"].values()), default=None)
        card["reference_languages"] = sorted({language_token(check["language"]) for check in card["reference_checks"]})


def language_token(language):
    """Language family of a reference, as the filters group it."""
    name = language.lower()
    if name in {"matlab", "gnu octave", "octave"}:
        return "matlab"
    return name if name in {"r", "python"} else "other"


SDK_ROUTES = {
    "rust": ("Rust", ("rust_linked", "rust_dynamic")),
    "python": ("Python", ("python",)),
    "r": ("R", ("r",)),
    "wasm": ("WASM", ("js_wasm",)),
    "octave": ("Octave", ("octave",)),
}
ROUTE_NAMES = {"rust_linked": "Rust (linked)", "rust_dynamic": "Rust (dynamic loading)", "python": "Python",
               "r": "R", "js_wasm": "WASM", "octave": "Octave"}
# The catalogue names these builds in its backend filter.
BUILDS = {"blas-on": "BLAS build", "omp-on": "OpenMP build", "blas-omp": "BLAS + OpenMP build", "cuda-on": "CUDA build"}
CHECK_LABELS = {
    "pass": "agrees within 1e-12",
    "deviates": "documented departure from the paper, reproduced exactly by an n4m preset",
    "warning": "a difference remains; see the method's note",
    "fail": "unexplained difference",
    "unmeasured": "declared, not measured in this campaign",
}
STATE_RANK = {"fail": 0, "warning": 1, "unmeasured": 2, "deviates": 3, "pass": 4}


def _state(status):
    return {"pass": "pass", "fail": "fail", "warning": "warning"}.get(status, "unmeasured")


def _worst(states):
    states = [state for state in states if state != "unmeasured"]
    return min(states, key=STATE_RANK.__getitem__) if states else "unmeasured"


def _fixtures(cell):
    match = re.match(r"Measured on (\d+) of", cell.get("description") or "")
    return int(match[1]) if match else None


def platform_checks(card):
    """Per-SDK and per-build agreement with native C++, for the matrix."""
    cli = (card.get("matrix") or {}).get("cli", {})
    sdks = []
    for key, (name, routes) in SDK_ROUTES.items():
        parts, states = [], []
        for route in routes:
            if cell := cli.get(route):
                states.append(_state(cell["status"]))
                count = _fixtures(cell)
                parts.append(f"{ROUTE_NAMES[route]}, called directly: {'same result as' if states[-1] == 'pass' else 'differs from'} "
                             f"native C++" + (f" on {count} test datasets" if count else ""))
        runs = ((card.get("sdk_matrix") or {}).get(key) or {}).get("runs")
        if runs:
            states.append(_state(runs["status"]))
            parts.append(f"inside a nirs4all pipeline: {runs['passed']} of {runs['total']} runs give the native result")
        state = _worst(states)
        sdks.append({"key": key, "name": name, "state": state, "rank": STATE_RANK[state],
                     "text": f"{name} · " + ("; ".join(parts) if parts else "not measured")})
    builds = []
    for key, name in BUILDS.items():
        cells = [(route, cli[f"{route}/{key}"]) for route in ROUTE_NAMES if f"{route}/{key}" in cli]
        if key in cli:
            cells.insert(0, ("C++", cli[key]))
        states = [_state(cell["status"]) for _, cell in cells]
        state = _worst(states)
        agreeing = sum(value == "pass" for value in states)
        text = (f"{name} · {agreeing} of {len(states)} runs (C++ and languages) give the standard build's result"
                if states else f"{name} · not measured")
        builds.append({"key": key, "name": name, "state": state, "rank": STATE_RANK[state], "text": text})
    return sdks, builds


TIMING_FIELDS = frozenset({
    "cli_timing_pairs", "sdk_timing_pairs", "timing_gaps", "timing_review", "timing_paired", "timing_scope",
    "timing_valid", "elapsed_ms", "cli_ns", "n4a_ns", "speed", "speed_display", "speed_ratio", "timed",
    "operator_speed_display", "operator_timed", "reference_calls_only",
})


def drop_timings(details):
    """Remove every timing field from the published method records, in place."""
    def strip(value):
        if isinstance(value, dict):
            for key in TIMING_FIELDS.intersection(value):
                del value[key]
            for key, item in value.items():
                if key not in {"fixture_settings", "fixture_labels"}:
                    strip(item)
        elif isinstance(value, list):
            for item in value:
                strip(item)
    strip(details)
