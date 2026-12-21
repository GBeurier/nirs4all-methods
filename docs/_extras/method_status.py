"""Present the frozen owner verdicts and the platform check matrix."""

import re
from collections import defaultdict

LABELS = {
    "pass": "Pass",
    "deviates": "Pass · reference variant",
    "faulty": "Pass · faulty reference",
    "original": "Original",
    "warning": "Warning",
    "fail": "Fail",
    "unmeasured": "Not measured",
}


def display(value):
    return "0" if not value else f"{value:.3g}"


def _reference_label(reference):
    display = reference.get("display") or {}
    name = " · ".join(
        filter(
            None, (display.get("library"), display.get("callable") or display.get("description"))
        )
    )
    return {
        "name": name or display.get("full") or reference.get("implementation") or reference["id"],
        "full": display.get("full") or reference.get("implementation") or reference["id"],
        "language": display.get("language") or reference.get("language") or "",
        "icon": display.get("icon"),
        "domain": reference.get("domain"),
    }


def apply_statuses(cards, problems):
    """Read the verdict and each reference's separate flag from the locked campaign."""
    checks = defaultdict(dict)
    for result in problems["references"]:
        checks[result["method"]][result["reference_id"]] = result
    for card in cards:
        owner = problems["methods"].get(card["id"])
        if owner is None:
            owner = {
                "coverage_status": "unmeasured",
                "status": "unmeasured",
                "note": "The method has no results in this archived campaign.",
                "largest": {},
            }
        card["campaign_status"] = owner["coverage_status"]
        status = card["status"] = owner["status"]
        card["status_label"] = LABELS[status]
        card["status_note"] = owner["note"]
        card["status_entries"] = owner.get("explained", [])
        card["original"] = status == "original"
        card["largest"] = {
            mode: dict(item, display=display(item["value"]))
            for mode, item in owner["largest"].items()
        }
        references = card.get("references") or {}
        declared = [references["primary"]] if references.get("primary") else []
        declared += references.get("secondaries", [])
        labels = {ref["id"]: _reference_label(ref) for ref in declared}
        if references:
            references["secondaries"] = [
                ref for ref in references["secondaries"] if ref["id"] in checks[card["id"]]
            ]
        card["reference_checks"] = []
        for rid, ref in checks[card["id"]].items():
            check = {
                **labels.get(rid, _reference_label(dict(ref, id=rid))),
                "id": rid,
                "role": ref["role"],
                "state": ref["state"],
                "comparisons": ref["comparisons"],
                "explained": ref.get("explained", []),
                "largest": ref.get("largest"),
                "metric": ref.get("metric"),
                "note": ref.get("note"),
                "display": display(ref.get("largest")),
            }
            card["reference_checks"].append(check)
            check["rank"] = STATE_RANK[check["state"]]
            check["text"] = " · ".join(
                filter(
                    None,
                    (
                        "Component check only" if card["original"] else None,
                        check["full"],
                        check["domain"] if card["original"] else None,
                        f"{_difference_phrase(check)} {check['display']} on {check['metric']}, over {check['comparisons']} "
                        f"comparison{'s' if check['comparisons'] != 1 else ''}"
                        if check["comparisons"]
                        else None,
                        check["note"] or CHECK_LABELS[check["state"]],
                    ),
                )
            )
        card["sdk_checks"], card["build_checks"] = platform_checks(card)
        card["largest_value"] = max(
            (mode["value"] for mode in card["largest"].values()), default=None
        )
        card["reference_languages"] = sorted(
            {language_token(check["language"]) for check in card["reference_checks"]}
        )


def _difference_phrase(check):
    """A flagged reference's difference is the package's own, never an n4m error."""
    if check["state"] == "faulty":
        return "the package deviates by"
    if check["state"] == "deviates":
        small = check["largest"] is not None and check["largest"] <= 1e-12
        return "with the package convention reproduced, largest difference" if small else "the package convention differs by"
    return "largest difference"


def language_token(language):
    """Language family of a reference, as the filters group it."""
    name = language.lower()
    if name in {"matlab", "gnu octave", "octave"}:
        return "matlab"
    return name if name in {"r", "python", "javascript"} else "other"


SDK_ROUTES = {
    "rust": ("Rust", ("rust_linked", "rust_dynamic")),
    "python": ("Python", ("python",)),
    "r": ("R", ("r",)),
    "wasm": ("WASM", ("js_wasm",)),
    "octave": ("Octave", ("octave",)),
}
ROUTE_NAMES = {
    "rust_linked": "Rust (linked)",
    "rust_dynamic": "Rust (dynamic loading)",
    "python": "Python",
    "r": "R",
    "js_wasm": "WASM",
    "octave": "Octave",
}
# The catalogue names these builds in its backend filter.
BUILDS = {
    "blas-on": "BLAS build",
    "omp-on": "OpenMP build",
    "blas-omp": "BLAS + OpenMP build",
    "cuda-on": "CUDA build",
}
CHECK_LABELS = {
    "pass": "agreement or independently verified rounding",
    "faulty": "independent control supports n4m",
    "deviates": "documented departure from the paper, reproduced exactly by an n4m preset",
    "warning": "open difference with a secondary reference; the method status does not depend on it",
    "fail": "unexplained difference",
    "unmeasured": "declared, not measured in this campaign",
}
STATE_RANK = {"fail": 0, "warning": 1, "unmeasured": 2, "faulty": 3, "deviates": 4, "pass": 5}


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
                parts.append(
                    f"{ROUTE_NAMES[route]}, called directly: {'same result as' if states[-1] == 'pass' else 'differs from'} "
                    f"native C++" + (f" on {count} test datasets" if count else "")
                )
        runs = ((card.get("sdk_matrix") or {}).get(key) or {}).get("runs")
        if runs:
            states.append(_state(runs["status"]))
            parts.append(
                f"inside a nirs4all pipeline: {runs['passed']} of {runs['total']} runs give the native result"
            )
        state = _worst(states)
        sdks.append(
            {
                "key": key,
                "name": name,
                "state": state,
                "rank": STATE_RANK[state],
                "text": f"{name} · " + ("; ".join(parts) if parts else "not measured"),
            }
        )
    builds = []
    for key, name in BUILDS.items():
        cells = [(route, cli[f"{route}/{key}"]) for route in ROUTE_NAMES if f"{route}/{key}" in cli]
        if key in cli:
            cells.insert(0, ("C++", cli[key]))
        states = [_state(cell["status"]) for _, cell in cells]
        state = _worst(states)
        agreeing = sum(value == "pass" for value in states)
        text = (
            f"{name} · {agreeing} of {len(states)} runs (C++ and languages) give the standard build's result"
            if states
            else f"{name} · not measured"
        )
        builds.append(
            {"key": key, "name": name, "state": state, "rank": STATE_RANK[state], "text": text}
        )
    return sdks, builds


TIMING_FIELDS = frozenset(
    {
        "cli_timing_pairs",
        "sdk_timing_pairs",
        "timing_gaps",
        "timing_review",
        "timing_paired",
        "timing_scope",
        "timing_valid",
        "elapsed_ms",
        "cli_ns",
        "n4a_ns",
        "speed",
        "speed_display",
        "speed_ratio",
        "timed",
        "operator_speed_display",
        "operator_timed",
        "reference_calls_only",
    }
)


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


TOLERANCE = 1e-12
FLAG_LABELS = {
    "faulty": "faulty reference",
    "deviates": "reference variant",
    "warning": "open difference with a secondary reference",
}


def _row_value(row):
    """The difference of one comparison row, as the owner engine reports it."""
    validation = row.get("validation") or {}
    if validation.get("rule") == "exact":
        value = validation.get("relative_error", row.get("delta"))
    else:
        value = validation.get("max_abs_diff", row.get("delta"))
    return abs(value) if isinstance(value, (int, float)) else None


def _reference_of(row):
    return row["right"] if row["right"].get("role") == "reference" else row["left"]


def preset_maxima(problems):
    """Largest difference after the package preset, per (method, reference)."""
    best = {}
    for proof in problems.get("preset_proofs", ()):
        if isinstance(proof.get("delta"), (int, float)):
            key = (proof["method"], proof["reference_id"])
            best[key] = max(best.get(key, 0.0), abs(proof["delta"]))
    return best


def mode_breakdown(cards, details, problems):
    """Split each mode's largest difference into agreement and flagged reference deviations.

    The owner maxima mix n4m's agreement with the passing references and the
    deviation of a faulty or variant reference. The card shows the first as Δ and
    names the second as the reference's own deviation, never as an n4m error.
    """
    presets = preset_maxima(problems)
    for card in cards:
        checks = {check["id"]: check for check in card["reference_checks"]}
        per_mode = defaultdict(dict)
        for row in details[card["id"]]["rows"]:
            if row["relation"] not in {"primary", "secondary"}:
                continue
            if (row.get("validation") or {}).get("rule") == "measurement-only":
                continue
            reference = _reference_of(row).get("reference_id")
            value = _row_value(row)
            if reference in checks and value is not None:
                per_mode[row["mode"]][reference] = max(per_mode[row["mode"]].get(reference, 0.0), value)
        for mode, largest in card["largest"].items():
            values = per_mode.get(mode, {})
            agreeing = [value for rid, value in values.items() if checks[rid]["state"] == "pass"]
            largest["agreement"] = max(agreeing) if agreeing else None
            largest["agreement_display"] = display(largest["agreement"]) if agreeing else None
            flags = []
            for rid, value in sorted(values.items(), key=lambda item: -item[1]):
                check = checks[rid]
                if check["state"] not in FLAG_LABELS or value <= TOLERANCE:
                    continue
                after = presets.get((card["id"], rid))
                flags.append({
                    "id": rid, "name": check["name"], "state": check["state"],
                    "label": FLAG_LABELS[check["state"]], "value": value, "display": display(value),
                    "after_preset": display(after) if after is not None else None,
                    "anchor": check["explained"][0] if check["explained"] else None,
                })
            largest["flags"] = flags
