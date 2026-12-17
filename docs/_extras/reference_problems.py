"""Projection of the owner verdicts and the discrepancy register for the Reference problems page.

The owner campaign flags each reference: faulty (an independent control supports
n4m) or variant (an n4m preset reproduces the package). The page lists faulty
references and unannounced variants as scientific problems, the choices that
packages document in their own section, and, for information, references that
implement another method and references that disagree with each other. Every
state, sentence and maximum comes from the sealed campaign projection.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from anchored_campaign import (
    FAMILY_ACCENTS,
    FAMILY_LABELS,
    LANGUAGE_ICONS,
    ordered_families,
)

RISK_ORDER = {"high": 3, "medium": 2, "low": 1}
LANGUAGES = (("r", "R"), ("python", "Python"), ("matlab", "MATLAB / Octave"), ("javascript", "JavaScript"),
             ("other", "Other"))
KINDS = {"faulty": "Faulty reference", "variant": "Reference variant", "choice": "Documented choice"}
# Register entries for a package that implements another method. The campaign
# compares that package with the method it implements; None marks a different
# definition that no n4m method implements.
OTHER_METHOD = {
    "cars-enpls-ensemble-importance": "selection.enpls_fs",
    "spa-plsvarsel-swp-name": "selection.swpa_pls",
    "stability-plsvarsel-centner-uve": "selection.uve",
    "simple-pls-scikit-learn-deflation": "models.pls.pls_regression",
    "simple-pls-ikpls-deflation": "models.pls.pls_regression",
    "simple-pls-mixomics-deflation": "models.pls.pls_regression",
    "swpa-libpls-classification": None,
    "linear-shap-conditional-background": None,
}
# Methods where two references disagree with each other, explained in one sentence.
REFERENCE_PAIR_NOTES = {
    "models.specialized.recursive": "The windowed control uses only the most recent training rows, while the "
    "archived batch fit uses all of them, so their predictions differ by design.",
    "preprocessing.signal_conversion.to_absorbance": "One reference floors small transmittance values before "
    "the logarithm and the other does not, which changes absorbance at very low intensities.",
}


def with_summaries(entries: list[dict], summaries: dict) -> list[dict]:
    """Register entries with their plain-language summary."""
    public = []
    for entry in entries:
        note = summaries.get(entry["id"])
        if not note:
            raise ValueError(f"Reference problem {entry['id']} has no plain-language summary")
        public.append({**entry, **note})
    return public


def entry_risk(entry: dict) -> str:
    """Risk of an unannounced entry from its effect class and register category."""
    effect = entry["effect"]
    defect = entry["nature"] == "defect"
    if effect == "discrete" or (defect and effect == "continuous"):
        return "high"
    if effect == "continuous" or (defect and effect == "edge"):
        return "medium"
    return "low"


def _language(text: str) -> tuple[list[str], str | None]:
    parts = re.split(r" and | / ", text.lower())
    families = {"matlab": "matlab", "gnu octave": "matlab", "octave": "matlab", "r": "r", "python": "python",
                "javascript": "javascript"}
    tokens = sorted({families.get(part, "other") for part in parts})
    return tokens, LANGUAGE_ICONS.get(parts[0])


def _display(value: float | None) -> str | None:
    if value is None:
        return None
    return "0" if value == 0 else f"{value:.3g}"


def _presets(method: dict, package: str) -> list[dict]:
    presets = (method.get("estimator") or {}).get("presets", [])
    name = package.split(" (")[0].lower()
    return [preset for preset in presets if preset["reference"].lower().startswith(name)]


def _card(method_id: str, refs: list[dict], index: dict, accents: dict, statuses: dict, suffix: str = "") -> dict:
    method = index.get(method_id)
    family = (method or {}).get("family", method_id.split(".")[0])
    differences = [ref["deviation"] for ref in refs if ref.get("deviation") is not None]
    return {
        "id": method_id + suffix,
        "method_id": method_id,
        "name": method["name"] if method else method_id,
        "page": method["page"] if method else None,
        "family": family,
        "family_label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
        "accent": accents.get(family, FAMILY_ACCENTS[0]),
        "references": refs,
        "difference": max(differences) if differences else None,
        "status": statuses.get(method_id),
    }


def problem_page(entries: list[dict], index: dict, methods: dict, engine: dict,
                 outside_pairs: dict | None, statuses: dict | None = None) -> dict:
    """Scientific problems, documented package choices and information sections."""
    statuses = statuses or {}
    register = {entry["id"]: entry for entry in entries}
    families = ordered_families({index.get(key, {}).get("family", key.split(".")[0]) for key in methods})
    accents = {name: FAMILY_ACCENTS[number % len(FAMILY_ACCENTS)] for number, name in enumerate(families)}
    cells = defaultdict(list)
    for cell in engine["discrepancies"]:
        cells[(cell["method"], cell["reference_id"])].append(cell)
    presets = defaultdict(list)
    for proof in engine.get("preset_proofs", ()):
        presets[(proof["method"], proof["reference_id"])].append(proof)

    shown = set()
    tables = {"problems": defaultdict(list), "choices": defaultdict(list)}
    open_differences = []
    rounding = []
    for result in engine["references"]:
        key = (result["method"], result["reference_id"])
        explained = [register[item] for item in result.get("explained", []) if item in register]
        if result["state"] == "warning":
            open_differences.append({**result, "entries": explained})
            shown.update(entry["id"] for entry in explained)
            continue
        if result["state"] == "pass" and explained:
            # A pass whose rounding difference an independent high-precision control explains.
            rounding.append({**result, "entries": explained})
            shown.update(entry["id"] for entry in explained)
            continue
        if result["state"] not in {"faulty", "deviates"}:
            continue
        shown.update(entry["id"] for entry in explained)
        kind = "faulty" if result["state"] == "faulty" else "variant"
        announced = bool(explained) and all(entry["announced"] for entry in explained)
        implementation = explained[0]["implementation"] if explained else {}
        language = implementation.get("language") or result.get("language") or ""
        tokens, icon = _language(language)
        raw = [abs(cell["delta"]) for cell in cells[key]
               if isinstance(cell.get("delta"), (int, float)) and math.isfinite(cell["delta"])]
        after = [abs(proof["delta"]) for proof in presets[key] if isinstance(proof.get("delta"), (int, float))]
        if kind == "variant" and not raw and not after:
            # The comparisons ran with the preset itself, so the measured maximum is the preset check.
            after = [result["largest"]] if result.get("largest") is not None else []
        package = implementation.get("package") or result.get("implementation") or result["reference_id"]
        reference = {
            "id": f"ref-{result['method']}-{result['reference_id']}",
            "reference_id": result["reference_id"],
            "role": result["role"],
            "kind": kind if kind == "faulty" or not announced else "choice",
            "flag": kind,
            "package": package,
            "version": implementation.get("version", ""),
            "function": implementation.get("function") or result.get("implementation") or "",
            "language": language,
            "languages": tokens,
            "icon": icon,
            "sentence": result["note"],
            "entries": explained,
            "deviation": max(raw) if raw else None,
            "deviation_display": _display(max(raw)) if raw else None,
            "deviation_cells": len(raw),
            "after_preset": _display(max(after)) if after else None,
            "comparisons": result["comparisons"],
            "presets": _presets(methods.get(result["method"], {}), package),
        }
        section = "problems" if kind == "faulty" or not announced else "choices"
        tables[section][result["method"]].append(reference)

    # Documented choices that no flagged reference carries, grouped by package call.
    grouped = defaultdict(list)
    for entry in entries:
        if entry["announced"] and entry["id"] not in shown and entry["id"] not in OTHER_METHOD:
            implementation = entry["implementation"]
            grouped[(entry["method_id"], implementation["package"], implementation["version"],
                     implementation["function"])].append(entry)
    for (method_id, package, version, function), items in grouped.items():
        items.sort(key=lambda item: item["id"])
        tokens, icon = _language(items[0]["implementation"]["language"])
        tables["choices"][method_id].append({
            "id": f"choice-{items[0]['id']}", "reference_id": items[0].get("reference_id"), "role": None,
            "kind": "choice", "flag": None, "package": package, "version": version, "function": function,
            "language": items[0]["implementation"]["language"], "languages": tokens, "icon": icon,
            "sentence": None, "entries": items, "deviation": None, "deviation_display": None,
            "deviation_cells": 0, "after_preset": None, "comparisons": None,
            "presets": _presets(methods.get(method_id, {}), package),
        })

    result = {}
    for name, table in tables.items():
        cards = []
        for method_id, refs in table.items():
            refs.sort(key=lambda ref: (ref["kind"] != "faulty", ref["package"].casefold()))
            cards.append(_card(method_id, refs, index, accents, statuses, "" if name == "problems" else "--choices"))
        cards.sort(key=lambda card: (card["name"].casefold(), card["method_id"]))
        result[name] = cards

    # Information: packages that implement another method, open secondary differences, reference pairs.
    other = []
    for entry_id, target in OTHER_METHOD.items():
        entry = register.get(entry_id)
        if not entry:
            raise ValueError(f"Register entry {entry_id} is missing")
        if target is not None and not any(item["method"] == target for item in engine["references"]):
            raise ValueError(f"{entry_id} names {target}, which has no published reference")
        source = index.get(entry["method_id"])
        destination = index.get(target) if target else None
        other.append({"entry": entry, "source": source["name"] if source else entry["method_id"],
                      "source_page": source["page"] if source else None,
                      "target": destination["name"] if destination else None,
                      "target_page": destination["page"] if destination else None})
    open_rows = []
    for item in open_differences:
        method = index.get(item["method"])
        open_rows.append({"method": method["name"] if method else item["method"],
                          "page": method["page"] if method else None, "reference": item["implementation"],
                          "language": item["language"], "sentence": item["note"],
                          "display": _display(item.get("largest")), "entries": item["entries"]})
    rounding_rows = []
    for item in rounding:
        method = index.get(item["method"])
        rounding_rows.append({"method": method["name"] if method else item["method"],
                              "page": method["page"] if method else None, "reference": item["implementation"],
                              "language": item["language"], "sentence": item["note"], "entries": item["entries"]})
    rounding_rows.sort(key=lambda row: row["method"].casefold())
    pairs = []
    for method_id, rows in sorted((outside_pairs or {}).items()):
        if not rows:
            continue
        names = sorted({f"{row['left']['implementation']} and {row['right']['implementation']}" for row in rows})
        deltas = [abs(row["delta"]) for row in rows if isinstance(row.get("delta"), (int, float))]
        largest = f" (largest difference {max(deltas):.3g})" if deltas else ""
        plural = "s" if len(rows) != 1 else ""
        sentence = REFERENCE_PAIR_NOTES.get(method_id) or (
            f"{'; '.join(names)} disagree on {len(rows)} comparison{plural}{largest}."
        )
        method = index.get(method_id)
        pairs.append({"method_id": method_id, "name": method["name"] if method else method_id,
                      "page": method["page"] if method else None, "sentence": sentence,
                      "count": len(rows), "pairs": names})
    pairs.sort(key=lambda pair: pair["name"].casefold())
    result.update(other=other, open=open_rows, rounding=rounding_rows, pairs=pairs, gaps=engine.get("additional_reference_gaps", []))

    problem_refs = [ref for card in result["problems"] for ref in card["references"]]
    result["families"] = [
        {"key": family, "label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
         "accent": accents[family],
         "count": sum(card["family"] == family for card in result["problems"] for _ in card["references"])}
        for family in families
        if any(card["family"] == family for card in result["problems"])
    ]
    result["kinds"] = {kind: sum(ref["kind"] == kind for ref in problem_refs) for kind in ("faulty", "variant")}
    result["languages"] = [(key, label, sum(key in ref["languages"] for ref in problem_refs))
                           for key, label in LANGUAGES]
    result["problem_count"] = len(problem_refs)
    result["choice_count"] = sum(len(card["references"]) for card in result["choices"])
    result["unexercised"] = sum(not entry["announced"] and entry["id"] not in shown
                                and entry["id"] not in OTHER_METHOD for entry in entries)
    return result
