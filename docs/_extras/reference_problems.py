"""Projection of the discrepancy register for the Reference problems page.

Each published reference is either a scientific problem (the package departs
from the paper without saying so) or a warning (the package documents the
departure).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from anchored_campaign import FAMILY_ACCENTS, FAMILY_LABELS, LANGUAGE_ICONS

RISK_ORDER = {"high": 3, "medium": 2, "low": 1}
RISK_LABELS = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}
LANGUAGES = (("r", "R"), ("python", "Python"), ("matlab", "MATLAB / Octave"), ("other", "Other"))
# Methods where two references disagree with each other, explained in one sentence.
REFERENCE_PAIR_NOTES = {
    "selection.spa": "The acronym SPA covers two different algorithms: auswahl runs successive projections, "
    "while plsVarSel runs sub-window permutation analysis. Their selections are not comparable.",
    "models.specialized.recursive": "The windowed control uses only the most recent training rows, while the "
    "archived batch fit uses all of them, so their predictions differ by design.",
    "preprocessing.signal_conversion.to_absorbance": "One reference floors small transmittance values before "
    "the logarithm and the other does not, which changes absorbance at very low intensities.",
    "models.multiblock.so_pls": "The multiblock package's prediction path disagrees with its own fitted "
    "values, even on calibration blocks.",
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
    families = {"matlab": "matlab", "gnu octave": "matlab", "octave": "matlab", "r": "r", "python": "python"}
    tokens = sorted({families.get(part, "other") for part in parts})
    return tokens, LANGUAGE_ICONS.get(parts[0])


def _number(text: str | None) -> float | None:
    match = re.search(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text or "")
    return float(match.group()) if match else None


def _difference(entries: list[dict], cells: dict) -> dict | None:
    """Largest measured difference against the paper-default n4m output."""
    best = None
    witnessed = 0
    total = 0
    for entry in entries:
        for cell in cells.get(entry["id"], ()):
            total += 1
            witnessed += entry["id"] in cell["witnessed"]
            delta = cell.get("delta")
            if isinstance(delta, (int, float)) and math.isfinite(delta):
                if best is None or abs(delta) > best[0]:
                    best = (abs(delta), cell["metric"])
    if best:
        return {"value": best[0], "display": f"{best[0]:.3g}", "metric": best[1],
                "cells": total, "witnessed": witnessed}
    for entry in entries:
        if text := entry.get("difference"):
            return {"value": _number(text), "display": text.removeprefix("max abs ").split(" (")[0],
                    "metric": "max abs" + (f" {text.split(' (')[1].rstrip(')')}" if " (" in text else ""),
                    "cells": total, "witnessed": witnessed}
    if total:
        return {"value": None, "display": "not finite", "metric": "", "cells": total, "witnessed": witnessed}
    return None


def _presets(method: dict, package: str) -> list[dict]:
    presets = (method.get("estimator") or {}).get("presets", [])
    name = package.split(" (")[0].lower()
    return [preset for preset in presets if preset["reference"].lower().startswith(name)]


def problem_page(entries: list[dict], index: dict, methods: dict, cells: dict | None,
                 outside_pairs: dict | None) -> dict:
    """Cards for the two tables and the reference-versus-reference section."""
    cells = cells or {}
    families = sorted({identifier.split(".")[0] for identifier in methods},
                      key=lambda name: (name == "aom_pop", name))
    accents = {name: FAMILY_ACCENTS[number % len(FAMILY_ACCENTS)] for number, name in enumerate(families)}
    references = defaultdict(list)
    for entry in entries:
        found = cells.get(entry["id"], [])
        entry = {**entry, "cells": found, "witnessed": sum(entry["id"] in cell["witnessed"] for cell in found)}
        implementation = entry["implementation"]
        key = (entry["announced"], entry["method_id"], implementation["package"],
               implementation["version"], implementation["function"])
        references[key].append(entry)
    tables = {False: defaultdict(list), True: defaultdict(list)}
    for (announced, method_id, package, version, function), items in references.items():
        items.sort(key=lambda item: item["id"])
        tokens, icon = _language(items[0]["implementation"]["language"])
        reference = {
            "id": f"{'w' if announced else 'p'}-{items[0]['id']}",
            "package": package,
            "version": version,
            "function": function,
            "language": items[0]["implementation"]["language"],
            "languages": tokens,
            "icon": icon,
            "entries": items,
            "presets": _presets(methods.get(method_id, {}), package),
            "difference": None if announced else _difference(items, cells),
        }
        if not announced:
            for item in items:
                item["risk"] = entry_risk(item)
            items.sort(key=lambda item: (-RISK_ORDER[item["risk"]], item["id"]))
            reference["risk"] = items[0]["risk"]
        tables[announced][method_id].append(reference)
    anchored = set()
    result = {}
    for announced, name in ((False, "problems"), (True, "warnings")):
        cards = []
        for method_id, refs in tables[announced].items():
            family = method_id.split(".")[0]
            method = index.get(method_id)
            refs.sort(key=lambda ref: (-RISK_ORDER.get(ref.get("risk"), 0), ref["package"].casefold()))
            differences = [ref["difference"]["value"] for ref in refs
                           if ref.get("difference") and ref["difference"]["value"] is not None]
            cards.append({
                "id": method_id if method_id not in anchored else f"{method_id}--warnings",
                "method_id": method_id,
                "name": method["name"] if method else method_id,
                "page": method["page"] if method else None,
                "family": family,
                "family_label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
                "accent": accents.get(family, FAMILY_ACCENTS[0]),
                "references": refs,
                "risk": refs[0].get("risk"),
                "difference": max(differences) if differences else None,
            })
            anchored.add(method_id)
        cards.sort(key=lambda card: (card["name"].casefold(), card["method_id"]))
        result[name] = cards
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
    for method_id, sentence in REFERENCE_PAIR_NOTES.items():
        if not any(pair["method_id"] == method_id for pair in pairs):
            method = index.get(method_id)
            pairs.append({"method_id": method_id, "name": method["name"] if method else method_id,
                          "page": method["page"] if method else None, "sentence": sentence,
                          "count": 0, "pairs": []})
    pairs.sort(key=lambda pair: pair["name"].casefold())
    result["pairs"] = pairs
    # Documented package choices are not problems: the filter counts cover the problems only.
    all_refs = [ref for card in result["problems"] for ref in card["references"]]
    result["families"] = [
        {"key": family, "label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
         "accent": accents[family],
         "count": sum(ref["entries"][0]["method_id"].split(".")[0] == family for ref in all_refs)}
        for family in families
        if any(ref["entries"][0]["method_id"].split(".")[0] == family for ref in all_refs)
    ]
    result["risks"] = {level: sum(ref.get("risk") == level for ref in all_refs) for level in RISK_ORDER}
    result["languages"] = [(key, label, sum(key in ref["languages"] for ref in all_refs))
                           for key, label in LANGUAGES]
    result["warning_count"] = sum(len(card["references"]) for card in result["warnings"])
    result["problem_count"] = sum(len(card["references"]) for card in result["problems"])
    return result
