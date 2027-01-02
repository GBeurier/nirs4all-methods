"""Group the register by consequence. The campaign supplies measurements, not classes."""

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

LANGUAGES = (("r", "R"), ("python", "Python"), ("matlab", "MATLAB / Octave"), ("javascript", "JavaScript"),
             ("other", "Other"))
KINDS = {
    "faulty": "Fault",
    "choice": "Different choice",
    "rounding": "Rounding or solver tolerance",
}
SECTIONS = {"faulty": "problems", "choice": "choices", "rounding": "rounding"}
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
    "archived batch fit uses all of them, so their predictions differ.",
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
    """Rate consequences independently of whether a package documents them."""
    if entry["nature"] != "defect":
        return "low"
    return "medium" if entry["effect"] == "edge" else "high"


def _kind(entry: dict) -> str | None:
    nature = entry["nature"]
    if nature in {"measurement-gap", "agreement"}:
        return None
    if nature == "reference-numerical-precision":
        return "rounding"
    return "faulty" if nature == "defect" else "choice"


def _language(text: str) -> tuple[list[str], str | None]:
    parts = re.split(r" and | / ", text.lower())
    families = {"matlab": "matlab", "gnu octave": "matlab", "octave": "matlab", "r": "r", "python": "python",
                "javascript": "javascript"}
    tokens = sorted({families.get(part, "other") for part in parts})
    return tokens, LANGUAGE_ICONS.get(parts[0])


def _card(method_id: str, refs: list[dict], index: dict, accents: dict, suffix: str) -> dict:
    method = index.get(method_id)
    family = (method or {}).get("family", method_id.split(".")[0])
    return {
        "id": method_id + suffix,
        "method_id": method_id,
        "name": method["name"] if method else method_id,
        "page": method["page"] if method else None,
        "family": family,
        "family_label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
        "accent": accents.get(family, FAMILY_ACCENTS[0]),
        "references": refs,
    }


def problem_page(entries: list[dict], index: dict, methods: dict, engine: dict,
                 outside_pairs: dict | None, statuses: dict | None = None) -> dict:
    """Keep distinct effects of the same package in their respective sections."""
    families = ordered_families({index.get(key, {}).get("family", key.split(".")[0]) for key in methods})
    accents = {name: FAMILY_ACCENTS[number % len(FAMILY_ACCENTS)] for number, name in enumerate(families)}
    references = {(ref["method"], ref["reference_id"]): ref for ref in engine["references"]}
    explained = {key for ref in references.values() for key in ref.get("explained", ())}
    proofs = defaultdict(list)
    for proof in engine.get("preset_proofs", ()):
        profile = proof.get("profile")
        preset = profile.get("preset") if isinstance(profile, dict) else profile
        delta = proof.get("delta")
        if isinstance(preset, str) and isinstance(delta, (int, float)) and math.isfinite(delta):
            proofs[proof["method"], proof["reference_id"], preset].append(abs(delta))

    grouped = defaultdict(list)
    unexercised = 0
    for entry in entries:
        kind = _kind(entry)
        if not kind:
            continue
        impl = entry["implementation"]
        method_id = entry["method_id"]
        key = (method_id, entry.get("reference_id"))
        target = index.get(OTHER_METHOD.get(entry["id"]))
        preset = (entry["native_compatibility"] or {}).get("preset")
        measured = proofs.get((*key, preset))
        rule = entry["paper_rule"]
        item = {
            **entry,
            "target": target,
            "rule_label": "What Methods does" if rule.startswith(
                ("Methods ", "The Methods ", "The native ", "Native ", "The default ",
                 "The qualified ", "The matched comparison ", "The equal-width native ")
            ) else "Definition and source",
            "preset_gap": f"{max(measured):.3g}" if measured and entry["id"] in explained else None,
        }
        grouped[kind, method_id, impl["package"], impl["version"], impl["function"]].append(item)
        if entry["id"] not in explained:
            unexercised += 1

    tables = {name: defaultdict(list) for name in SECTIONS.values()}
    for (kind, method_id, package, version, function), items in grouped.items():
        language = items[0]["implementation"]["language"]
        tokens, icon = _language(language)
        ref = references.get((method_id, items[0].get("reference_id")))
        tables[SECTIONS[kind]][method_id].append({
            "id": f"ref-{items[0]['id']}",
            "kind": kind,
            "role": ref["role"] if ref else None,
            "package": package,
            "version": version,
            "function": function,
            "language": language,
            "languages": tokens,
            "icon": icon,
            "entries": items,
        })

    result = {}
    for name, table in tables.items():
        cards = []
        for method_id, refs in table.items():
            refs.sort(key=lambda ref: (ref["package"].casefold(), ref["function"]))
            suffix = "" if name == "problems" else f"--{name}"
            cards.append(_card(method_id, refs, index, accents, suffix))
        result[name] = sorted(cards, key=lambda card: (card["name"].casefold(), card["method_id"]))

    pairs = []
    for method_id, rows in sorted((outside_pairs or {}).items()):
        if not rows:
            continue
        names = sorted({f"{row['left']['implementation']} and {row['right']['implementation']}" for row in rows})
        deltas = [abs(row["delta"]) for row in rows if isinstance(row.get("delta"), (int, float))]
        largest = f" (largest difference {max(deltas):.3g})" if deltas else ""
        plural = "s" if len(rows) != 1 else ""
        sentence = REFERENCE_PAIR_NOTES.get(method_id) or (
            f"{', '.join(names)} disagree on {len(rows)} comparison{plural}{largest}."
        )
        method = index.get(method_id)
        pairs.append({"method_id": method_id, "name": method["name"] if method else method_id,
                      "page": method["page"] if method else None, "sentence": sentence,
                      "count": len(rows), "pairs": names})
    pairs.sort(key=lambda pair: pair["name"].casefold())
    cards = [card for section in SECTIONS.values() for card in result[section]]
    refs = [ref for card in cards for ref in card["references"]]
    result["families"] = [
        {"key": family, "label": FAMILY_LABELS.get(family, family.replace("_", " ").capitalize()),
         "accent": accents[family],
         "count": sum(len(card["references"]) for card in cards if card["family"] == family)}
        for family in families if any(card["family"] == family for card in cards)
    ]
    result["languages"] = [(key, label, sum(key in ref["languages"] for ref in refs))
                           for key, label in LANGUAGES]
    counts = {kind: sum(ref["kind"] == kind for ref in refs) for kind in KINDS}
    internal_gaps = {(e["method_id"], e.get("reference_id")): e["id"] for e in entries
                     if e["nature"] == "measurement-gap" and e.get("reference_id") and not e.get("problem_only")}
    result.update(
        labels=KINDS, kinds=counts, problem_count=counts["faulty"], choice_count=counts["choice"],
        rounding_count=counts["rounding"], total=len(refs), unexercised=unexercised,
        manual_evidence=[e for e in entries if e["nature"] == "measurement-gap"
                         and not e.get("reference_id") and not e.get("problem_only")],
        notes=[e for e in entries if e["nature"] == "agreement"
               or (e["nature"] == "measurement-gap" and e.get("problem_only"))],
        pairs=pairs, internal_anchors=list(internal_gaps.values()),
        gaps=[gap for gap in engine.get("additional_reference_gaps", ())
              if (gap["method"], gap["reference"]) not in internal_gaps],
    )
    return result
