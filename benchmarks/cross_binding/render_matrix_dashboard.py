#!/usr/bin/env python3
"""Export the shared Methods comparison browser as one self-contained HTML file."""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DOCS / "_extras"))
from comparison_bindings import DEDICATED, ROLES
from comparison_site import load_qualification, presentation, qualification_passed


def script_json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-docs", action="store_true", help="Link to the Sphinx site beside the exported HTML.")
    parser.add_argument("--csv", type=Path, help="Single orchestrator CSV; defaults to the archived dashboard JSON.")
    parser.add_argument("--template", type=Path, default=DOCS / "_templates/comparison.html")
    parser.add_argument("--predict-evidence", type=Path)
    parser.add_argument("--family-evidence", type=Path)
    parser.add_argument("--registry-evidence", type=Path)
    parser.add_argument("--ui-package", type=Path, default=os.environ.get("N4M_UI_PACKAGE_DIR", DOCS / "_build/ui/node_modules/nirs4all-ui"))
    args = parser.parse_args()
    if args.csv:
        from build_landing import build_payload
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(args.csv, Path(tmp) / "full_matrix.csv")
            archive = build_payload(Path(tmp))["payload"]
    else:
        archive = json.loads((DOCS / "_static/bench-data.json").read_text())
    raw = {"archive": archive}
    sets = [("archive", "Benchmark CSV" if args.csv else "Archived benchmark matrix")]
    companions = {}
    if args.predict_evidence:
        raw["predict"], companions = load_qualification(args.predict_evidence, args.family_evidence, args.registry_evidence)
        sets.insert(0, ("predict", "Candidate qualification"))
        if not args.csv and qualification_passed(companions):
            raw.pop("archive")
            sets.pop()
    base = "./" if args.local_docs else "https://methods.nirs4all.org/"
    data = {key: presentation(DOCS, obj, key, companions) for key, obj in raw.items()}
    raw.update({name: receipt for name, (receipt, _) in companions.items() if name not in {ROLES, DEDICATED}})
    for dataset in data.values():
        for method in dataset["methods"]:
            if method.get("documentation"):
                method["documentation"] = base + method["documentation"]
    bundle = args.ui_package / "dist/browser"
    notices = [args.ui_package / "LICENSE", args.ui_package / "LICENSING.md", args.ui_package / "THIRD_PARTY_NOTICES.md",
               *(args.ui_package / "assets/method-languages").glob("LICENSE.*"),
               *(p for p in (args.ui_package / "LICENSES").rglob("*") if p.is_file())]
    inline = {"styles": (bundle / "browser.css").read_text() + (DOCS / "_static/comparison.css").read_text(),
              "bundle": (bundle / "nirs4all-ui-browser.iife.js").read_text(),
              "controller": (DOCS / "_static/comparison.js").read_text(),
              "data": script_json(data), "raw": script_json(raw),
              "licenses": script_json({str(p.relative_to(args.ui_package)): p.read_text() for p in notices})}
    template = Environment(autoescape=True).from_string(args.template.read_text())
    page = template.render(comparison_sets=sets, inline=inline,
                           comparison_primary_file=data[sets[0][0]]["source"],
                           validation_inventory=bool(companions.get("catalog-execution-v1.json")),
                           logo="data:image/svg+xml;base64," + base64.b64encode((DOCS / "_static/brand/horizontal.svg").read_bytes()).decode(),
                           pathto=lambda path, asset=False: base + path + ("" if asset else ".html"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
