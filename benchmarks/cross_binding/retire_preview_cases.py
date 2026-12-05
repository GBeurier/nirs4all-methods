# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Copy a staged preview without the named cases, so a re-recorded set can be staged in their place.

``stage_spectral_sdk_preview --predictions`` refuses a case ID that the preview already holds, and a
staged preview cannot replace an archive in place. This tool writes a new preview that keeps every other
case byte for byte (hard links on one filesystem, copies otherwise) and drops the named cases from the
index. The source preview is not changed. The next stage verifies the whole tree again.

    python -m benchmarks.cross_binding.retire_preview_cases --preview P --ids IDS_FILE --out OUT [--report R]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def retire(preview: Path, ids: set[str], out: Path) -> dict:
    index = json.loads((preview / "index.json").read_bytes())
    present = {case["id"]: method for method, entry in index.items() for case in entry["cases"]}
    if missing := sorted(ids - set(present)):
        raise ValueError(f"cases not in the preview: {missing}")
    if out.exists():
        raise FileExistsError(out)
    retired = {(present[case_id], case_id) for case_id in ids}
    link = os.link if preview.stat().st_dev == out.parent.stat().st_dev else shutil.copy2

    def ignore(directory, names):
        relative = Path(directory).relative_to(preview).parts
        if len(relative) == 1:
            return [name for name in names if (relative[0], name) in retired]
        return []

    shutil.copytree(preview, out, copy_function=link, ignore=ignore)
    kept = {}
    for method, entry in index.items():
        cases = [case for case in entry["cases"] if case["id"] not in ids]
        if not cases:
            shutil.rmtree(out / method, ignore_errors=True)
            continue
        kept[method] = {**entry, "cases": cases,
                        "scenarios": [item for item in entry["scenarios"] if item["id"] not in ids]}
    (out / "index.json").unlink()
    (out / "index.json").write_text(json.dumps(kept))
    return {"source": str(preview), "out": str(out), "retired": sorted(ids),
            "kept_cases": sum(len(entry["cases"]) for entry in kept.values()),
            "methods_without_cases": sorted(set(index) - set(kept))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True, help="File with one case ID per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = retire(args.preview.resolve(), {line.strip() for line in args.ids.read_text().splitlines() if line.strip()},
                    args.out.resolve())
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "retired"} | {"retired": len(report["retired"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
