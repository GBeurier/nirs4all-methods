# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""List the scopes whose declared third-party route the strict SDK release matrix still owes.

The strict matrix, not a hand-picked list, names the cells to measure. For each ``METHOD=ROUTE``
target this reads every scope whose cell is ``missing`` and keeps those the matrix reports as gaps
(a scope whose gap is carried by another member of its proven analysis group stays with that
member). Each gap scope is paired with the preview case that can hold the evidence:

* ``carriers``: scopes with a matched-route receipt, which accept host library runs
  (``run_r_matched_libraries``);
* ``slot_cases``: plain prediction cases of the analysis group, which accept a library slot
  archive (``run_prediction_library_slots``).

Nothing is filtered by numeric outcome; the runners refuse inexact scopes with a recorded reason.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

RECEIPT = "matched-receipt.json"
REFERENCE = "python-reference.n4a"


def select(matrix: dict, preview: Path, targets: list[str]) -> dict:
    """Return the strict gap scopes of every ``METHOD=ROUTE`` target with the cases that can carry them."""
    selection = {
        "matrix_sha256": matrix["sdk_index_sha256"],
        "release_sha": matrix["release_sha"],
        "targets": {},
    }
    for target in targets:
        method, route = target.split("=", 1)
        entry = matrix["methods"][method]
        gaps = {
            gap["scope"]
            for gap in entry["gaps"]
            if gap["kind"] == "third_party" and gap["route"] == route
        }
        statuses, rows, carried = Counter(), [], []
        for scope in entry["scopes"]:
            cell = scope["third_parties"].get(route)
            if cell is None:
                statuses["not obligated"] += 1
                continue
            statuses[cell["status"]] += 1
            if cell["status"] != "missing":
                continue
            if scope["id"] not in gaps:
                carried.append(scope["id"])
                continue
            members = (scope.get("analysis_scope") or {}).get("members") or [
                scope["id"]
            ]
            slot = next(
                (
                    member
                    for member in members
                    if not (preview / method / member / RECEIPT).is_file()
                    and (preview / method / member / REFERENCE).is_file()
                ),
                None,
            )
            rows.append(
                {
                    "scope": scope["id"],
                    "analysis_members": members,
                    "dataset_sha256": scope["dataset_sha256"],
                    "matched_receipt": (
                        preview / method / scope["id"] / RECEIPT
                    ).is_file(),
                    "slot_case": slot,
                }
            )
        selection["targets"][target] = {
            "cell_statuses": dict(statuses),
            "gap_scopes": [row["scope"] for row in rows],
            "carried_by_group_member": carried,
            "carriers": [row["scope"] for row in rows if row["matched_receipt"]],
            "without_receipt": [
                row["scope"] for row in rows if not row["matched_receipt"]
            ],
            "slot_cases": sorted(
                {row["slot_case"] for row in rows if row["slot_case"]}
            ),
            "slot_cases_without_receipt": sorted(
                {
                    row["slot_case"]
                    for row in rows
                    if row["slot_case"] and not row["matched_receipt"]
                }
            ),
            "no_slot_case": [row["scope"] for row in rows if not row["slot_case"]],
            "rows": rows,
        }
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument(
        "--target", action="append", required=True, metavar="METHOD=ROUTE"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    selection = select(json.loads(args.matrix.read_bytes()), args.preview, args.target)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(selection, file, indent=1, allow_nan=False)
        file.write("\n")
    for target, body in selection["targets"].items():
        print(
            target,
            body["cell_statuses"],
            "gap scopes",
            len(body["gap_scopes"]),
            "carriers",
            len(body["carriers"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
