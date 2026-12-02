#!/usr/bin/env python3
"""Summarize live parity CSVs. Inspect by default; use --out to save a snapshot.

Strict mode requires evidence and rejects recorded errors, missing comparisons,
and divergences. The CI cell inventory is checked separately by its producer.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "docs" / "_extras"))

DEFAULT_RESULTS = REPO / "benchmarks" / "cross_binding" / "results"


def build_summary(results_dir: Path) -> dict:
    """Method-level parity summary, derived from the dashboard payload."""
    from build_landing import build_payload  # local import: needs no libn4m

    payload = build_payload(results_dir)["payload"]
    methods = payload["method_scores"]
    return {
        "generated_at": payload["generated_at"],
        "host": payload.get("host", {}),
        "scenario_model": "(method, n, p, seed, backend) — see parity/SCENARIOS_MIN.md",
        "methods": methods,
        "totals": totals(methods),
    }


def totals(methods: dict) -> dict:
    reference: Counter = Counter()
    binding: Counter = Counter()
    for scores in methods.values():
        reference.update(scores["reference"])
        binding.update(scores["binding"])
    return {"methods": len(methods), "reference": dict(reference), "binding": dict(binding)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, help="write the summary to this file")
    ap.add_argument("--method", default="all", help="one dashboard method id, or 'all'")
    ap.add_argument("--strict", action="store_true",
                    help="require a completed comparison and reject failed verdicts")
    args = ap.parse_args(argv)

    summary = build_summary(args.results)
    if args.method != "all":
        if args.method not in summary["methods"]:
            print(f"no evidence for method: {args.method}", file=sys.stderr)
            return 2
        summary["methods"] = {args.method: summary["methods"][args.method]}
        summary["totals"] = totals(summary["methods"])

    t = summary["totals"]
    print(f"  methods:            {t['methods']}")
    print(f"  reference verdicts: {dict(sorted(t['reference'].items()))}")
    print(f"  binding verdicts:   {dict(sorted(t['binding'].items()))}")
    if not summary["methods"] or not any(t["reference"].values()) and not any(t["binding"].values()):
        print(f"no parity evidence in {args.results}", file=sys.stderr)
        return 1

    failed_verdicts = {"error", "not_run", "drift", "divergent"}
    failures = 0
    for method, scores in summary["methods"].items():
        verdicts = Counter(scores["reference"])
        verdicts.update(scores["binding"])
        failed = {key: count for key, count in verdicts.items() if key in failed_verdicts}
        if failed or not verdicts.get("exact"):
            print(f"  {method}: {failed or 'no completed passing comparison'}")
            failures += 1
    if args.strict and failures:
        return 1

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"parity summary → {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
