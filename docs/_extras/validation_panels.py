"""Render scientific validation panels from recorded comparison edges."""

from collections import defaultdict
from html import escape
from math import isfinite


def _numeric(value):
    return isinstance(value, (float, int)) and isfinite(value)


def _name(run):
    if run["role"] == "native" and run.get("mode") != "sdk":
        return "Native C++"
    return run["implementation"]


def _differences(row):
    check = row.get("validation") or {}
    absolute = check.get("max_abs_diff")
    if absolute is None and "absolute" in row["metric"].lower():
        absolute = row.get("delta")
    relative = check.get("max_rel_diff")
    metric = "Maximum relative difference"
    if relative is None:
        relative = check.get("relative_error")
        metric = check.get("relative_metric") or metric
    return absolute, relative, metric


def reference_results(rows, pairs, *, mode="cli"):
    """Aggregate the native/reference and reference/reference measurements by pair."""
    groups = defaultdict(list)
    for row in (*rows, *pairs):
        if row["mode"] != mode or row["relation"] not in {
            "primary",
            "secondary",
            "unqualified",
            "reference-pair",
        }:
            continue
        left, right = sorted(
            (row["left"], row["right"]),
            key=lambda run: (_name(run) != "Native C++", _name(run)),
        )
        relation = row["relation"]
        versions = tuple(run.get("version") or "" for run in (left, right))
        groups[relation, _name(left), _name(right), versions].append(row)
    comparisons = []
    for (relation, left, right, versions), records in sorted(groups.items()):
        observed = {row.get("equivalence") for row in records}
        verdicts = {row["status"] for row in records}
        if relation == "primary":
            status = next(
                (
                    state
                    for state in ("fail", "warning", "pending-requalification", "pass")
                    if state in verdicts
                ),
                "measured",
            )
        else:
            status = (
                "outside"
                if "outside" in observed
                else "within"
                if "within" in observed
                else "measured"
            )
        magnitudes = [_differences(row) for row in records]
        relative = max(
            ((rel, metric) for _, rel, metric in magnitudes if _numeric(rel)),
            default=(None, ""),
        )
        comparisons.append(
            {
                "relation": relation,
                "left": left,
                "right": right,
                "versions": versions,
                "status": status,
                "fixtures": len({row["fixture"] for row in records}),
                "max_abs": max(
                    (value for value, _, _ in magnitudes if _numeric(value)),
                    default=None,
                ),
                "max_rel": relative[0],
                "relative_metric": relative[1],
            }
        )
    return comparisons


def validation_panel(detail):
    """Keep one interactive view of the recorded comparisons and their run table."""
    method = detail["method"]
    url = escape(method["details"])
    explorer = ""
    if detail.get("hosts"):
        explorer = (
            "<p>Choose a dataset or filter the implementations. Select a point to find "
            "the corresponding run in the table. The differences measure agreement "
            "with the selected comparison. They do not measure prediction accuracy on new samples.</p>"
            f'<iframe class="method-explorer" title="Run comparisons for {escape(method["name"])}" '
            f'loading="lazy" src="../{url}&amp;embedded=1"></iframe>'
        )
    return (
        '<div class="site-validation">'
        f'<nav class="method-links" aria-label="Validation resources"><a href="../{url}">Open full results</a>'
        f'<a href="../validation.html#{escape(method["id"])}">Validation matrix</a>'
        '<a href="../benchmarks/protocol.html">How comparisons work</a></nav>'
        f"{explorer}</div>"
    )
