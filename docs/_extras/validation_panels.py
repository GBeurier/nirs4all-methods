"""Render scientific validation panels from recorded comparison edges."""

from collections import defaultdict
from html import escape
from math import floor, isfinite, log10

VERDICTS = {
    "pass": "Pass",
    "warning": "Warning",
    "fail": "Fail",
    "pending-requalification": "Pending requalification",
    "outside": "Outside budget",
    "within": "Within budget",
    "measured": "Measured",
}


def _numeric(value):
    return isinstance(value, (float, int)) and isfinite(value)


def _sci(value):
    return f"{value:.2e}" if _numeric(value) else "—"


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


def _status(status):
    label = VERDICTS[status]
    return f'<span class="site-status is-{status}">{label}</span>'


def _pair(row):
    return ' <span aria-hidden="true">↔</span> '.join(
        f"{escape(name)}{' ' + escape(version) if version and name != 'Native C++' else ''}"
        for name, version in zip(
            (row["left"], row["right"]), row["versions"], strict=True
        )
    )


def _section(title, comparisons):
    if not comparisons:
        return f"<h3>{title}</h3><p>No matched comparison is recorded.</p>"
    absolute_count = sum(_numeric(row["max_abs"]) for row in comparisons)
    relative_count = sum(_numeric(row["max_rel"]) for row in comparisons)
    field = "max_rel" if relative_count > absolute_count else "max_abs"
    positive = [
        row[field] for row in comparisons if _numeric(row[field]) and row[field] > 0
    ]
    low = floor(log10(min(positive))) if positive else -16
    high = floor(log10(max(positive))) + 1 if positive else 0
    scale_name = "Relative" if field == "max_rel" else "Absolute"
    scale = (
        f'<p class="comparison-scale">{scale_name} difference · log scale '
        f"from 1e{low} to 1e{high} · zero at the left edge</p>"
        if positive
        else ""
    )
    bars, table = [], []
    for row in comparisons:
        name, status = _pair(row), _status(row["status"])
        absolute, relative = row["max_abs"], row["max_rel"]
        axis = ""
        value = row[field]
        if _numeric(value):
            position = 0 if value == 0 else (log10(value) - low) / (high - low)
            axis = (
                '<span class="comparison-track" aria-hidden="true">'
                f'<i class="is-{row["status"]}" style="--position:{position:.4f}"></i></span>'
            )
        bars.append(
            f"<li><div><span>{name}</span>{status}</div>{axis}<dl><div><dt>Abs</dt><dd>{_sci(absolute)}</dd></div>"
            f'<div><dt>Rel</dt><dd title="{escape(row["relative_metric"])}">{_sci(relative)}</dd></div></dl></li>'
        )
        table.append(
            f'<tr><th scope="row">{name}</th><td>{row["fixtures"]}</td><td>{_sci(absolute)}</td>'
            f'<td title="{escape(row["relative_metric"])}">{_sci(relative)}</td><td>{status}</td></tr>'
        )
    return (
        f'<h3>{title}</h3>{scale}<ul class="comparison-plot">{"".join(bars)}</ul>'
        '<details class="comparison-fold"><summary>Comparison table</summary>'
        f'<div class="comparison-scroll" tabindex="0" role="region" aria-label="{title}">'
        '<table><thead><tr><th scope="col">Comparison</th><th scope="col">Fixtures</th>'
        '<th scope="col">Max abs.</th><th scope="col">Max recorded rel.</th><th scope="col">Result</th>'
        f"</tr></thead><tbody>{''.join(table)}</tbody></table></div></details>"
    )


def validation_panel(detail):
    """Plot the best-covered numeric delta and show both as values."""
    method = detail["method"]
    measurements = detail["reference_results"]
    native = [
        row
        for row in measurements
        if row["relation"] in {"primary", "secondary", "unqualified"}
    ]
    reference = [row for row in measurements if row["relation"] == "reference-pair"]
    legend = (
        '<p class="comparison-scale">Values are maxima across the recorded fixtures and output fields. '
        "Relative differences use the metric recorded by each test. A dash means no numeric delta was recorded.</p>"
        if measurements
        else ""
    )
    links = f'<a href="../{escape(method["details"])}">Fixtures, bindings and build comparisons</a>'
    links += f' · <a href="../validation.html#{escape(method["id"])}">Matrix row</a>'
    if "sdk_reference_results" in detail:
        sdk = _section("Reference vs in-n4a SDK", detail["sdk_reference_results"])
    else:
        sdk = '<div class="validation-mode"><strong>In-n4a SDK</strong><span>pending: SDK update</span></div>'
    explorer = ""
    if detail.get("hosts"):
        explorer = (
            '<h3>Differences and timings</h3>'
            '<p>Inspect individual fixtures and all five SDKs. The chart and run table share the filters.</p>'
            f'<iframe class="method-explorer" title="Run comparisons for {escape(method["name"])}" '
            f'loading="lazy" src="../{escape(method["details"])}&amp;embedded=1"></iframe>'
        )
    return (
        '<div class="site-validation">'
        + explorer
        + sdk
        + "<p>Native C++ and the in-n4a SDK run are validated against the primary reference. "
        "Every binding and build variant is validated against native C++. "
        "Secondary comparisons report agreement. The primary gives the science verdict.</p>"
        + legend
        + _section("Reference vs native", native)
        + _section("Reference vs reference", reference)
        + f'<p>{links} · <a href="../benchmarks/protocol.html">Validation protocol</a></p></div>'
    )
