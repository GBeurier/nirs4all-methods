"""Generate method-page test documentation from the campaign shipped with the site."""

from collections import Counter, defaultdict
from html import escape
from urllib.parse import quote, urlencode

from comparison_families import scientific_reference

from catalog.scripts.validation_status import archived_reference

# Evidence producers used by the documentation workflow.
PROTOCOLS = {
    "predict": (
        "Held-out prediction",
        "Fit on the training rows and compare predictions on separate evaluation rows.",
        "qualify_predict.py",
    ),
    "mb-pls-r-heldout": (
        "MB-PLS held-out prediction",
        "Fit on the same calibration blocks, then compare predictions and predictive RMSE on separate rows.",
        "qualify_mb_pls_r.py",
    ),
    "compute-variants": (
        "CPU build comparison",
        "Compare accelerated builds with portable Methods on the same inputs.",
        "qualify_compute_variants.py",
    ),
    "compute-variants-cuda": (
        "CUDA build comparison",
        "Compare CUDA and portable predictions on the same held-out rows and record an observed cuBLAS call.",
        "qualify_compute_variants.py",
    ),
    "registry": (
        "Registry comparison",
        "Run the native method and the named reference using the recorded fit and output protocol.",
        "registry_evidence.py",
    ),
    "synthetic-registry": (
        "Synthetic registry challenge",
        "Compare each method's declared outputs across matrix shapes, distributions and input units.",
        "synthetic_registry_campaign.py",
    ),
    "family": (
        "Method-specific tests",
        "Replay the named fixture or execute the recorded mathematical or regression check.",
        "family_evidence.py",
    ),
    "live-spectral-v1": (
        "Direct C++ spectral and diagnostic tests",
        "Run the standalone C ABI probe and the independent reference against the same recorded inputs.",
        "spectral_live_evidence.py",
    ),
    "registry-heldout": (
        "Direct C++ held-out prediction",
        "Fit on the calibration rows and compare the predictions on independent evaluation rows.",
        "qualify_registry_predictions.py",
    ),
    "registry-selector": (
        "Direct C++ selected feature indices",
        "Compare selected columns on the same features, responses and explicit calibration folds.",
        "qualify_registry_selectors.py",
    ),
    "registry-splitter": (
        "Direct C++ ordered split indices",
        "Compare ordered calibration and evaluation indices against the independent splitter.",
        "qualify_registry_splitters.py",
    ),
    "registry-model-observation": (
        "Direct C++ matched model outputs",
        "Compare the same fitted reconstruction or held-out prediction under the recorded reference parameters.",
        "qualify_model_observations.py",
    ),
    "standalone-originals": (
        "Standalone C++ outputs and binding fixtures",
        "Execute the same operation through the public C ABI and compare the recorded typed outputs.",
        "run_standalone_originals.py",
    ),
    "matched-diagnostic-hosts-v1": (
        "Dedicated diagnostic binding tests",
        "Run the standalone C++ probe and the default bindings on the same recorded inputs.",
        "run_matched_diagnostic_hosts.py",
    ),
    "matched-direct-spectral-hosts-v1": (
        "Direct binding spectral tests",
        (
            "Run the generic fit and transform role of each binding on the exact arrays of the direct spectral "
            "scenario, then compare each output with C++ bit for bit and with the independent reference by the "
            "recorded rule."
        ),
        "run_matched_direct_spectral_hosts.py",
    ),
}


def _value(value):
    if isinstance(value, dict):
        return " · ".join(
            f"<code>{escape(key)}</code> = {_value(item)}"
            for key, item in value.items()
        )
    if isinstance(value, list):
        return ", ".join(_value(item) for item in value)
    if isinstance(value, bool):
        return str(value).lower()
    return escape(str(value))


def _field(label, value):
    if value is None or value == {} or value == []:
        return ""
    return f"<dt>{escape(label)}</dt><dd>{_value(value)}</dd>"


INFORMATIONAL = {
    "expected_refusal", "native_invariant", "native_invariant_required",
    "informational", "non_independent_oracle", "optional_runtime_unavailable", "reference_withdrawn",
    "related_comparison",
}


def _status(status):
    tone = "pass" if status == "pass" else "info" if status in INFORMATIONAL else "fail"
    return (f'<span class="n4-protocol-status is-{tone}" data-status="{escape(status)}">'
            f'{escape(status.replace("_", " "))}</span>')


def _case(cell, revision, link_source):
    scenario = cell.get("scenario", {})
    test = cell.get("test", {})
    case = (
        scenario.get("id") or test.get("case") or test.get("path") or test.get("suite")
    )
    parts = [
        _field("Operation", cell["operation"]),
        _field("Evidence type", cell.get("source_kind")),
        _field("What is checked", cell.get("witness")),
        _field("Expected output", cell.get("expected_output")),
    ]
    parts.extend(_field("Binding or runtime limit", limit) for limit in cell.get("route_limits", ()))
    config = {
        k: v
        for k, v in scenario.items()
        if k not in {"inputs", "id", "fixture", "method", "profiles"} and v is not None
    }
    parts.extend(
        (
            _field("Configuration", config),
            _field(
                "Input shapes",
                {
                    k: v["shape"]
                    for k, v in scenario.get("inputs", {}).items()
                    if "shape" in v
                },
            ),
            _field("Fixture cases", cell.get("scenario_ids")),
            _field("Fixture", cell.get("fixture") or scenario.get("fixture")),
        )
    )
    operands = cell.get("operands", {})
    for key in dict.fromkeys(edge.get("right") for edge in cell.get("comparisons", [])):
        if key in operands:
            operand = operands[key]
            identity = {
                k: operand[k]
                for k in ("library", "language", "version", "symbol", "implementation", "predict_symbol")
                if k in operand
            }
            if "versions" in operand:
                identity["recorded environment"] = operand["versions"]
            parts.append(_field(f"Comparison basis · {key}", identity))
    reference_label = "Reference information"
    if cell.get("source_kind") == "frozen_replay" and not scientific_reference(cell):
        reference_label = "Regression fixture provenance"
    parts.extend(
        (
            _field(reference_label, cell.get("reference")),
            _field("Acceptance criterion", cell.get("metric")),
            _field("Recorded output metrics", cell.get("metrics")),
            _field("Executed dataset measurements", cell.get("measurements")),
            _field("Related operations and controls", {
                name: {key: value for key, value in detail.items()
                       if key in {"status", "reason", "rmse_rel", "symbol", "versions", "rank_max"}}
                for name, detail in cell.get("diagnostics", {}).items() if isinstance(detail, dict)
            }),
        )
    )
    criteria = []
    for edge in cell.get("comparisons", []):
        rule = {
            k: v
            for k, v in edge.items()
            if k
            in {
                "metric",
                "output",
                "rtol",
                "atol",
                "max_absolute_delta",
                "value",
                "direction",
                "tolerance",
                "denominator",
                "absolute_protection",
            }
        }
        if rule and rule not in criteria:
            criteria.append(rule)
    parts.extend(_field("Recorded comparison rule", rule) for rule in criteria)
    reasons = dict.fromkeys(
        str(reason)
        for reason in [
            cell.get("reason"),
            *cell.get("failures", []),
            *(edge.get("reason") for edge in cell.get("comparisons", [])),
        ]
        if reason
    )
    parts.extend(_field("Diagnostic", reason) for reason in reasons)
    path = (test.get("source") or test.get("path") or "").split(":")[0]
    if test:
        parts.append(_field("Test entry", test))
    if path and link_source:
        parts.append(
            f'<dt>Test source</dt><dd><a href="https://github.com/GBeurier/nirs4all-methods/blob/{quote(revision, safe="")}/{quote(path)}">{escape(path)}</a></dd>'
        )
    return (f'<details class="n4-case"><summary>{_value(case or cell["operation"])} '
            f'{_status(cell["status"])}</summary><dl>{"".join(parts)}</dl></details>')


def protocol_sections(receipts, *, link_source=True):
    """Group only actually recorded runs by stable method ID and test procedure."""
    by_method = defaultdict(list)
    for filename, receipt in receipts.items():
        name = filename.removesuffix("-evidence-v1.json").removesuffix(".json")
        if name not in PROTOCOLS:
            continue
        title, purpose, producer = PROTOCOLS[name]
        revision = receipt["release_sha"]
        dirty = receipt["source_dirty"]
        source_links = link_source and not dirty
        groups = defaultdict(list)
        for cell in receipt["cells"]:
            if archived_reference(cell):
                continue
            method = cell.get("catalog_id")
            if name in {"family", "live-spectral-v1", "registry-heldout", "registry-selector", "registry-splitter", "registry-model-observation", "standalone-originals"}:
                method = cell["method"]
            if method is None and name in {"registry", "synthetic-registry"}:
                method = "registry." + cell["method"]
            if method:
                groups[method].append(cell)
        for method, cells in groups.items():
            counts = Counter(c["status"] for c in cells)
            summary = " ".join(f"<span>{n} {_status(status)}</span>" for status, n in counts.items())
            source = f'<a href="../_static/{filename}">Run record (JSON)</a>'
            if source_links:
                source += f' · <a href="https://github.com/GBeurier/nirs4all-methods/blob/{quote(revision, safe="")}/benchmarks/cross_binding/{producer}">Evidence producer</a>'
            else:
                source += f" · <code>{escape(producer)}</code>"
            version = "local modified checkout" if dirty else escape(revision[:12])
            runtime = receipt.get("host", {}).get("python")
            environment = _field("Python runtime", runtime) + _field(
                "Reference environment", receipt.get("reference_environment")
            )
            environment = f"<dl>{environment}</dl>" if environment else ""
            items = "".join(_case(c, revision, source_links) for c in cells)
            by_method[method].append(
                f'<details class="n4-protocol" data-producer="{name}"><summary><strong>{title}</strong> '
                f'<span class="n4-summary-counts">{summary}</span></summary>'
                f'<p>{purpose}</p><p>{source} · {version}</p>{environment}{items}</details>'
            )
    return by_method


def sdk_protocol_section(method):
    """Summarize measured pipeline procedures and link their archived recipes."""
    scenarios = method.get("pipelineScenarios", [])
    if not scenarios:
        return ""
    groups = defaultdict(list)
    for scenario in scenarios:
        protocol = scenario.get("comparisonProtocol") or "SDK comparison"
        groups[protocol].append(scenario)
    items = []
    for protocol, runs in groups.items():
        counts = Counter(run["native"]["referenceCheck"] for run in runs)
        summary = " ".join(f"<span>{count} {_status(status)}</span>" for status, count in counts.items())
        notes = " ".join(dict.fromkeys(run["basisNote"] for run in runs if run.get("basisNote")))
        deltas = [run["native"].get("referenceDelta", {}) for run in runs]
        rules = sorted({f'{delta["metric"]} ≤ {delta["tolerance"]:g}' for delta in deltas if "tolerance" in delta})
        link = "../pipeline-replay.html?" + urlencode({"method": method["id"], "scenario": runs[0]["id"]})
        details = f"<p>{escape(notes)}</p>" if notes else ""
        thresholds = f"<p>{escape(' · '.join(rules))}</p>" if rules else ""
        items.append(
            f'<li><strong>{escape(protocol)}</strong> {summary}{details}{thresholds}'
            f'<p><a href="{escape(link, quote=True)}">Inspect the archived recipes and results</a></p></li>'
        )
    return '<div class="n4-sdk-protocols"><h4>n4a procedures</h4><ul>' + "".join(items) + "</ul></div>"
