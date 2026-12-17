"""Project the method catalogue and divergence register into the Sphinx site."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from html import escape
from pathlib import Path

from build_methods import parse_methods_catalog
from comparison_data import comparison_index
from method_article import article_path
from method_page_layout import compatibility_options, layout_method
from reference_problems import entry_risk, problem_page, with_summaries
from sphinx.util import logging

LOGGER = logging.getLogger(__name__)

# Catalogue YAML family names, with prefixes for families that share one task.
TASKS = (
    (
        "scatter",
        "Scatter correction & normalisation",
        "Reduce scatter, intensity differences and scale effects.",
        (
            "preprocessing.scatter",
            "preprocessing.scaling",
            "preprocessing.orthogonalization",
        ),
    ),
    (
        "baseline",
        "Baseline correction",
        "Estimate and remove baseline drift or background.",
        ("preprocessing.baselines",),
    ),
    (
        "derivatives",
        "Derivatives & smoothing",
        "Smooth noise, resolve bands and compute spectral derivatives.",
        (
            "preprocessing.derivatives",
            "preprocessing.smoothing",
            "preprocessing.wavelets",
        ),
    ),
    (
        "alignment",
        "Alignment & warping",
        "Align peaks and place spectra on a common wavelength grid.",
        ("preprocessing.alignment", "preprocessing.resampling"),
    ),
    (
        "signal",
        "Signal conversion & preprocessing",
        "Convert measurement units, correct splices and combine preprocessing operators.",
        ("preprocessing.signal_conversion", "preprocessing.specialized"),
    ),
    (
        "transfer",
        "Calibration transfer",
        "Apply a calibration across instruments or measurement domains.",
        ("preprocessing.transfer", "models.transfer"),
    ),
    (
        "selection",
        "Variable selection",
        "Find informative wavelengths and intervals.",
        ("selection", "preprocessing.feature_selection", "filters.feature"),
    ),
    (
        "models",
        "Regression & classification",
        "Fit PLS, multiblock, sparse, kernel, local and ensemble models.",
        ("models",),
    ),
    (
        "validation",
        "Model validation, splitting & utilities",
        "Partition samples, score chains, tune calibration and prepare models for deployment.",
        (
            "splitters",
            "model_selection",
            "diagnostics.validation",
            "diagnostics.variance_components",
            "utilities.sweep",
        ),
    ),
    (
        "diagnostics",
        "Outlier detection & diagnostics",
        "Screen samples, monitor models and interpret predictions.",
        (
            "filters",
            "diagnostics.clustering",
            "diagnostics.explain",
            "diagnostics.pls",
            "diagnostics.preflight",
        ),
    ),
    (
        "augmentation",
        "Data augmentation",
        "Simulate realistic variability in training spectra.",
        ("augmentation",),
    ),
    (
        "statistics",
        "Metrics & statistics",
        "Measure model performance, test differences and summarise data.",
        ("diagnostics", "utilities"),
    ),
)

MODEL_GROUPS = {
    "aom_pop.aom": "AOM & POP regression",
    "models.pls": "PLS family, PCR & kernel PLS",
    "models.multiblock": "Multiblock models",
    "models.sparse": "Sparse models",
    "models.local": "Local models",
    "models.ensembles": "Ensembles",
    "models.classification": "Classification",
    "models.regularized": "Regularised regression",
    "models.heads": "Generalised linear & ordinal models",
    "models.specialized": "Specialised latent models",
    "models.neural": "Neural models",
}


def analytical_task(family: str, display_family: str = "") -> str:
    """Use the most specific declared prefix (for example filters.feature)."""
    if family.startswith("aom_pop."):
        return {"models": "models", "preprocessing": "signal", "utilities": "validation"}[display_family]
    matches = [
        (len(prefix), task)
        for task, _, _, families in TASKS
        for prefix in families
        if family == prefix or family.startswith(prefix + ".")
    ]
    if not matches:
        raise ValueError(f"No analytical task assigned to catalogue family {family}")
    return max(matches)[1]


def _catalogue_body(groups: dict, toctree: str) -> str:
    parts = [
        "# Methods catalogue",
        "",
        "Choose an analytical task, then open a method for its scientific basis, parameters and validation.",
        "",
        "```{raw} html",
        (
            '<div class="catalogue-tools"><label for="catalogue-search">Find a method</label>'
            '<input type="search" id="catalogue-search" placeholder="Name, abbreviation, or catalogue ID" '
            'aria-controls="catalogue-groups"><span id="catalogue-count" role="status"></span></div>'
        ),
        '<nav class="catalogue-jump" aria-label="Analytical tasks">',
    ]
    for key, label, _, _ in TASKS:
        parts.append(
            f'<a href="#{key}">{escape(label)} <small>{len(groups[key])}</small></a>'
        )
    parts.extend(['</nav><div id="catalogue-groups">', "```", ""])
    for key, label, description, _ in TASKS:
        parts.extend(
            [
                "```{raw} html",
                f'<section class="catalogue-group" id="{key}">',
                f"<h2>{escape(label)}</h2><p>{escape(description)}</p>",
            ]
        )
        subgroups = defaultdict(list)
        for entry in groups[key]:
            subgroup = (
                MODEL_GROUPS.get(entry["yaml_family"], "") if key == "models" else ""
            )
            subgroups[subgroup].append(entry)
        for subgroup, entries in sorted(subgroups.items()):
            parts.append("<div data-method-subgroup>")
            if subgroup:
                parts.append(f"<h3>{escape(subgroup)}</h3>")
            parts.append('<ul class="method-grid">')
            for entry in entries:
                name, identifier = escape(entry["name"]), escape(entry["id"])
                parts.append(
                    f'<li data-method-card><a href="{escape(entry["page"])}.html">'
                    f"<strong>{name}</strong><code>{identifier}</code></a></li>"
                )
            parts.extend(["</ul>", "</div>"])
        parts.extend(["</section>", "```", ""])
    parts.extend(
        [
            "```{raw} html",
            "</div>",
            "```",
            "",
            (
                '<p><a href="scientific-references.html">Scientific references</a> · '
                '<a href="../matrix.html">Comparison explorer</a> · '
                '<a href="../validation.html">Validation matrix</a></p>'
            ),
            "",
            toctree,
        ]
    )
    return "\n".join(parts)


def _register_groups(entries: list[dict], index: dict) -> list[dict]:
    by_method = defaultdict(list)
    for entry in entries:
        by_method[entry["method_id"]].append(entry)
    return [
        {
            "id": method,
            "method": index.get(method),
            "entries": sorted(items, key=lambda item: (item["announced"], item["id"])),
        }
        for method, items in sorted(by_method.items())
    ]


def _publish_register(out: Path, document: dict, entries: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    public = {**document, "entries": entries}
    (out / "discrepancy-register.json").write_text(
        json.dumps(public, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    columns = (
        "id",
        "method_id",
        "summary",
        "risk",
        "implementation_kind",
        "package",
        "version",
        "function",
        "language",
        "reference_id",
        "cited_paper",
        "aspect",
        "nature",
        "announced",
        "announcement",
        "paper_rule",
        "implemented_rule",
        "native_compatibility",
        "compatibility_status",
        "compatibility_requirement",
        "magnitude",
        "reproduction",
        "affected_comparisons",
        "reference_discrepancy",
    )
    with (out / "discrepancy-register.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for entry in entries:
            row = {**entry, **entry["implementation"]}
            del row["implementation"]
            row["announced"] = json.dumps(row["announced"])
            row["native_compatibility"] = json.dumps(
                row["native_compatibility"], ensure_ascii=False
            )
            for key in ("affected_comparisons", "reference_discrepancy"):
                if key in row:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
            writer.writerow(row)


def configure_site(app, docs: Path) -> None:
    """Read checked-in inputs and build views without rewriting method sources."""
    index_path = docs / "methods/comparison-index.json"
    reference_path = docs.parent / "parity/reference_model.json"
    register_path = docs.parent / "parity/discrepancy_register.json"
    summaries_path = docs.parent / "parity/discrepancy_summaries.json"
    register_document = json.loads(register_path.read_bytes())
    entries = with_summaries(
        register_document.pop("entries"),
        json.loads(summaries_path.read_bytes())["entries"],
    )
    for entry in entries:
        if not entry["announced"]:
            entry["risk"] = entry_risk(entry)
    references = json.loads(reference_path.read_bytes())["methods"]
    methods = {
        method["method_id"]: method
        for method in parse_methods_catalog(docs.parent / "catalog" / "methods")
    }
    index = {}
    groups = defaultdict(list)
    labels = {key: label for key, label, _, _ in TASKS}
    for entry in comparison_index(docs):
        identifier = entry["id"]
        family = methods[identifier]["family"]
        task = analytical_task(family, entry["family"])
        name = entry["name"]
        if name.islower():
            name = re.sub(
                r"\b(aom|emsc|msc|pca|pcr|pls|pls2|pls1|snv|rmse|rmsecv|rms|vip)\b",
                lambda token: token[0].upper(),
                name,
            )
            name = name[0].upper() + name[1:]
        if identifier == "models.pls.kernel_rosipal_trejo":
            name = "Kernel PLS (Rosipal–Trejo)"
        if identifier == "preprocessing.scatter.vsn":
            name = "Variable sorting for normalization (VSN)"
        if identifier == "preprocessing.scatter.correlation_weighted_snv":
            name = "Correlation-weighted SNV"
        entry.update(name=name, yaml_family=family, task=task, task_label=labels[task])
        index[identifier] = entry
        groups[task].append(entry)
    for rows in groups.values():
        rows.sort(key=lambda entry: (entry["name"].casefold(), entry["id"]))
    by_page = {f"methods/{entry['page']}": entry for entry in index.values()}
    register = _register_groups(
        [{**entry, "native_compatibility": compatibility_options(entry)} for entry in entries], index
    )
    divergences = {group["id"]: group["entries"] for group in register}
    app.config.html_context.update(
        site_tasks=[
            (key, label, description, len(groups[key]))
            for key, label, description, _ in TASKS
        ],
        site_method_count=len(index),
    )

    def read_source(current_app, docname, source):
        source[0] = source[0].replace(
            "benchmarks/methodology.md", "benchmarks/protocol.md"
        )
        if docname == "methods/index":
            current_app.env.note_dependency(index_path)
            current_app.env.note_dependency(__file__)
            for identifier in index:
                current_app.env.note_dependency(
                    docs.parent / f"catalog/methods/{identifier}.yaml"
                )
            toctree = source[0].split("```{toctree}", 1)[1].split("```", 1)[0]
            extra_pages = [
                entry["page"]
                for entry in index.values()
                if entry["page"] not in toctree.splitlines()
            ]
            extra = "".join(f"{page}\n" for page in extra_pages)
            source[0] = _catalogue_body(groups, f"```{{toctree}}{toctree}{extra}```\n")
        elif entry := by_page.get(docname):
            identifier = entry["id"]
            method = methods[identifier]
            for name in (
                "method_page_layout.py", "method_article.py", "method_references.py",
                "method_examples.py", "method_examples_python_js.py",
                "method_examples_r_matlab.py", "method_examples_rust.py",
            ):
                current_app.env.note_dependency(Path(__file__).with_name(name))
            current_app.env.note_dependency(article_path(identifier))
            current_app.env.note_dependency(
                docs.parent / "bindings/js/src/estimatorRolesGenerated.ts"
            )
            for header in method.get("headers") or ():
                current_app.env.note_dependency(docs.parent / header)
            if method.get("estimator"):
                current_app.env.note_dependency(
                    docs.parent / "cpp/include/n4m/estimator.h"
                )
            current_app.env.note_dependency(index_path)
            current_app.env.note_dependency(reference_path)
            current_app.env.note_dependency(register_path)
            current_app.env.note_dependency(
                docs.parent / f"catalog/methods/{identifier}.yaml"
            )
            source[0], missing = layout_method(
                source[0],
                entry,
                method,
                references.get(identifier, {}),
                divergences.get(identifier, []),
            )
            source[0] = source[0].replace(
                "benchmarks/methodology.md", "benchmarks/protocol.md"
            )
            if missing:
                LOGGER.warning(
                    "Missing scientific content (%s) for %s",
                    ", ".join(missing),
                    identifier,
                    location=docname,
                )

    def page_context(_, name, template, context, doctree):
        context["method_article"] = by_page.get(name)
        context["catalogue_article"] = name == "methods/index"
        context["developer_article"] = name in {
            "developer",
            "ARCHITECTURE",
            "MIGRATION_ABI2",
            "dashboard_contract",
            "native-default-r2",
            "integration_boundaries",
        } or name.startswith(
            (
                "abi/",
                "architecture/",
                "bindings/",
                "dev/",
                "parity/",
                "contracts/",
                "reviews/",
            )
        )

    def problems_context(_, name, template, context, doctree):
        # Runs after the campaign handler, which supplies the measured cells.
        if name == "divergence-register":
            context["problems"] = problem_page(
                entries,
                index,
                methods,
                context["engine"],
                context.get("outside_pairs"),
                context.get("method_statuses"),
            )

    def publish(_, exception):
        if exception is None and app.builder.format == "html":
            _publish_register(Path(app.outdir) / "_static", register_document, entries)

    app.connect("source-read", read_source, priority=400)
    app.connect("html-page-context", page_context)
    app.connect("html-page-context", problems_context, priority=600)
    app.connect("build-finished", publish)
