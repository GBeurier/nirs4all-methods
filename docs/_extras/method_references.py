"""Readable summaries of reference coverage alongside the exact comparison records."""

from __future__ import annotations

import json
import re
from html import escape

from method_examples import language_label
from sdk_campaign import self_reference

# A comparison can cover just one output. Preserve the full conditions in the
# disclosure and explain which scientific result the reader can compare here.
SCOPE = {
    (
        "preprocessing.baselines.modpoly",
        "r-baseline-baseline-modpolyfit",
    ): "Compares corrected spectra when clipping against the original signal and stopping on the change in the spectrum.",
    (
        "preprocessing.baselines.modpoly",
        "python-pybaselines-baseline-modpoly-use-original",
    ): "Clips against the original spectrum and stops when the fitted baseline stabilises.",
    (
        "preprocessing.baselines.modpoly",
        "python-pybaselines-baseline-modpoly",
    ): "Clips against the previous iteration. Agreement holds through polynomial degree five. Differences can exceed tolerance at degree six.",
    (
        "preprocessing.scatter.snv",
        "r-prospectr-standardnormalvariate",
    ): "Centres each spectrum and divides by its sample standard deviation. Use at least two channels with finite values.",
    (
        "preprocessing.scatter.snv",
        "python-numpy-mean-numpy-std",
    ): "Also covers population standard deviation, centring alone and scaling alone.",
    (
        "preprocessing.scatter.snv",
        "python-scipy-stats-zscore",
    ): "Centres each spectrum and divides by the population standard deviation.",
    (
        "models.pls.pls_regression",
        "r-pls-plsr",
    ): "Uses centred predictors and responses, with matching solvers and predictor scaling. The response is left unscaled.",
    (
        "models.pls.pls_regression",
        "python-sklearn-cross-decomposition-plsregression",
    ): "Checks NIPALS with one response at the default settings. Multiple responses require tighter convergence settings.",
    (
        "models.pls.pls_regression",
        "python-ikpls",
    ): "Checks NIPALS with one or several responses, with and without scaling.",
    (
        "diagnostics.approximate_press",
        "r-pls-simpls-loo",
    ): "Checks prediction error sums for each component count with one response. It excludes pooled RMSE and the choice of rank.",
    (
        "diagnostics.correlation_test",
        "python-scipy-correlation-statistics",
    ): "Checks Pearson and Spearman correlations and the exact permutation test. The randomised test uses different draws.",
    (
        "diagnostics.pca_monitor",
        "r-mdatools-pca",
    ): "Checks T², Q and eigenvalues after fitting the full calibration set. It excludes alarm limits and out-of-fold statistics.",
    (
        "diagnostics.pls_diagnostics",
        "r-mdatools-pls-distances",
    ): "Checks Q and T² for a single response on calibration and held-out samples. The package does not report the same DModX.",
    (
        "filters.correlation",
        "python-sklearn-selectkbest-f-regression",
    ): "Checks that the same wavelengths are selected for a fixed number of variables. Threshold-based filtering is outside this comparison.",
    (
        "model_selection.relative_gain",
        "python-statsmodels-combine-effects-dl",
    ): "Checks the pooled gain, its standard error and heterogeneity using supplied variances. NumPy checks the ordinary mean and spread.",
    (
        "models.regularized.continuum_regression",
        "r-jico-continuum",
    ): "Compares directions up to sign for one response and one to three components with the JICO preset. This check is on directions only.",
    (
        "models.specialized.recursive",
        "r-pls-simpls-window",
    ): "Checks predictions after fitting the final window of unscaled samples. It excludes the step-by-step updates.",
    (
        "preprocessing.derivatives.second_derivative",
        "r-prospectr-gapder",
    ): "Checks the interior wavelengths. The first and last two wavelengths use a different edge rule and are excluded.",
    (
        "selection.sipls",
        "matlab-itoolbox-sipls",
    ): "Checks the winning interval combination and the exact set of selected wavelengths using the same validation splits.",
    (
        "selection.st",
        "r-plsvarsel-stpls",
    ): "Checks cross-validation errors across the grid, then coefficients and selected variables at the first minimum.",
    (
        "selection.vip_spa",
        "python-auswahl-vip-spa",
    ): "Checks which wavelengths were selected on four single-response datasets with the auswahl preset.",
    (
        "selection.wvc",
        "r-plsvarsel-wvc-pls",
    ): "Checks scores, weights and loadings for one response. The package does not rank the top wavelengths.",
    (
        "utilities.transfer_metrics",
        "r-factominer-coeffrv",
    ): "Checks similarity between paired, centred datasets using the RV coefficient. It excludes the PCA score comparisons.",
}
BASIS = {
    "established-package": "Published package",
    "composed-primitives": "Built from published operations",
    "authors-code": "Authors’ implementation",
    "published-source": "Published source",
    "analytic-witness": "Calculated from the definition",
    "equivalent": "Equivalent in the comparison",
    "equivalent-on-domain": "Equivalent under the stated conditions",
    "known-divergence": "Known difference",
    "unqualified": "Agreement not established",
}


def _library(item: dict) -> str:
    """Prefer a declared package name over a namespace inferred from a qualified call."""
    name = item["implementation"]
    package = item.get("package")
    if not package:
        name = name.removeprefix("R ")
        package = re.split(r"::|[. (]", name, maxsplit=1)[0]
        package = {
            "sklearn": "scikit-learn",
            "BaggingRegressor": "scikit-learn",
            "numpy": "NumPy",
            "scipy": "SciPy",
            "pywt": "PyWavelets",
            "skimage": "scikit-image",
            "authors'": "Authors’ code",
            "Kneen": "Kneen and Annegarn",
            "N-way": "N-way Toolbox",
        }.get(package, package)
    version = (
        f" <small>{escape(item['version'])}</small>" if item.get("version") else ""
    )
    return f'<strong class="method-library">{escape(package)}</strong>{version}'


def _conditions(item: dict) -> str:
    """Keep conditions, limitations and provenance distinct, with one observation per line."""
    groups = []
    for field, label in (
        ("domain", "Test conditions"),
        ("divergence", "What differs"),
        ("note", "Interpretation"),
        ("provenance", "Evidence"),
    ):
        if not item.get(field):
            continue
        text = re.sub(
            r"^(?:Partial output|Exact support):\s*", "", item[field], flags=re.IGNORECASE
        )
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
        points = "".join(f"<li>{escape(text)}</li>" for text in sentences)
        groups.append(f"<dt>{label}</dt><dd><ul>{points}</ul></dd>")
    if settings := item.get("native_compatibility"):
        options = "".join(
            f"<li><code>{escape(name)} = {escape(json.dumps(value))}</code></li>"
            for name, value in settings.items()
        )
        groups.append(f"<dt>Matching settings</dt><dd><ul>{options}</ul></dd>")
    if not groups:
        return ""
    return (
        "<details><summary>Test details</summary><dl>"
        + "".join(groups)
        + "</dl></details>"
    )


def comparison_table(identifier: str, declaration: dict) -> str:
    """Separate what was tested from which comparison determines the verdict."""
    primary = declaration.get("primary")
    primaries = ([primary] if primary else []) + declaration.get(
        "additional_primaries", []
    )
    rows = []
    for item in primaries + declaration.get("secondaries", []):
        if self_reference(item["id"], item["implementation"]):
            continue
        main = item in primaries
        role = "Main" if main else "Additional"
        basis = BASIS[item["basis"] if main else item["status"]]
        summary = SCOPE.get((identifier, item["id"]))
        if not summary and (domain := item.get("domain")):
            # Show concise conditions up front. Keep longer protocols intact behind the disclosure.
            sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", domain, maxsplit=1)[0]
            if len(sentence) <= 165:
                summary = sentence
        limit = (
            "<small>Command line only</small>" if item.get("modes") == ["cli"] else ""
        )
        rows.append(
            f'<tr><th scope="row">{_library(item)}<small>{language_label(item["language"])}</small></th>'
            f"<td><b>{role}</b>{limit}<small>{basis}</small></td>"
            f"<td>{escape(summary) if summary else escape(item['implementation'])}{_conditions(item)}</td></tr>"
        )
    intro = ""
    if not primary:
        intro = (
            "<p>No independent primary implementation is listed for this method. "
            "The validation section shows which checks are available.</p>"
        )
    if not rows:
        return intro
    if primary and len(rows) > 1:
        intro = (
            "<p>The main reference sets the benchmark for agreement. "
            "Additional comparisons show where other implementations agree or differ.</p>"
        )
    return (
        intro
        + '<div class="method-scroll" tabindex="0" role="region" aria-label="Reference implementations">'
        '<table class="method-references"><thead><tr><th>Library or source</th><th>Role</th>'
        "<th>What was compared</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def implementation_records(method: dict, declaration: dict) -> str:
    """Retain precise function names, versions and source URLs for reproducibility."""
    primary = declaration.get("primary")
    records = []
    for item in (
        ([primary] if primary else [])
        + declaration.get("additional_primaries", [])
        + declaration.get("secondaries", [])
    ):
        if not self_reference(item["id"], item["implementation"]):
            records.append(
                (
                    _library(item),
                    escape(item["implementation"]),
                    language_label(item["language"]),
                )
            )
    for ref in method["parity"]["references"]:
        if self_reference(ref["library"]):
            continue
        name = f'<strong class="method-library">{escape(ref["library"])}</strong>'
        url = ref.get("doi_or_url") or ""
        if url.startswith(("http://", "https://")):
            name = f'<a href="{escape(url)}">{name}</a>'
        records.append(
            (
                name + " " + escape(ref.get("version") or ""),
                escape(ref.get("function") or "—"),
                "Catalogue",
            )
        )
    if not records:
        return ""
    rows = "".join(
        f'<tr><th scope="row">{lib}</th><td><code>{call}</code></td><td>{origin}</td></tr>'
        for lib, call, origin in dict.fromkeys(records)
    )
    return (
        '<div class="method-scroll" tabindex="0" role="region" aria-label="Reference functions">'
        "<table><thead><tr><th>Source and version</th><th>Function or procedure</th><th>Language or record</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div>"
    )
