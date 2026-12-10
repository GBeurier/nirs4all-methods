"""Sphinx config for nirs4all-methods docs.

Root document is `about.md` (the project info page). The actual landing
page at `/index.html` is a fully custom interactive benchmark dashboard
generated from `_templates/comparison.html` via `html_additional_pages`;
the scientific records are projected at build time by `_extras/comparison_site.py`.

Build locally:
    pip install -r docs/requirements.txt
    bash scripts/stage_comparison_ui.sh
    sphinx-build -b html docs docs/_build/html

The docs workflow builds previews for branch and PR checks. A manual run on
main publishes the reviewed release site after checking its archive digest.
"""

from __future__ import annotations

import datetime as _dt
import html as _html
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_Path(__file__).parent / "_extras"))
_sys.path.insert(0, str(_Path(__file__).parent.parent / "catalog" / "scripts"))

from render_api import abi_version

# ---- project --------------------------------------------------------

project = "nirs4all-methods"
author = "G. Beurier and contributors"
copyright = f"{_dt.datetime.now().year}, {author}"

# Read version from cpp version header when available, else fallback.
release = "1.6.1"
version = "1.6"

# ---- extensions -----------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinxext.opengraph",
]

# ---- Open Graph (social cards) --------------------------------------

ogp_site_url = "https://methods.nirs4all.org/"
ogp_image = "https://methods.nirs4all.org/_static/brand/og.png"
html_baseurl = "https://methods.nirs4all.org/"
ogp_custom_meta_tags = [
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    '<meta name="twitter:card" content="summary_large_image" />',
]

# myst-parser: enable the optional features we actually use.
myst_enable_extensions = [
    "colon_fence",          # ::: blocks
    "deflist",
    "fieldlist",
    "linkify",              # auto-detect URLs
    "substitution",
    "tasklist",
    "attrs_inline",
    "dollarmath",           # $...$ inline and $$...$$ block math
    "amsmath",              # \begin{align}...\end{align} environments
]
myst_substitutions = {"n4m_abi_version": abi_version()}
myst_heading_anchors = 3
# Some long titles in benchmarks; allow.
suppress_warnings = ["myst.header"]

# Treat .md as source files (alongside .rst for compatibility).
source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

# Master doc — `about.md` (project info). The `index` slot is taken
# over by the custom landing dashboard (see html_additional_pages below).
root_doc = "about"
master_doc = "about"

# Skip the per-phase implementation logs (huge + transient).
exclude_patterns = [
    "_build",
    "_private",
    "nirs4all_integration_map.md",
    "reviews/**",
    "parity_audit_2026_05/**",
    "_bench/**",
    "**/.ipynb_checkpoints",
    # Internal maintainer docs relocated out of the repo root (not part of the
    # rendered site — they were never under docs/ before).
    "archives/**",
    "dev/RELEASE_READINESS.md",
    "dev/PRODUCTION_AUDIT.md",
    "dev/DISTRIBUTION.md",
]

# autosectionlabel: prefix labels with the document so duplicate
# section names across pages don't collide.
autosectionlabel_prefix_document = True

# ---- html theme -----------------------------------------------------

html_theme = "alabaster"  # ships with sphinx, no extra dep
html_title = "nirs4all-methods"
html_short_title = "nirs4all-methods"
html_show_sourcelink = True
html_logo = "_static/brand/stacked.png"
html_favicon = "_static/brand/favicon.ico"

html_theme_options = {
    "description": "Portable PLS / NIRS engine in C++17 with a stable C ABI "
                    "and thin first-class bindings for Python, R, MATLAB, "
                    "Octave, JavaScript / WebAssembly and Rust.",
    "github_user": "GBeurier",
    "github_repo": "nirs4all-methods",
    # Alabaster's github_button is a third-party iframe (ghbtns.com) that
    # interrupts the sidebar visually. Disabled — a quiet repo link in
    # the footer (or wordmark hover) is sufficient.
    "github_button": False,
    "fixed_sidebar": True,
    "sidebar_width": "280px",
    "page_width": "1380px",
    "show_relbars": True,
}

html_sidebars = {
    "**": [
        "about.html",
        "navigation.html",
        "searchbox.html",
    ]
}

# Static assets dir.
html_static_path = ["_static"]

# Alabaster auto-injects _static/custom.css via its layout, so
# listing it again in html_css_files would duplicate the <link>.
# The last entry is the GoatCounter beacon (privacy-friendly, no cookies) on the
# themed pages; the custom comparison carries its own copy. All methods pages
# report the single ecosystem path "/methods" so the cockpit shows one row.
html_js_files = [
    "tab-combo.js",
    "sidebar-scroll.js",
    (
        "https://gc.zgo.at/count.js",
        {
            "data-goatcounter": "https://nirs4all.goatcounter.com/count",
            "data-goatcounter-settings": '{"path": "/methods"}',
            "async": "async",
        },
    ),
]

# Templates dir — Sphinx auto-discovers `_templates/`, but list it
# explicitly so the custom comparison template is picked up.
templates_path = ["_templates"]

# Both public addresses resolve to the shared method comparison browser.
html_additional_pages = {
    "index": "comparison.html",
    "matrix": "comparison.html",
    "validation": "validation_inventory.html",
    "method-results": "method_results.html",
    "pipeline-replay": "pipeline_replay.html",
}


def _canonical_url_for_pagename(pagename: str) -> str:
    base = html_baseurl.rstrip("/")
    return f"{base}/" if pagename == "index" else f"{base}/{pagename}.html"


def _seo_page_context(app, pagename, templatename, context, doctree):
    context["n4a_canonical_url"] = _canonical_url_for_pagename(pagename)
    context["n4a_sitemap_url"] = html_baseurl.rstrip("/") + "/sitemap.xml"


def _write_seo_files(app, exception):
    if exception:
        return
    outdir = _Path(app.outdir)
    base = html_baseurl.rstrip("/")
    urls: list[str] = []
    for html_file in sorted(outdir.rglob("*.html")):
        rel = html_file.relative_to(outdir).as_posix()
        urls.append(f"{base}/" if rel == "index.html" else f"{base}/{rel}")
    body = "".join(f"  <url><loc>{_html.escape(url)}</loc></url>\n" for url in urls)
    (outdir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{body}</urlset>\n",
        encoding="utf-8",
    )
    (outdir / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {base}/sitemap.xml\n",
        encoding="utf-8",
    )
    (outdir / "CNAME").write_text("methods.nirs4all.org\n", encoding="utf-8")
    (outdir / ".nojekyll").write_text("", encoding="utf-8")


def setup(app):
    """Wire the Methods-owned evidence artifact into the shared comparison browser."""
    from comparison_site import configure_comparison

    app.config.html_context = dict(app.config.html_context or {})
    configure_comparison(app, _Path(__file__).parent)
    app.connect("html-page-context", _seo_page_context)
    app.connect("build-finished", _write_seo_files)
