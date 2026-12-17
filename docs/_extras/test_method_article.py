"""Check the article contract and audit the complete scientific catalogue."""

import json
from pathlib import Path

from build_methods import parse_methods_catalog
from comparison_data import comparison_index
from method_article import article, parameter_table, quality_issues
from method_page_layout import _paper_list, _sections, layout_method
from method_references import SCOPE, comparison_table

DOCS = Path(__file__).resolve().parents[1]


def audit_articles() -> dict[str, list[str]]:
    """Render every method in memory and collect completeness and editorial issues."""
    methods = {
        row["method_id"]: row
        for row in parse_methods_catalog(DOCS.parent / "catalog/methods")
    }
    declarations = json.loads(
        (DOCS.parent / "parity/reference_model.json").read_bytes()
    )["methods"]
    registry = json.loads(
        (DOCS.parent / "parity/discrepancy_register.json").read_bytes()
    )["entries"]
    entries = comparison_index(DOCS)
    assert {entry["id"] for entry in entries} == methods.keys()
    issues = {}
    for entry in entries:
        method_id = entry["id"]
        source = (DOCS / "methods" / f"{entry['page']}.md").read_text(encoding="utf-8")
        page, missing = layout_method(
            source,
            entry,
            methods[method_id],
            declarations.get(method_id, {}),
            [item for item in registry if item["method_id"] == method_id],
        )
        findings = [f"page missing {field}" for field in missing]
        findings += quality_issues(
            methods[method_id], entry["name"], article(method_id)
        )
        for heading in (
            "Parameters",
            "References and implementations",
            "Code examples",
            "Developer details",
            "Validation",
        ):
            if f"\n## {heading}\n" not in page:
                findings.append(f"page missing {heading}")
        if "Papers and background\n:class-container: method-detail\n\n- " not in page:
            findings.append("references missing list formatting")
        details = page.partition("## Developer details")[2]
        if details.count("::::{dropdown}") != details.count(":open:"):
            findings.append("closed developer section")
        if "no current source-verified entry point" in source:
            findings.append("a generated binding was overlooked")
        if page.count('role="tabpanel"') != (
            1
            if method_id
            in {
                "aom_pop.linear_ridge_stack",
                "models.ensembles.moment_stack",
            }
            else 5
        ):
            findings.append("language examples missing")
        if findings:
            issues[method_id] = findings
    return issues


def test_catalogue_articles_have_structured_fields():
    methods = parse_methods_catalog(DOCS.parent / "catalog/methods")
    for method in methods:
        record = article(method["method_id"])
        assert {
            "purpose",
            "when_to_use",
            "principle",
            "mathematics",
            "parameters",
        } <= record.keys()
        assert isinstance(record["parameters"], dict)


def test_all_catalogue_articles_pass_quality_audit():
    assert not audit_articles()


def test_authored_titles_replace_legacy_index_labels():
    titles = {entry["id"]: entry["name"] for entry in comparison_index(DOCS)}
    assert titles["models.pls.kernel"] == "Centered-Gram SIMPLS kernel regression"
    assert titles["augmentation.splines.spline_smoothing"] == "FITPACK cubic smoothing"


def test_parameter_cells_preserve_unions_optional_and_arrays():
    method = {
        "params": [
            {
                "name": "weights",
                "type": "float[] | null",
                "default": [0.2, 0.8],
                "optional": True,
            },
            {"name": "rank", "type": "int"},
        ]
    }
    table = parameter_table(
        method, {"weights": "Channel weights.", "rank": "Number of scores."}
    )
    assert r"| `weights` | `float[] \| null` (optional) | `[0.2, 0.8]` |" in table
    assert "| `rank` | `int` (required) |" in table


def test_quality_checks_detect_science_and_metadata_regressions():
    method = {
        "params": [
            {"name": "tolerance", "type": "double", "default": 0.01},
            {"name": "scale", "type": "double", "default": 1},
        ]
    }
    record = {
        "purpose": "Spectral scaling.",
        "when_to_use": "Spectral scaling.",
        "principle": "See `n4m_transform_scale` in `cpp/src/foo.cpp`.",
        "mathematics": "$$\n\\leq\n$$",
        "parameters": {
            "tolerance": "Defaults to 0.1.",
            "scale": "Missing description.",
        },
        "quantitative": True,
    }
    assert quality_issues(method, "Spectral scaling", record) == [
        "purpose duplicates title or first use case",
        "principle contains an implementation identifier",
        "mathematics contains malformed mathematics",
        "tolerance contradicts its structured default",
        "scale has no scientific description",
    ]
    record["mathematics"] = "At every step\n$$\nx=y\n$$"
    assert "mathematics contains malformed mathematics" in quality_issues(
        method, "Scaling", record
    )
    record["mathematics"] = r"$\leq$"
    assert "mathematics contains malformed mathematics" in quality_issues(
        method, "Scaling", record
    )
    record["mathematics"] = ""
    assert "missing quantitative mathematics" in quality_issues(
        method, "Scaling", record
    )


if __name__ == "__main__":
    issues = audit_articles()
    print(json.dumps(issues, ensure_ascii=False, indent=2))
    raise SystemExit(bool(issues))


def test_reference_scope_summaries_match_published_records():
    """Present scientific scope before detailed conditions, including partial comparisons."""
    declarations = json.loads(
        (DOCS.parent / "parity/reference_model.json").read_bytes()
    )["methods"]
    covered = set()
    for identifier, declaration in declarations.items():
        table = comparison_table(identifier, declaration)
        for ref in [
            declaration.get("primary"),
            *declaration.get("additional_primaries", []),
            *declaration.get("secondaries", []),
        ]:
            if not ref:
                continue
            key = identifier, ref["id"]
            if (
                "partial output" in str(ref).lower()
                or "exact support" in str(ref).lower()
            ):
                assert key in SCOPE
            if key in SCOPE:
                assert SCOPE[key] in table
                covered.add(key)
    assert covered == set(SCOPE)


def test_bibliography_preserves_authors_and_doi_punctuation():
    source = (DOCS / "methods/models_pls_pls_regression.md").read_text(encoding="utf-8")
    citations = _paper_list(_sections(source)["Bibliographic source"])
    assert "- Wold, Sjöström & Eriksson (2001)" in citations
    assert "- Geladi & Kowalski (1986)" in citations
    assert "- Rännar, Lindgren, Geladi & Wold (1994)" in citations
    assert "https://doi.org/10.1016/S0169-7439(01)00155-1" in citations
    assert _paper_list("A. Author (2001). Title.\n\nB. Author (2021). Title.") == (
        "- A. Author (2001). Title.\n- B. Author (2021). Title."
    )
    already_listed = "- Author (2001). [DOI](https://doi.org/10.1002/abc;2-S)"
    assert _paper_list(already_listed) == already_listed
