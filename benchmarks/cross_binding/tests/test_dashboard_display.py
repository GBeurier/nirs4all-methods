"""Public comparison table checks against owner evidence and built pages."""
import functools
import gzip
import hashlib
import http.server
import json
import os
import re
import threading
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

import pytest

from scripts.campaign_reference_warning import reviewed_recheck

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"


@pytest.fixture(scope="module")
def published():
    directory = Path(os.environ.get("N4M_COMPARISON_SITE", DOCS / "_build/html"))
    if not (directory / "matrix.html").is_file():
        pytest.skip("Set N4M_COMPARISON_SITE to the built Sphinx HTML directory")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_served_comparison_browser(published):
    from urllib.error import HTTPError

    from playwright.sync_api import sync_playwright

    with urlopen(f"{published}/") as response:
        home = response.read()
    with urlopen(f"{published}/matrix.html") as response:
        catalog_page = response.read()
    # Older published snapshots use their own campaign controls and qualification data.
    has_campaign = b'id="method-comparison"' in home and b'id="catalog-results"' not in home
    has_receipts = b'value="predict"' in home
    for path in ("bench-data.json", "comparison-archive.json"):
        with pytest.raises(HTTPError, match="404"):
            urlopen(f"{published}/_static/{path}")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            if has_campaign:
                check_campaign_pages(page, published)
                return
            if b'id="method-comparison"' in catalog_page:
                check_dedicated_catalog(page, published)
                return
            page.goto(f"{published}/matrix.html?evidence=predict")
            with urlopen(f"{published}/_static/comparison-{'predict' if has_receipts else 'catalog'}.json") as response:
                method_count = len(json.load(response)["methods"])
            page.locator(".n4mc-result").filter(has_text=f"{method_count} of").wait_for()
            assert page.locator(".n4mc-card").count() == method_count
            assert page.get_by_role("navigation", name="Catalog pages").count() == 0
            if has_receipts:
                page.get_by_role("searchbox").fill("models.pls.pls_regression")
                card = page.locator('article[data-algo="models.pls.pls_regression"]')
                card.get_by_role("region", name="CLI", exact=True).get_by_role("link", name="View CLI and n4a results").click()
                page.get_by_role("region", name="CLI comparisons").get_by_role("table").wait_for()
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                return
            assert "No measurements available" in page.locator("#comparison-caption").inner_text()
            assert not page.get_by_text("Download results", exact=True).is_visible()
            page.get_by_role("searchbox").fill("models.pls.pls_regression")
            card = page.locator('article[data-algo="models.pls.pls_regression"]')
            assert card.get_by_role("link", name="Documentation for").is_visible()
            card.get_by_role("link", name="Documentation for").click()
            assert "/methods/models_pls_pls_regression.html" in page.url
            assert "No measurements available" in page.get_by_role("main").inner_text()
            page.go_back()
            page.get_by_role("searchbox").fill("unknown_test_method")
            assert page.locator(".n4mc-card").count() == 0
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        finally:
            browser.close()


def check_dedicated_catalog(page, published):
    from playwright.sync_api import expect

    with urlopen(f"{published}/_static/comparison-catalog.json") as response:
        method_ids = {method["id"] for method in json.load(response)["methods"]}
    if os.environ.get("N4M_PREDICT_EVIDENCE") and os.environ.get("N4M_EVIDENCE_SHA"):
        revision = os.environ["N4M_EVIDENCE_SHA"]
        for path in ("", "matrix.html", "validation.html"):
            with urlopen(f"{published}/{path}") as response:
                preview = response.read().decode()
            assert "archived five-host reference study" in preview
            assert 'href="_static/comparison-predict.json"' in preview and revision[:12] in preview
        with urlopen(f"{published}/_static/comparison-predict.json") as response:
            prediction = json.load(response)
        assert {method["id"] for method in prediction["methods"]} == method_ids
        assert prediction["source"] == "predict-evidence-v1.json"
        with urlopen(f"{published}/_static/predict-evidence-v1.json") as response:
            receipt = json.load(response)
        assert receipt["release_sha"] == revision and not receipt["source_dirty"]
    page.goto(f"{published}/matrix.html")
    cards = page.locator("#method-comparison article[data-algo]")
    expect(cards).to_have_count(len(method_ids))
    assert set(cards.evaluate_all("cards => cards.map(card => card.dataset.algo)")) == method_ids
    expect(page.locator("#anchored-catalog-count")).to_have_text(
        f"{len(method_ids)} of {len(method_ids)} methods"
    )
    search = page.get_by_role("searchbox")
    method = "models.pls.pls_regression"
    search.fill(method)
    card = cards.locator(f"xpath=self::*[@data-algo='{method}']")
    expect(cards.filter(visible=True)).to_have_count(1)
    expect(card).to_be_visible()
    documentation = card.locator("a.method-link")
    documentation.focus()
    page.keyboard.press("Enter")
    expect(page).to_have_url(re.compile(r"/methods/models_pls_pls_regression\.html$"))

    page.goto(f"{published}/validation.html")
    rows = page.locator("tr[data-method]")
    expect(rows).to_have_count(len(method_ids))
    assert set(rows.evaluate_all("rows => rows.map(row => row.dataset.method)")) == method_ids
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    if page.locator("#validation-filters").count():
        check_unified_filters(page, published, method_ids)


def filter_groups(page, prefix):
    """Labels and chip names of each filter group, in page order."""
    return page.locator(f"#{prefix}-filters [data-filter]").evaluate_all(
        """groups => groups.map(group => [
            group.querySelector('.n4c-filter-label').textContent.trim(),
            [...group.querySelectorAll('button[data-value]')].map(button => button.dataset.value),
        ])"""
    )


def check_unified_filters(page, published, method_ids):
    """The catalogue and the matrix share chip filters, sort direction, reset and URL state."""
    from playwright.sync_api import expect

    method_count = len(method_ids)
    campaign = Path(os.environ.get("N4M_ANCHORED_CAMPAIGN") or DOCS / "benchmarks/mf1/anchored-campaign.json.gz")
    with gzip.open(campaign.with_name("reference-problems.json.gz")) as stream:
        owner = json.load(stream)
    expected = {key: item["status"] for key, item in owner["methods"].items()}
    outside_campaign = method_ids - expected.keys()
    # These methods were added after the sealed MF1 study.
    assert outside_campaign <= {
        "aom_pop.aom_pls_da",
        "aom_pop.aom_ridge_classifier",
        "augmentation.noise.detector_noise",
        "diagnostics.classification_metrics",
        "diagnostics.paired_bootstrap",
        "models.pls.pls_canonical",
        "models.pls.pls_svd",
        "models.specialized.koopman_pls",
        "preprocessing.signal_conversion.component_mixture",
        "preprocessing.signal_conversion.to_atr",
        "utilities.concentration_sampler",
        "utilities.target_sampler",
        "utilities.transfer_choice",
    }
    archived_note = "The method has no results in this archived campaign."
    expected.update(dict.fromkeys(outside_campaign, "unmeasured"))

    page.goto(f"{published}/")
    catalogue = filter_groups(page, "catalog")
    assert [label for label, _ in catalogue] == ["Family", "Status", "Reference"]
    # Only the sort order is a list box; every filter is a chip.
    expect(page.get_by_role("combobox")).to_have_count(1)
    # Keep the campaign's main verdicts and show other chips only when represented.
    states = ["", "pass", "deviates", "faulty", "original"]
    states.extend(state for state in ("insufficient-evidence", "unmeasured") if state in expected.values())
    assert dict(catalogue)["Status"] == states
    insufficient = page.locator('#method-comparison article[data-verdict="insufficient-evidence"]')
    if "insufficient-evidence" in expected.values():
        expect(insufficient.first).to_contain_text("Insufficient evidence")
    expect(page.locator("body")).not_to_contain_text("witnessed discrepancy")
    # No timing is published anywhere: no ratio, clock, sort key or legend.
    expect(page.locator(".n4c-time, .n4c-hourglass, [data-speed-cli], [data-sdk-clock]")).to_have_count(0)
    expect(page.locator("#catalog-sort option")).to_have_text(["Name", "Status", "Largest difference"])
    expect(page.locator("body")).not_to_contain_text("Time ratio")
    # Plain wording: no command-line, file-format or "scope" jargon on the cards.
    expect(page.locator("#method-comparison")).not_to_contain_text(re.compile(r"\bCLI\b|\bn4a\b|\bscopes?\b", re.IGNORECASE))
    # The nirs4all SDK and n4m are never shown as a reference.
    references = page.locator("#method-comparison .n4c-ident.is-ref").all_text_contents()
    assert references and not any(re.search(r"nirs4all|\bn4m\b", value) for value in references)
    cards = page.locator("#method-comparison article[data-algo]")
    assert cards.evaluate_all("rs => Object.fromEntries(rs.map(r => [r.dataset.algo, r.dataset.verdict]))") == expected
    # An Original method can have secondary checks on individual components.
    components = {ref["method"] for ref in owner["references"] if expected[ref["method"]] == "original"}
    partial = page.locator('#method-comparison article[data-reference="original"]:has(.n4c-ident.is-ref)')
    assert set(partial.evaluate_all("rs => rs.map(r => r.dataset.algo)")) == components
    assert all(ref["role"] == "secondary" for ref in owner["references"] if ref["method"] in components)
    # The "?" carries the owner note and one plain sentence per flagged reference.
    explained = cards.locator("button[data-verdict-dialog]").evaluate_all(
        """buttons => Object.fromEntries(buttons.map(b => [b.closest("article").dataset.algo,
            document.getElementById(b.dataset.verdictDialog).querySelector("[id^=verdict-summary-]").textContent]))"""
    )
    flagged = {ref["method"] for ref in owner["references"] if ref["state"] in {"faulty", "deviates", "warning"}}
    # The mode boxes stay minimal: a Δ or "No agreeing reference", the count and at most a flag icon.
    expect(page.locator("#method-comparison .n4c-mode .n4c-flag")).to_have_count(0)
    airpls_modes = page.locator('#method-comparison article[data-algo="preprocessing.baselines.airpls"] .n4c-mode')
    for box in airpls_modes.all():
        expect(box).to_contain_text("No agreeing reference")
        expect(box.locator("[data-flagged]")).to_have_count(1)
        expect(box).not_to_contain_text("deviates")
    notes = {key: item["note"] for key, item in owner["methods"].items() if item["note"]}
    notes.update(dict.fromkeys(outside_campaign, archived_note))
    assert set(explained) == notes.keys() | flagged
    for key, note in notes.items():
        assert " ".join(note.split()) in " ".join(explained[key].split())
    for ref in owner["references"]:
        if ref["state"] in {"faulty", "deviates", "warning"} and ref["note"]:
            assert " ".join(ref["note"].split()) in " ".join(explained[ref["method"]].split())
    verdicts = page.get_by_role("group", name="Status", exact=True)
    not_measured = {key for key, state in expected.items() if state == "unmeasured"}
    if not_measured:
        chip = verdicts.get_by_role("button", name=f"Not measured {len(not_measured)}")
        chip.click()
        visible = cards.filter(visible=True)
        expect(visible).to_have_count(len(not_measured))
        assert set(visible.evaluate_all("rs => rs.map(r => r.dataset.algo)")) == not_measured
        expect(visible.first).to_contain_text("Not measured")
        chip.click()
        expect(visible).to_have_count(method_count)
    warnings = list(expected.values()).count("faulty")
    warning = verdicts.get_by_role("button", name=f"Pass · faulty reference {warnings}")
    warning.focus()
    page.keyboard.press("Space")
    expect(warning).to_have_attribute("aria-pressed", "true")
    expect(verdicts.get_by_role("button", name=re.compile("^All statuses"))).to_have_attribute("aria-pressed", "false")
    expect(cards.filter(visible=True)).to_have_count(warnings)
    expect(page).to_have_url(re.compile(r"[?&]verdict=faulty(&|$)"))
    page.keyboard.press("Enter")
    expect(warning).to_have_attribute("aria-pressed", "false")
    expect(cards.filter(visible=True)).to_have_count(method_count)
    originals = page.locator('#method-comparison article[data-reference="original"]').count()
    page.get_by_role("group", name="Reference", exact=True).get_by_role(
        "button", name=re.compile(r"^Original")).click()
    expect(cards.filter(visible=True)).to_have_count(originals)
    reset = page.locator("#catalog-reset")
    expect(reset).to_be_visible()
    reset.click()
    expect(reset).to_be_hidden()
    expect(cards.filter(visible=True)).to_have_count(method_count)

    # The largest difference sorts from the largest; the direction toggles and persists in the URL.
    direction = page.get_by_role("group", name="Sort direction")
    ascending = direction.get_by_role("button", name="Ascending")
    descending = direction.get_by_role("button", name="Descending")
    page.get_by_label("Sort", exact=True).select_option("difference")
    expect(descending).to_have_attribute("aria-pressed", "true")
    differences = """sections => sections.map(section =>
        [...section.querySelectorAll('article[data-diff]:not([data-diff=""])')].map(card => Number(card.dataset.diff)))"""
    for values in page.locator(".n4c-family").evaluate_all(differences):
        assert values == sorted(values, reverse=True)
    ascending.click()
    expect(ascending).to_have_attribute("aria-pressed", "true")
    for values in page.locator(".n4c-family").evaluate_all(differences):
        assert values == sorted(values)
    for state in ("sort=difference", "direction=asc"):
        expect(page).to_have_url(re.compile(rf"[?&]{state}(&|$)"))
    page.reload()
    expect(ascending).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="Group by method family").click()
    page.get_by_label("Sort", exact=True).select_option("name")
    descending.click()
    names = page.locator("#catalog-flat article[data-algo]").evaluate_all("cards => cards.map(card => card.dataset.name)")
    assert len(names) == method_count
    assert page.evaluate("names => names.every((name, i) => !i || names[i - 1].localeCompare(name) >= 0)", names)
    reset.click()
    expect(page.locator("#catalog-flat")).to_be_hidden()

    # The matrix shares the groups and adds the reference language.
    page.goto(f"{published}/validation.html")
    matrix = filter_groups(page, "validation")
    assert matrix[:3] == catalogue
    assert matrix[3][0] == "Reference language"
    assert {"r", "python", "matlab", "javascript"} <= set(matrix[3][1])
    expect(page.get_by_role("combobox")).to_have_count(1)
    table = page.get_by_role("table", name="Method validation matrix")
    for group in ("References", "Languages: same result as native C++", "Builds: same result as the standard build"):
        expect(table.get_by_role("columnheader", name=group, exact=True)).to_be_visible()
    for name in ("Rust", "Python", "R", "WASM", "Octave", "BLAS", "OpenMP", "BLAS + OpenMP", "CUDA"):
        expect(table.locator("thead tr:last-child").get_by_role("button", name=name, exact=True)).to_have_count(1)
    expect(page.locator("main")).not_to_contain_text(re.compile(r"Portable|Primary reference|\d SDKs"))
    # The method column stays in view while the table scrolls sideways.
    assert table.locator("tbody th.n4m-sticky").first.evaluate("cell => getComputedStyle(cell).position") == "sticky"
    # Each reference cell names the library and its difference; an original method has no reference cell.
    airpls = table.locator('tr[data-method="preprocessing.baselines.airpls"]')
    rows = table.locator("tr[data-method]")
    assert rows.evaluate_all("rs => Object.fromEntries(rs.map(r => [r.dataset.method, r.dataset.verdict]))") == expected
    checks = defaultdict(dict)
    for ref in owner["references"]:
        checks[ref["method"]][ref["reference_id"]] = ref["state"]
    rendered = rows.evaluate_all("""rs => Object.fromEntries(rs.map(r => [r.dataset.method,
        Object.fromEntries([...r.querySelectorAll("a[data-reference-id]")].map(a =>
            [a.dataset.referenceId, [...a.classList].find(c => c.startsWith("is-")).slice(3)]))]))""")
    assert rendered == {key: checks[key] for key in expected}
    expect(table.locator('tr[data-reference="original"] a[data-reference-id]').first).to_have_attribute(
        "aria-label", re.compile("^Component check only")
    )
    expect(airpls.locator(".n4c-badge")).to_contain_text("Pass · faulty reference")
    expect(airpls.locator("a.n4m-mark.is-warning")).to_have_count(2)
    main = airpls.locator("td a.n4m-mark").first
    main.hover()
    # A faulty reference's difference is the package's own deviation, not an n4m error.
    expect(page.locator("#n4c-tip")).to_contain_text(re.compile(r"airPLS.*the package deviates by 2\.08", re.DOTALL | re.IGNORECASE))
    original = table.locator('tr[data-reference="original"]').first
    expect(original.locator(".n4m-original")).to_have_text("Original method, no external reference")
    expect(original.locator("td.n4m-original ~ td a.n4m-mark")).to_have_count(9)
    # Flagged references link to the explanation. Passing references link to run details.
    expect(main).to_have_attribute("href", re.compile(r"divergence-register\.html#airpls-octave-"))
    with page.expect_navigation():
        table.locator('tr[data-method="models.pls.kopls"] a.n4m-mark').first.click()
    expect(page).to_have_url(re.compile(r"method-results\.html\?method=models\.pls\.kopls"))
    page.go_back()

    table.get_by_role("button", name="Status", exact=True).click()
    expect(table.locator("th[aria-sort]")).to_have_count(1)
    expect(page).to_have_url(re.compile(r"[?&]sort=verdict(&|$)"))
    page.get_by_role("group", name="Status", exact=True).get_by_role("button", name=re.compile("^Pass · faulty")).click()
    expect(table.locator("tr[data-method]:visible")).to_have_count(warnings)
    page.reload()
    expect(table.locator("tr[data-method]:visible")).to_have_count(warnings)
    page.locator("#validation-reset").click()
    expect(table.locator("tr[data-method]:visible")).to_have_count(method_count)
    page.get_by_role("group", name="Reference language", exact=True).get_by_role("button", name=re.compile("^R ")).click()
    languages = table.locator("tr[data-method]:visible").evaluate_all("rows => rows.map(row => row.dataset.language)")
    assert languages and all("r" in value.split() for value in languages)
    page.locator("#validation-reset").click()

    page.get_by_role("button", name="Group by method family").click()
    table.get_by_role("button", name="Main", exact=True).click()
    flat = table.locator("tbody[data-flat] tr[data-method]")
    expect(flat).to_have_count(method_count)
    values = [float(value) for value in flat.evaluate_all("rows => rows.map(row => row.dataset['ref-1'])") if value]
    assert values == sorted(values, reverse=True)
    for state in ("sort=ref-1", "group=flat"):
        expect(page).to_have_url(re.compile(rf"[?&]{state}(&|$)"))
    page.locator("#validation-reset").click()


TOP_BAR_PAGES = ("", "validation.html", "divergence-register.html", "benchmarks/protocol.html", "about.html",
                 "methods/pp_snv.html", "method-results.html?method=preprocessing.scatter.snv", "developer.html")


def test_theme_follows_system_and_survives_navigation(published):
    """The comparison UI and Furo must display the same theme, including article text."""
    from playwright.sync_api import expect, sync_playwright

    def check_contrast(text, surface, dark):
        # Resolve translucent nirs4all-ui foregrounds against their actual opaque surface.
        colors = text.evaluate(
            """(node, selector) => [getComputedStyle(node).color,
                getComputedStyle(node.closest(selector)).backgroundColor]""", surface
        )
        foreground, background = ([float(n) for n in re.findall(r"[0-9.]+", color)] for color in colors)
        alpha = foreground[3] if len(foreground) == 4 else 1

        def luminance(rgb):
            channels = (value / 255 for value in rgb)
            linear = (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels)
            return sum(weight * value for weight, value in zip((.2126, .7152, .0722), linear, strict=True))

        ink = luminance([fg * alpha + bg * (1 - alpha) for fg, bg in zip(foreground[:3], background, strict=True)])
        paper = luminance(background)
        assert (ink > paper) == dark, colors
        assert (max(ink, paper) + .05) / (min(ink, paper) + .05) >= 4.5, colors

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(color_scheme="dark", viewport={"width": 390, "height": 844})
        try:
            page.goto(f"{published}/about.html")
            root = page.locator("html")
            expect(root).to_have_attribute("data-theme", "dark")
            article = page.locator("article p").first
            check_contrast(article, ".site-furo", True)
            page.emulate_media(color_scheme="light")
            expect(root).to_have_attribute("data-theme", "light")
            check_contrast(article, ".site-furo", False)
            page.get_by_role("button", name="Dark mode", exact=True).press("Enter")
            for path in ("", "validation.html", "method-results.html?method=preprocessing.scatter.snv", "methods/aom_pls.html"):
                assert page.goto(f"{published}/{path}").ok
                expect(root).to_have_attribute("data-theme", "dark")
                expect(page.get_by_role("button", name="Dark mode", exact=True)).to_have_attribute("aria-pressed", "true")
                if path.startswith("method-results"):
                    check_contrast(page.locator(".n4-mrc-head h3").first, ".n4-mrc", True)
            check_contrast(article, ".site-furo", True)
            page.get_by_role("button", name="Use system theme").click()
            expect(root).to_have_attribute("data-theme", "light")
            page.get_by_role("button", name="Light mode", exact=True).click()
            page.emulate_media(color_scheme="dark")
            page.reload()
            expect(root).to_have_attribute("data-theme", "light")
            check_contrast(article, ".site-furo", False)
        finally:
            browser.close()


def test_method_article_language_tabs_and_validation(published):
    """The example, its source and the shared validation view stay usable on mobile."""
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(color_scheme="dark", viewport={"width": 390, "height": 844})
        try:
            page.context.grant_permissions(["clipboard-read", "clipboard-write"])
            page.goto(f"{published}/methods/pp_modpoly.html#code-examples")
            examples = page.locator(".method-examples")
            expect(examples.get_by_role("tab")).to_have_count(5)
            expect(examples.get_by_role("tabpanel")).to_have_count(1)
            expect(examples.get_by_role("tabpanel")).to_contain_text("from n4m.roles import ModPoly")
            examples.get_by_role("tab", name="Python").press("ArrowRight")
            expect(page.locator("#tab-r")).to_be_focused()
            code = page.locator("#panel-r code")
            expect(code).to_contain_text("library(n4m)")
            examples.get_by_role("button", name="Copy code").click()
            expect(examples.get_by_role("button", name="Copied")).to_be_visible()
            assert page.evaluate("navigator.clipboard.readText()") == code.text_content()
            page.reload()
            expect(page.locator("#panel-r")).to_be_visible()
            page.locator("#tab-r").press("End")
            expect(page.locator("#panel-rust")).to_be_visible()
            page.locator("#tab-rust").press("Home")
            expect(page.locator("#panel-python")).to_be_visible()
            page.goto(f"{published}/methods/pp_modpoly.html#panel-matlab")
            expect(page.locator("#panel-matlab")).to_contain_text("n4m.RolePipeline")
            expect(page.locator("#tab-matlab")).to_have_attribute("aria-selected", "true")
            expect(page.locator(".method-references .method-library").first).to_have_text("baseline")
            page.locator(".method-references summary").first.click()
            expect(page.locator(".method-references dl").first).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert "no current source-verified entry point" not in page.locator("article").text_content()
            if page.locator(".method-explorer").count():
                page.locator(".method-explorer").scroll_into_view_if_needed()
                frame = page.frame_locator(".method-explorer")
                expect(frame.locator(".n4-mrc")).to_be_visible()
                expect(frame.locator("table").first).to_be_attached()
                expect(frame.locator("html")).to_have_attribute("data-theme", "dark")
                assert not page.locator(".comparison-plot").count()
            page.goto(f"{published}/methods/models_ensembles_moment_stack.html#code-examples")
            expect(examples.get_by_role("tab")).to_have_count(1)
            expect(page.locator("#panel-python")).to_be_visible()
        finally:
            browser.close()


def test_article_expands_with_run_filters_and_chart(published):
    """The article should be the only scroll surface for filters and plots."""
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 850})
        try:
            page.goto(f"{published}/methods/pp_snv.html#validation")
            expect(page.locator("#developer-details details.method-detail").first).to_have_js_property("open", True)
            expect(page.locator("#developer-details details.method-detail:not([open])")).to_have_count(0)
            iframe = page.locator(".method-explorer")
            if not iframe.count():
                pytest.skip("This snapshot does not contain the reference run explorer")
            iframe.scroll_into_view_if_needed()
            frame = page.frame_locator(".method-explorer")
            chart = frame.locator(".n4-mrc")
            expect(chart).to_be_visible()

            def check_size():
                page.wait_for_function("""() => {
                    const frame = document.querySelector('.method-explorer');
                    const doc = frame.contentDocument;
                    const panels = ['html', '.n4c-detail-filters', '.n4-mrc', '.n4-mrc-plot'];
                    return Math.abs(frame.clientHeight - doc.body.getBoundingClientRect().height) <= 1
                      && panels.every(selector => {
                          const panel = doc.querySelector(selector);
                          return panel.scrollWidth <= panel.clientWidth + 1
                            && panel.scrollHeight <= panel.clientHeight + 1;
                      });
                }""")

            check_size()
            initial = iframe.evaluate("e => e.clientHeight")
            fixtures = frame.locator(".n4c-fixture-filter summary")
            fixtures.click()
            expect(frame.locator("#method-result-fixture")).to_be_visible()
            check_size()
            assert iframe.evaluate("e => e.clientHeight") > initial
            fixtures.click()
            check_size()
            chart.get_by_role("button", name="Expand every group").click()
            check_size()
            assert iframe.evaluate("e => e.clientHeight") > initial
            chart.get_by_role("button", name="Collapse groups").click()
            check_size()
            page.set_viewport_size({"width": 390, "height": 844})
            check_size()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            first = chart.locator('.n4-mrc-mark[tabindex="0"]').first
            first.press("Enter")
            expect(frame.locator("tr.is-selected").first).to_be_attached()
            expect(first).to_have_attribute("aria-pressed", "true")
        finally:
            browser.close()


def test_run_chart_keeps_reference_flags(published):
    """Reference variants and faulty implementations are flags on passing checks."""
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page()
        try:
            for method, flag in (
                ("diagnostics.approximate_press", "faulty reference"),
                ("diagnostics.pls_diagnostics", "reference variant"),
            ):
                page.goto(f"{published}/method-results.html?method={method}")
                chart = page.locator(".n4-mrc")
                expect(chart).to_be_visible()
                reference = chart.locator('.n4-mrc-row.is-reference .n4-mrc-mark.is-pass')
                assert reference.count()
                for mark in reference.all():
                    mark.focus()
                    if flag in chart.locator('[role="tooltip"]').inner_text():
                        break
                else:
                    pytest.fail(f"{method} is missing the {flag} explanation")
        finally:
            browser.close()


def test_adaptive_methods_are_grouped_by_use(published):
    """Cards, matrix rows and result links share the same family without duplicating methods."""
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page()
        try:
            for path, key in (("", "algo"), ("matrix.html", "algo"), ("validation.html", "method")):
                page.goto(f"{published}/{path}")
                rows = page.locator(f'[data-{key}^="aom_pop."][data-family]')
                families = rows.evaluate_all(
                    "(rows, key) => rows.map(row => [row.dataset[key], row.dataset.family])", key
                )
                assert len(families) == len(dict(families))
                for method, family in families:
                    if method == "aom_pop.aom_preprocessing":
                        assert family == "preprocessing"
                    elif method in {"aom_pop.aom_chain_scores", "aom_pop.linear_ridge_grid", "aom_pop.linear_stack_compress"}:
                        assert family == "utilities"
                    else:
                        assert family == "models"
                assert {"aom_pop.aom_preprocessing", "aom_pop.aom_pls", "aom_pop.pop_pls", "aom_pop.aom_chain_scores"} <= dict(families).keys()
            page.goto(f"{published}/method-results.html?method=aom_pop.pop_pls")
            expect(page.locator("#method-result-family")).to_have_attribute("href", re.compile(r"family=models$"))
            page.goto(f"{published}/methods/index.html")
            expect(page.locator('#models a[href="aom_pls.html"]')).to_have_count(1)
            expect(page.locator('#signal a[href="aom_preprocess.html"]')).to_have_count(1)
            expect(page.locator('#validation a[href="aom_pop_aom_chain_scores.html"]')).to_have_count(1)
        finally:
            browser.close()


def test_top_bar_is_identical_on_every_page(published):
    """Same markup, boxes and styles of the top bar on every kind of page; only the current section differs."""
    from playwright.sync_api import sync_playwright

    probe = """() => {
        const bar = document.querySelector("body header.methods-header");
        const parts = [bar, bar.querySelector(".methods-header-inner"), bar.querySelector(".methods-brand img"),
                       ...bar.querySelectorAll(".methods-nav a"), bar.querySelector(".methods-ecosystem")];
        const box = node => { const r = node.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].map(Math.round); };
        const style = (node, current) => { const c = getComputedStyle(node);
            return [c.fontFamily, c.fontSize, c.fontWeight, c.lineHeight, c.padding, c.margin, c.borderRadius,
                    current ? "current" : c.color, current ? "current" : c.backgroundColor]; };
        return {
            markup: bar.outerHTML.replace(/ aria-current="[a-z]+"/g, "").replace(/(href|src)="[^"]*"/g, ""),
            boxes: parts.map(box),
            styles: parts.map(node => style(node, node.hasAttribute("aria-current"))),
            current: [...bar.querySelectorAll(".methods-nav a[aria-current]")].map(node => {
                const c = getComputedStyle(node); return [node.textContent, c.color, c.backgroundColor]; }),
        };
    }"""
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            bars = {}
            for path in TOP_BAR_PAGES:
                response = page.goto(f"{published}/{path}")
                if not response.ok:
                    pytest.skip(f"The served snapshot has no {path}")
                page.evaluate("document.fonts.ready")
                bars[path] = page.evaluate(probe)
        finally:
            browser.close()
    first = bars[""]
    for path, bar in bars.items():
        assert bar["markup"] == first["markup"], path
        assert bar["boxes"] == first["boxes"], path
        # The colours of the current link are compared separately below.
        for index, (style, reference) in enumerate(zip(bar["styles"], first["styles"], strict=True)):
            if "current" in style or "current" in reference:
                style, reference = style[:-2], reference[:-2]
            assert style == reference, (path, index)
        # Exactly one section is current, with the same active style everywhere.
        assert len(bar["current"]) == 1, path
        assert bar["current"][0][1:] == first["current"][0][1:], path
    assert [bars[path]["current"][0][0] for path in TOP_BAR_PAGES] == [
        "Catalogue", "Matrix", "Reference problems", "Protocol", "Documentation", "Catalogue", "Catalogue", "Documentation"]


def check_campaign_pages(page, published):
    from playwright.sync_api import expect

    with urlopen(f"{published}/_static/comparison-catalog.json") as response:
        method_count = len(json.load(response)["methods"])
    page.goto(f"{published}/")
    primary = page.get_by_role("navigation", name="Primary")
    expect(primary.get_by_role("link", name="Matrix")).to_be_visible()
    expect(page.locator("#method-comparison .mcard")).to_have_count(method_count)
    expect(page.locator(".n4c-family h2").first).to_be_visible()
    ratios = page.locator(".n4c-card .n4c-time").all_text_contents()
    assert not any(re.search(r"\d[eE][+-]?\d+×", value) for value in ratios)
    cow = page.locator('[data-algo="preprocessing.alignment.cow_align"]')
    expect(cow.locator(".n4c-time").nth(0)).to_contain_text("Reference call timings")
    assert page.locator(".n4c-card [data-tip]").count() == 0
    variance = page.locator('[data-algo="filters.variance"]')
    expect(variance.locator(".n4c-time").nth(0)).to_contain_text(re.compile(r"\d×"))
    expect(variance.locator(".n4c-time").nth(1)).to_contain_text(re.compile(r"\d×"))
    expect(variance.locator(".n4c-mode-metric").filter(has_text=re.compile(r"\d× pipeline"))).to_be_visible()
    for family in ("diagnostics", "utilities"):
        values = page.locator(f'.n4c-card[data-family="{family}"] .n4c-delta b').all_text_contents()
        assert values and all(value != "—" for value in values)
    page.set_viewport_size({"width": 320, "height": 844})
    long_name = page.locator('[data-algo="preprocessing.orthogonalization.osc"]')
    identities = long_name.locator(".n4c-ident-text")
    expect(identities).to_have_count(2)
    for identity in identities.all():
        assert identity.evaluate("""element => {
            const library = element.querySelector('.n4c-pkg').getBoundingClientRect();
            const method = element.querySelector('b');
            const text = document.createRange();
            text.selectNodeContents(method);
            const bounds = method.getBoundingClientRect();
            return bounds.top >= library.bottom && [...text.getClientRects()].every(
                line => line.left >= bounds.left - 1 && line.right <= bounds.right + 1
            );
        }""")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    verdicts = page.get_by_role("group", name="Verdict", exact=True)
    warning_count = page.locator('#method-comparison .mcard[data-validation="warning"]').count()
    warning_filter = verdicts.get_by_role("button", name=f"Warning {warning_count}")
    warning_filter.focus()
    page.keyboard.press("Space")
    expect(warning_filter).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#method-comparison .mcard:visible")).to_have_count(warning_count)
    expect(page).to_have_url(re.compile(r"\?verdict=warning$"))
    page.reload()
    expect(warning_filter).to_have_attribute("aria-pressed", "true")
    page.get_by_role("group", name="Reference", exact=True).get_by_role(
        "button", name=re.compile(r"^External reference")
    ).click()
    expect(page.locator("#method-comparison .mcard:visible")).to_have_count(warning_count)
    page.locator("#catalog-reset").click()
    expect(page.locator("#method-comparison .mcard:visible")).to_have_count(method_count)
    assert page.get_by_role("combobox").count() == 1
    page.get_by_role("navigation", name="Method families").locator(
        'button[data-family="preprocessing"]'
    ).click()
    expect(page.locator(".n4c-family:visible")).to_have_count(1)
    card = page.locator('[data-algo="preprocessing.baselines.beads"]')
    expect(card.locator(".n4c-ident.is-n4m .n4c-logo")).to_be_visible()
    language = card.locator(".n4c-ident.is-ref img.n4mc-lang")
    expect(language).to_be_visible()
    assert language.evaluate("image => image.complete && image.naturalWidth > 0")
    expect(card.locator(".n4c-ident.is-ref")).not_to_contain_text("lam0")
    expect(card.locator(".n4c-badge")).to_have_text(re.compile("Warning"))
    help_button = card.get_by_role("button", name=re.compile(r"^Explain the warning"))
    help_button.hover()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_be_hidden()
    help_button.click()
    expect(dialog).to_contain_text("MATLAB code run in GNU Octave")
    expect(dialog.get_by_role("link", name="BEADS solver study")).to_have_attribute(
        "href", "parity/beads_solver_sensitivity.html"
    )
    expect(dialog.get_by_role("link", name="Run details")).to_have_attribute(
        "href", "method-results.html?method=preprocessing.baselines.beads&verdict=warning"
    )
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(help_button).to_be_focused()
    expect(card.locator(".n4c-delta b")).to_have_count(2)
    expect(card.locator(".n4c-time .n4c-hourglass")).to_have_count(2)
    doc_link = card.locator(".method-link")
    doc = doc_link.get_attribute("href")
    doc_link.focus()
    page.keyboard.press("Enter")
    expect(page).to_have_url(urljoin(f"{published}/", doc))
    expect(primary.get_by_role("link", name="Matrix")).to_be_visible()
    comparison = page.locator("details.n4c-doc-campaign")
    expect(comparison).to_be_attached()
    assert comparison.get_attribute("open") is None
    expect(comparison.get_by_role("table", include_hidden=True)).to_be_hidden()
    comparison.locator("summary").click()
    expect(comparison.get_by_role("table")).to_be_visible()

    page.goto(f"{published}/")
    card.get_by_role("link", name=re.compile("Run details")).click()
    expect(page.locator("#method-result-content")).to_be_visible()
    expect(page.get_by_role("link", name="BEADS solver study")).to_have_attribute(
        "href", "parity/beads_solver_sensitivity.html"
    )
    fixture = page.get_by_role("group", name="Fixture", exact=True).locator(
        'button[data-value="authors-toolbox-gaussian"]'
    )
    fixture.click()
    expect(fixture).to_have_attribute("aria-pressed", "true")
    assert page.get_by_role("combobox").count() == 0
    page.get_by_text("Method, reference and build settings", exact=True).click()
    settings = page.locator("#method-fixture-settings")
    expect(settings).to_contain_text("Portable C++")
    expect(settings).to_contain_text("max_iter")
    expect(settings).to_contain_text("0.005")
    expect(page.locator("#method-result-content")).not_to_contain_text(
        re.compile(r"\b[\da-f]{40,64}\b")
    )
    panel = page.locator("#method-result-runs")
    table = panel.locator("table.n4c-compare")
    expect(table).to_have_count(1)
    chart = panel.locator(".method-result-chart")
    if os.getenv("N4M_UI_PACKAGE_DIR"):
        expect(chart.locator("> *")).to_have_count(1)
        expect(panel.locator("table")).to_have_count(1)
        expect(panel.get_by_role("region", name="Runs against portable C++")).to_be_visible()
        expect(chart.locator("select")).to_have_count(0)
    expect(page.locator("#method-result-scores [data-tip]")).to_have_count(0)
    for mode in ("cli", "sdk"):
        group = table.locator(f"tbody[data-mode={mode}]")
        expect(group).to_have_attribute("data-fixture", "authors-toolbox-gaussian")
        expect(group.locator(".is-anchor .n4c-impl-name").first).to_have_text(
            "Portable n4m C++"
        )
        expect(group.locator(".is-reference .n4mc-lang").first).to_be_visible()
        expect(group.locator(".is-binding .n4c-logo").first).to_be_visible()
    page.get_by_role("group", name="Execution mode").get_by_role("button", name="n4a").click()
    expect(table.locator("tbody[data-mode=cli]")).to_have_count(0)
    if os.getenv("N4M_UI_PACKAGE_DIR"):
        expect(chart.locator(".n4-mrc-mark[aria-label*=', CLI, ']")).to_have_count(0)
        expect(chart.locator(".n4-mrc-mark[aria-label*=', n4a, ']").first).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})

    page.goto(f"{published}/method-results.html?method=preprocessing.scatter.snv")
    timings = page.locator("#method-result-timings")
    timings.locator("summary").click()
    expect(timings.get_by_role("table")).to_be_visible()
    expect(timings.get_by_role("columnheader", name="n4m", exact=True)).to_be_visible()
    assert timings.locator("tbody tr").count() > 0
    numeric = page.locator("#method-result-runs .n4c-compare")
    expect(numeric.get_by_role("columnheader", name="Error / budget")).to_be_visible()
    if numeric.locator(".n4c-num[title^='atol']").count():
        expect(numeric.locator(".n4c-num[title^='atol']").first).to_contain_text("rtol")

    page.goto(f"{published}/method-results.html?method=filters.variance")
    page.locator("#method-result-timings summary").click()
    expect(page.locator("#method-result-timings tbody .n4c-run-mode.is-cli")).to_have_count(4)
    sample_download = page.get_by_role("link", name=re.compile("raw timing samples"))
    expect(sample_download).to_be_visible()
    with urlopen(urljoin(page.url, sample_download.get_attribute("href"))) as response:
        samples = json.load(response)["cli_timing_pairs"]
    assert all(len(pair["clock_samples"]["native"]["samples_ms"]) == pair["samples"] for pair in samples)
    primary.get_by_role("link", name="Matrix").click()
    expect(page.locator("tr[data-method]")).to_have_count(method_count)
    assert page.get_by_role("combobox").count() == 0
    matrix_verdicts = page.get_by_role("group", name="Method verdict")
    matrix_verdicts.get_by_role("button", name="Warning", exact=True).click()
    expect(page.locator("tr[data-method]:visible")).to_have_count(warning_count)
    matrix_verdicts.get_by_role("button", name="All verdicts").click()
    builds = page.get_by_role("group", name="Build columns")
    builds.get_by_role("button", name="Portable build").click()
    expect(page.locator('thead th[data-group="cuda-on"]').first).to_be_hidden()
    builds.get_by_role("button", name="All builds").click()
    page.locator("#validation-search").fill("beads")
    expect(page.locator("tr[data-method]:visible")).to_have_count(1)
    warning = page.locator('tr[data-method="preprocessing.baselines.beads"] .is-caveat').first
    warning.focus()
    expect(page.locator("#validation-tooltip")).to_contain_text(re.compile(r"Δ.*ms", re.DOTALL))
    page.keyboard.press("ArrowRight")
    expect(warning).not_to_be_focused()
    check_rechecked_verdicts(page, published)
    check_recipe_downloads(page, published)
    if os.getenv("N4M_UI_PACKAGE_DIR"):
        check_method_run_chart(page, published)
    check_catalog_sort_and_scroll(page, published)


def check_catalog_sort_and_scroll(page, published):
    from playwright.sync_api import expect

    page.goto(f"{published}/")
    sort = page.get_by_label("Sort", exact=True)
    expect(sort.locator("option")).to_have_text(["Name", "CLI time", "n4a time", "CLI diff", "n4a diff"])
    direction = page.get_by_role("button", name="Descending order")
    grouping = page.get_by_role("button", name="Group by method family")
    original = page.locator('.mcard[data-reference="original"]').first
    expect(original.locator(".n4c-ident.is-original")).to_have_text("Original n4m method")
    expect(original.locator(".n4c-vs")).to_have_count(0)
    signal_times = page.locator('[data-algo="utilities.signal_type_detector"] .n4c-time')
    expect(signal_times).to_have_text(["Time ratio —", "Time ratio No comparable timing"])
    icoshift = page.locator('[data-algo="preprocessing.alignment.icoshift_align"] .n4c-delta b')
    expect(icoshift).to_have_text(["0%", "0%"])

    grouping.click()
    expect(grouping).to_have_attribute("aria-pressed", "false")
    cards = page.locator("#catalog-flat article[data-algo]")
    names = cards.evaluate_all("cards => cards.map(card => card.dataset.name)")
    assert len(names) == page.locator(".n4c-card").count()
    assert page.evaluate("names => names.every((name,i) => !i || names[i-1].localeCompare(name) <= 0)", names)

    sort.select_option("diff-cli")
    direction.click()
    scores = cards.evaluate_all("cards => cards.map(card => card.dataset.diffCli)")
    measured = [float(score) for score in scores if score]
    assert measured == sorted(measured, reverse=True)
    assert scores[len(measured):] == [""] * (len(scores) - len(measured))
    page.reload()
    expect(sort).to_have_value("diff-cli")
    expect(direction).to_have_attribute("aria-pressed", "true")
    expect(grouping).to_have_attribute("aria-pressed", "false")
    for width in (1280, 390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        catalog = page.get_by_role("region", name="Method cards")
        controls = page.locator(".n4c-catalog-controls")
        top = controls.bounding_box()["y"]
        assert catalog.bounding_box()["height"] > 350
        catalog.evaluate("node => { node.scrollTop = 500; }")
        assert catalog.evaluate("node => node.scrollTop") > 0
        assert controls.bounding_box()["y"] == top
        assert page.evaluate("scrollY === 0 && document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})


def check_method_run_chart(page, published):
    """The run chart shares the run filters, selection and baseline with the single run table."""
    from playwright.sync_api import expect

    method = "preprocessing.alignment.dtw_align"
    with urlopen(f"{published}/_static/anchored-campaign/{method}.json") as response:
        details = json.load(response)
    references = [row for row in details["rows"] if row["relation"] == "reference"]
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"{published}/method-results.html?method={method}")
    chart = page.get_by_role("region", name="Runs against portable C++")
    expect(chart).to_be_visible()
    # Build variants start collapsed per binding and expand on demand.
    expand = chart.get_by_role("button", name="Python: show its 5 builds")
    expect(expand).to_have_attribute("aria-expanded", "false")
    # Exact repeats share one numbered mark instead of overlapping.
    expect(chart.locator(".n4-mrc-count")).to_contain_text("repeated values share")
    expand.click()
    expect(chart.get_by_role("group", name="Python · CUDA build")).to_be_visible()

    builds = page.get_by_role("group", name="n4m build")
    builds.get_by_role("button", name="Show only CUDA build").click()
    expect(page).to_have_url(re.compile(r"build=cuda-on"))
    rows = page.locator(".n4c-compare tr.n4c-row:is(.is-binding, .is-variant)")
    assert rows.count() and all("CUDA" in text for text in rows.locator(".n4c-build").all_inner_texts())
    expect(page.locator("#tip-cuda-build")).to_have_text(re.compile("does not record whether work was dispatched to a GPU"))
    builds.get_by_role("button", name="Show all").click()
    expect(page).not_to_have_url(re.compile(r"build="))

    marks = chart.locator(".n4-mrc-mark.is-difference")
    expect(marks.and_(chart.locator("[tabindex='0']"))).to_have_count(1)
    first = marks.first
    label = first.get_attribute("aria-label")
    first.focus()
    page.keyboard.press("ArrowDown")
    moved = page.evaluate("document.activeElement.getAttribute('aria-label')")
    assert moved and moved != label
    page.keyboard.press("Enter")
    selected = page.locator(".n4c-compare tr.n4c-row.is-selected")
    assert selected.count() >= 1
    expect(page).to_have_url(re.compile(r"run="))
    expect(chart.locator(".n4-mrc-mark[aria-pressed=true]").first).to_be_visible()
    page.get_by_role("button", name="Clear selection").click()
    expect(selected).to_have_count(0)

    page.get_by_role("group", name="Chart baseline").get_by_role("button", name=re.compile("^Canonical reference")).click()
    chart = page.get_by_role("region", name="Runs against the canonical reference")
    expect(chart).to_contain_text("Measured comparisons with the canonical reference")
    metric = Counter(row["metric"] for row in references).most_common(1)[0][0]
    expect(chart.locator(".n4-mrc-mark.is-difference")).to_have_count(
        len({(row["mode"], row["delta"]) for row in references if row["metric"] == metric})
    )
    expect(chart.locator(".n4-mrc-key").filter(has_text="n4a method")).to_be_visible()
    assert page.locator(".n4c-compare tr.is-off-baseline").count() > 0
    chart.locator(".n4-mrc-mark.is-time").first.click()
    expect(page.locator("#method-result-timings")).to_have_attribute("open", "")
    expect(page.locator("#method-result-timings tbody.is-selected")).to_have_count(1)

    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{published}/method-results.html?method=models.pls.pls_regression")
    chart = page.get_by_role("region", name="Runs against portable C++")
    expect(chart.get_by_role("group", name="Measurement")).to_be_visible()
    expect(chart.locator(".n4-mrc-mark.is-range").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})


def check_recipe_downloads(page, published):
    from playwright.sync_api import expect

    method = "aom_pop.aom_preprocessing"
    with urlopen(f"{published}/_static/anchored-campaign/{method}.json") as response:
        details = json.load(response)
    available = {
        run["recipe_download"]: run["recipe_sha256"]
        for run in [
            *(run for row in details["rows"] for run in (row["left"], row["right"])),
            *details["unpaired"],
        ]
        if run.get("recipe_download")
    }
    if not available:
        assert not os.getenv("N4M_CAMPAIGN_RECIPE_DIR")
        return
    page.goto(f"{published}/method-results.html?method={method}")
    links = page.locator("tbody[data-mode=sdk] a.n4c-recipe-download")
    expect(links.first).to_be_visible()
    expect(links.first).to_have_text(re.compile(r"^Download (JSON|YAML)$"))
    expect(page.locator("tbody[data-mode=cli] a.n4c-recipe-download")).to_have_count(0)
    assert set(links.evaluate_all("links => links.map(link => link.getAttribute('href'))")) == available.keys()
    with page.expect_download() as downloaded:
        links.first.click()
    assert hashlib.sha256(downloaded.value.path().read_bytes()).hexdigest() == available[links.first.get_attribute("href")]


def test_reference_problems_page(published):
    """Scientific problems, then documented package choices outside the problem counts."""
    from playwright.sync_api import expect, sync_playwright

    with urlopen(f"{published}/divergence-register.html") as response:
        html = response.read().decode()
    if 'id="problems-filters"' not in html:
        pytest.skip("The served snapshot predates the Reference problems tables")
    with urlopen(f"{published}/_static/discrepancy-register.json") as response:
        entries = json.load(response)["entries"]
    assert entries and all(entry["implementation_kind"] == "third-party" for entry in entries)
    assert all(entry["summary"] for entry in entries)
    campaign = Path(os.environ.get("N4M_ANCHORED_CAMPAIGN") or DOCS / "benchmarks/mf1/anchored-campaign.json.gz")
    with gzip.open(campaign.with_name("reference-problems.json.gz")) as stream:
        owner = json.load(stream)
    announced = {entry["id"]: entry["announced"] for entry in entries}
    # Scientific problems: faulty references, and variants the package does not document.
    expected = {
        (ref["method"], ref["reference_id"]) for ref in owner["references"]
        if ref["state"] == "faulty"
        or (ref["state"] == "deviates" and not all(announced.get(item, False) for item in ref["explained"]))
    }
    problems = len(expected)
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{published}/divergence-register.html")
            status = page.locator("#problems-count")
            expect(status).to_have_text(f"{problems} of {problems} references with problems")
            problem_rows = page.locator("#scientific-problems [data-rp-ref]")
            warning_rows = page.locator("#warnings [data-rp-ref]")
            expect(problem_rows).to_have_count(problems)
            assert {row for row in problem_rows.evaluate_all("rs => rs.map(r => r.dataset.kind)")} == {"faulty", "variant"}
            # Every flagged reference shows the owner's plain sentence.
            sentences = " ".join(" ".join(text.split()) for text in problem_rows.locator(".rp-what").all_text_contents())
            for ref in owner["references"]:
                if (ref["method"], ref["reference_id"]) in expected:
                    assert " ".join(ref["note"].split()) in sentences
            # Documented package choices sit below the problems and stay out of their counts.
            expect(page.get_by_role("heading", name="Documented package choices")).to_be_visible()
            assert page.evaluate("""() => document.querySelector('#scientific-problems')
                .compareDocumentPosition(document.querySelector('#warnings')) & Node.DOCUMENT_POSITION_FOLLOWING""")
            assert {row for row in warning_rows.evaluate_all("rows => rows.map(row => row.dataset.kind)")} == {"choice"}
            assert filter_groups(page, "problems")[1] == ["Flag", ["", "faulty", "variant"]]
            assert [label for label, _ in filter_groups(page, "problems")] == ["Family", "Flag", "Language"]
            assert "javascript" in filter_groups(page, "problems")[2][1]
            # Each card carries the owner status of its method, and no stale wording remains.
            expect(page.locator("#scientific-problems [data-rp-card] .n4c-badge").first).to_be_visible()
            main = page.locator("main")
            expect(main).not_to_contain_text(re.compile(r"High risk|Announced \(warning\)|\bWarning\b"))
            expect(page.get_by_role("heading", name="Packages that implement another method")).to_be_visible()
            expect(page.locator("#spa-plsvarsel-swp-name")).to_contain_text("Subwindow permutation analysis")

            faulty = page.locator("#problems-kind button[data-value='faulty']")
            faulty.focus()
            page.keyboard.press("Enter")
            expect(faulty).to_have_attribute("aria-pressed", "true")
            expect(page).to_have_url(re.compile(r"[?&]kind=faulty"))
            visible = page.locator("[data-rp-ref]:visible")
            assert set(visible.evaluate_all("rows => rows.map(row => row.dataset.kind)")) == {"faulty"}
            expect(page.locator("#warnings [data-rp-empty]")).to_be_visible()
            page.locator("#problems-language button[data-value='r']").click()
            assert all("r" in row.split() for row in visible.evaluate_all("rows => rows.map(row => row.dataset.language)"))
            page.reload()
            expect(page.locator("#problems-language button[data-value='r']")).to_have_attribute("aria-pressed", "true")
            page.locator("#problems-reset").click()
            expect(status).to_have_text(f"{problems} of {problems} references with problems")
            expect(page.locator("#problems-reset")).to_be_hidden()

            page.get_by_label("Sort", exact=True).select_option("difference")
            expect(page.locator("#problems-direction button[data-value='desc']")).to_have_attribute("aria-pressed", "true")
            values = [float(value) for value in page.locator("#scientific-problems [data-rp-card]").evaluate_all(
                "cs => cs.map(c => c.dataset.difference)") if value]
            assert values == sorted(values, reverse=True)
            page.locator("#problems-reset").click()

            row = problem_rows.first
            row.get_by_role("button", name=re.compile("^Details for")).click()
            dialog = page.locator("dialog[open]")
            expect(dialog).to_be_visible()
            for label in ("What the paper says", "What the package does", "Measured effect", "Reproduce in n4m", "Reproduction test"):
                expect(dialog.get_by_text(label, exact=True).first).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("dialog[open]")).to_have_count(0)

            # The catalogue and matrix link a flagged reference to its register entry, which opens its details.
            page.goto(f"{published}/divergence-register.html?kind=variant#airpls-octave-late-residual-cancellation")
            expect(page.locator("dialog[open] #airpls-octave-late-residual-cancellation")).to_be_visible()
            page.goto(f"{published}/divergence-register.html#preprocessing.baselines.airpls")
            expect(page.locator("[id='preprocessing.baselines.airpls']")).to_have_class(re.compile("is-target"))
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert not errors
        finally:
            browser.close()


def test_stock_kernel_warning_requires_independent_evidence():
    receipt = json.loads((DOCS / "parity/campaign-failure-replay.json").read_bytes())
    scope = next(scope for scope in receipt["scopes"] if scope["method"] == "models.pls.kernel")
    row = next(row for row in scope["comparisons"] if row["candidate"]["status"] == "fail")
    verdict = reviewed_recheck(scope, row)
    assert verdict["status"] == "warning"
    assert verdict["validation"]["within_budget"] is False
    assert verdict["validation"]["score"] == row["candidate"]["validation"]["score"]

    changed = deepcopy(scope)
    changed["exact_control"]["candidate_cpp_controller"]["fold_scores"][1] = 2
    assert reviewed_recheck(changed, row)["status"] == "fail"
    changed = deepcopy(scope)
    changed["exact_control"]["reference"]["fold_scores"] = [0, 0]
    assert reviewed_recheck(changed, row)["status"] == "fail"


def check_rechecked_verdicts(page, published):
    from urllib.error import HTTPError

    from playwright.sync_api import expect

    try:
        with urlopen(f"{published}/_static/anchored-campaign/campaign-failure-replay.json") as response:
            replay = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return
        raise
    with urlopen(f"{published}/_static/anchored-campaign/measurements.json.gz") as response:
        packed = response.read()
    assert hashlib.sha256(packed).hexdigest() == replay["campaign_sha256"]

    def key(scope, row):
        return tuple(scope[field] for field in ("method", "scenario", "fixture_sha256")) + tuple(
            row[field] for field in ("mode", "left", "right", "metric")
        )

    updated = {
        key(scope, row): reviewed_recheck(scope, row)["status"]
        for scope in replay["scopes"]
        for row in scope["comparisons"]
    }
    assert updated and set(updated.values()) <= {"pass", "warning", "fail"}
    methods = {identity[0] for identity in updated}
    by_method = defaultdict(Counter)
    for scope in json.loads(gzip.decompress(packed))["scopes"]:
        if scope["method"] in methods:
            by_method[scope["method"]].update(
                updated.get(key(scope, row), row["status"]) for row in scope["comparisons"]
            )
    verdicts = {
        method: next((verdict for verdict in ("fail", "warning") if counts[verdict]), "pass")
        for method, counts in by_method.items()
    }
    page.goto(f"{published}/")
    for method, verdict in verdicts.items():
        card = page.locator(f'article[data-algo="{method}"]')
        expect(card).to_have_attribute("data-validation", verdict)
        expect(card.locator(".n4c-card-verdict .n4c-badge")).to_have_text(
            re.compile(rf"^[✓!×]\s+{verdict.title()}$")
        )
        if method == "models.pls.kernel" and verdict == "warning":
            card.get_by_role("button", name=re.compile(r"^Explain the warning")).click()
            dialog = page.get_by_role("dialog")
            expect(dialog).to_contain_text("R kernlab rounds")
            expect(dialog.get_by_role("link", name="Kernel PLS rounding study")).to_have_attribute(
                "href", re.compile(r"parity/campaign_divergences\.html#kernel-pls$")
            )
            page.keyboard.press("Escape")
    expect(page.locator(".n4c-replay, .n4c-replay-overview")).to_have_count(0)

    page.goto(f"{published}/validation.html")
    for method, verdict in verdicts.items():
        row = page.locator(f'tr[data-method="{method}"]')
        expect(row).to_have_attribute("data-status", verdict)
        expect(row.locator(".n4c-verdict-col .n4c-badge")).to_have_text(
            re.compile(rf"^[✓!×]\s+{verdict.title()}$")
        )

    for method in ("utilities.q_residuals", "models.pls.kernel"):
        page.goto(f"{published}/method-results.html?method={method}")
        counts = by_method[method]
        expect(page.locator("#method-result-badge .n4c-badge")).to_have_text(
            re.compile(rf"^[✓!×]\s+{verdicts[method].title()}$")
        )
        expect(page.locator("#method-result-replay, .n4c-replay-result")).to_have_count(0)
        for verdict in ("pass", "fail", "warning"):
            expect(page.locator(f".n4c-compare .n4c-verdict .n4c-badge.is-{verdict}")).to_have_count(counts[verdict])
        if counts["fail"]:
            page.get_by_role("group", name="Verdict", exact=True).get_by_role(
                "button", name=re.compile(r"Fail")
            ).click()
            expect(page.locator(".n4c-compare .n4c-verdict .n4c-badge")).to_have_count(counts["fail"])



def test_candidate_scientific_page_and_browser_share_the_record(published):
    """Compare rendered numbers with the producer JSON, independently of the view adapter."""
    from playwright.sync_api import expect, sync_playwright

    with urlopen(f"{published}/") as response:
        if b'value="predict"' not in response.read():
            pytest.skip("This build has no measurements")
    with urlopen(f"{published}/_static/predict-evidence-v1.json") as response:
        raw = json.load(response)
    with urlopen(f"{published}/_static/comparison-predict.json") as response:
        methods = json.load(response)["methods"]
    pls = next(method for method in methods if method["id"] == "models.pls.pls_regression")
    has_sdk_comparisons = bool(pls.get("pipelineScenarios"))
    cell = next(cell for cell in raw["cells"] if cell["method"] == "pls" and cell["status"] == "pass")
    left = cell["operands"]["native_c_abi"]
    value = left["score"]["value"]
    show_time = raw.get("host", {}).get("measurement_source") == "local" or bool(os.getenv("N4M_TIMING_MACHINE"))
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/?evidence=predict")
            page.get_by_role("searchbox").fill("models.pls.pls_regression")
            card = page.locator('[data-algo="models.pls.pls_regression"]')
            reference = card.locator(".n4mc-reference-name")
            symbol = cell["operands"]["sklearn"]["predict_symbol"]
            assert symbol.split("(", 1)[0].split(".")[-1] in reference.inner_text()
            assert card.get_by_role("heading", level=3).inner_text() == "pls.pls_regression"
            assert card.locator(".n4mc-card-type").inner_text() == "pls regression"
            card.get_by_label("How this reference was tested").click()
            assert symbol in card.locator(".n4mc-reference-help > div").inner_text()
            card.get_by_label("How this reference was tested").click()
            cli_panel = card.get_by_role("region", name="CLI", exact=True)
            assert "Δ" in cli_panel.locator(".n4mc-reference-delta").inner_text()
            assert " ms" not in card.inner_text()
            identity = reference.locator(".n4mc-reference-identity").get_attribute("title")
            assert cli_panel.get_by_text("n4m C++ vs reference", exact=True).is_visible()
            assert cli_panel.locator(".n4mc-reference-delta").count() == 1
            assert card.get_by_role("group", name="Scientific reference").count() == 1
            assert not card.get_by_role("tablist").count()
            assert reference.locator(".n4mc-reference-identity").get_attribute("title") == identity
            cli_link = cli_panel.get_by_role("link", name="View CLI and n4a results")
            sdk_panel = card.get_by_role("region", name="n4a", exact=True)
            href = "pipeline-replay.html?method=models.pls.pls_regression"
            expect(cli_link).to_have_attribute("href", href)
            tooltip = cli_panel.locator(".n4mc-parity-ref[title]").first
            expect(tooltip).to_have_attribute("title", re.compile(r".+ · .+"))
            if has_sdk_comparisons:
                assert sdk_panel.is_visible()
                assert "n4a" in sdk_panel.locator(".n4mc-reference-delta").get_attribute("title")
                expect(sdk_panel.get_by_role("link", name="View CLI and n4a results")).to_have_attribute("href", href)
            else:
                assert sdk_panel.count() == 0
            cli_link.click()
            expect(page).to_have_url(re.compile(r"/pipeline-replay.html\?method=models.pls.pls_regression"))
            summary = page.get_by_role("region", name="CLI comparisons").get_by_role("table", name="Comparison summary")
            expect(summary).to_be_visible()
            assert page.get_by_role("region", name="n4a comparisons").count() == int(has_sdk_comparisons)
            selected = page.locator(f'option[data-scenario="{cell["scenario"]["id"]}"]').get_attribute("value")
            page.get_by_label("Scope", exact=True).select_option(selected)
            native_summary = summary.locator('[data-implementation="libn4m"]').first
            assert "Native C++" in native_summary.inner_text()
            reference_timing = summary.locator('[data-implementation="scikit-learn"]').first.get_by_text("0%", exact=True)
            if show_time:
                assert reference_timing.is_visible()
                assert f'Mean {left["timing"]["value"]} ms' in str(native_summary.locator('[title*=" ms"]').evaluate_all(
                    "(cells) => cells.map(cell => cell.title)"))
            else:
                assert reference_timing.count() == 0
            assert native_summary.locator(f'span[title^="Mean {value} "]').count() == 1
            if has_sdk_comparisons:
                chart = page.get_by_role("region", name="Runs by implementation")
                expect(chart).to_be_visible()
                expect(page.get_by_text("Archived predictions", exact=True)).to_have_count(0)
                chart.get_by_label("Dataset", exact=True).select_option("mean")
                expect(chart.get_by_text("Mean values by implementation", exact=True)).to_be_visible()
                chart.get_by_text("Mean values by implementation", exact=True).click()
                expect(chart.get_by_role("table", name="Mean measurements")).to_be_visible()
                chart.get_by_label("Dataset", exact=True).select_option("")
                expect(chart.locator(".n4-run-point").first).to_be_visible()
            page.goto(f"{published}/methods/models_pls_pls_regression.html")
            document_replay = page.get_by_role("link", name="Replay nirs4all comparisons")
            assert document_replay.get_attribute("href") == f"../{pls['pipelineReplay']}"
            document_table = page.get_by_role("region", name="CLI comparisons").get_by_role("table", name="Comparison summary")
            assert document_table.is_visible()
            if has_sdk_comparisons:
                assert page.get_by_role("region", name="n4a comparisons").is_visible()
            page.get_by_label("Scope", exact=True).select_option(selected)
            assert document_table.locator('[data-implementation="libn4m"]').first.locator(f'span[title^="Mean {value} "]').count() == 1
            assert page.get_by_role("link", name="Full details").is_visible()
            protocols = page.locator("#parity-test-protocols")
            prediction = protocols.locator("details").filter(has=page.locator("summary", has_text="Held-out prediction")).first
            prediction.locator("summary").first.click()
            scenario = prediction.locator("details").filter(has=page.locator("summary", has_text=cell["scenario"]["id"])).first
            scenario.locator("summary").click()
            assert cell["operands"]["sklearn"]["predict_symbol"] in scenario.inner_text()
            assert str(cell["scenario"]["seed"]) in scenario.inner_text()
            assert "rmse_rel" in scenario.inner_text()
            assert prediction.get_by_role("link", name="Run record (JSON)").get_attribute("href") == "../_static/predict-evidence-v1.json"
        finally:
            browser.close()


def test_catalog_validation_filters_and_complete_list(published):
    from playwright.sync_api import expect, sync_playwright

    with urlopen(f"{published}/") as response:
        if b'value="predict"' not in response.read():
            pytest.skip("This build has no measurements")
    with urlopen(f"{published}/_static/comparison-predict.json") as response:
        methods = json.load(response)["methods"]
    classified = [m for m in methods if m.get("validation")]
    if not classified:
        pytest.skip("This build has no matching catalog validation results.")
    failures = [m for m in classified if m["validation"]["status"] == "failed"]
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/?evidence=predict")
            validation = page.get_by_label("Validation filter")
            assert page.get_by_label("Highlighted metric").count() == 0
            assert page.get_by_label("Implementation", exact=True).count() == 0
            if failures:
                validation.select_option("failed")
                page.locator(".n4mc-result").filter(has_text=f"{len(failures)} of").wait_for()
                assert set(page.locator(".n4mc-card").evaluate_all("(cards) => cards.map(c => c.dataset.validation)")) == {"failed"}
                validation.select_option("")
            else:
                assert validation.locator('option[value="failed"]').count() == 0
            canonical = [m for m in classified if m.get("canonicalReference", {}).get("kind") == "external"]
            if canonical:
                external = page.get_by_role("button", name="With external reference")
                external.click()
                assert external.get_attribute("aria-pressed") == "true"
                ids = {m["id"] for m in canonical}
                actual = set(page.locator(".n4mc-card").evaluate_all("(cards) => cards.map(c => c.dataset.algo)"))
                assert ids <= actual
                external.click()
            assert page.locator(".n4mc-card").count() == len(methods)
            page.get_by_role("link", name="Validation matrix").click()
            matrix = page.get_by_role("table", name="Validation matrix")
            matrix.wait_for()
            expect(matrix.locator("tr[data-status]")).to_have_count(len(classified), timeout=20000)
            page.locator("#validation-status").select_option("failed")
            assert matrix.locator("tr[data-status]:visible").count() == matrix.locator(
                'tr[data-status="failed"], tr[data-sdk-status="failed"]').count()
            page.locator("#validation-status").select_option("")
            assert matrix.get_by_role("columnheader", name="CLI", exact=True).is_visible()
            assert matrix.get_by_role("columnheader", name="n4a", exact=True).is_visible()
        finally:
            browser.close()


def test_mb_pls_distinguishes_the_two_block_weighting_profiles(published):
    from playwright.sync_api import expect, sync_playwright

    with urlopen(f"{published}/") as response:
        if b'value="predict"' not in response.read():
            pytest.skip("This build has no measurements")
    method_id = "models.multiblock.mb_pls"
    with urlopen(f"{published}/_static/comparison-predict.json") as response:
        methods = {item["id"]: item for item in json.load(response)["methods"]}
    if not any(row.get("externalWarning") for item in methods[method_id].get("pipelineScenarios", [])
               for row in item["libraries"]):
        pytest.skip("This build has no archived multiblock comparison")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/?evidence=predict")
            page.get_by_role("searchbox").fill(method_id)
            card = page.locator(f'[data-algo="{method_id}"]')
            reference = card.get_by_role("group", name="Scientific reference")
            expect(reference).to_contain_text("Native C++")
            expect(card.get_by_role("region", name="n4a", exact=True)).to_be_visible()
            expect(reference).to_contain_text("Native C++")
            expect(card.locator(".n4mc-reference-delta")).to_have_count(0)
            card.get_by_role("region", name="n4a", exact=True).get_by_role("link", name="View CLI and n4a results").click()
            summary = page.get_by_role("region", name="n4a comparisons").get_by_role("table", name="Comparison summary")
            row = summary.locator("tr.role-reference")
            expect(row).to_have_count(1)
            expect(row).to_contain_text("n4m")
            expect(summary.locator('tr[data-implementation="multiblock"]').filter(has_text="External warning")).to_have_count(1)
            page.get_by_text("Chart data and run details", exact=True).click()
            expect(page.get_by_role("table", name="Archived run measurements")).to_be_visible()
            page.go_back()
            page.get_by_role("searchbox").fill(method_id)
            standardized = page.locator(f'[data-algo="{method_id}_standardized_simpls"]')
            expect(standardized.get_by_role("group", name="Scientific reference")).to_contain_text("mbpls")
            expect(standardized.get_by_role("region", name="n4a", exact=True).locator(".n4mc-reference-delta")).to_be_visible()
        finally:
            browser.close()


def test_pls_diagnostics_reports_stock_and_adapted_results_and_audited_builds(published):
    """The presentation must show measurements that the release matrix credited."""
    from urllib.error import HTTPError

    from playwright.sync_api import expect, sync_playwright

    try:
        with urlopen(f"{published}/_static/comparison-predict.json") as response:
            methods = json.load(response)["methods"]
    except HTTPError as error:
        if error.code == 404:
            pytest.skip("This build has no release evidence")
        raise
    method = next(item for item in methods if item["id"] == "diagnostics.pls_diagnostics")
    if not method.get("pipelineScenarios"):
        pytest.skip("This build has no audited SDK build measurements")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/pipeline-replay.html?method=diagnostics.pls_diagnostics")
            expect(page.locator("#pipeline-validation-notes")).to_contain_text("one PLS component")
            case = page.get_by_label("Scope", exact=True).locator('option[value="case:pls_diagnostics-rank-one-seed-332"]')
            page.get_by_label("Scope", exact=True).select_option(case.get_attribute("value"))
            for mode in ("CLI", "n4a"):
                summary = page.get_by_role("region", name=f"{mode} comparisons")
                stock = summary.locator('[data-implementation="mdatools"]').filter(has=page.get_by_text("Stock", exact=True))
                expect(stock).to_have_count(1)
                expect(stock).to_contain_text("External warning")
                expect(stock).to_contain_text("eigenvalue")
                expect(stock.locator('[title^="Mean 6.146193794269524 "]')).to_have_count(1)
                adapted = summary.locator('[data-implementation="mdatools"]').filter(
                    has=page.get_by_text("Adapted · one PLS component", exact=True))
                expect(adapted).to_have_count(1)
                expect(adapted).to_contain_text("Passed")
                expect(adapted.locator('[title^="Mean 6.217248937900877e-15 "]')).to_have_count(1)
                expect(summary.get_by_text("Pending", exact=True)).to_have_count(0)
            sdk = page.get_by_role("region", name="n4a comparisons")
            for build in ("BLAS build", "OpenMP build", "BLAS + OpenMP build"):
                row = sdk.locator(f'[data-implementation="{build}"]')
                expect(row).to_contain_text("Passed")
                expect(row.locator('[title*="Max absolute diagnostic difference"]')).to_have_count(1)
        finally:
            browser.close()


def test_classifier_chart_distinguishes_the_pls_callable_chains(published):
    """Two SDK runs from the same package keep their full implementation identity."""
    from urllib.error import HTTPError

    from playwright.sync_api import expect, sync_playwright

    try:
        with urlopen(f"{published}/_static/pipeline-preview/index.json") as response:
            methods = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            pytest.skip("This build has no SDK comparison archive")
        raise
    method = "models.classification.pls_lda"
    if method not in methods:
        pytest.skip("This build has no PLS-LDA reference profile")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/pipeline-replay.html?method={method}")
            chart = page.get_by_role("region", name="Runs by implementation")
            dataset = chart.get_by_label("Dataset", exact=True)
            dataset.select_option("case:multiclass_holdout_v1-1735")
            chart.get_by_text("Chart data and run details", exact=True).click()
            table = chart.get_by_role("table", name="Archived run measurements")
            stock = table.get_by_role("row").filter(has=page.get_by_role("button", name="scikit-learn", exact=True))
            hybrid = table.get_by_role("row").filter(
                has=page.get_by_role("button", name="R pls → scikit-learn", exact=True))
            expect(stock).to_have_count(1)
            expect(stock).to_contain_text("External warning")
            expect(hybrid).to_have_count(1)
            expect(hybrid).to_contain_text("pass")
            dataset.select_option("mean")
            chart.get_by_text("Mean values by implementation", exact=True).click()
            averages = chart.get_by_role("table", name="Mean measurements")
            expect(averages.get_by_role("rowheader", name="scikit-learn", exact=True).first).to_be_visible()
            expect(averages.get_by_role("rowheader", name="R pls → scikit-learn", exact=True).first).to_be_visible()
        finally:
            browser.close()


def test_packed_pipeline_download_and_wasm_replay(published):
    """The Pages transport preserves the original download and the saved replay."""
    from playwright.sync_api import expect, sync_playwright

    replay = f"{published}/pipeline-replay.html?method=models.pls.pls_regression&scenario=pls-normal-tall-v1-matched-routes"
    with urlopen(replay) as response:
        if b'data-archive-encoding="gzip"' not in response.read():
            pytest.skip("This build has unpacked replay archives")

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page(accept_downloads=True)
            page.goto(replay)
            page.get_by_text("Replay or inspect a pipeline", exact=True).click()
            playground = page.get_by_role("region", name="Pipeline replay playground", exact=True)
            expect(playground.get_by_role("status")).to_have_text("Ready to replay the saved WASM pipeline.")
            replay_host = page.locator("#pipeline-replay")
            expect(replay_host).to_have_attribute("data-receipt-encoding", "gzip")
            evidence_root = urljoin(replay, replay_host.get_attribute("data-root"))
            with urlopen(urljoin(evidence_root, "index.json")) as response:
                catalog = json.load(response)
            receipt = next(case["spectralHostReceipt"] for entry in catalog.values() for case in entry["cases"]
                           if case.get("spectralHostReceipt"))
            with urlopen(urljoin(evidence_root, f"{receipt}.gz")) as response:
                expected_receipt = gzip.decompress(response.read()).decode("utf-8")
            assert page.evaluate(
                """async ({module, root, receipt}) => {
                    const { archiveTransport } = await import(module);
                    const transport = archiveTransport(new URL(root), "gzip", "gzip");
                    return (await transport.fetchFile(receipt)).text();
                }""",
                {"module": urljoin(replay, "_static/archive-transport.mjs"),
                 "root": evidence_root, "receipt": receipt},
            ) == expected_receipt
            link = playground.get_by_role("link", name="Python SDK archive")
            archive = urljoin(replay, link.get_attribute("href"))
            assert archive.endswith(".n4a.gz")
            with urlopen(archive) as response:
                original = gzip.decompress(response.read())
            with page.expect_download() as downloaded:
                link.click()
            assert downloaded.value.suggested_filename == Path(archive).name.removesuffix(".gz")
            assert downloaded.value.path().read_bytes() == original

            playground.get_by_role("button", name="Run in WebAssembly").click()
            expect(playground.get_by_role("status")).to_have_text(re.compile(r"\d+ held-out predictions · n4m"))
            metrics = playground.locator(".n4-replay-metrics")
            expect(metrics.get_by_text("Max |Δ| vs Saved WASM run", exact=True)).to_be_visible()
            expect(metrics.locator(".is-pass")).to_have_count(2)
        finally:
            browser.close()
