"""Public comparison table checks against owner evidence and built pages."""
import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
sys.path.insert(0, str(DOCS / "_extras"))
from comparison_data import build_comparison


def test_archived_pls_provenance():
    raw = json.loads((DOCS / "_static/bench-data.json").read_text())
    data = build_comparison(DOCS, raw)
    method = next(m for m in data["methods"] if m["id"] == "models.pls.pls_fit_simple")
    case = next(s for s in method["scenarios"] if s["id"] == "pls-200x50-t1")
    assert case["native"]["milliseconds"] == 1.698
    assert case["native"]["name"] == "BLAS + OpenMP"
    assert case["native"]["referenceDelta"]["value"] == pytest.approx(6.238841697721173e-16, abs=1e-30)
    assert case["reference"]["milliseconds"] == 2.156
    assert case["reference"]["language"] == "Python"
    py = next(m for m in case["variants"] if m["name"] == "python")
    assert py["nativeDelta"]["value"] == 0
    assert "referenceDelta" not in py
    assert any("scenarios" in m and not m["scenarios"] for m in data["methods"])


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
    from urllib.request import urlopen

    from playwright.sync_api import sync_playwright

    with urlopen(f"{published}/") as response:
        has_archive = b'value="archive"' in response.read()
    if not has_archive:
        with urlopen(f"{published}/_static/catalog-execution-v1.json") as response:
            assert json.load(response)["status"] == "qualified"
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            page.goto(f"{published}/matrix.html" + ("?evidence=archive" if has_archive else ""))
            pager = page.locator(".n4mc-page-tools")
            pager.get_by_role("button", name="Next").click()
            assert pager.get_by_role("button", name="Page 2", exact=True).get_attribute("aria-current") == "page"
            pager.get_by_role("button", name="Page 4", exact=True).click()
            assert pager.get_by_role("button", name="Page 4", exact=True).get_attribute("aria-current") == "page"
            page.get_by_role("navigation", name="Catalog pages at end").get_by_role("button", name="Previous page").click()
            assert pager.get_by_role("button", name="Page 3", exact=True).get_attribute("aria-current") == "page"
            if not has_archive:
                page.get_by_role("searchbox").fill("models.pls.pls_regression")
                card = page.locator('article[data-algo="models.pls.pls_regression"]')
                eye = card.get_by_role("button", name="Quick view for")
                eye.click()
                assert page.get_by_role("dialog").get_by_role("table").first.is_visible()
                page.keyboard.press("Escape")
                page.wait_for_function("(el) => el === document.activeElement", arg=eye.element_handle())
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                return
            page.get_by_role("searchbox").fill("models.pls.pls_fit_simple")
            card = page.locator('article[data-algo="models.pls.pls_fit_simple"]')
            eye = card.get_by_role("button", name="Quick view for")
            eye.click()
            quick = page.get_by_role("dialog")
            assert quick.is_visible()
            assert quick.get_by_role("table", name="Implementation measurements for").is_visible()
            assert quick.locator(".n4mc-row-native .n4mc-ms").is_visible()
            assert quick.locator(".lang-python").count() > 0
            assert quick.get_by_role("link", name="Documentation").is_visible()
            page.keyboard.press("Escape")
            assert quick.count() == 0
            page.wait_for_function("(el) => el === document.activeElement", arg=eye.element_handle())
            card.get_by_role("link", name="Documentation for").click()
            assert "/methods/pls.html" in page.url
            page.goto(f"{published}/?evidence=archive&method=models.pls.pls_fit_simple&metric=time")

            matrix = page.locator(".n4-ledger-detail table")
            assert {"Reference", "Native", "Third-party", "Binding"} <= set(matrix.locator(".n4-ledger-role").all_text_contents())
            page.get_by_label("Highlighted metric").select_option("time")
            assert matrix.locator(".n4mc-row-native .n4mc-ms").inner_text() == "1.698 ms"
            picker = page.get_by_label("Comparison scenario")
            if picker.count():
                picker.select_option("pls-200x50-t3")
            else:
                page.locator('button[data-scenario="pls-200x50-t3"]').click()
            assert matrix.locator(".n4mc-row-native .n4mc-ms").inner_text() == "1.788 ms"
            page.locator('a[href="methods/pls.html"]').first.click()
            assert "/methods/pls.html" in page.url
            page.go_back()
            assert "pls-200x50-t3" in page.url
            assert matrix.locator(".n4mc-row-native .n4mc-ms").inner_text() == "1.788 ms"
            page.keyboard.press("Escape")
            page.get_by_role("searchbox").fill("multibranch_regressor")
            page.locator(".n4mc-card-matrix").first.click()
            assert "No scenario was measured" in page.locator(".n4mc-none").inner_text()
            page.keyboard.press("Escape")
            page.get_by_role("searchbox").fill("unknown_test_method")
            assert page.locator(".n4mc-card").count() == 0
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto(f"{published}/?evidence=archive&method=models.pls.pls_fit_simple&metric=time")
            matrix.wait_for()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        finally:
            browser.close()


def test_candidate_scientific_page_and_browser_share_the_record(published):
    """Compare rendered numbers with the producer JSON, independently of the view adapter."""
    from urllib.request import urlopen
    from playwright.sync_api import sync_playwright

    with urlopen(f"{published}/") as response:
        if b'value="predict"' not in response.read():
            pytest.skip("Archive-only build")
    with urlopen(f"{published}/_static/predict-evidence-v1.json") as response:
        raw = json.load(response)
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
            assert "scikit-learn" in card.locator(".n4mc-card-reference").inner_text()
            assert "Native difference" in card.inner_text()
            assert " ms" not in card.inner_text()
            assert card.locator(".n4mc-barcode i").count() > 5
            card.get_by_role("button", name="Quick view for").click()
            popup = page.get_by_role("dialog")
            assert popup.get_by_role("columnheader").filter(has_text="Score").is_visible()
            help_link = popup.get_by_label("Timing hardware and protocol").first
            if show_time:
                help_link.click()
                assert popup.locator(".n4-ledger-timing[open]").is_visible()
                assert f"{left['timing']['value']:.5g} ms" in popup.locator(".n4mc-row-native").inner_text()
            else:
                assert popup.locator(".n4mc-row-native .n4mc-ms").count() == 0
            page.goto(f"{published}/?evidence=predict&metric=score&method=models.pls.pls_regression&scenario={cell['scenario']['id']}")
            text = page.locator(".n4mc-row-native .n4-ledger-num").first.inner_text()
            assert float(text.split()[0].replace(",", "")) == pytest.approx(value, rel=5e-4)
            assert left["score"]["metric"] in page.locator(".n4-ledger-key").inner_text()
            for key, op in cell["operands"].items():
                assert page.locator(".n4-ledger-detail [data-implementation]").evaluate_all("(rows, name) => rows.some(r => r.dataset.implementation === name)", op.get("library", key))
            scenario_select = page.get_by_label("Comparison scenario")
            registry_option = scenario_select.locator("option").filter(has_text="Registry pls")
            scenario_select.select_option(registry_option.get_attribute("value"))
            pairwise = page.locator(".n4-third-party")
            assert pairwise.evaluate("(element) => element.open")
            assert "ikpls" in pairwise.inner_text().lower()
            assert "mixomics" in pairwise.inner_text().lower()
            assert pairwise.locator("td[aria-label='Pass']").count() == 0
            page.goto(f"{published}/methods/models_pls_pls_regression.html")
            protocols = page.locator("#parity-test-protocols")
            prediction = protocols.locator("details").filter(has=page.locator("summary", has_text="Held-out prediction")).first
            prediction.locator("summary").first.click()
            scenario = prediction.locator("details").filter(has=page.locator("summary", has_text=cell["scenario"]["id"])).first
            scenario.locator("summary").click()
            assert cell["operands"]["sklearn"]["predict_symbol"] in scenario.inner_text()
            assert str(cell["scenario"]["seed"]) in scenario.inner_text()
            assert "rmse_rel" in scenario.inner_text()
            assert prediction.get_by_role("link", name="Run record (JSON)").get_attribute("href") == "../_static/predict-evidence-v1.json"
            table = page.locator(".n4-ledger-documentation table").filter(has_text=left["library"]).first
            assert f"{value:.5g}" in table.inner_text()
            if show_time:
                assert f"{left['timing']['value']:.5g} ms" in table.inner_text()
            else:
                assert table.locator(".n4mc-ms").count() == 0
        finally:
            browser.close()


def test_catalog_validation_filters_and_complete_list(published):
    from urllib.request import urlopen
    from playwright.sync_api import sync_playwright

    with urlopen(f"{published}/") as response:
        if b'value="predict"' not in response.read():
            pytest.skip("Archive-only build")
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
            page.get_by_label("Validation filter").select_option("failed")
            if failures:
                page.locator(".n4mc-result").filter(has_text=f"{len(failures)} of").wait_for()
                assert set(page.locator(".n4mc-card").evaluate_all("(cards) => cards.map(c => c.dataset.validation)")) == {"failed"}
            else:
                page.get_by_text("No methods match", exact=True).wait_for()
            page.get_by_role("link", name="Validation results").click()
            page.get_by_role("heading", name=f"Failed validation ({len(failures)})").wait_for()
            assert page.locator("tbody tr").count() == len(classified)
        finally:
            browser.close()
