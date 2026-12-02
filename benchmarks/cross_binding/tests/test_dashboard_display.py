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
    from playwright.sync_api import sync_playwright
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            page.goto(f"{published}/matrix.html?evidence=archive")
            toggle = page.get_by_role("button", name="PLS regression (SIMPLS)", exact=False).first
            toggle.focus()
            page.keyboard.press("Enter")
            assert toggle.get_attribute("aria-expanded") == "true"
            assert page.locator(".n4mc-group th").all_text_contents() == [
                "Canonical reference", "Native implementation", "Other libraries", "Methods bindings & build variants",
            ]
            page.get_by_label("Show metric").select_option("time")
            assert page.locator(".n4mc-value").first.inner_text() == "1.698 ms"
            page.get_by_label("Scenario", exact=True).select_option("pls-200x50-t3")
            assert page.locator(".n4mc-value").first.inner_text() == "1.788 ms"
            page.get_by_role("link", name="Method documentation ↗", exact=True).last.click()
            assert "/methods/pls.html" in page.url
            page.go_back()
            assert "pls-200x50-t3" in page.url
            assert page.locator(".n4mc-value").first.inner_text() == "1.788 ms"
            page.get_by_role("searchbox").fill("multibranch_regressor")
            page.locator(".n4mc-row-button").first.click()
            assert "No scenario was measured" in page.locator(".n4mc-expanded").inner_text()
            page.get_by_role("searchbox").fill("unknown_test_method")
            assert "No results" in page.locator(".n4mc-summary").inner_text()
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto(f"{published}/?evidence=archive&method=models.pls.pls_fit_simple&metric=time")
            page.locator(".n4mc-details").wait_for()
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
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page()
            page.goto(f"{published}/?evidence=predict&metric=score&method=models.pls.pls_regression&scenario={cell['scenario']['id']}")
            text = page.locator(".n4mc-value").first.inner_text()
            assert float(text.split()[0].replace(",", "")) == pytest.approx(value, rel=5e-4)
            assert left["score"]["metric"] in text
            for key, op in cell["operands"].items():
                assert op.get("library", key) in page.locator(".n4mc-details").inner_text()
            page.goto(f"{published}/methods/models_pls_pls_regression.html")
            table = page.locator("table").filter(has_text="Difference to reference").filter(has_text=left["library"]).first
            assert f"{value:.5g}" in table.inner_text()
            assert f"{left['timing']['value']:.5g} ms" in table.inner_text()
        finally:
            browser.close()
