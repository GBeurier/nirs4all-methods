"""Public comparison table checks against owner evidence and built pages."""
import functools
import gzip
import http.server
import json
import os
import re
import threading
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

import pytest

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
        has_receipts = b'value="predict"' in response.read()
    for path in ("bench-data.json", "comparison-archive.json"):
        with pytest.raises(HTTPError, match="404"):
            urlopen(f"{published}/_static/{path}")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            page.goto(f"{published}/matrix.html?evidence=predict")
            with urlopen(f"{published}/_static/comparison-{'predict' if has_receipts else 'catalog'}.json") as response:
                method_count = len(json.load(response)["methods"])
            page.locator(".n4mc-result").filter(has_text=f"{method_count} of").wait_for()
            assert page.locator(".n4mc-card").count() == method_count
            assert page.get_by_role("navigation", name="Catalog pages").count() == 0
            if has_receipts:
                page.get_by_role("searchbox").fill("models.pls.pls_regression")
                card = page.locator('article[data-algo="models.pls.pls_regression"]')
                grid = card.get_by_role("button", name="Quick view for")
                grid.click()
                assert page.get_by_role("dialog").get_by_role("table").first.is_visible()
                page.keyboard.press("Escape")
                page.wait_for_function("(el) => el === document.activeElement", arg=grid.element_handle())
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



def _assert_measured_timing(native_row, expected):
    timing = native_row.locator("span[title$=' ms']")
    assert float(timing.get_attribute("title").removesuffix(" ms")) == pytest.approx(expected)

def test_candidate_scientific_page_and_browser_share_the_record(published):
    """Compare rendered numbers with the producer JSON, independently of the view adapter."""
    from playwright.sync_api import sync_playwright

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
            replay = card.get_by_role("link", name="Replay nirs4all comparisons for")
            sdk_panel = card.get_by_role("region", name="n4a", exact=True)
            if has_sdk_comparisons:
                assert sdk_panel.is_visible()
                assert "n4a" in sdk_panel.locator(".n4mc-reference-delta").get_attribute("title")
                assert replay.get_attribute("href") == "pipeline-replay.html?method=models.pls.pls_regression"
            else:
                assert sdk_panel.count() == 0
                assert replay.count() == 0
            card.get_by_role("button", name="Quick view for").click()
            popup = page.get_by_role("dialog")
            summary = popup.get_by_role("region", name="CLI comparisons").get_by_role("table", name="Comparison summary")
            assert summary.is_visible()
            assert popup.get_by_role("table").count() == (2 if has_sdk_comparisons else 1)
            selected = popup.locator(f'option[data-scenario="{cell["scenario"]["id"]}"]').get_attribute("value")
            popup.get_by_label("Scope", exact=True).select_option(selected)
            native_summary = summary.locator('[data-implementation="libn4m"]').first
            assert "Native C++" in native_summary.inner_text()
            reference_timing = summary.locator('[data-implementation="scikit-learn"]').first.get_by_text("0%", exact=True)
            if show_time:
                assert reference_timing.is_visible()
            else:
                assert reference_timing.count() == 0
            assert native_summary.locator(f'span[title^="Mean {value} "]').count() == 1
            popup.get_by_role("button", name="Full details").click()
            table = page.get_by_role("table", name="All parity comparisons")
            assert table.is_visible()
            assert table.locator("tbody[data-scenario]").count() > 1
            case = table.locator(f'tbody[data-scenario="{cell["scenario"]["id"]}"]')
            native = case.locator(".role-native")
            assert float(native.locator("td").nth(3).inner_text().split()[0]) == pytest.approx(value, rel=5e-4)
            assert left["score"]["metric"] in native.inner_text()
            if show_time:
                case.get_by_label("Timing hardware and protocol").first.click()
                assert case.locator(".n4-ledger-timing[open]").is_visible()
                _assert_measured_timing(native, left["timing"]["value"])
            else:
                assert " ms" not in native.inner_text()
            for key, op in cell["operands"].items():
                assert table.locator("[data-implementation]").evaluate_all("(rows, name) => rows.some(r => r.dataset.implementation === name)", op.get("library", key))
            pairs = table.locator(".n4-ledger-pair")
            if pairs.count():
                assert "ikpls" in " ".join(pairs.all_inner_texts()).lower()
                assert "mixomics" in " ".join(pairs.all_inner_texts()).lower()
                assert pairs.get_by_label("Pass").count() == 0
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
    from playwright.sync_api import sync_playwright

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
            page.get_by_label("Validation filter").select_option("failed")
            if failures:
                page.locator(".n4mc-result").filter(has_text=f"{len(failures)} of").wait_for()
                assert set(page.locator(".n4mc-card").evaluate_all("(cards) => cards.map(c => c.dataset.validation)")) == {"failed"}
            else:
                page.get_by_text("No methods match", exact=True).wait_for()
            page.get_by_role("link", name="Validation matrix").click()
            matrix = page.get_by_role("table", name="Validation matrix")
            matrix.wait_for()
            assert matrix.locator("tr[data-status]").count() == len(classified)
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
            card.get_by_role("link", name="Replay nirs4all comparisons for").click()
            replay = page.frame_locator('iframe[title="Pipeline replay playground"]')
            summary = replay.get_by_role("table", name="Comparison summary")
            row = summary.locator("tr.role-reference")
            expect(row).to_have_count(1)
            expect(row).to_contain_text("n4m")
            expect(summary.locator('tr[data-implementation="multiblock"]').filter(has_text="External warning")).to_have_count(1)
            expect(replay.get_by_role("table", name="Archived run measurements")).to_be_visible()
            page.get_by_role("button", name="Close replay").click()
            standardized = page.locator(f'[data-algo="{method_id}_standardized_simpls"]')
            expect(standardized.get_by_role("group", name="Scientific reference")).to_contain_text("mbpls")
            expect(standardized.get_by_role("region", name="n4a", exact=True).locator(".n4mc-reference-delta")).to_be_visible()
        finally:
            browser.close()


def test_packed_pipeline_download_and_wasm_replay(published):
    """The Pages transport preserves the original download and the saved replay."""
    from playwright.sync_api import expect, sync_playwright

    replay = f"{published}/pipeline-replay.html?method=models.pls.pls_regression&scenario=pls-normal-tall-v1"
    with urlopen(replay) as response:
        if b'data-archive-encoding="gzip"' not in response.read():
            pytest.skip("This build has unpacked replay archives")

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            page = browser.new_page(accept_downloads=True)
            page.goto(replay)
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
