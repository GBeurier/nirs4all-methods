"""Fixture capsules show short names and open a delayed, non-blocking detail popover."""
import functools
import http.server
import os
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PAGE = "method-results.html?method="
FIXTURES = "#method-result-fixture"
CAPSULE = f"{FIXTURES} .n4c-fx-capsule"
INFO = f"{FIXTURES} .n4c-fx-info"
POPOVER = "#n4c-fx-pop"


@pytest.fixture(scope="module")
def published():
    directory = Path(os.environ.get("N4M_COMPARISON_SITE", ROOT / "docs/_build/html"))
    if not (directory / "method-results.html").is_file():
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


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as runtime:
        launched = runtime.chromium.launch(executable_path=os.getenv("N4M_TEST_CHROMIUM"))
        try:
            yield launched
        finally:
            launched.close()


def open_method(browser, published, method, **options):
    page = browser.new_page(**{"viewport": {"width": 1280, "height": 900}, **options})
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.goto(f"{published}/{PAGE}{method}")
    page.wait_for_selector("#method-result-content:not([hidden])")
    return page


@pytest.mark.parametrize("method", [
    "preprocessing.scatter.snv",
    "models.pls.pls_regression",
    "splitters.kennard_stone",
    "diagnostics.hdbscan",
])
def test_capsules_show_shapes_and_keep_the_raw_identity(browser, published, method):
    page = open_method(browser, published, method)
    try:
        capsules = page.locator(CAPSULE)
        assert capsules.count() > 0
        for index in range(min(capsules.count(), 12)):
            capsule = capsules.nth(index)
            raw = capsule.get_attribute("data-value")
            text = capsule.inner_text().strip()
            assert raw and raw != text, "the filter value must stay the raw scenario id"
            assert text[0].isdigit() and "×" in text, text
            assert capsule.get_attribute("aria-pressed") in {"true", "false"}
        assert page.errors == []
    finally:
        page.close()


def test_popover_waits_before_opening_and_a_sweep_opens_nothing(browser, published):
    page = open_method(browser, published, "preprocessing.scatter.snv")
    try:
        popover = page.locator(POPOVER)
        page.locator(CAPSULE).first.hover()
        time.sleep(0.25)
        assert popover.is_hidden()
        page.wait_for_selector(POPOVER, state="visible", timeout=2000)
        assert popover.get_attribute("role") == "tooltip"
        text = popover.inner_text()
        for heading in ("Data", "Parameters"):
            assert heading.lower() in text.lower()
        assert "×" in text
        page.mouse.move(5, 300)
        page.wait_for_selector(POPOVER, state="hidden", timeout=2000)
        for index in range(5):
            page.locator(CAPSULE).nth(index).hover()
            time.sleep(0.1)
        assert popover.is_hidden()
    finally:
        page.close()


def test_keyboard_focus_is_delayed_and_enter_pins_a_dialog(browser, published):
    page = open_method(browser, published, "models.pls.pls_regression")
    try:
        popover = page.locator(POPOVER)
        page.locator(INFO).nth(1).focus()
        time.sleep(0.2)
        assert popover.is_hidden()
        page.keyboard.press("Enter")
        assert popover.is_visible() and popover.get_attribute("role") == "dialog"
        assert "Copy" in popover.inner_text() or popover.locator("button").count() >= 2
        page.keyboard.press("Escape")
        assert popover.is_hidden()
        assert page.evaluate("document.activeElement.classList.contains('n4c-fx-info')")
    finally:
        page.close()


def test_pinned_details_do_not_block_filtering(browser, published):
    page = open_method(browser, published, "preprocessing.scatter.snv")
    try:
        popover = page.locator(POPOVER)
        page.locator(INFO).first.click()
        assert popover.is_visible()
        target = page.locator(CAPSULE).nth(2)
        raw = target.get_attribute("data-value")
        target.click()
        assert popover.is_hidden()
        assert target.get_attribute("aria-pressed") == "true"
        assert raw.replace(" ", "%20") in page.url or raw in page.url
    finally:
        page.close()


def test_table_titles_use_short_names_but_keep_raw_dataset_values(browser, published):
    page = open_method(browser, published, "preprocessing.scatter.snv")
    try:
        names = {c.get_attribute("data-value"): c.inner_text().strip() for c in page.locator(CAPSULE).all()}
        title = page.locator(".n4c-fixture-row .n4c-fx-title").first.inner_text().strip()
        assert title in names.values()
        raw_group = page.locator(".n4c-fixture-row").first.locator("xpath=ancestor-or-self::*[@data-fixture][1]").get_attribute("data-fixture")
        assert raw_group in names
    finally:
        page.close()


def test_mobile_tap_opens_a_sheet_without_horizontal_overflow(browser, published):
    page = open_method(browser, published, "models.pls.pls_regression",
                       viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    try:
        info = page.locator(INFO).first
        info.scroll_into_view_if_needed()
        info.tap()
        page.wait_for_selector(POPOVER, state="visible", timeout=2000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        box = page.locator(POPOVER).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 390
    finally:
        page.close()


def test_chart_runs_carry_short_names_and_unchanged_numbers(browser, published):
    wrap = """
    (() => {
      window.__chartRuns = [];
      let ui;
      Object.defineProperty(window, "Nirs4allUIBrowser", {
        configurable: true,
        get: () => ui,
        set: value => {
          ui = { ...value, mountMethodRunChart: (el, props) => {
            window.__chartRuns = props.marks.map(mark => ({
              scenario: mark.fixture, dataset: mark.fixtureLabel, value: mark.value,
            }));
            return value.mountMethodRunChart(el, props);
          } };
        },
      });
    })();
    """
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.add_init_script(wrap)
    try:
        page.goto(f"{published}/{PAGE}preprocessing.scatter.snv")
        page.wait_for_selector("#method-result-content:not([hidden])")
        page.wait_for_function("window.__chartRuns.length > 0")
        names = {c.inner_text().strip() for c in page.locator(CAPSULE).all()}
        raw = {c.get_attribute("data-value") for c in page.locator(CAPSULE).all()}
        runs = page.evaluate("window.__chartRuns")
        assert {run["scenario"] for run in runs} <= raw
        assert {run["dataset"] for run in runs} <= names
        assert not ({run["dataset"] for run in runs} & raw)
    finally:
        page.close()
