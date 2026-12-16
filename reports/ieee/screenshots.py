"""Take dashboard screenshots for the report with a headless browser.

Expects the app running on :8501 (real data and models) and on :8502 (an empty
models folder, to show the missing-model message). Writes PNGs to
reports/ieee/build/screenshots/. Each shot is independent: one failure is
reported and the rest still run.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "build" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
failures = []


def settle(page, seconds=4.0):
    """Wait until Streamlit has finished running the script."""
    page.wait_for_selector("[data-testid='stApp']", timeout=180_000)
    deadline = time.time() + 240
    while time.time() < deadline:
        running = page.locator("[data-testid='stStatusWidget']").count()
        spinners = page.locator("[data-testid='stSpinner']").count()
        if not running and not spinners:
            break
        time.sleep(1)
    time.sleep(seconds)


def open_app(browser, port):
    page = browser.new_page(viewport={"width": 1500, "height": 950}, device_scale_factor=2)
    page.goto(f"http://localhost:{port}", timeout=180_000)
    page.wait_for_selector("text=Appointment no-show risk", timeout=240_000)
    settle(page, 6)
    return page


def shot(name, fn):
    try:
        fn()
        print("ok", name)
    except Exception:
        failures.append(name)
        print("FAILED", name)
        traceback.print_exc()


CURRENT = {"threshold": 0.55}  # the slider's default


def set_threshold(page, value):
    """Move the slider with the arrow keys (one press = 0.01)."""
    slider = page.get_by_role("slider").first
    slider.click()  # focuses the thumb (clicking it does not move it)
    steps = round((value - CURRENT["threshold"]) / 0.01)
    key = "ArrowRight" if steps > 0 else "ArrowLeft"
    for _ in range(abs(steps)):
        page.keyboard.press(key)
        time.sleep(0.05)
    CURRENT["threshold"] = value
    settle(page, 4)
    shown = page.locator("[data-testid='stSliderThumbValue']").first.inner_text()
    print("slider now shows", shown, "wanted", value)


def wait_for_images(page):
    page.wait_for_function(
        "Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)", timeout=60_000
    )
    time.sleep(2)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = open_app(browser, 8501)

    shot("dashboard_full", lambda: page.screenshot(path=OUT / "dashboard_full.png", full_page=True))

    def explanation_panel():
        col = page.locator("[data-testid='stColumn']").filter(has=page.get_by_text("Why this score?")).last
        col.locator("img").last.scroll_into_view_if_needed()
        wait_for_images(page)
        col.scroll_into_view_if_needed()
        col.screenshot(path=OUT / "explanation_panel.png")
    shot("explanation_panel", explanation_panel)

    def ranked_table():
        col = page.locator("[data-testid='stColumn']").filter(has=page.get_by_text("Ranked appointments")).last
        col.screenshot(path=OUT / "ranked_table.png")
    shot("ranked_table", ranked_table)

    def thresholds():
        page.evaluate("document.querySelectorAll('*').forEach(e => { if (e.scrollTop) e.scrollTop = 0 }); window.scrollTo(0, 0)")
        time.sleep(1)
        for t in (0.45, 0.65):
            set_threshold(page, t)
            page.screenshot(path=OUT / f"threshold_{int(t * 100)}.png", clip={"x": 0, "y": 0, "width": 1500, "height": 520})
        set_threshold(page, 0.55)
        page.screenshot(path=OUT / "threshold_55.png", clip={"x": 0, "y": 0, "width": 1500, "height": 520})
    shot("thresholds", thresholds)

    def overview():
        page.get_by_role("tab", name="Model overview").click()
        settle(page, 4)
        page.screenshot(path=OUT / "model_overview.png", full_page=True)
        page.get_by_role("tab", name="Schedule").click()
        settle(page, 2)
    shot("model_overview", overview)

    def logreg():
        page.get_by_text("Logistic Regression", exact=True).click()
        settle(page, 6)
        col = page.locator("[data-testid='stColumn']").filter(has=page.get_by_text("Why this score?")).last
        col.locator("img").last.scroll_into_view_if_needed()
        wait_for_images(page)
        col.screenshot(path=OUT / "explanation_panel_logreg.png")
    shot("logreg", logreg)

    def missing_model():
        page2 = open_app(browser, 8502)
        page2.screenshot(path=OUT / "missing_model.png", clip={"x": 0, "y": 0, "width": 1500, "height": 560})
    shot("missing_model", missing_model)

    browser.close()

print("failures:", failures)
sys.exit(1 if len(failures) > 3 else 0)
