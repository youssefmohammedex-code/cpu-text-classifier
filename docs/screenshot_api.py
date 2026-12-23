"""Take docs/api.png (the interactive docs at /docs answering a real request) and docs/words.png (the page at /).

    pip install playwright          # drives the Microsoft Edge already on Windows; no browser download
    uvicorn api.main:app --port 8000
    python docs/screenshot_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8000/docs"
TEXT = "Nvidia unveiled a new AI chip that it says is twice as fast as its predecessor."
OUT = Path(__file__).resolve().parent / "api.png"
WORDS = OUT.with_name("words.png")


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1)
        page.goto(URL)
        block = page.locator("#operations-default-predict_predict_post")
        block.locator(".opblock-summary").click()
        block.get_by_role("button", name="Try it out").click()
        block.locator("textarea.body-param__text").fill(f'{{\n  "text": "{TEXT}"\n}}')
        block.get_by_role("button", name="Execute").click()
        block.locator(".responses-table .response-col_description pre").first.wait_for(timeout=15_000)
        block.locator("textarea.body-param__text").evaluate("e => e.style.height = '80px'")
        page.wait_for_timeout(500)
        # From the endpoint's title bar down to the end of the live response, in page coordinates.
        top, bottom = page.evaluate("""() => {
            const block = document.querySelector('#operations-default-predict_predict_post');
            const live = block.querySelector('.live-responses-table');
            return [block.getBoundingClientRect().top + scrollY - 8,
                    live.getBoundingClientRect().bottom + scrollY + 8];
        }""")
        page.screenshot(path=str(OUT), full_page=True, clip={"x": 20, "y": top, "width": 1060, "height": bottom - top})
        page = browser.new_page(viewport={"width": 760, "height": 420}, device_scale_factor=2)
        page.goto(URL.removesuffix("docs"))
        page.locator("#go").click()  # the example already in the box
        page.locator("#words span").first.wait_for(timeout=15_000)
        page.screenshot(path=str(WORDS), full_page=True)
        browser.close()
    print(f"Wrote {OUT} and {WORDS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
