"""Use the finished demo like a visitor, in the engines of Chrome, Firefox and Safari, on a computer and on a phone.

    python scripts/build_web.py
    pip install pytest playwright && playwright install firefox webkit      # on Linux also chromium
    python -m pytest web

WebKit is Safari's engine, but not Safari itself: an iPhone can still behave differently.
"""

from __future__ import annotations

import functools
import re
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect, sync_playwright

SITE = Path(__file__).resolve().parent.parent / "site"
VISITORS = {"chrome": ("chromium", None), "chrome-phone": ("chromium", "Pixel 7"), "firefox": ("firefox", None),
            "safari": ("webkit", None), "safari-phone": ("webkit", "iPhone SE")}
EXPLAINED = re.compile("heavy words|No single word decides")
SECONDS = 1000


class Server(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may differ

    def log_message(self, *args) -> None:
        pass


@pytest.fixture(scope="module")
def address():
    assert (SITE / "model.onnx").exists(), "build the demo first: python scripts/build_web.py"
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Server, directory=str(SITE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module", params=VISITORS)
def context(request):
    engine, device = VISITORS[request.param]
    with sync_playwright() as p:
        edge = {"channel": "msedge"} if engine == "chromium" and sys.platform == "win32" else {}
        browser = getattr(p, engine).launch(**edge)
        yield browser.new_context(**(p.devices[device] if device else {}))
        browser.close()


@pytest.fixture(scope="module")
def demo(context, address):
    """The loaded page. Every test writes its own headline, so they don't depend on each other."""
    page, errors = context.new_page(), []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.goto(address)
    expect(page.locator("#reading")).to_have_text(EXPLAINED, timeout=90 * SECONDS)
    yield page
    assert not errors


def write(page: Page, text: str) -> None:
    page.click("#write")
    page.fill("#text", text)
    page.click("#sort")
    expect(page.locator("#headline")).to_have_text(text.strip())
    expect(page.locator("#reading")).to_have_text(EXPLAINED, timeout=60 * SECONDS)


def fits(page: Page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_the_first_headline_is_sorted_and_the_page_divides(demo):
    demo.reload()
    expect(demo.locator("#reading")).to_have_text(EXPLAINED, timeout=90 * SECONDS)
    expect(demo.locator("#verdict")).to_contain_text(re.compile(r"The model says Sports, \d+% sure\. Wikinews filed it"))
    demo.wait_for_timeout(1 * SECONDS)  # the bands move for 0.7 s
    widths = demo.eval_on_selector_all("#field div", "bands => bands.map(b => b.getBoundingClientRect().width / innerWidth)")
    shown = [int(s.rstrip("%")) / 100 for s in demo.locator("#scores dd").all_inner_texts()]
    assert widths == pytest.approx(shown, abs=0.02)
    assert demo.evaluate("[...document.fonts].some(f => f.family.includes('Archivo') && f.status === 'loaded')")
    assert fits(demo)


def test_words_that_mattered_are_drawn_heavier(demo):
    write(demo, "Kenya's Brigid Kosgei sets new world record at Chicago Marathon")
    demo.wait_for_timeout(1 * SECONDS)
    heaviest = demo.eval_on_selector_all(
        "#headline button", "words => Math.max(...words.map(w => Number(getComputedStyle(w).fontWeight)))")
    assert heaviest > 800
    # The variable font must really be drawn: the same word is wider when it is heavy and wide.
    normal, heavy = demo.evaluate("""() => {
        const word = document.querySelector('#headline button'), width = () => word.getBoundingClientRect().width;
        const old = word.style.cssText, set = css => { word.style.cssText = css + ';transition:none'; return width(); };
        const out = [set('--weight:520;--width:100%'), set('--weight:900;--width:125%')];
        word.style.cssText = old;
        return out;
    }""")
    assert heavy > normal * 1.15


def test_words_can_be_struck_out_and_put_back(demo):
    write(demo, "Microsoft completes acquisition of GitHub")
    before = demo.inner_text("#verdict")
    word = demo.get_by_role("button", name="acquisition")
    word.click()
    expect(demo.locator("#verdict")).to_have_text(re.compile("^Without “acquisition”: "), timeout=20 * SECONDS)
    expect(word).to_have_attribute("aria-pressed", "true")
    demo.click("#restore")
    expect(demo.locator("#verdict")).to_have_text(before)
    expect(demo.locator("#restore")).to_be_hidden()


def test_enter_sends_your_own_text_and_odd_text_fades_the_page(demo):
    demo.click("#write")
    expect(demo.locator("#text")).to_be_focused()
    demo.fill("#text", "")
    demo.keyboard.type("I love my cat, she sleeps all day.")
    demo.keyboard.press("Enter")
    expect(demo.locator("#reading")).to_have_text(re.compile("^The model doubts this is English news"), timeout=60 * SECONDS)
    expect(demo.locator("body")).to_have_class("doubted")
    demo.click("#another")
    expect(demo.locator("body")).not_to_have_class("doubted", timeout=60 * SECONDS)


def test_long_texts_and_long_words_fit(demo):
    write(demo, "The central bank raised interest rates again. " * 7)
    assert fits(demo)
    write(demo, "Rates " + "x" * 300)
    assert fits(demo)


@pytest.mark.parametrize("context", ["chrome"], indirect=True)  # slow, and the same everywhere
def test_words_the_model_never_read_are_marked(demo):
    # A sentence is 7 words and a full stop, 8 tokens: 126 tokens hold 15 sentences and 6 words.
    write(demo, "The central bank raised interest rates again. " * 20)
    assert demo.locator("#headline button:disabled").count() == 140 - 111


def test_a_failed_download_is_explained(context, address):
    page = context.new_page()
    page.route("**/model.onnx", lambda route: route.abort())
    page.goto(address)
    expect(page.locator("#verdict")).to_have_text(re.compile("^The model could not be loaded: .*reload the page"))
    page.close()
