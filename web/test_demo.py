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
EXPLAINED = re.compile("Click any word|No single word decided")
FIRST = "Kenya's Brigid Kosgei sets new world record at Chicago Marathon"
APPLE = "Apple, Inc. confirms acquisition of Shazam"
TOPICS = ["World", "Sports", "Business", "Sci/Tech"]
SECONDS = 1000


class Server(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may differ

    def log_message(self, *args) -> None:
        pass


class Queue(ThreadingHTTPServer):
    request_queue_size = 64  # the usual 5 is too short for a browser that asks for everything at once


@pytest.fixture(scope="module")
def address():
    assert (SITE / "model.onnx").exists(), "build the demo first: python scripts/build_web.py"
    server = Queue(("127.0.0.1", 0), functools.partial(Server, directory=str(SITE)))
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
    expect(page.locator("#verdict")).to_contain_text("sure", timeout=30 * SECONDS)
    yield page
    assert not errors


def write(page: Page, text: str) -> None:
    page.click("#write")
    page.fill("#text", text)
    expect(page.locator("#sort")).to_be_enabled(timeout=90 * SECONDS)
    page.click("#sort")
    expect(page.locator("#headline")).to_have_text(text.strip())
    expect(page.locator("#reading")).to_have_text(EXPLAINED, timeout=60 * SECONDS)


def fits(page: Page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def shares(page: Page) -> list[float]:
    return [{"<1%": 0.0, ">99%": 1.0}.get(s) if s[0] in "<>" else int(s.rstrip("%")) / 100 for s in page.locator("#sections b").all_inner_texts()]


def test_the_first_headline_is_answered_without_the_model(context, address):
    page = context.new_page()
    page.route("**/model.onnx", lambda route: None)  # never arrives
    page.goto(address)
    expect(page.locator("#headline")).to_have_text(FIRST)
    expect(page.locator("#verdict")).to_have_text(re.compile(r"^Sports, \d+% sure\. Wikinews’s editors put it there too\.$"))
    page.click("#try")
    expect(page.locator("#verdict")).to_have_text(re.compile("^Without “Marathon”, it’s World, "))
    page.locator("#headline button").nth(1).click()  # two words out: this needs the model
    expect(page.locator("#verdict")).to_contain_text("still loading")
    page.click("#write")
    expect(page.locator("#reading")).to_contain_text("still loading")
    expect(page.locator("#sort")).to_be_disabled()
    page.close()


def test_the_sections_open_as_wide_as_they_are_likely(demo):
    for title in (APPLE, "Chess: R"):
        demo.locator(".columns button", has_text=title).click()
        demo.wait_for_timeout(1200)  # the sections move for 0.7 s
        sizes = demo.eval_on_selector_all("#sections li", """all => { const boxes = all.map(b => b.getBoundingClientRect());
            const down = boxes[1].top > boxes[0].top, size = b => down ? b.height : b.width, sum = boxes.reduce((s, b) => s + size(b), 0);
            return boxes.map(b => size(b) / sum); }""")
        said = shares(demo)
        assert sum(said) == pytest.approx(1, abs=0.03)
        assert sizes.index(max(sizes)) == said.index(max(said))
        assert sizes == pytest.approx(said, abs=0.16 if demo.viewport_size["width"] <= 700 else 0.08)  # nothing closes completely
        names = demo.eval_on_selector_all("#sections li", """all => all.every(li => { const a = li.getBoundingClientRect(), b = li.querySelector("span").getBoundingClientRect();
            return b.left >= a.left - 1 && b.right <= a.right + 1 && b.top >= a.top - 1 && b.bottom <= a.bottom + 1; })""")
        assert names, "a name sticks out of its section"
        assert fits(demo)
    assert demo.evaluate("[...document.fonts].some(f => f.family.includes('Archivo') && f.status === 'loaded')")


def test_every_ready_headline_is_in_the_column_it_was_given(demo):
    counts = {topic: demo.locator(f".columns [data-topic='{topic}'] li").count() for topic in TOPICS}
    assert sum(counts.values()) == 24
    wrong = demo.locator(".columns mark").count()
    expect(demo.locator("#sorted-note")).to_contain_text(f"{24 - wrong} are where Wikinews’s editors put them")
    for topic in TOPICS:
        for button in demo.locator(f".columns [data-topic='{topic}'] button").all():
            title = button.get_attribute("data-text")
            button.click()
            expect(demo.locator("#headline")).to_have_text(title)
            expect(demo.locator("#verdict")).to_have_text(re.compile(f"^{topic}, "))
            expect(button).to_have_attribute("aria-current", "true")
            assert fits(demo)


def test_the_ready_answers_are_the_models_own(demo):
    """What was worked out when the page was built is what the model says in this browser."""
    for title in (APPLE, "Belgium stops telegram services", "Uber London to lose operator licence after September"):
        demo.locator(".columns button", has_text=title).click()
        ready = shares(demo)
        write(demo, title)
        assert shares(demo) == pytest.approx(ready, abs=0.1)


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


def test_words_can_be_taken_out_and_put_back(demo):
    write(demo, "Microsoft completes acquisition of GitHub")
    before = demo.inner_text("#verdict")
    word = demo.locator("#headline").get_by_role("button", name="acquisition")
    word.click()
    expect(demo.locator("#verdict")).to_have_text(re.compile("^Without “acquisition”, "), timeout=20 * SECONDS)
    expect(word).to_have_attribute("aria-pressed", "true")
    demo.locator("#headline").get_by_role("button", name="completes").click()
    expect(demo.locator("#verdict")).to_have_text(re.compile("^Without those 2 words, "), timeout=20 * SECONDS)
    demo.click("#restore")
    expect(demo.locator("#verdict")).to_have_text(before)
    expect(demo.locator("#restore")).to_be_hidden()
    for name in ("Microsoft", "completes", "acquisition", "of", "GitHub"):
        demo.locator("#headline").get_by_role("button", name=name, exact=True).click()
    assert demo.locator("#headline [aria-pressed=true]").count() == 4  # one word always stays


def test_the_page_follows_while_you_type(demo):
    demo.locator(".columns button", has_text=APPLE).click()
    demo.click("#write")
    expect(demo.locator("#text")).to_be_focused()
    expect(demo.locator("#text")).to_have_value("")
    expect(demo.locator("#sort")).to_be_enabled(timeout=90 * SECONDS)
    demo.keyboard.type("The striker scored twice as United beat City in the derby")
    expect(demo.locator("#verdict")).to_have_text(re.compile("^Sports, "), timeout=20 * SECONDS)
    demo.fill("#text", "The central bank raised interest rates again")
    expect(demo.locator("#verdict")).to_have_text(re.compile("^Business, "), timeout=20 * SECONDS)
    demo.fill("#text", "")
    expect(demo.locator("#verdict")).to_be_empty()
    assert set(demo.locator("#sections b").all_inner_texts()) == {""}
    demo.keyboard.press("Escape")
    expect(demo.locator("#headline")).to_have_text(APPLE)
    expect(demo.locator("#verdict")).to_contain_text("Sci/Tech")


def test_enter_sends_your_own_text_and_odd_text_fades_the_page(demo):
    demo.click("#write")
    demo.fill("#text", "")
    demo.keyboard.type("I love my cat, she sleeps all day.")
    expect(demo.locator("#sort")).to_be_enabled(timeout=90 * SECONDS)
    demo.keyboard.press("Enter")
    expect(demo.locator("#reading")).to_have_text(re.compile("^The model isn’t sure this is English news.*(Click|No single)"), timeout=60 * SECONDS)
    expect(demo.locator("#paper")).to_have_class(re.compile("doubted"))
    demo.locator(".columns button", has_text=APPLE).click()
    expect(demo.locator("#paper")).not_to_have_class(re.compile("doubted"))


def test_another_headline_visits_all_of_them(demo):
    demo.reload()
    expect(demo.locator("#headline")).to_have_text(FIRST)
    seen = set()
    for _ in range(24):
        demo.click("#another")
        seen.add(demo.inner_text("#headline"))
    assert len(seen) == 24


def test_only_words_that_are_out_are_crossed_out_in_high_contrast(context, address):
    page = context.new_page()
    page.emulate_media(forced_colors="active")
    page.goto(address)
    expect(page.locator("#headline")).to_have_text(FIRST)
    page.click("#try")
    lines = page.eval_on_selector_all("#headline button", "all => all.map(b => getComputedStyle(b).textDecorationLine)")
    if page.evaluate("matchMedia('(forced-colors: active)').matches"):  # not in every engine
        assert lines.count("line-through") == 1
    page.close()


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


def test_failed_downloads_are_explained(context, address):
    page = context.new_page()
    page.route("**/model.onnx", lambda route: route.abort())
    page.goto(address)
    expect(page.locator("#verdict")).to_contain_text("sure")  # the ready headlines don't need it
    page.wait_for_timeout(1 * SECONDS)
    page.click("#write")
    expect(page.locator("#reading")).to_have_text(re.compile("^The model could not be loaded: .*reload the page"))
    page.close()
    page = context.new_page()
    page.route("**/headlines.json", lambda route: route.abort())
    page.goto(address)
    expect(page.locator("#text")).to_be_focused()  # your own headlines still work
    expect(page.locator("#sort")).to_be_enabled(timeout=90 * SECONDS)
    page.fill("#text", "The striker scored twice as United beat City in the derby")
    expect(page.locator("#verdict")).to_have_text(re.compile("^Sports, "), timeout=20 * SECONDS)
    page.close()
