"""Collect recent news headlines with topics chosen by the outlet's own editors, not by us.

    python -m eval.collect_recent             # writes eval/recent_news.jsonl
    python -m eval.collect_recent --since 2010-01-01 --per-topic 100 --tuning 40 --exclude eval/recent_news.jsonl
                                  --out eval/headlines.jsonl      # a second set, with none of the first one's articles

Source: English Wikinews (CC BY 2.5, and CC BY 4.0 for text published after 16 December 2024), through its public API.
The newest --per-topic articles of each topic are kept, by publication date, if published since --since. An article filed under two of our four
topics is left out, because it has no single right answer. Nothing here looks at the model's predictions.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent / "recent_news.jsonl"
API = "https://en.wikinews.org/w/api.php?"
TOPICS = {"World": ("Politics and conflicts", "Disasters and accidents"), "Sports": ("Sports",),
          "Business": ("Economy and business",), "Sci/Tech": ("Science and technology",)}
CANDIDATES = 300  # newest pages looked at per topic
ABBREVIATIONS = ("a.m.", "p.m.", " Dr.", " Mr.", " Mrs.", " Ms.", " St.", " Prof.", " Gen.", " Lt.", " Sgt.", " Sen.",
                 " Rep.", " Gov.", " Jr.", " No.", " vs.")  # a full stop after these doesn't end the sentence


def api(**params: str) -> dict:
    query = urllib.parse.urlencode({"action": "query", "format": "json", "formatversion": "2", **params})
    request = urllib.request.Request(API + query, headers={"User-Agent": "news-topic-eval/1.0 (small research script)"})
    for wait in (10, 30, 60, None):
        time.sleep(1)  # one request at a time, about one a second
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            asked = e.headers.get("Retry-After", "")
            time.sleep(max(wait, int(asked) if asked.isdigit() else 0))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def members(category: str) -> dict[int, str]:
    pages, more = {}, {}
    while True:
        d = api(list="categorymembers", cmtitle=f"Category:{category}", cmnamespace="0", cmlimit="500", **more)
        pages.update({m["pageid"]: m["title"] for m in d["query"]["categorymembers"]})
        if "continue" not in d:
            return pages
        more = d["continue"]


def publication_date(categories: list[str]) -> date | None:
    """Wikinews files every article under its date, such as "Category:March 5, 2024"."""
    for name in categories:
        try:
            return datetime.strptime(name, "%B %d, %Y").date()
        except ValueError:
            pass
    return None


def page_categories(ids: list[int]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {i: [] for i in ids}
    for start in range(0, len(ids), 50):
        more: dict = {}
        while True:
            d = api(prop="categories", cllimit="500", pageids="|".join(map(str, ids[start:start + 50])), **more)
            for page in d["query"]["pages"]:
                out[page["pageid"]] += [c["title"].removeprefix("Category:") for c in page.get("categories", [])]
            if "continue" not in d:
                break
            more = d["continue"]
    return out


def first_sentence(extract: str) -> str:
    """The first real paragraph's first sentence; the line above it is only the date."""
    for line in extract.splitlines():
        line = " ".join(line.split())
        if len(line) > 60:
            for end in re.finditer(r"(?<=[a-z0-9)\"][.!?])\s+(?=[A-Z\"])", line):
                if not line[:end.start()].endswith(ABBREVIATIONS):
                    return line[:end.start()]
            return line
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-topic", type=int, default=75)
    parser.add_argument("--since", type=date.fromisoformat, default=date(2018, 1, 1), help="YYYY-MM-DD")
    parser.add_argument("--exclude", type=Path, help="a file written by this script, whose articles are left out")
    parser.add_argument("--tuning", type=int, default=0, help="mark this many articles per topic, drawn at random, as "
                                                             "tuning and the rest as test")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    lines = args.exclude.read_text(encoding="utf-8").splitlines() if args.exclude else []
    used = {int(json.loads(line)["url"].rpartition("=")[2]) for line in lines}

    found = {topic: {k: v for c in names for k, v in members(c).items()} for topic, names in TOPICS.items()}
    rows = []
    for topic, pages in found.items():
        single = [i for i in pages if i not in used and sum(i in other for other in found.values()) == 1]
        newest = sorted(single, reverse=True)[:CANDIDATES]  # page ids grow with time
        dated = []
        for i, names in page_categories(newest).items():
            day = publication_date(names)
            if day and day >= args.since and "Published" in names:
                dated.append((day, i))
        kept = sorted(dated, reverse=True)[:args.per_topic]
        print(f"{topic}: {len(pages):,} articles, {len(single):,} with one topic, kept {len(kept)} "
              f"from {kept[-1][0]} to {kept[0][0]}", flush=True)
        for day, i in kept:
            rows.append({"date": day.isoformat(), "label": topic, "title": pages[i], "pageid": i})

    for start in range(0, len(rows), 20):
        part = rows[start:start + 20]
        d = api(prop="extracts", exintro="1", explaintext="1", exlimit="20",
                pageids="|".join(str(r["pageid"]) for r in part))
        text = {p["pageid"]: p.get("extract", "") for p in d["query"]["pages"]}
        for r in part:
            r["lead"] = first_sentence(text[r["pageid"]])
            r["url"] = f"https://en.wikinews.org/?curid={r.pop('pageid')}"
    if args.tuning:
        rng = random.Random(0)
        for topic in TOPICS:
            group = [r for r in rows if r["label"] == topic]
            chosen = {id(r) for r in rng.sample(group, args.tuning)}
            for r in group:
                r["split"] = "tuning" if id(r) in chosen else "test"
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} articles, {sum(not r['lead'] for r in rows)} without a first sentence -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
