"""Collect Wikinews articles to train on, with topics chosen by the editors. None of them is in a test set.

    python -m eval.collect_training           # writes data/wikinews.jsonl, about half an hour
    python -m textclf.data --wikinews         # then: data/train_wikinews.parquet, AG News plus these

Source and topics as in collect_recent.py. Articles in recent_news.jsonl and headlines.jsonl are left out, and so are
articles whose title is close to one of theirs, because Wikinews often covers the same event more than once.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

from eval.collect_recent import TOPICS, api, first_sentence, members, page_categories, publication_date

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "wikinews.jsonl"
HELD_OUT = ("recent_news.jsonl", "headlines.jsonl")
SAME_STORY = 0.5  # share of words two titles have in common
NOT_ARTICLES = ("wikinews shorts", "news briefs", "wikinews:", "print edition")


def title_words(title: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"\w+", title.lower()) if len(w) > 2)


def close(a: frozenset[str], b: frozenset[str]) -> bool:
    return len(a & b) >= SAME_STORY * max(1, len(a | b))


def held_out() -> tuple[set[int], list[frozenset[str]]]:
    rows = [json.loads(line) for name in HELD_OUT
            for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines()]
    return {int(r["url"].rpartition("=")[2]) for r in rows}, [title_words(r["title"]) for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-topic", type=int, default=1500, help="the newest this many articles of each topic")
    parser.add_argument("--since", type=date.fromisoformat, default=date(2006, 1, 1), help="YYYY-MM-DD")
    args = parser.parse_args(argv)

    used, titles = held_out()
    found = {topic: {k: v for c in names for k, v in members(c).items()} for topic, names in TOPICS.items()}
    rows = []
    for topic, pages in found.items():
        single = [i for i, title in pages.items()
                  if i not in used and sum(i in other for other in found.values()) == 1
                  and not title.lower().startswith(NOT_ARTICLES)
                  and not any(close(title_words(title), t) for t in titles)]
        newest = sorted(single, reverse=True)[:int(args.per_topic * 1.2)]  # some are unpublished or too old
        dated = []
        for i, names in page_categories(newest).items():
            day = publication_date(names)
            if day and day >= args.since and "Published" in names:
                dated.append((day, i))
        kept = sorted(dated, reverse=True)[:args.per_topic]
        print(f"{topic}: {len(single):,} usable, kept {len(kept):,} from {kept[-1][0]} to {kept[0][0]}", flush=True)
        rows += [{"date": day.isoformat(), "label": topic, "title": pages[i], "pageid": i} for day, i in kept]

    for start in range(0, len(rows), 20):
        part = rows[start:start + 20]
        d = api(prop="extracts", exintro="1", explaintext="1", exlimit="20",
                pageids="|".join(str(r["pageid"]) for r in part))
        text = {p["pageid"]: p.get("extract", "") for p in d["query"]["pages"]}
        for r in part:
            r["lead"] = first_sentence(text.get(r["pageid"], ""))
            r["url"] = f"https://en.wikinews.org/?curid={r.pop('pageid')}"
        if start % 1000 == 0:
            print(f"first sentences: {start + len(part):,} of {len(rows):,}", flush=True)
    rows = [r for r in rows if r["lead"]]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows):,} articles -> {OUT.name}: {dict(Counter(r['label'] for r in rows))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
