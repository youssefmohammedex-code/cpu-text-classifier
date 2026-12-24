"""The recent-news test set and the helpers that collected it. No network."""

import json
from datetime import date
from pathlib import Path

import pytest

from eval.collect_recent import first_sentence, publication_date
from eval.collect_training import close, title_words
from eval.run_headlines import DOUBTFUL_LABELS as NEW_DOUBTFUL
from eval.run_recent import DOUBTFUL_LABELS
from textclf.predictor import OnnxClassifier

ROOT = Path(__file__).resolve().parent.parent
ROWS = [json.loads(line) for line in (ROOT / "eval" / "recent_news.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("text, expected", [
    ("Friday, May 3, 2024\n\nA team in Leeds found a new species of beetle in a garden last week. It is small.",
     "A team in Leeds found a new species of beetle in a garden last week."),
    ("Shortly after 9:00 a.m. Friday, two trains collided outside the central station. Nobody died.",
     "Shortly after 9:00 a.m. Friday, two trains collided outside the central station."),
    ("Last month, a study by the archaeologist Dr. Naomi Example described stone tools. It was long.",
     "Last month, a study by the archaeologist Dr. Naomi Example described stone tools."),
    ("Too short.", ""),
])
def test_first_sentence(text, expected):
    assert first_sentence(text) == expected


def test_publication_date():
    assert publication_date(["Sports", "March 5, 2024"]) == date(2024, 3, 5)
    assert publication_date(["Sports", "Published"]) is None


def test_the_set_is_clean():
    assert len(ROWS) == 260
    assert len({r["title"] for r in ROWS}) == len({r["url"] for r in ROWS}) == 260
    assert all(r["date"] >= "2018-01-01" and r["lead"] and r["title"] for r in ROWS)
    assert {r["label"] for r in ROWS} == {"World", "Sports", "Business", "Sci/Tech"}
    assert set(DOUBTFUL_LABELS) <= {r["title"] for r in ROWS}


def test_saved_results_match_the_model():
    saved = json.loads((ROOT / "results" / "recent.json").read_text(encoding="utf-8"))
    assert [a["url"] for a in saved["articles"]] == [r["url"] for r in ROWS]
    clf = OnnxClassifier(ROOT / "models" / "minilm-onnx")
    same = [clf.predict([f"{r['title']} {r['lead']}"])[0].label == a["headline_and_lead"]["answer"]
            for r, a in zip(ROWS[::5], saved["articles"][::5], strict=True)]
    assert sum(same) >= len(same) - 1  # int8 kernels differ slightly between CPUs


def test_the_headline_set_is_clean_and_new():
    rows = [json.loads(line) for line in (ROOT / "eval" / "headlines.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({r["title"] for r in rows}) == len({r["url"] for r in rows}) == 400
    assert not {r["url"] for r in rows} & {r["url"] for r in ROWS}
    counts = {(t, s): sum(r["label"] == t and r["split"] == s for r in rows)
              for t in ("World", "Sports", "Business", "Sci/Tech") for s in ("tuning", "test")}
    assert counts == {(t, s): 40 if s == "tuning" else 60 for t, s in counts}
    assert set(NEW_DOUBTFUL) <= {r["title"] for r in rows if r["split"] == "test"}


def test_titles_about_the_same_event_are_close():
    a = title_words("Football: Arsenal signs Aubameyang from Dortmund")
    assert close(a, title_words("Arsenal signs Aubameyang from Borussia Dortmund"))
    assert not close(a, title_words("Football: Marcelo signs contract extension with Real Madrid"))
