# CPU text classifier

[![ci](https://github.com/youssefmohammedex-code/cpu-text-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/youssefmohammedex-code/cpu-text-classifier/actions/workflows/ci.yml)

A news-topic classifier that is trained, optimized and served entirely on a laptop CPU (AMD Ryzen 7 4750U, 16 GB RAM, no GPU). It sorts English news text into **World, Sports, Business or Sci/Tech**.

**[Try it in your browser](https://youssefmohammedex-code.github.io/cpu-text-classifier/)** (downloads about 20 MB the first time; your text stays on your device).

**[Get the model on Hugging Face](https://huggingface.co/youssefmohammad/minilm-ag-news)** to use it in your own code, with `transformers` or ONNX Runtime.

<a href="https://youssefmohammedex-code.github.io/cpu-text-classifier/"><img src="docs/demo.png" alt="The demo page for the headline San Diego joins US-wide No Kings protests. A green band for Sports fills 88% of the page, and the words Kings, Diego and joins are the heaviest" width="760"></a>

The page is the chart: each topic's band is as wide as it is likely, and the words that pushed the answer are heavier. This one is a mistake, and "Kings" caused it. Strike that word out and the page turns to World.

- **Trained on the CPU in 55 minutes:** MiniLM-L6 (22.7M parameters) fine-tuned on 20,000 AG News articles.
- **92.2% accuracy on the 7,600-article held-out test set,** against 89.5% for a TF-IDF baseline.
- **Made 2.9× faster and 4× smaller for serving:** ONNX export plus int8 quantization take one text from 15.4 ms to 5.3 ms and the model from 91 MB to 23 MB, for −0.07 points of accuracy. Sorting texts by length before batching then doubles batch throughput.
- **Says when it shouldn't be trusted:** it warned about 42 of 48 held-out texts that aren't English news, and wrongly doubted 2% of 7,600 real articles ([details](#5-knowing-when-not-to-trust-it)).
- **Checked on recent news:** 84% on 260 articles from 2018 to 2026, against 92% on the 2004-era test set ([details](#6-does-it-still-work-on-recent-news)).
- **Tested against six times more training data:** 94.0% on the test set, but no better on recent news, so the smaller run is still the one served ([details](#would-more-training-data-help)).
- **Shows which words drove each answer,** in the API and on a small web page ([details](#7-which-words-drove-the-answer)).
- **Also runs entirely in the browser,** with no server: the same topic as the Python version on 895 of 896 texts ([details](#9-in-the-browser)).
- **Served by FastAPI without PyTorch:** the API runs on ONNX Runtime and the `tokenizers` library only. Docker image included; CI builds it and calls it.

![Accuracy against latency for each model variant](docs/tradeoff.png)

## Results at a glance

Held-out test set, 7,600 articles, scored once at the end. Latency is one text at a time (what one API request sees); throughput is batches of 32 in data order ([sorting by length](#sorting-texts-by-length-2-the-throughput) doubles it). 8 CPU threads.

| Model | Accuracy | Macro-F1 | Size | Latency p50 | p95 | Texts/s |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 89.50% | 0.895 | 5.7 MB | 0.6 ms | 0.7 ms | 12,762 |
| MiniLM, PyTorch fp32 | **92.25%** | 0.922 | 90.9 MB | 15.4 ms | 19.5 ms | 89 |
| MiniLM, PyTorch dynamic int8 | 92.17% | 0.922 | 58.6 MB | 22.1 ms | 28.6 ms | 91 |
| MiniLM, ONNX fp32 | **92.25%** | 0.922 | 91.0 MB | 9.8 ms | 14.3 ms | 106 |
| **MiniLM, ONNX int8 (served)** | 92.18% | 0.922 | **23.0 MB** | **5.3 ms** | **8.1 ms** | **130** |

Raw numbers, with every prediction: [results/](results/).

## How it was built

### 1. Data and a baseline

[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) has 120,000 training and 7,600 test articles (headline plus first sentence), 4 balanced topics. [textclf/data.py](textclf/data.py) fixes three splits:

- **train:** 20,000 training articles, 5,000 per topic. Small enough to fine-tune on a CPU in under an hour.
- **dev:** 2,000 other training articles. Every choice (epochs, which variant to serve) was made on dev.
- **test:** the official 7,600-article test set, scored once at the end, after the served model was chosen.

The text has broken HTML escapes from its source feeds (`world #39;s` for "world's"); `clean()` repairs them, with tests.

The baseline is TF-IDF on words and word pairs with logistic regression ([textclf/baseline.py](textclf/baseline.py)). It fits in 11–18 seconds and reaches **90.3% on dev**, whatever the regularization strength (90.15–90.30% for C from 1 to 30). That's a high bar: news topics are largely decided by keywords.

### 2. Fine-tuning on the CPU

[textclf/train.py](textclf/train.py) fine-tunes [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a 6-layer, 22.7M-parameter model, with a plain PyTorch loop: batches of 32 padded only to their longest text, AdamW at 1e-4, linear warm-up and decay, 2 epochs.

| Epoch | Dev accuracy | Time |
|---|---|---|
| 1 | 90.85% | 34 min |
| 2 | **92.40%** | 55 min |

A training step takes about 2 seconds on 8 cores (timed before choosing the training size), so 20,000 articles × 2 epochs fit in under an hour. The second epoch added 1.5 points; a third would have cost about 20 more minutes, and wasn't tried.

### 3. Making it fast and small

[textclf/export.py](textclf/export.py) exports the model to ONNX, then applies dynamic int8 quantization (weights stored as 8-bit integers, activations quantized on the fly). [textclf/benchmark.py](textclf/benchmark.py) scores each variant on the same texts. On dev:

| Dev, 2,000 texts | Accuracy | Size | 1 text, 8 threads | 1 text, 1 thread |
|---|---|---|---|---|
| TF-IDF | 90.30% | 5.7 MB | 0.6 ms | 0.6 ms |
| PyTorch fp32 | 92.40% | 90.9 MB | 14.9 ms | 25.8 ms |
| PyTorch int8 | 92.50% | 58.6 MB | 17.5 ms | 21.5 ms |
| ONNX fp32 | 92.40% | 91.0 MB | 7.0 ms | 14.6 ms |
| **ONNX int8** | 92.10% | **23.0 MB** | **6.2 ms** | **11.9 ms** |

**Decision (on dev, before the test run): serve ONNX int8.** It's 2.4× faster than PyTorch for one text, 4× smaller, and costs 0.3 points on dev (6 of 2,000 texts). On the test set the cost turned out to be 0.07 points.

What the measurements show:

- **Most of the speed-up comes from ONNX Runtime, not from int8.** ONNX fp32 is already 1.6–2.1× faster than PyTorch for one text (fused operations, less overhead per call). int8 adds a further 1.1–1.8×, and cuts the size by 4×.
- **PyTorch's own int8 is a poor deal here:** slower than fp32 with 8 threads, and still 58.6 MB, because it only quantizes the linear layers and leaves the word-embedding table (30,522 words × 384 numbers, 47 MB) in fp32; ONNX quantizes it too.
- **The gain shrinks for big batches:** 89 → 130 texts/s (1.5×), in data order (sorting by length doubles both, below). This CPU (Zen 2) has no VNNI instructions for fast int8 arithmetic, so int8's main win here is memory traffic, which matters most for single texts.
- **Fewer threads hurt PyTorch more:** with one thread, ONNX int8 needs 11.9 ms per text against PyTorch's 25.8 ms, so the model would still answer quickly on a one-core cloud instance.
- **Quantization makes results depend slightly on the batch.** In fp32, padding changes nothing (a test checks it). In dynamic int8, one activation scale is picked per batch, so a text's scores move by up to 0.05 depending on what it's batched with. The predicted topic didn't change for any test sentence; a test keeps it that way.

### Sorting texts by length: 2× the throughput

A batch is padded to its longest text, so a batch that mixes 20-token and 120-token texts spends most of its work on padding. Sorting the texts by token count before cutting them into batches of 32 fixes that. Dev, 8 threads (`python -m textclf.benchmark --sorted`):

| Texts/s, batches of 32 | In data order | Sorted by characters | **Sorted by tokens** | Gain |
|---|---|---|---|---|
| PyTorch fp32 | 88 | 126 | **157** | 1.8× |
| PyTorch int8 | 106 | 157 | **211** | 2.0× |
| ONNX fp32 | 104 | 163 | **226** | 2.2× |
| ONNX int8 | 128 | 200 | **251** | 2.0× |

- **Sort by tokens, not characters:** numbers, names and rare words split into many tokens, so character length is a rough guide and gains a third less.
- **Combined with ONNX int8, batch scoring is 2.9× faster than plain PyTorch** (88 → 251 texts/s).
- [textclf/predictor.py](textclf/predictor.py) now sorts inside every call, so `/predict/batch` gets it too, and answers still come back in the order sent (a test checks it).
- **One side effect, the same as above:** ONNX int8's dev accuracy moved from 92.10% to 92.40%, only because its texts were batched differently. That's dynamic quantization's batch dependence again; the 0.3 points are noise, not an improvement.

A bug worth noting: the first sorted run showed no gain at all. The saved `tokenizer.json` keeps a "pad to the same length" setting, so every text seemed to have the same length and the sort did nothing. The benchmark now turns that off before measuring.

### 4. Where it's wrong

On the test set, ONNX int8 gets 594 of 7,600 articles wrong:

| True topic → predicted | Errors |
|---|---|
| Business → Sci/Tech | 143 |
| Sci/Tech → Business | 134 |
| World → Business | 79 |
| Sci/Tech → World | 54 |
| Business → World | 51 |
| Other pairs | 133 |

- **Almost half the errors (277 of 594) are Business and Sci/Tech confused with each other:** tech-company news ("Microsoft finalises three-year government deal", labeled Sci/Tech) is often both.
- **Sports is nearly solved** (F1 0.975); Business is the hardest topic (0.888).
- **Some errors are debatable labels:** "Brazil football great Socrates is set to make his debut for non-league Garforth Town" is labeled World; the model says Sports.
- **Against TF-IDF:** MiniLM fixes 358 of TF-IDF's mistakes and adds 154 of its own; 440 articles fool both.
- **fp32 against int8:** they disagree on 76 articles; int8 is right on 33 of them and fp32 on 38.

### 5. Knowing when not to trust it

A classifier with four topics answers with one of them whatever it reads. Before this step, `asdf qwer zxcv` was Sci/Tech with 98% confidence, and an Arabic football headline was World with 98%. Two fixes, both built by [textclf/calibrate.py](textclf/calibrate.py) into one 198 KB file, without retraining. The predicted topics stay the same.

**A warning when the text isn't English news.** The model's average hidden state for a text is compared with 256 typical ones (k-means centers of 10,000 training articles). A text that isn't close to any of them gets a warning, and so does one written mostly in another alphabet. The threshold is set so that 2% of dev articles are doubted.

I wrote the test texts and committed them before building the check: 56 for tuning and 80 held out, run once at the end ([eval/unusual_texts.jsonl](eval/unusual_texts.jsonl)).

| | Tuning | **Held out** |
|---|---|---|
| Not English news: warned | 27 of 32 | **42 of 48** |
| of these, kinds not in the tuning texts (reviews, stories, encyclopedia) | – | **13 of 15** |
| Short news headlines: wrongly doubted | 0 of 24 | **3 of 32** |
| AG News articles: wrongly doubted | 2.0% of 2,000 | **2.0% of 7,600** |

- **The model's own confidence is a much weaker signal.** At the same 2% of doubted dev articles, a confidence threshold caught 14 of the 32 tuning texts and this check 25. The alphabet rule caught 2 more.
- **The articles it doubts are hard ones:** the model gets 55% of them right, against 92% overall.
- **What it misses:** other languages in the Latin alphabet (German, Turkish), some commands (`docker run ...`) and science facts ("Photosynthesis turns light, water and carbon dioxide into sugar"). `asdf qwer zxcv` still gets through too, though all 6 held-out gibberish texts were caught.
- **It warns instead of refusing,** because it is sometimes wrong: "Alcaraz beats Sinner in five sets" was doubted.

**Confidence that means what it says.** The model was too sure of itself. Dividing its raw scores by 1.22 before the softmax (temperature scaling, fitted on dev) brings confidence closer to accuracy. On the 7,600 test articles:

| Confidence | Accuracy before | Accuracy now |
|---|---|---|
| 0.95–1.00 | 97.1% | 98.0% |
| 0.90–0.95 | 80.8% | 91.2% |
| 0.80–0.90 | 74.3% | 78.0% |
| 0.70–0.80 | 68.7% | 70.7% |
| 0.50–0.70 | 50.2% | 55.1% |

The average gap between confidence and accuracy (expected calibration error) fell from 3.3 to 1.9 points. Below 0.9 the model is still somewhat too sure.

**Cost:** about 0.3 ms per text in the quietest of four rounds; the other rounds were too noisy to tell. The timings elsewhere in this README were measured before the check was added.

### 6. Does it still work on recent news?

AG News is about 20 years old, so its test set says little about today's news. I collected 260 [Wikinews](https://en.wikinews.org) articles published from March 2018 to May 2026, with the topics its editors gave them, and committed them before running the model on them once ([eval/collect_recent.py](eval/collect_recent.py), [eval/run_recent.py](eval/run_recent.py)).

| | World | Sports | Business | Sci/Tech | **Average of the topics** |
|---|---|---|---|---|---|
| Headline + first sentence (as in training) | 66 of 75 | 68 of 75 | 26 of 35 | 63 of 75 | **84.2%** (95% interval 79–89%) |
| Headline only | 66 of 75 | 66 of 75 | 24 of 35 | 62 of 75 | **81.8%** (77–87%) |
| AG News test, for comparison | | | | | **92.2%** |

- **About 8 points lower.** Part of that is the labels: before the run I listed 7 articles whose topic looked wrong for these four, such as a shooting at an amusement park filed under Business. Without them the score is 86.7% (82–91%).
- **Most mistakes are on the border between two topics:** "Microsoft completes acquisition of GitHub" (Business) was called Sci/Tech, and "Australian cricketer Shane Warne dies aged 52" (Sports) was called World.
- **Confidence is too high here:** 91% on average, for 86% of all 260 articles right. The correction in section 5 was fitted on old news and only partly carries over.
- **The warning is useful, but fires more often:** on 17 of the 260 articles (6.5%, against 2% on AG News). The model got only 6 of those 17 right.

**What this can't show:** Wikinews differs from AG News in its writers and its topic rules as well as its age, so the drop isn't all due to time. Business has only 35 articles, because articles filed under two of the topics were left out. The World articles are all from 2025 and 2026, and the other topics go back to 2018.

The headlines and first sentences in `eval/recent_news.jsonl` and `eval/headlines.jsonl` are from Wikinews and its contributors, under [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) (published before 16 December 2024) or [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (after). Each entry links to its article. Only the first sentence of each article is kept.

### Would more training data help?

I trained the same model on every AG News article left after removing dev, test and duplicates: 117,835 instead of 20,000, in 2 hours 47 minutes. Its int8 setting and calibration were chosen on dev. Before the held-out runs I committed a rule: it replaces the served model only if it scores higher on the test set **and** no lower on recent news.

| | Served (20,000 articles) | Trained on 117,835 |
|---|---|---|
| AG News test accuracy | 92.2% | **94.0%** |
| TF-IDF baseline, same training data | 89.5% | 92.2% |
| Calibration error on the test set | 1.9 points | **1.1 points** |
| Recent news, headline + first sentence | **84.2%** | 83.5% |
| Recent news, headline only | **81.8%** | 77.8% |
| Not English news: warned | **42 of 48** | 40 of 48 |
| Short news headlines: wrongly doubted | **3 of 32** | 5 of 32 |

**It isn't served.** It is clearly better on news like its training data, and no better on today's.

- **The recent-news gaps are within chance** (95% interval of the difference: −4.1 to +2.6 points with the first sentence, −8.3 to +0.1 for headlines alone), but there is no sign of a gain.
- **One cause is visible.** 15 Sports headlines were lost (and 2 gained), and 9 of the 15 start with "Football:" or the like ("English football:"). "Football: Cristiano Ronaldo leaves Real Madrid for Juventus" is World with 98% confidence; without the first word it is Sports with 98%. In the training data, 33 of the 88 articles that start that way are labeled World, which probably taught it this.
- **For TF-IDF, six times the data is worth as much as switching to MiniLM:** both reach 92.2%.

Results: [results/full-training/](results/full-training/). To repeat it, run `python -m textclf.train --data train_full --name minilm-full` (it continues where it stopped if interrupted), then `python -m textclf.export --src models/minilm-full --dst models/minilm-full-onnx --per-channel`, and pass `--model minilm-full-onnx` to the calibration and evaluation scripts.

### Would training on headlines help?

Nearly every training text is a headline plus a description, and the model is weaker on headlines alone. So I trained it again on the same 20,000 articles plus a copy of each one cut to its first 4 to 12 words (AG News doesn't mark where the headline ends), in 51 minutes. To judge it I collected 400 more Wikinews headlines from 2011 to 2025, none of them in the first set: 160 for tuning and 240 held out ([eval/headlines.jsonl](eval/headlines.jsonl), [eval/run_headlines.py](eval/run_headlines.py)). On tuning data:

| | Served | With short copies | Trained on 117,835 |
|---|---|---|---|
| Wikinews headlines (160) | **81.3%** | 80.0% | 75.0% |
| Wikinews headline + first sentence (160) | **86.3%** | 84.4% | 84.4% |
| AG News dev articles cut to 4 to 12 words (2,000) | 84.2% | **86.0%** | 85.3% |

**It didn't help, so it isn't served.** The model did get better at short texts, but only at AG News ones: it fixed 4 of the 160 headlines and broke 6, which is within chance. That suggests the problem is less the length of today's headlines than how they differ from 2004's, and more old news can't teach that. The model trained on all the articles is behind on this second set too. Since the new model was no better on tuning data, the 240 held-out headlines were not used for it.

### Would newer news help?

Yes, on news like today's. I added 4,865 Wikinews articles from 2006 to 2023 to the 20,000, each with and without its first sentence ([eval/collect_training.py](eval/collect_training.py)). None of them is in a test set, and articles with a title close to a test headline were left out too. Before training I committed the rule for replacing the served model: ahead on the 160 tuning headlines, then a gain on the 240 held-out ones that isn't chance, and at most 0.5 points lost on the AG News test.

| | Served | With Wikinews articles |
|---|---|---|
| Tuning headlines (160) | 81.3% | **87.5%** |
| **Held-out headlines (240)** | 89.2% | **93.8%** (gain +4.6 points, 95% interval 2.1 to 7.5) |
| Held-out headline + first sentence | 89.2% | **91.7%** |
| The first 260 recent articles, headline + first sentence | 84.2% | **88.9%** |
| AG News test accuracy | **92.20%** | 91.67% |
| Not English news: warned | **42 of 48** | 36 of 48 |

**It isn't served: it lost 0.53 points on AG News, 40 of 7,600 articles, and the rule allowed 38.** A near miss is still a miss, and the rule was set to stop me from arguing with a result afterwards.

- **Part of the gain may be Wikinews itself:** the test headlines come from the same site, so the model may have learned its style and its editors' topic rules as well as newer news.
- **Business gains least** (44 to 47 of 60), and its extra articles all date from 2006 to 2011: the newer ones are in the test sets.

### Would both together help?

On AG News, yes; on held-out headlines, not measurably. I trained on all 117,835 AG News articles plus the same Wikinews articles (3 h 9 min), under the same rule, committed beforehand:

| | Served | 20,000 + Wikinews | All of AG News + Wikinews |
|---|---|---|---|
| Tuning headlines (160) | 81.3% | 87.5% | **88.1%** |
| **Held-out headlines (240)** | 89.2% | **93.8%** | 89.6% (gain +0.4 points, 95% interval -2.9 to 3.8) |
| Held-out headline + first sentence | 89.2% | **91.7%** | 90.0% |
| The first 260 recent articles, headline + first sentence | 84.2% | **88.9%** | 86.9% |
| AG News test accuracy | 92.20% | 91.67% | **94.11%** |
| Not English news: warned | **42 of 48** | 36 of 48 | 39 of 48 |

**It isn't served either:** the rule asked for a gain on the held-out headlines that isn't chance. The likely reason is dilution: the Wikinews texts are about a third of the training set with 20,000 AG News articles, but only 8% with all of them.

The tuning headlines alone would have picked this model, which is why the held-out ones are kept apart. They have now scored two new models, so a further attempt needs new headlines.

### 7. Which words drove the answer

<img src="docs/words.png" alt="The web page answering Sci/Tech for the headline Technology giant Microsoft completes acquisition of GitHub, with GitHub highlighted as the main reason" width="640">

Each word is left out in turn and the text is scored again. A word's weight is how far the answer's log-odds fall without it; below zero, the word was pushing towards another topic. This explains two of the mistakes in section 6 (weights for the headline alone):

- "Technology giant Microsoft completes acquisition of GitHub" (Business, called Sci/Tech): "GitHub" alone (+2.2) outweighs "giant" (−0.6) and "acquisition" (−0.4).
- "Australian cricketer Shane Warne dies aged 52" (Sports, called World): "cricketer" does push away from World (−2.3), but "Australian" (+1.9) and "dies" (+1.4) win.

**Are these really the words the model uses?** [eval/run_words.py](eval/run_words.py) checks on 400 test articles of about 38 words, against words of 4 letters or more picked at random:

| | Heaviest words | Random words |
|---|---|---|
| Answer changes without the top 3 words | **18.0%** | 2.8% |
| Answer stays the same with only the top 5 words | **92.3%** | 82.8% |

- **Most answers don't hang on a few words:** in 82% of articles the answer survives losing its three heaviest words, because the rest of the text points the same way.
- **Two other methods did no better** on 100 dev articles: replacing words with `[MASK]`, and scoring random halves of the text. All three changed 13–15% of answers and kept 97–98%, so the simplest is served.
- **Limits:** words are left out one at a time, so when two words say the same thing, each looks less important than it is. The weights explain the model, not the news.
- **The pages only mark weights of 0.5 or more.** When the model is very sure, as with "The striker scored twice as United beat City 3-1 in the derby.", no single word changes much, and the small weights that remain can even point away from the answer. The pages then say that the answer comes from the text as a whole.
- **Cost:** one inference per word, about 160 ms for an average article and 1.7 s for the longest text the model reads. That's why it has its own endpoint and `/predict` is unchanged.

### 8. Serving

[api/main.py](api/main.py) is a FastAPI app with four endpoints, and the page above at `/`:

```http
GET  /health          -> {"status": "ok", "labels": [...]}
POST /predict         {"text": "..."}             -> {"label", "confidence", "scores", "warning"}
POST /explain         {"text": "..."}             -> the same, plus "words": [{"word", "start", "end", "weight"}, ...]
POST /predict/batch   {"texts": ["...", ...]}     -> {"predictions": [...], "model", "latency_ms"}
```

```powershell
uvicorn api.main:app --port 8000
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body '{"text": "Nvidia unveiled a new AI chip that it says is twice as fast as its predecessor."}'
```

```json
{"label": "Sci/Tech", "confidence": 0.9414, "scores": {"World": 0.0097, "Sports": 0.0029, "Business": 0.046, "Sci/Tech": 0.9414}, "warning": null}
```

For a text that isn't news, such as "I love my cat, she sleeps all day.":

```json
{"label": "World", "confidence": 0.4994, "scores": {"World": 0.4994, "Sports": 0.0205, "Business": 0.0486, "Sci/Tech": 0.4315}, "warning": "This does not look like English news, so the topic may be meaningless."}
```

The same request in the interactive docs at `/docs` (screenshot taken by [docs/screenshot_api.py](docs/screenshot_api.py)):

<img src="docs/api.png" alt="The /predict endpoint in the interactive API docs, answering Sci/Tech with 0.94 confidence" width="640">

Input is validated (empty, whitespace-only and over-5,000-character texts, and batches over 64, are rejected with 422). Texts longer than 128 tokens are truncated, as in training. 

The serving code ([textclf/predictor.py](textclf/predictor.py)) needs only ONNX Runtime, `tokenizers` and NumPy, so the [Dockerfile](Dockerfile) installs no PyTorch:

```powershell
docker build -t news-topic-api .
```

```powershell
docker run -p 8000:8000 news-topic-api
```

**Load test** ([scripts/load_test.py](scripts/load_test.py), one uvicorn worker, client on the same laptop; [results/load-test.json](results/load-test.json)):

| Concurrent requests | Requests/s | p50 | p95 |
|---|---|---|---|
| 1 | 76 | 12.9 ms | 15.9 ms |
| 4 | **141** | 27.1 ms | 37.6 ms |
| 8 | 107 | 55.9 ms | 182 ms |
| 16 | 77 | 86.2 ms | **667 ms** |

Throughput peaks at about 4 concurrent requests, and past 8 the slowest requests wait much longer. **The model isn't the bottleneck; the HTTP layer is.** Five experiments narrowed it down:

| Tried | Requests/s at 16 concurrent | p95 at 16 |
|---|---|---|
| As served | 77 | 667 ms |
| Fewer ONNX Runtime threads per request (1, 2, 4) | 80–91 | 616–775 ms |
| Only 1, 2 or 4 inferences at once (a semaphore) | 87–92 | 643–671 ms |
| Server and load generator pinned to separate cores | 100 | 625 ms |
| `async` endpoint (inference strictly in arrival order) | 69 | 1,036 ms |
| **`/health`, which runs no model at all** | 127 | **403 ms** |

An endpoint that does nothing manages only about 190 requests/s here even one at a time, and shows the same tail. So the limit is one uvicorn worker on Windows with a Python load generator, not inference (about 6 ms a text). The semaphore didn't help and was removed. The next step would be several uvicorn workers on Linux, measured with a compiled load generator such as `wrk`.

### 9. In the browser

[web/](web/) runs the same int8 model on the visitor's own device with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly), so a static host is enough and the text never leaves the browser. [web/classifier.js](web/classifier.js) is a rewrite of the Python inference code, including the WordPiece tokenizer, the confidence correction, the news check and the word weights.

[eval/compare_web.py](eval/compare_web.py) compares the two versions in Microsoft Edge ([results/web.json](results/web.json)):

| | Browser against Python |
|---|---|
| Same tokens | 7,996 of 7,996 texts |
| Same topic | 499 of 500 AG News test articles, 260 of 260 recent ones, 136 of 136 unusual texts |
| Same "not news" warning | 896 of 896 |
| Largest difference in confidence | 0.046 (0.001–0.003 on average) |
| Time for one prediction | 55 ms (median, one thread) |
| Time to weigh the words of an article | 1.5 s (median) |

- **Word weights are less stable than topics.** The heaviest word was the same in 30 of 40 articles. Most of that is int8's dependence on the batch, not the browser: Python agrees with itself in only 32 of 40 when it uses batches of 8 instead of 32.
- **It is online at [youssefmohammedex-code.github.io/cpu-text-classifier](https://youssefmohammedex-code.github.io/cpu-text-classifier/).** GitHub Actions puts it there after every push to main that passes all the checks. The first visit downloads about 20 MB (39 MB uncompressed): the model, and the runtime.
- **Timings vary with load:** an earlier run on a busier laptop took 94 ms per prediction and 5 s for the words. The page shows the topic first and the progress of the rest.

The headlines on the page are from Wikinews, with links to the articles. Its typeface is [Archivo](https://fontsource.org/fonts/archivo) (SIL Open Font License), served with the page.

To build it (needs [Node.js](https://nodejs.org)) and open it at http://127.0.0.1:8080:

```powershell
npm --prefix web ci --ignore-scripts
```

```powershell
python scripts/build_web.py
```

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

## Run it

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

Then, in order:

```text
python -m textclf.data                        # download AG News, save the three splits (data/)
python -m textclf.baseline                    # TF-IDF baseline, scored on dev
python -m textclf.train                       # fine-tune MiniLM, about an hour on 8 cores
python -m textclf.export                      # ONNX fp32 + int8 in models/minilm-onnx/
python -m textclf.calibrate                   # confidence correction and the news check, about 2 minutes
python -m eval.run_unusual                    # does it warn about the right texts? (--split test: held out, already used)
python -m eval.run_recent                     # accuracy on 260 recent articles
python -m eval.run_words                      # are the highlighted words the ones that matter? (--split test: held out)
python -m textclf.benchmark                   # every variant on dev (--threads 1, --split test)
python -m textclf.plot results/benchmark-test-8t.json
uvicorn api.main:app --port 8000
```

The int8 model and its tokenizer are committed (23 MB), so the API, its tests and the Docker image work without training.

## Tests

```powershell
python -m pytest -q
```

75 tests, run on GitHub Actions on Linux and Windows without PyTorch. They cover the text cleaning, the split sampling (balanced, disjoint, repeatable), the scoring code, the API (validation, batching order, OpenAPI) with a fake model, and the real int8 model: obvious headlines for each topic, at least 88% on a 200-article dev sample, batch and single answers agreeing, sorted batches returning answers in the order sent, long texts truncated rather than rejected. They also check that the news check warns about odd text and never changes a topic, and that word weights point at the right place in the text. Four more tests in Node hold the browser version to the Python version's answers, in their own CI job. The same job then uses the finished demo like a visitor in the engines of Chrome, Firefox and Safari, at computer and phone sizes ([web/test_demo.py](web/test_demo.py)); that is Safari's engine, not a real iPhone. Another job builds the Docker image, starts it and checks that a football headline comes back as Sports.

## Project layout

```text
textclf/
  data.py        AG News download, cleaning, fixed train/dev/test splits
  baseline.py    TF-IDF + logistic regression
  train.py       fine-tuning loop (PyTorch, CPU)
  export.py      ONNX export and int8 quantization
  calibrate.py   confidence correction and the "is this English news?" check
  predictor.py   inference with ONNX Runtime + tokenizers (what the API uses)
  benchmark.py   accuracy, size, latency and throughput of every variant
  metrics.py     accuracy, macro-F1, confusion matrix
  plot.py        the accuracy-against-latency chart
api/             FastAPI app (main.py) and its web page (index.html)
eval/            texts that aren't news, recent news articles, and the scripts that score them
scripts/         load test, and the script that builds the browser demo
web/             the browser demo and its tests
docs/            chart, screenshots and the script that takes them
models/minilm-onnx/   the served int8 model and tokenizer
results/         benchmark, training and load-test results
tests/           pytest suite
```

## Roadmap

- [x] TF-IDF baseline, scored on dev.
- [x] Fine-tune MiniLM on the CPU, choosing epochs on dev.
- [x] ONNX export and int8 quantization, benchmarked against PyTorch on accuracy, size, latency and throughput.
- [x] Held-out test set, scored once.
- [x] FastAPI service without PyTorch, with tests, a Dockerfile and a load test.
- [x] Find the cause of the latency tail past 8 concurrent requests: the HTTP layer (one uvicorn worker on Windows), not the model.
- [x] Warn about texts that aren't English news (42 of 48 held out) and correct the confidence.
- [x] Test on recent news (84% on 260 articles, 2018 to 2026).
- [x] Show which words drove each answer.
- [x] Run the model in the browser, checked against the Python version, and put it online.
- [ ] Several uvicorn workers on Linux, load-tested with `wrk`.
- [x] Sort texts by length before batching (less padding): 2× the batch throughput.
- [ ] Static int8 quantization with a calibration set, on a CPU with VNNI, to see whether int8 then speeds up batches too.
- [x] Train on all the articles: 94.0% on the test set, close to published results (about 94–95%), but no gain on recent news.
- [x] Train on short copies of the articles too, for bare headlines: no gain on Wikinews headlines, so not served.
- [x] Train on newer news from Wikinews: +4.6 points on held-out headlines, but 0.53 points lost on AG News, just over the limit set beforehand, so not served.
- [x] Combine the newer articles with all of AG News: 94.1% on AG News, but no measurable gain on held-out headlines, so not served.
- [ ] Give the newer articles more weight in the combined training, and score it on newly collected headlines.

## License

MIT. AG News comes from the [AG corpus of news articles](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html); see its page for terms of use.
