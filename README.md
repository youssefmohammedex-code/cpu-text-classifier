# CPU text classifier

[![ci](https://github.com/youssefmohammedex-code/cpu-text-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/youssefmohammedex-code/cpu-text-classifier/actions/workflows/ci.yml)

A news-topic classifier that is trained, optimized and served entirely on a laptop CPU (AMD Ryzen 7 4750U, 16 GB RAM, no GPU). It sorts English news text into **World, Sports, Business or Sci/Tech**.

**[Try it in your browser](https://youssefmohammedex-code.github.io/cpu-text-classifier/)** (your own headlines need a 19 MB download the first time; what you type stays on your device).

**[Get the model on Hugging Face](https://huggingface.co/youssefmohammad/minilm-ag-news)** to use it in your own code, with `transformers` or ONNX Runtime.

<a href="https://youssefmohammedex-code.github.io/cpu-text-classifier/"><img src="docs/demo.png" alt="The demo page for the headline Kenya's Brigid Kosgei sets new world record at Chicago Marathon. The green of Sports fills most of the page, and Marathon is the heaviest word" width="760"></a>

The page is the chart: each section is as wide as it is likely, and the words that pushed the answer are heavier. Here "Marathon" decides: take that word out and the page turns to World. Below it are 24 headlines the model had never seen, in the columns it put them in, mistakes included.

- **Trained without a GPU:** MiniLM-L6 (22.7M parameters), fine-tuned on 20,000 AG News articles in 55 minutes.
- **2.9× faster and 4× smaller:** one text went from 15.4 ms to 5.3 ms and the model from 91 MB to 23 MB, for 0.07 points of accuracy.
- **Says when it shouldn't be trusted:** it warned about 42 of 48 held-out texts that aren't English news, and wrongly doubted 2% of real articles.
- **Shows its reasons:** which words pushed the answer, and how hard.
- **Runs in two places:** as an API without PyTorch (FastAPI and Docker), and entirely in the browser with no server.

## Results

The 7,600 articles of the AG News test set, scored once at the end. Latency is for one text at a time and throughput for batches of 32, on 8 CPU threads.

| Model | Accuracy | Macro-F1 | Size | Latency p50 | p95 | Texts/s |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 89.50% | 0.895 | 5.7 MB | 0.6 ms | 0.7 ms | 12,762 |
| MiniLM, PyTorch fp32 | **92.25%** | 0.922 | 90.9 MB | 15.4 ms | 19.5 ms | 89 |
| MiniLM, PyTorch dynamic int8 | 92.17% | 0.922 | 58.6 MB | 22.1 ms | 28.6 ms | 91 |
| MiniLM, ONNX fp32 | **92.25%** | 0.922 | 91.0 MB | 9.8 ms | 14.3 ms | 106 |
| **MiniLM, ONNX int8 (served)** | 92.18% | 0.922 | **23.0 MB** | **5.3 ms** | **8.1 ms** | **130** |

![Accuracy against latency for each model variant](docs/tradeoff.png)

Most of the speed-up comes from ONNX Runtime, the rest from int8 weights. [Sorting texts by length](docs/experiments.md#sorting-texts-by-length-2-the-throughput) before batching then doubles the throughput. [Raw results, with every prediction](results/)

### Does it still work on today's news?

Less well. AG News is from around 2004, so I collected 260 Wikinews articles from 2018 to 2026: the average over the four topics is **84%**, against 92% on the old test set. [How it was measured, and what it can't show](docs/experiments.md#6-does-it-still-work-on-recent-news)

### Would more training data help?

I trained four other models. The rule for replacing the one in use was committed before the held-out runs, and none of them met it.

| Trained on | AG News test | 240 held-out recent headlines | Served? |
|---|---|---|---|
| **20,000 AG News articles** | 92.2% | 89.2% | **yes** |
| [117,835 AG News articles](docs/experiments.md#would-more-training-data-help) | 94.0% | not run | no: no better on the 260 recent articles |
| [20,000, plus a short copy of each](docs/experiments.md#would-training-on-headlines-help) | not run | not run | no: no better on the tuning headlines |
| [20,000 + 4,865 newer Wikinews articles](docs/experiments.md#would-newer-news-help) | 91.7% | **93.8%** | no: lost 40 AG News articles, and the limit was 38 |
| [117,835 + 4,865 newer Wikinews articles](docs/experiments.md#would-both-together-help) | **94.1%** | 89.6% | no: the gain on headlines is within chance |

### What I learned

- **More old data doesn't fix old data.** Six times more 2004-era news raised the test score, with no measurable gain on recent news. A few thousand newer articles did help there.
- **Set the rule before seeing the result.** One model gained 4.6 points on recent headlines and missed its other limit by 2 articles of 7,600. Without a rule fixed beforehand, I could have argued it either way.
- **Almost half the mistakes are between Business and Sci/Tech.** News about tech companies is often both. [Where it's wrong](docs/experiments.md#4-where-its-wrong)
- **High confidence isn't proof.** An Arabic football headline was World with 98% confidence before the news check was added. [How the check works, and what it misses](docs/experiments.md#5-knowing-when-not-to-trust-it)
- **Find the cause before fixing it.** With 16 requests at once, the slowest took 667 ms. An endpoint that runs no model has the same kind of delay, so the web server was the limit, not the model. [Load test](docs/experiments.md#8-serving)

**[The full write-up, with every experiment](docs/experiments.md)**

## Use it

The int8 model is in the repository (23 MB), so the API runs without training anything:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-serve.txt
.venv\Scripts\python -m uvicorn api.main:app --port 8000
```

Then open http://127.0.0.1:8000 for the page, http://127.0.0.1:8000/docs for the interactive API docs, or send a request:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body '{"text": "Nvidia unveiled a new AI chip that it says is twice as fast as its predecessor."}'
```

```json
{"label": "Sci/Tech", "confidence": 0.9414, "scores": {"World": 0.0097, "Sports": 0.0029, "Business": 0.046, "Sci/Tech": 0.9414}, "warning": null}
```

`/explain` adds the weight of each word, and `/predict/batch` takes up to 64 texts. Empty texts and texts over 5,000 characters are rejected.

With Docker:

```powershell
docker build -t news-topic-api .
docker run -p 8000:8000 news-topic-api
```

<details>
<summary><b>Train it yourself</b></summary>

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

</details>

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-test.txt
.venv\Scripts\python -m pytest -q
```

81 tests, run on Linux and Windows on every push. They cover the text cleaning, the data split, the API and the real int8 model. Other jobs compare the browser version with the Python one, use the finished demo in the engines of Chrome, Firefox and Safari, and build and call the Docker image. The demo goes online only if everything passes.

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
docs/            the full write-up, chart, screenshots and the script that takes them
models/minilm-onnx/   the served int8 model and tokenizer
results/         benchmark, training and load-test results
tests/           pytest suite
```

## License

MIT. AG News comes from the [AG corpus of news articles](https://web.archive.org/web/20261112071833/http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html); see its page for terms of use. The Wikinews texts are by its contributors, under CC BY ([details](docs/experiments.md#6-does-it-still-work-on-recent-news)).
