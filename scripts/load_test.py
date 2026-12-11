"""Send concurrent requests to a running API and report throughput and latency.

    uvicorn api.main:app --port 8000          # in another terminal
    python scripts/load_test.py --requests 500 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

SAMPLE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "dev_sample.jsonl"


async def run(url: str, texts: list[str], n: int, concurrency: int) -> dict:
    latencies: list[float] = []
    errors = 0
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(texts[i % len(texts)])

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal errors
        while not queue.empty():
            text = queue.get_nowait()
            start = time.perf_counter()
            r = await client.post(f"{url}/predict", json={"text": text})
            latencies.append((time.perf_counter() - start) * 1000)
            errors += r.status_code != 200

    async with httpx.AsyncClient(timeout=30) as client:
        await client.get(f"{url}/health")
        start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        seconds = time.perf_counter() - start
    latencies.sort()
    return {"requests": n, "concurrency": concurrency, "errors": errors,
            "requests_per_s": round(n / seconds, 1), "p50_ms": round(statistics.median(latencies), 1),
            "p95_ms": round(latencies[int(0.95 * (len(latencies) - 1))], 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    args = parser.parse_args()
    texts = [json.loads(line)["text"] for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    for c in args.concurrency:
        print(json.dumps(asyncio.run(run(args.url, texts, args.requests, c))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
