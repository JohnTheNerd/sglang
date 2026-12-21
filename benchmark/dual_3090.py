"""Time an idle dual-3090 server on loopback. No model output is saved.

This sends synthetic traffic and can evict cached prefixes. Run only during
an authorized idle window. Never change GPU power limits (fire hazard).
"""

import argparse
import json
import os
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor


CODE = (
    (
        "# Python. Implement an async worker pool with bounded queues, retries, "
        "and graceful shutdown. Include tests.\nimport asyncio\nfrom typing import"
    ),
    (
        "// TypeScript. Implement a typed event bus with on, off, emit, once and "
        "error handling. Include unit tests.\nexport class EventBus<"
    ),
    (
        "// Go. Implement a thread safe TTL cache with periodic cleanup, Close "
        "and table tests.\npackage cache\n\nimport (\n"
    ),
    (
        "// Rust. Implement a generic min heap with push, pop and FromIterator, "
        "plus tests.\n#[derive(Debug)]\npub struct MinHeap<T> {\n"
    ),
    (
        "// C++17. Implement an interval tree for overlap queries with insert "
        "and remove and tests.\n#include <algorithm>\n#include <vector>\n"
    ),
    (
        "# Python. Write pytest tests for pathlib file operations including temp "
        "directories, symlinks and failure cases.\nfrom pathlib import "
        "Path\nimport pytest\n\ndef test_"
    ),
    (
        "// Java. Implement a simple CSV parser with quoting, multiline strings, "
        "and error handling.\nimport java.io.*;\nimport java.util.*;\n\npublic class "
        "CsvParser {"
    ),
    (
        "-- PostgreSQL. Create normalized tables for a bookstore with orders, "
        "payments, inventory and indexes, then sample data.\nCREATE TABLE authors "
        "(\n"
    ),
)


WRITING = tuple(
    f"Write an original short story about {topic} with vivid imagery, "
    "distinctive dialogue and at least 900 words."
    for topic in (
        "a lighthouse and a letter",
        "a haunted clock",
        "a lost explorer",
        "a singing lake",
        "a flying train",
        "a man and his cat",
        "an impossible storm",
        "a dancing tree",
    )
)
OUTPUT = 384
PREFIX = 16384


def request(port, path, body=None):
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("SGLANG_BENCH_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    return urllib.request.urlopen(req, timeout=180)


def generate(port, prompt, count, gate=None):
    stream = gate is not None
    body = dict(
        cache_salt=str(uuid.uuid4()),
        stream=stream,
        sampling_params=dict(
            temperature=1.0, top_k=20, top_p=0.95, max_new_tokens=count, ignore_eos=True
        ),
    )
    body["text" if isinstance(prompt, str) else "input_ids"] = prompt
    events = []
    if stream:
        gate.wait(timeout=30)
    start = time.monotonic()
    with request(port, "generate", body) as response:
        if stream:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                now = time.monotonic()
                meta = json.loads(line[6:])["meta_info"]
                tokens = meta["completion_tokens"]
                if tokens and (not events or tokens > events[-1][1]):
                    events.append((now, tokens))
            if len(events) < 2:
                raise RuntimeError("Incomplete stream")
        else:
            meta = json.load(response)["meta_info"]
    if (
        meta["completion_tokens"] != count
        or meta["cached_tokens"]
        or meta.get("num_retractions")
    ):
        raise RuntimeError("Incomplete generation, cached prompt or retracted request")
    return start, events, meta


def overlap(streams):
    """Count cumulative token deltas while every stream is decoding."""
    first = max(events[0][0] for _, events, _ in streams)
    last = min(events[-1][0] for _, events, _ in streams)
    if last <= first:
        raise RuntimeError("No common decode interval")

    def at(events, when):
        return max(count for t, count in events if t <= when)

    tokens = sum(at(e, last) - at(e, first) for _, e, _ in streams)
    wall = max(e[-1][0] for _, e, _ in streams) - min(t for t, _, _ in streams)
    return tokens, last - first, wall


def concurrent(port, prompts):
    gate = threading.Barrier(len(prompts))
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return overlap(list(pool.map(lambda p: generate(port, p, OUTPUT, gate), prompts)))


def benchmark(port):
    with request(port, "server_info") as response:
        cfg = json.load(response)
    if cfg["max_running_requests"] < 8:
        raise RuntimeError("The full benchmark needs eight slots")
    keys = (
        "max_running_requests",
        "chunked_prefill_size",
        "context_length",
        "speculative_adaptive",
        "disable_custom_all_reduce",
    )
    print(json.dumps({key: cfg.get(key) for key in keys}))
    generate(port, WRITING[0], 96)
    # Use distinct, reproducible IDs below this checkpoint's vocabulary size.
    seconds = 0.0
    for seed in range(3):
        ids = [1000 + (i * 7919 + seed) % 30001 for i in range(PREFIX)]
        meta = generate(port, ids, 16)[2]
        if meta["prompt_tokens"] != PREFIX:
            raise RuntimeError("Unexpected prefix length")
        seconds += meta["prefill_latency"]
    print(f"16K prefill: {3 * PREFIX / seconds:.1f} tokens/s")
    for kind, prompts in (("writing", WRITING), ("code", CODE)):
        elapsed = sum(
            (OUTPUT - 1) / generate(port, p, OUTPUT)[2]["decode_throughput"]
            for p in prompts
        )
        print(f"Solo {kind}: {len(prompts) * (OUTPUT - 1) / elapsed:.1f} tokens/s")
    for kind, prompts in (
        ("writing", WRITING),
        ("mixed", CODE[:4] + WRITING[4:]),
        ("code", CODE),
    ):
        runs = [concurrent(port, prompts) for _ in range(3)]
        tokens, elapsed, wall = map(sum, zip(*runs))
        total = tokens / elapsed
        print(
            f"Eight {kind}: {total:.1f} tokens/s combined, {total / 8:.1f} per "
            f"stream, {3 * 8 * OUTPUT / wall:.1f} end-to-end"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    benchmark(parser.parse_args().port)
