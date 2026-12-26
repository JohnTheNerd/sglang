# Qwen4 on two RTX 3090s

Run **Qwen4-35B-A3B** with vision, tool calling and a **1,048,576-token context** on two 24 GiB RTX 3090s. This SGLang fork targets the [cyankiwi QAT-HAWQ checkpoint](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT-HAWQ). The [launcher](run.sh) detects the GPU link at startup. **NVLink is optional.**

Eight requests can run concurrently. They share the token pool, so a single long prompt can use nearly all of it. The default profile keeps CUDA graphs for both prefill and decode.

## Measured performance

Tokens per second on the same pair of RTX 3090s. Solo columns show one request. Eight-stream columns show **combined** decode throughput.

| GPU transport | 16K prefill | Solo writing | Solo code | 8 writing | 8 mixed | 8 code |
|---|---:|---:|---:|---:|---:|---:|
| NVLink | 9,330 | 188 | 289 | 920 | 1,044 | 1,227 |
| Host memory, GPU peer access disabled | 6,339 | 160 | 243 | 684 | 778 | 907 |

NVLink improved prefill by **47%**, solo writing by **18%** and eight-stream code throughput by **35%**. With eight code requests, that works out to about **153 vs 113 tokens/s per stream**. Both profiles passed a 1,024 × 1,024 image color check before and after the benchmark.

The bridge stayed installed for both runs. Automatic selection enabled custom all-reduce v2, NCCL reported `P2P/IPC`, and GPU 0 sent and received about 50 GiB each over NVLink. In the host run we disabled GPU peer transfers and custom all-reduce. NCCL reported `SHM/direct` and the NVLink byte counters stayed flat. Direct PCIe peer access was unavailable on this pair. A machine without a bridge may have different PCIe bandwidth, CPU placement and shared memory limits.

[Reproduce the measurements](#reproduce-the-measurements) with the included client. These short synthetic workloads measure speed. A long chat, a large image or a different draft acceptance rate can change the results.

## Quick start

Use Linux with two free RTX 3090s, a CUDA 13 compatible driver, a C++ build toolchain and room for kernel compilation. The test environment had 32 GiB of host RAM available. The pinned embedding tables alone use about **19.1 GiB**. Allow extra RAM for cold builds and enough shared memory for interprocess communication, especially in containers.

**Never change GPU power limits on the test system. The owner reports a fire hazard.** The launcher only queries GPU capabilities.

From the repository root, install this checkout in a virtual environment. The benchmark used Python 3.12, PyTorch 2.14.1+cu130, Humming 0.1.18, FlashInfer 0.7.6.post1 and the Python tree cache. See the [package dependencies](python/pyproject.toml).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
SGLANG_BUILD_RUST_EXTS=none .venv/bin/python -m pip install -e ./python
./run.sh --check-link
```

Download the complete checkpoint, including the tokenizer and model code. The weights are distributed separately under the model's own license. Review the files before launch because the server uses `--trust-remote-code`.

```bash
.venv/bin/hf download cyankiwi/Qwen4-35B-A3B-QAT-HAWQ \
  --local-dir models/Qwen4-35B-A3B-QAT-HAWQ
./run.sh
```

If you already have the checkpoint, use `MODEL_PATH=/absolute/path/to/checkpoint ./run.sh`. To save settings, copy [run.local.env.example](run.local.env.example) to `run.local.env` and edit the plain values without quotes or shell expansion. Environment variables take precedence. Git ignores the local file and the top-level `models/` directory.

The OpenAI-compatible API listens on `127.0.0.1:5000` by default. The launcher enables metrics and supplies no API key. Keep it on loopback unless you have arranged access controls. Set `SGLANG_HOST` to change the bind address.

```bash
curl -fsS http://127.0.0.1:5000/v1/models
curl -fsS http://127.0.0.1:5000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 135 times 7?"}],"reasoning_effort":"off","max_completion_tokens":32}'
```

The server accepts model aliases for this one checkpoint. Chat defaults to `xhigh` reasoning. Use `reasoning_effort: "off"` for short answers. Explicit sampling settings from the client take precedence over the mode defaults.

## How it fits

- **Model and embeddings.** Humming runs the asymmetric INT5 experts. By default, the two ranks split the checkpoint's FP8 engram tables in pinned host RAM and gather the rows each token needs. We also tested the [experimental BF16 reader](#optional-bf16-engrams) on NVLink.
- **Context.** The launcher uses FP8 E5M2 for the full-window KV cache and BF16 for QSA scoring. The 1,280-token prefill chunks leave room for vision and graph replay on the tested pair.
- **Decode.** The [adaptive MTP policy](examples/runtime/engine/adaptive_request_local.json) tries four drafts for the first 24 solo verification rounds. It chooses a depth from one to four using the average number of accepted drafts per round, then reconsiders every 128 matching rounds. Batches of two to eight use two steps. See [how the averaging works](docs/docs/advanced_features/adaptive_speculative_decoding.mdx#request-local-history).

### Transport selection

`./run.sh --check-link` runs the [probe](scripts/dual_3090_link.py) without loading weights. It checks the two CUDA-visible devices in both directions and matches them to NVML by PCI bus address. The default device mask is `0,1`. Select a different pair with `CUDA_VISIBLE_DEVICES`.

| Selection | Launcher behavior |
|---|---|
| `TP_LINK=auto` (default) | Prefer NVLink, then direct PCIe peer access, then host memory. |
| `TP_LINK=nvlink` | Require detected NVLink and leave SGLang custom all-reduce enabled. |
| `TP_LINK=pcie` | Require a detected PCIe peer path and let NCCL handle collectives. This path has CPU test coverage only. |
| `TP_LINK=host` | Disable peer transfers and custom all-reduce, and enable NCCL shared memory. |

The probe checks reported capabilities. NCCL chooses its actual transport at runtime. `NCCL_P2P_DISABLE=1` selects host mode in automatic detection. If a driver reports working peer access but startup hangs or fails during communication, retry with `TP_LINK=host` after the failed process exits.

### Other profiles

| Command | Use |
|---|---|
| `PREFILL_CHUNK_SIZE=1024 ./run.sh` | Reduce prefill scratch space if memory is tight. |
| `CONCURRENCY=2 ./run.sh` | Two slots, 2,560-token prefill chunks and three fixed draft steps. |
| `MTP_STEPS=2 ./run.sh` | Fix the draft depth at two. |
| `MTP=0 ./run.sh` | Disable speculative decoding. |

## Optional BF16 engrams

The experimental reader uses the **original BF16 n-gram embeddings** from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The other weights, tokenizer, vision encoder and MTP stay on the QAT-HAWQ checkpoint. Outputs may change. We have **no measured quality improvement**.

| Profile | Table size | Host RAM for rows | Storage during inference |
|---|---:|---:|---|
| `pinned` (default) | 19.07 GiB FP8 | 19.07 GiB | All rows resident |
| `ssd` | 38.15 GiB BF16 | 16 GiB in this example | Direct reads on LRU misses, with prefetch during chunked prefill |

Use a reliable local SSD with Linux native AIO and `O_DIRECT` support. Keep both checkpoints complete and unchanged while serving. **A storage error during a CUDA callback can terminate a worker.** Reserve extra RAM for the row index, LRU links, pinned transfers and prefetch buffers. The 16 GiB budget covers cached rows across both workers combined. The cache fills on demand and evicts the least recently used rows when full.

From the repository root, keep `MODEL_PATH` pointed at QAT-HAWQ. Download the original checkpoint separately if needed.

```bash
.venv/bin/hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B

PLE_OFFLOAD_BACKEND=ssd \
PLE_OFFLOAD_DIR="$PWD/models/Qwen4-35B-A3B" \
PLE_SSD_CACHE_MIB=16384 ./run.sh
```

For a persistent setting, uncomment the three `PLE_` lines in [run.local.env.example](run.local.env.example) when copying them into `run.local.env`. Use an absolute directory there. Restart the server after edits. To restore FP8, set `PLE_OFFLOAD_BACKEND=pinned`. The launcher ignores the BF16 directory and cache size in pinned mode. For the serial control below, use `PLE_OFFLOAD_BACKEND=ssd-serial` to turn off lookahead while keeping the same LRU.

Verify the active backend with a running server. The cache size applies only to SSD modes.

```bash
curl -fsS http://127.0.0.1:5000/server_info | python3 -c \
  'import json, sys; s = json.load(sys.stdin); print(s["ple_offload_backend"], s["ple_ssd_cache_mib"])'
```

### BF16 performance on two bridged RTX 3090s

These earlier trials used **three fixed draft steps** (`MTP_STEPS=3`), eight slots, 1,280-token chunks and a 16 GiB LRU. The headline transport comparison uses adaptive MTP and different prompts. Compare columns within this table. All rates are tokens/s.

| Workload | Pinned FP8 | BF16 serial reads | BF16 double-buffered |
|---|---:|---:|---:|
| Code prefill, first pass | 8,931 | 5,537 | 6,864 |
| Code prefill, repeat | 9,009 | 9,015 | 9,015 |
| Docs prefill, first pass | 8,945 | 3,696 | 5,302 |
| Docs prefill, repeat | 8,940 | 9,015 | 8,984 |
| Code decode, two runs | 254 / 258 | 247 / 256 | 232 / 249 |
| Prose decode, two runs | 183 / 188 | 170 / 173 | 168 / 186 |

Each profile started a fresh server. The client sent 32,768 tokens of source code twice, then 32,768 tokens of documentation twice. Fresh cache salts prevented prompt reuse. The row cache persisted across requests, so documentation could reuse some code rows. Decode tests used short prompts, temperature zero and 384 generated tokens. Individual runs vary with draft acceptance.

Double buffering overlapped some first-pass reads with model computation. Repeated inputs nearly matched pinned FP8. A later rerun after bounding staging buffers measured 7,240 / 8,930 for code and 5,400 / 8,868 for docs (first / repeat). Storage latency and how often your prompts reuse rows will affect results. See the [reader details and limitations](python/sglang/srt/mem_cache/engram/README.md#experimental-native-ssd-alternative-for-qwen4).

## Reproduce the measurements

The transport table used the [earlier exponential moving average policy](examples/runtime/engine/adaptive_request_local_ema.json). The commands below select it for both runs. Omit the `--speculative-adaptive-config` arguments to measure the current windowed policy.

Use an idle server. The [benchmark](benchmark/dual_3090.py) sends synthetic requests that can evict cached prefixes. Start one server at a time and wait for it to become ready. Run the client in a second terminal. Stop the server and wait for the GPUs to be released before changing modes.

```bash
# Server terminal, first run
PLE_OFFLOAD_BACKEND=pinned TP_LINK=nvlink ./run.sh \
  --speculative-adaptive-config examples/runtime/engine/adaptive_request_local_ema.json
# Server terminal, second run, after stopping the first
PLE_OFFLOAD_BACKEND=pinned TP_LINK=host ./run.sh \
  --speculative-adaptive-config examples/runtime/engine/adaptive_request_local_ema.json

# Client terminal, once per run
python3 benchmark/dual_3090.py
```

The client defaults to loopback port 5000 and accepts `--port`. It prints selected server settings and rates without saving generated text. For transport verification, set `NCCL_DEBUG=INFO` on the server and inspect its channel lines.

- **Prefill** pools server prefill time for three uncached 16,384-token inputs after warmup.
- **Solo** pools server decode time over eight prompts per workload, excluding the first token.
- **Eight streams** counts token increments from the last stream's first output through the first stream's final output. Each workload runs three batches. Mixed batches split evenly between code and writing. The client also reports per-stream and end-to-end rates.
- Decode workloads use 384 output tokens per prompt, temperature 1, top-p 0.95, top-k 20 and ignored EOS. Each request gets a new cache salt. Samples vary across runs.

## Upstream

This is an independent fork of [SGLang](https://github.com/sgl-project/sglang). See the [upstream README](README.upstream.md) for the broader project, documentation and citations. The source retains the [Apache 2.0 license](LICENSE).
