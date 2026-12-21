# HiCache Engram storage

HiCache provides a unified storage interface for immutable Engram tables.
Models supply integer row IDs and interpret the returned bytes; storage backends
own the tables and perform the reads. `HiCacheEngramStorage` defines this contract
through `initialize`, `lookup` and `close`, independently of the KV page/key
interface. Engram storage does not require `--enable-hierarchical-cache` or a
host KV pool.

The current backend, `MooncakeEngramStorage`, uses Mooncake EngramStore to own
local host snapshots and read rows on the caller's CUDA stream. Enable it with
`--enable-hi-engram`. This boolean flag defaults to disabled. Select the backend
through `--hi-engram-config`; `backend` defaults to `local`. Omitting the flag
preserves each model's native implementation. `backend: "remote"` is reserved
and fails when the Engram component is constructed:
Mooncake's remote table API does not yet support CUDA stream/graph lookup.

## Model integration

Currently supported: **Qwen4-Exp**, including Qwen3.8-Flash-Next PLE N-gram tables.
Additional models can use the same byte-row storage contract.

For vocab-parallel tables, `HiCacheVocabParallelEmbedding` preserves checkpoint
loading, TP shard masking, dtype conversion and the embedding/prefetch interface.
It delegates row access to `HiCacheEngramStorage` through
`sglang.srt.mem_cache.engram.create_storage`. These tensor and model concerns
stay outside `MooncakeEngramStorage`, so the storage backend does not depend on
embedding dtypes or distributed model state. Qwen4-Exp selects the embedding
class directly from `enable_hi_engram`; hashing, scales, projections, request
history, collectives and prefetch scheduling remain in the model.

## Usage

Install the CUDA-enabled wheel from
[Mooncake #4701](https://github.com/kvcache-ai/Mooncake/pull/4701), which supplies
`mooncake.engram.EngramStore` and `mooncake._engram_cuda`. The ordinary Mooncake KV
backend does not provide this table API. Native execution does not import it.

Start a supported model with local HiCache Engram storage:

```bash
python -m sglang.launch_server \
  --model-path /models/Qwen3.8-Flash-Next-FP8 \
  --tp-size 4 --ep-size 4 \
  --ple-offload-embedding \
  --enable-hi-engram \
  --hi-engram-config '{"backend": "local", "local_dir": "/dev/shm/sglang-engram"}'
```

Local HiCache Engram storage keeps the table on the host even when native PLE
offloading is disabled. `--ple-offload-embedding` enables Qwen4-Exp's existing
side-stream prefetch. `--ple-offload-backend` and `--ple-offload-dir` configure the
native offloader. HiCache accepts storage options as a JSON object through
`--hi-engram-config`. Supported keys are `backend` (default `local`) and
`local_dir` (default `/dev/shm/sglang-engram`). The config may be omitted when
using these defaults. Malformed JSON, unsupported backends,
unknown keys and invalid directory values are rejected when the Engram component
is constructed, before allocating or loading its embedding weights.

## Ownership and ordering

The first eager lookup publishes an immutable copy of the loaded CPU weights.
Each table and TP rank owns an anonymous snapshot (`persistent=False`), so
worker exit leaves no named table files and instances cannot reuse stale weights.
After successful publication, the adapter releases the checkpoint parameter's
CPU storage; only the snapshot retains the table data. Initialization temporarily
holds both copies. CUDA lookup pins the snapshot in full. This is not an
on-demand host page cache; a disk directory does not eliminate the RAM requirement.

Lookup accepts int32/int64 IDs and returns byte rows on the same device. ID -1
produces zeros for masked shards. CPU lookup is synchronous; CUDA lookup enqueues
on the caller's current stream. Consumers on another stream must wait, as Qwen's
prefetch path already does. Warm up every table and CUDA lookup shape before graph
capture. Destroy graphs and finish outstanding GPU work before closing storage.

Tables cannot be updated after publication. Restart the engine when changing PLE
weights; live weight reload is not supported for this backend.

## Validation

Validation results and experiment settings are recorded in the PR. The standalone
benchmark and integration-check scripts are maintained with the experiment
artifacts outside the SGLang source tree.

Compare native and HiCache execution in fresh processes with identical inputs,
TP/EP, host offloading, KV capacity and graph settings. Check output tokens and
logprobs under controlled scheduling; measure latency and throughput separately.

## Experimental native SSD alternative for Qwen4

For the dual-3090 launcher, see [setup, rollback and measurements](../../../../../README.md#optional-bf16-engrams).
The launcher uses a 16 GiB row budget when SSD mode is selected. Direct
server launches default to 4 GiB unless overridden.

The native offloader can read a matching BF16 n-gram table directly from a
second local safetensors checkpoint. Keep the normal model path, tokenizer
and inference flags. Append these options to the launch command.

```bash
--ple-offload-embedding --ple-offload-backend ssd \
--ple-offload-dir "$BF16_CHECKPOINT" --ple-ssd-cache-mib 4096
```

Use this mode only with a trusted, complete, immutable checkpoint for the same
model and tokenizer. It replaces the n-gram weights and their scalar scale.
All other weights come from the primary checkpoint. This can change model
outputs. The loader checks the table dimensions and the n-gram hash buffers.
It cannot establish that the tokenizer and learned weights are compatible.

This experiment supports one PLE layer, eight bigram and eight trigram heads,
128 BF16 elements per row and equal-size shards. It requires Linux, CUDA,
a C++17 compiler, Linux native AIO and a filesystem supporting direct reads.
It does not use HiCache. The cache setting budgets row payload across TP ranks.
Allow additional RAM for the row index, LRU links, pinned transfers and the
second buffer. Storage errors during a CUDA host callback are fatal to the
worker. Use an isolated test instance.

For a single chunked prompt the scheduler computes the next chunk's row IDs.
The reader fetches that chunk into a second buffer during model computation.
Each gather compares all predicted IDs with the actual GPU IDs before using
the prefetched rows. Different IDs, padding, concurrent requests and decode
can require synchronous lookups. Use `--ple-offload-backend ssd-serial` for a
comparison with the same row cache and no lookahead. Use fresh cache salts
to distinguish warm engram lookups from prompt prefix reuse. Restore
`--ple-offload-backend pinned` to use the original checkpoint table.
