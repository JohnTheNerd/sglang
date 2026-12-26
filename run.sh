#!/usr/bin/env bash
# Never change GPU power limits on this system (fire hazard).
# CONCURRENCY=2 selects the original two-request profile. CLI arguments go last.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Read plain values only. Never evaluate the contents of a local settings file.
if [[ -f "$root/run.local.env" ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
        case "$line" in
            MODEL_PATH=*) MODEL_PATH=${MODEL_PATH:-${line#*=}} ;;
            SGLANG_HOST=*) SGLANG_HOST=${SGLANG_HOST:-${line#*=}} ;;
            SGLANG_DISABLE_HUMMING_MOE_STREAM_K=*)
                export SGLANG_DISABLE_HUMMING_MOE_STREAM_K=${SGLANG_DISABLE_HUMMING_MOE_STREAM_K:-${line#*=}}
                ;;
            PLE_OFFLOAD_BACKEND=*) PLE_OFFLOAD_BACKEND=${PLE_OFFLOAD_BACKEND:-${line#*=}} ;;
            PLE_OFFLOAD_DIR=*) PLE_OFFLOAD_DIR=${PLE_OFFLOAD_DIR:-${line#*=}} ;;
            PLE_SSD_CACHE_MIB=*) PLE_SSD_CACHE_MIB=${PLE_SSD_CACHE_MIB:-${line#*=}} ;;
            ''|'#'*) ;;
            *) echo 'Invalid run.local.env line. See run.local.env.example.' >&2; exit 2 ;;
        esac
    done < "$root/run.local.env"
fi
model=${MODEL_PATH:-$root/models/Qwen4-35B-A3B-QAT-HAWQ}
export PATH="$root/.venv/bin:$PATH"
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
# The pinned engrams take about 19 GiB of host RAM. Keep compiler
# subprocesses and malloc arenas bounded, including on a cold kernel cache.
export MAX_JOBS=${MAX_JOBS:-1}
export HUMMING_MAX_PARALLEL_BUILD_WORKERS=${HUMMING_MAX_PARALLEL_BUILD_WORKERS:-1}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
# Keep CPU affinity but allow allocations to spill beyond the preferred node.
export SGLANG_NUMA_BIND_V2=${SGLANG_NUMA_BIND_V2:-0}
export TOKENIZERS_PARALLELISM=false

requests=${CONCURRENCY:-8}
spec_args=()
fraction=0.88
slots=24
case ${MTP:-1} in
    1)
        # Top-k one verifies a chain of drafts plus one target token.
        # Short writing favored two drafts. Retain the original two-slot profile.
        default_steps=2
        if [[ $requests == 2 ]]; then default_steps=3; fi
        steps=${MTP_STEPS:-$default_steps}
        if [[ ! $steps =~ ^[1-9][0-9]*$ ]]; then
            echo 'MTP_STEPS must be a positive integer. Use MTP=0 to disable speculation.' >&2
            exit 2
        fi
        spec_args=(--speculative-algorithm NEXTN --speculative-num-steps "$steps"
                   --speculative-eagle-topk 1 --speculative-num-draft-tokens "$((steps + 1))")
        fraction=0.925
        slots=10
        ;;
    0) ;;
    *) echo 'MTP must be 0 or 1' >&2; exit 2 ;;
esac

# Adapt a solo request from two steps. Concurrent batches use two steps.
# An explicit depth, MTP=0 or the two-slot fallback keeps static behavior.
adaptive=${MTP_ADAPTIVE:-0}
if [[ -z ${MTP_ADAPTIVE:-} && -z ${MTP_STEPS:-} && ${MTP:-1} == 1 && $requests == 8 ]]; then
    adaptive=1
fi
case $adaptive in
    0) ;;
    1)
        if [[ ${MTP:-1} != 1 || $requests != 8 || ! $steps =~ ^[1-4]$ ]]; then
            echo 'MTP_ADAPTIVE=1 needs MTP=1, CONCURRENCY=8 and MTP_STEPS in 1..4' >&2
            exit 2
        fi
        spec_args+=(--speculative-adaptive --speculative-adaptive-config
                    "$root/examples/runtime/engine/adaptive_request_local.json")
        ;;
    *) echo 'MTP_ADAPTIVE must be 0 or 1' >&2; exit 2 ;;
esac

state_args=()
case $requests in
    8)
        # One live slot, one lazy tracking slot and one slot for prefix reuse.
        # Keep the full token pool with MTP and up to eight active requests.
        export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
        state_args=(--mamba-radix-cache-strategy extra_buffer_lazy)
        slots=24
        if [[ ${MTP:-1} == 1 ]]; then fraction=0.95; fi
        chunk=${PREFILL_CHUNK_SIZE:-1280}
        ;;
    2)
        export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=0
        chunk=${PREFILL_CHUNK_SIZE:-2560}
        ;;
    *) echo 'CONCURRENCY must be 8 or 2' >&2; exit 2 ;;
esac
if [[ ! $chunk =~ ^[1-9][0-9]*$ ]] || (( chunk % 64 )); then
    echo 'PREFILL_CHUNK_SIZE must be a positive multiple of the 64-token page size' >&2
    exit 2
fi
shapes=()
for size in 16 32 64 128 256 512 1024 1536 2048 3072 4096 6144; do
    if (( size < chunk )); then shapes+=("$size"); fi
done
shapes+=("$chunk")

# Full context needs a smaller KV pool format. Keep QSA scoring in BF16 on SM86.
context=${CONTEXT_LENGTH:-1048576}
kv=auto
cache_args=()
if (( context > 524288 )); then
    # SM86 Triton can load E5M2 directly. Leave space for vision activations.
    kv=fp8_e5m2
    # Cap KV allocation even with the higher fraction needed for MTP.
    cache_args=(--max-mamba-cache-size "$slots" --max-total-tokens 1052672)
fi
link_args=()
case ${TP_LINK:-auto} in
    auto|nvlink|pcie|host) ;;
    *) echo 'TP_LINK must be auto, nvlink, pcie or host' >&2; exit 2 ;;
esac
link=$(python3 "$root/scripts/dual_3090_link.py" "${TP_LINK:-auto}")
case $link in
    host)
        export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0 NCCL_NVLS_ENABLE=0
        export SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=0
        link_args+=(--disable-custom-all-reduce)
        ;;
    pcie) link_args+=(--disable-custom-all-reduce) ;;
    nvlink) ;;
    *) echo 'Could not determine GPU transport' >&2; exit 1 ;;
esac
echo "TP link: $link" >&2
if [[ ${1:-} == --check-link ]]; then exit 0; fi
if [[ ! -d "$model" ]]; then
    echo 'Set MODEL_PATH to your local Qwen4-35B-A3B-QAT-HAWQ directory.' >&2
    exit 2
fi
ple_args=(--ple-offload-embedding --ple-offload-backend "${PLE_OFFLOAD_BACKEND:-pinned}")
case ${PLE_OFFLOAD_BACKEND:-pinned} in
    pinned) ;;
    ssd|ssd-serial)
        if [[ ! -d ${PLE_OFFLOAD_DIR:-} || $PLE_OFFLOAD_DIR -ef $model ]]; then
            echo 'Set PLE_OFFLOAD_DIR to the complete BF16 Qwen4-35B-A3B checkpoint.' >&2
            exit 2
        fi
        cache_mib=${PLE_SSD_CACHE_MIB:-16384}
        if [[ ! $cache_mib =~ ^[1-9][0-9]*$ ]]; then
            echo 'PLE_SSD_CACHE_MIB must be a positive integer.' >&2
            exit 2
        fi
        ple_args+=(--ple-offload-dir "$PLE_OFFLOAD_DIR" --ple-ssd-cache-mib "$cache_mib")
        ;;
    *) echo 'PLE_OFFLOAD_BACKEND must be pinned, ssd or ssd-serial' >&2; exit 2 ;;
esac
exec python3 -m sglang.launch_server \
    --model-path "$model" --served-model-name qwen4-35b-a3b --accept-any-model-name \
    --host "${SGLANG_HOST:-127.0.0.1}" --port 5000 --sleep-on-idle \
    --trust-remote-code --enable-multimodal \
    --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-metrics \
    --default-chat-template-kwargs '{"reasoning_effort":"xhigh"}' \
    --model-loader-extra-config '{"enable_multithread_load":false}' --mm-io-worker-num 2 \
    --tp-size 2 --dtype bfloat16 \
    "${ple_args[@]}" \
    --qsa-indexer-dtype bfloat16 --kv-cache-dtype "${KV_DTYPE:-$kv}" \
    --context-length "$context" --chunked-prefill-size "$chunk" \
    --cuda-graph-bs-prefill "${shapes[@]}" \
    --max-running-requests "$requests" --cuda-graph-max-bs-decode "$requests" \
    "${state_args[@]}" "${link_args[@]}" \
    --mem-fraction-static "$fraction" "${cache_args[@]}" "${spec_args[@]}" "$@"
