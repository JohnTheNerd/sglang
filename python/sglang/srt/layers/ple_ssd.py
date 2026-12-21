"""Experimental BF16 SSD reader for a single Qwen4 PLE layer per CUDA worker."""

import ctypes as c
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

_active = None


class Call(c.Structure):
    _fields_ = [
        ("reader", c.c_void_p),
        ("ids", c.c_void_p),
        ("out", c.c_void_p),
        ("count", c.c_int),
    ]


def _native():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "reader.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-pthread",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        api = c.CDLL(str(lib))
    api.create_reader.argtypes = [c.c_int] * 4
    api.create_reader.restype = c.c_void_p
    api.add_shard.argtypes = [c.c_void_p, c.c_char_p, c.c_int64]
    api.hint.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int]
    api.hint.restype = None
    api.run_gather.argtypes = [c.POINTER(Call)]
    api.run_gather.restype = None
    api.destroy_reader.argtypes = [c.c_void_p]
    api.destroy_reader.restype = None
    return api


def read_layout(root, total):
    shards, params = {}, {}
    if not root:
        raise ValueError("Set --ple-offload-dir to the BF16 checkpoint")
    for path in sorted(Path(root).glob("*.safetensors")):
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError(f"Invalid header length in {path}")
            header = json.loads(f.read(n))
            size = os.fstat(f.fileno()).st_size
            for name, meta in header.items():
                if ".ple.ple_embedding." not in name:
                    continue
                start, end = meta["data_offsets"]
                offset = 8 + n + start
                if not 0 <= start < end <= size - n - 8:
                    raise ValueError(f"Invalid PLE range in {path}")
                m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
                if m:
                    i = int(m[1])
                    rows = meta["shape"][0]
                    if (
                        i in shards
                        or meta["dtype"] != "BF16"
                        or meta["shape"] != [rows, 128]
                        or end - start != rows * 256
                    ):
                        raise ValueError(f"Expected unique BF16 PLE shards in {path}")
                    shards[i] = (path, offset, rows)
                else:
                    key = name.rsplit(".", 1)[-1]
                    if key in (
                        "layer_multipliers",
                        "ngram_heads_vocab_sizes",
                        "ngram_heads_offsets",
                    ):
                        expected = 24 if key == "layer_multipliers" else 128
                        if (
                            key in params
                            or meta["dtype"] != "I64"
                            or end - start != expected
                        ):
                            raise ValueError(f"Invalid PLE parameter {key}")
                        f.seek(offset)
                        params[key] = np.frombuffer(f.read(end - start), "<i8")
    if not shards or sorted(shards) != list(range(len(shards))) or len(params) != 3:
        raise ValueError("Incomplete or incompatible BF16 PLE checkpoint")
    if any(s[2] * len(shards) != total for s in shards.values()):
        raise ValueError("Expected evenly sharded PLE weights matching the target")
    return [shards[i] for i in range(len(shards))], params


def hash_rows(tokens, start, end, eos, params):
    # Shifted rows never cross an EOS boundary.
    x = np.full(end - start + 2, eos, dtype=np.int64)
    part = tokens[max(0, start - 2):end]
    x[-len(part):] = part
    a, b, c_ = params["layer_multipliers"]
    pair = (x[2:] * a) ^ (x[1:-1] * b)
    triple = pair ^ (np.where(x[1:-1] == eos, eos, x[:-2]) * c_)
    mixed = np.stack([pair] * 8 + [triple] * 8, axis=1)
    return np.ascontiguousarray(
        mixed % params["ngram_heads_vocab_sizes"] + params["ngram_heads_offsets"]
    )


def queue_next(req):
    reader = _active
    if reader is None:
        return
    tokens = req.full_untruncated_fill_ids
    mid = req.extend_end
    end = min(len(tokens), mid + req.extend_len)
    if mid >= end or req.extend_len < 16:
        return
    cur = hash_rows(tokens, req.prefix_len, mid, reader.eos, reader.params)
    nxt = hash_rows(tokens, mid, end, reader.eos, reader.params)
    reader.api.hint(reader.ptr, cur.ctypes.data, cur.size, nxt.ctypes.data, nxt.size)


class SSDReader:
    def __init__(self, embedding, root, cache_mib, eos):
        global _active
        if _active is not None or embedding.embedding_dim != 128:
            raise ValueError("SSD PLE requires a single 128-wide table per worker")
        shards, self.params = read_layout(root, embedding.org_vocab_size)
        ids = embedding.shard_indices
        lo, hi = ids.org_vocab_start_index, ids.org_vocab_end_index
        capacity = min(cache_mib * 4096 // embedding.tp_size, hi - lo)
        if capacity < 1:
            raise ValueError("Invalid PLE SSD cache size")
        self.eos = eos
        self.unchecked = set(self.params)
        self.api = _native()
        self.ptr = self.api.create_reader(lo, hi, shards[0][2], capacity)
        if not self.ptr:
            raise RuntimeError("Could not initialize Linux AIO or allocate PLE cache")
        for path, start, _ in shards:
            err = self.api.add_shard(self.ptr, os.fsencode(path), start)
            if err:
                self.api.destroy_reader(self.ptr)
                raise OSError(err, os.strerror(err), path)
        major = torch.version.cuda.split(".")[0]
        self.launch = c.CDLL(f"libcudart.so.{major}").cudaLaunchHostFunc
        self.launch.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
        # CUDA graphs retain these addresses until the worker exits.
        self.buffers = {}
        self.calls = {}
        _active = self

    def validate_hash(self, name, value):
        if not torch.equal(value.cpu(), torch.tensor(self.params[name], device="cpu")):
            raise ValueError(f"SSD PLE hash mismatch for {name}")
        self.unchecked.discard(name)

    def check_hashes_loaded(self):
        if self.unchecked:
            raise ValueError(f"Missing PLE hash parameters: {sorted(self.unchecked)}")

    def gather(self, ids, output):
        n = ids.numel()
        # A single PLE stream orders D2H, host callback and H2D. Round up
        # storage so varying eager batch sizes cannot pin a buffer per size.
        capacity = 1 << (n - 1).bit_length()
        if capacity not in self.buffers:
            keys = torch.empty(capacity, dtype=torch.int64, device="cpu", pin_memory=True)
            rows = torch.empty(
                (capacity, 128), dtype=torch.bfloat16, device="cpu", pin_memory=True
            )
            self.buffers[capacity] = keys, rows
        keys, rows = self.buffers[capacity]
        if n not in self.calls:
            self.calls[n] = Call(self.ptr, keys.data_ptr(), rows.data_ptr(), n)
        call = self.calls[n]
        keys[:n].copy_(ids, non_blocking=True)
        err = self.launch(
            torch.cuda.current_stream().cuda_stream, self.api.run_gather, c.byref(call)
        )
        if err:
            raise RuntimeError(f"cudaLaunchHostFunc returned {err}")
        output.view(n, 128).copy_(rows[:n], non_blocking=True)
