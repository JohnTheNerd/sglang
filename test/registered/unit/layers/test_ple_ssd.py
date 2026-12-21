"""Guard SSD lookahead against stale prompts, TP ownership and LRU eviction."""

import ctypes
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.srt.layers.ple_ssd import Call, _native, hash_rows, read_layout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPLELookahead(CustomTestCase):
    def test_hash_carries_history_across_chunks_but_resets_at_eos(self):
        params = {
            "layer_multipliers": np.array([3, 5, 7]),
            "ngram_heads_offsets": np.arange(16) * 103,
            "ngram_heads_vocab_sizes": np.full(16, 103),
        }
        tokens = [1, 2, 3, 17, 4, 5, 6]
        rows = hash_rows(tokens, 2, 7, 17, params)
        for row, (cur, prev, oldest) in zip(
            rows, [(3, 2, 1), (17, 3, 2), (4, 17, 17), (5, 4, 17), (6, 5, 4)]
        ):
            pair = cur * 3 ^ prev * 5
            expected = [pair % 103] * 8 + [(pair ^ oldest * 7) % 103] * 8
            np.testing.assert_array_equal(row, np.arange(16) * 103 + expected)

    def test_truncated_shard_rejected_before_direct_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            header = b'{"layer.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[1,128],"data_offsets":[0,256]}}'
            path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(255))
            with self.assertRaisesRegex(ValueError, "Invalid PLE range"):
                read_layout(tmp, 1)

    def test_pending_rows_are_checked_before_use(self):
        # Deliberately unaligned BF16 payload, a row spanning two pages,
        # repeated IDs, nonlocal rows, and a cache smaller than the batch.
        api = _native()
        ptr = api.create_reader(0, 24, 32, 5)
        self.assertTrue(ptr)
        self.addCleanup(api.destroy_reader, ptr)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows"
            path.write_bytes(bytes(80) + b"".join(bytes([i]) * 256 for i in range(32)))
            self.assertEqual(api.add_shard(ptr, os.fsencode(path), 80), 0)

            def gather(keys):
                out = np.empty((keys.size, 256), dtype=np.uint8)
                call = Call(ptr, keys.ctypes.data, out.ctypes.data, keys.size)
                api.run_gather(ctypes.byref(call))
                for key, row in zip(keys, out):
                    self.assertEqual(row.tobytes(), bytes([key if key < 24 else 0]) * 256)

            cur = np.tile(np.array([15, 3, 15, 31], dtype=np.int64), 64)
            nxt = np.arange(256, dtype=np.int64) % 32
            for actual in (nxt, np.roll(nxt, 1)):
                api.hint(ptr, cur.ctypes.data, cur.size, nxt.ctypes.data, nxt.size)
                gather(cur)
                gather(actual)


if __name__ == "__main__":
    unittest.main()
