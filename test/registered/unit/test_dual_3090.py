"""CPU checks for the two-GPU launcher and streaming benchmark."""

import os
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
PROBE = runpy.run_path(str(ROOT / "scripts/dual_3090_link.py"))
BENCH = runpy.run_path(str(ROOT / "benchmark/dual_3090.py"))


class TestTransport(CustomTestCase):
    def setUp(self):
        self.cuda = Mock()
        self.cuda.cudaGetDeviceCount.return_value = (0, 2)
        self.cuda.cudaDeviceCanAccessPeer.return_value = (0, True)
        self.cuda.cudaDeviceGetPCIBusId.side_effect = lambda size, i: (
            0,
            [b"B\0", b"A\0"][i],
        )
        self.nvml = Mock(
            NVML_P2P_STATUS_OK=0,
            NVML_P2P_CAPS_INDEX_READ=(0,),
            NVML_P2P_CAPS_INDEX_WRITE=1,
            NVML_P2P_CAPS_INDEX_NVLINK=2,
            NVML_P2P_CAPS_INDEX_PCI=3,
        )
        self.nvml.nvmlDeviceGetHandleByPciBusId.side_effect = {b"A": 5, b"B": 7}.get

    def test_bidirectional_transport(self):
        for missing, expected in [
            (set(), "nvlink"),
            ({2}, "pcie"),
            ({2, 3}, "host"),
            ({1}, "host"),
            ({0}, "host"),
        ]:
            with self.subTest(missing=missing):
                # Only one direction is missing the indicated capabilities.
                def status(src, dst, cap):
                    if (src, dst) == (5, 7):
                        return int(cap in missing)
                    return int((src, dst) != (7, 5))

                self.nvml.nvmlDeviceGetP2PStatus.side_effect = status
                self.assertEqual(PROBE["detect_link"](self.cuda, self.nvml), expected)

    def test_cuda_peer_denied(self):
        self.cuda.cudaDeviceCanAccessPeer.side_effect = [(0, True), (0, False)]
        self.assertEqual(PROBE["detect_link"](self.cuda, self.nvml), "host")

    def test_disabled_peer_override(self):
        with patch.dict(os.environ, NCCL_P2P_DISABLE="1"):
            self.assertEqual(PROBE["choose_link"]("auto"), "host")
            with self.assertRaisesRegex(ValueError, "detected host"):
                PROBE["choose_link"]("nvlink")

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(ROOT / "run.sh", root)
            python = root / ".venv/bin/python3"
            python.parent.mkdir(parents=True)
            python.write_text(
                """#!/bin/bash
# Test stub only. Never touch GPU power limits (fire hazard).
if [[ $1 == */dual_3090_link.py ]]; then echo "$LINK"; exit; fi
printf '%s\\n' "${NCCL_P2P_DISABLE:-0}" "${NCCL_SHM_DISABLE:-0}" "$@"
"""
            )
            python.chmod(0o755)
            model = root / "model with spaces"
            model.mkdir()
            settings = root / "run.local.env"
            settings.write_text(f"MODEL_PATH={model}")

            def launch(link, **env):
                return subprocess.check_output(
                    ["bash", str(root / "run.sh")],
                    env=dict(PATH=os.defpath, LINK=link, **env),
                    text=True,
                ).splitlines()

            args = launch("nvlink")
            self.assertIn(str(model), args)
            self.assertIn("127.0.0.1", args)
            self.assertIn("--speculative-adaptive", args)
            self.assertNotIn("--disable-custom-all-reduce", args)
            self.assertEqual(args[args.index("--ple-offload-backend") + 1], "pinned")
            bf16 = root / "BF16 weights"
            bf16.mkdir()
            settings.write_text(
                f"MODEL_PATH={model}\nPLE_OFFLOAD_BACKEND=ssd\n"
                f"PLE_OFFLOAD_DIR={bf16}\nPLE_SSD_CACHE_MIB=8192\n"
            )
            cached = launch("nvlink")
            self.assertEqual(cached[cached.index("--model-path") + 1], str(model))
            self.assertEqual(cached[cached.index("--ple-offload-backend") + 1], "ssd")
            self.assertEqual(cached[cached.index("--ple-offload-dir") + 1], str(bf16))
            self.assertEqual(cached[cached.index("--ple-ssd-cache-mib") + 1], "8192")
            self.assertEqual(launch("nvlink", PLE_OFFLOAD_BACKEND="pinned"), args)
            for override in (
                {"PLE_OFFLOAD_DIR": str(model)},
                {"PLE_OFFLOAD_DIR": str(root / "missing")},
                {"PLE_SSD_CACHE_MIB": "0"},
            ):
                with self.subTest(override=override):
                    with self.assertRaises(subprocess.CalledProcessError):
                        launch("nvlink", **override)
            args = launch("pcie")
            self.assertIn("--disable-custom-all-reduce", args)
            self.assertEqual(args[:2], ["0", "0"])
            settings.write_text("MODEL_PATH=/missing\nSGLANG_HOST=0.0.0.0\n")
            args = launch(
                "host", MODEL_PATH=tmp, CONCURRENCY="2", NCCL_SHM_DISABLE="1"
            )
            self.assertIn("0.0.0.0", args)
            self.assertEqual(args[:2], ["1", "0"])
            self.assertIn("--disable-custom-all-reduce", args)
            self.assertNotIn("--speculative-adaptive", args)
            self.assertEqual(args[args.index("--speculative-num-steps") + 1], "3")


class TestBenchmark(CustomTestCase):
    def test_common_decode_interval(self):
        # Include multi-token emissions and exclude the tail of the slower stream.
        streams = [
            (0, [(1, 1), (2, 4), (3, 6), (6, 8)], {}),
            (1, [(2, 1), (4, 4), (5, 8)], {}),
        ]
        self.assertEqual(BENCH["overlap"](streams), (9, 3, 6))


if __name__ == "__main__":
    unittest.main()
