"""Check the two CUDA-visible GPUs without changing hardware settings.

Never change GPU power limits (fire hazard). This process exits before the
server starts so the probe holds no GPU resources during model loading.
"""

import argparse
import os
import sys


def cuda_result(result):
    status, value = result
    if status != 0:
        raise RuntimeError(f"CUDA query failed ({status})")
    return value


def detect_link(cuda, nvml):
    """Resolve CUDA ordinals by bus address, including reordered device masks."""
    count = cuda_result(cuda.cudaGetDeviceCount())
    if count != 2:
        raise ValueError(f"Expected two visible GPUs, found {count}")

    pairs = ((0, 1), (1, 0))
    if not all(cuda_result(cuda.cudaDeviceCanAccessPeer(i, j)) for i, j in pairs):
        return "host"

    nvml.nvmlInit()
    try:
        handles = [
            nvml.nvmlDeviceGetHandleByPciBusId(
                cuda_result(cuda.cudaDeviceGetPCIBusId(32, i)).split(b"\0")[0]
            )
            for i in range(2)
        ]

        def supports(capability):
            # Some nvidia-ml-py builds define the READ enum as (0,).
            if isinstance(capability, tuple):
                (capability,) = capability
            return all(
                nvml.nvmlDeviceGetP2PStatus(handles[i], handles[j], capability)
                == nvml.NVML_P2P_STATUS_OK
                for i, j in pairs
            )

        if supports(nvml.NVML_P2P_CAPS_INDEX_READ) and supports(
            nvml.NVML_P2P_CAPS_INDEX_WRITE
        ):
            if supports(nvml.NVML_P2P_CAPS_INDEX_NVLINK):
                return "nvlink"
            if supports(nvml.NVML_P2P_CAPS_INDEX_PCI):
                return "pcie"
        return "host"
    finally:
        nvml.nvmlShutdown()


def choose_link(requested):
    if requested == "host" or os.environ.get("NCCL_P2P_DISABLE") == "1":
        detected = "host"
    else:
        import pynvml
        from cuda.bindings import runtime

        try:
            detected = detect_link(runtime, pynvml)
        except pynvml.NVMLError as exc:
            print(f"NVML peer check failed ({exc}), using host memory", file=sys.stderr)
            detected = "host"
    if requested not in ("auto", detected):
        raise ValueError(f"Requested {requested}, detected {detected}")
    return detected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["auto", "nvlink", "pcie", "host"])
    args = parser.parse_args()
    try:
        print(choose_link(args.mode))
    except (ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
