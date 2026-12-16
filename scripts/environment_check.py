"""Hardware, Python, PyTorch, and CUDA environment diagnostic script for ORBIT-LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.utilities.device import detect_hardware, get_memory_stats, resolve_device, supports_mixed_precision


def main() -> int:
    profile = detect_hardware()
    device = resolve_device("auto")
    amp_ok, amp_dtype = supports_mixed_precision(device)
    mem_stats = get_memory_stats(device)

    print("=" * 72)
    print("ORBIT-LLM v0.1 — Environment & Hardware Diagnostic")
    print("=" * 72)
    print(f"OS                   : {profile.os_name} {profile.os_release}")
    print(f"Python               : {profile.python_version}")
    print(f"PyTorch              : {profile.pytorch_version}")
    print(f"CUDA Available       : {profile.cuda_available}")
    print(f"PyTorch CUDA Version : {profile.torch_cuda_version}")
    print(f"cuDNN Version        : {profile.cudnn_version}")
    print(f"CPU                  : {profile.cpu_processor}")
    print(f"CPU Cores (P / L)    : {profile.cpu_physical_cores} / {profile.cpu_logical_cores}")
    print(f"System RAM (Avail/Tot): {profile.ram_available_gb} GB / {profile.ram_total_gb} GB")
    if profile.cuda_available:
        print(f"GPU Name             : {profile.gpu_name}")
        print(f"GPU VRAM (Free/Total): {profile.gpu_free_memory_mb} MB / {profile.gpu_total_memory_mb} MB")
        print(f"Compute Capability   : {profile.gpu_compute_capability}")
    elif profile.nvidia_smi_detected_gpu:
        print(f"nvidia-smi GPU       : {profile.nvidia_smi_detected_gpu}")
    print(f"Selected Device      : {device}")
    print(f"Mixed Precision      : {amp_ok} ({amp_dtype})")
    print(f"Process RSS          : {mem_stats['process_rss_mb']} MB")
    if profile.diagnostic_notes:
        print("-" * 72)
        print(f"Notes: {profile.diagnostic_notes}")
    print("=" * 72)
    print("\nJSON Summary:")
    print(json.dumps(profile.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
