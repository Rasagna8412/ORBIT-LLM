"""Hardware and PyTorch execution environment detection utilities."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import psutil
import torch


@dataclass
class HardwareProfile:
    """Detected Python, PyTorch, CPU, RAM, and GPU/CUDA capabilities."""

    os_name: str
    os_release: str
    python_version: str
    pytorch_version: str
    cuda_available: bool
    torch_cuda_version: Optional[str]
    cudnn_version: Optional[int]
    gpu_count: int
    gpu_name: Optional[str]
    gpu_total_memory_mb: Optional[float]
    gpu_free_memory_mb: Optional[float]
    gpu_compute_capability: Optional[str]
    cpu_processor: str
    cpu_physical_cores: Optional[int]
    cpu_logical_cores: Optional[int]
    ram_total_gb: float
    ram_available_gb: float
    recommended_device: str
    amp_bf16_supported: bool
    amp_fp16_supported: bool
    nvidia_smi_detected_gpu: Optional[str] = None
    diagnostic_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _probe_nvidia_smi() -> Optional[str]:
    """Query nvidia-smi if available when PyTorch lacks CUDA support."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0]
    except Exception:
        return None
    return None


def detect_hardware() -> HardwareProfile:
    """Inspect system CPU, RAM, Python, PyTorch, and CUDA GPU hardware."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)

    cuda_available = bool(torch.cuda.is_available())
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    gpu_name: Optional[str] = None
    gpu_total_mb: Optional[float] = None
    gpu_free_mb: Optional[float] = None
    gpu_cc: Optional[str] = None
    amp_bf16 = False
    amp_fp16 = False
    nvidia_smi_gpu: Optional[str] = None
    notes: list[str] = []

    if cuda_available and gpu_count > 0:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_total_mb = round(props.total_memory / (1024**2), 2)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            gpu_free_mb = round(free_bytes / (1024**2), 2)
        except Exception:
            gpu_free_mb = None
        gpu_cc = f"{props.major}.{props.minor}"
        amp_fp16 = props.major >= 7
        amp_bf16 = bool(torch.cuda.is_bf16_supported())
        recommended = "cuda"
        if gpu_total_mb <= 6500:
            notes.append(
                f"Detected <=6.5GB VRAM ({gpu_total_mb:.0f} MB). Keep batch sizes small (e.g. 2-8) and context_length <= 512."
            )
    else:
        recommended = "cpu"
        nvidia_smi_gpu = _probe_nvidia_smi()
        if nvidia_smi_gpu:
            notes.append(
                f"NVIDIA GPU detected by driver ({nvidia_smi_gpu}), but installed PyTorch ({torch.__version__}) is CPU-only. "
                "Running safely on CPU; install a CUDA-enabled PyTorch wheel to unlock GPU execution."
            )
        else:
            notes.append("No CUDA GPU available to PyTorch; using CPU execution.")

    cudnn_ver = torch.backends.cudnn.version() if cuda_available else None

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=sys.version.split()[0],
        pytorch_version=torch.__version__,
        cuda_available=cuda_available,
        torch_cuda_version=torch.version.cuda,
        cudnn_version=cudnn_ver,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        gpu_total_memory_mb=gpu_total_mb,
        gpu_free_memory_mb=gpu_free_mb,
        gpu_compute_capability=gpu_cc,
        cpu_processor=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unknown"),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        recommended_device=recommended,
        amp_bf16_supported=amp_bf16,
        amp_fp16_supported=amp_fp16,
        nvidia_smi_detected_gpu=nvidia_smi_gpu,
        diagnostic_notes=" ".join(notes),
    )


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda[:idx]' into a validated torch.device."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cpu":
        return torch.device("cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{requested}', but torch.cuda.is_available() is False "
                f"(installed PyTorch: {torch.__version__}). Use 'cpu' or install CUDA-enabled PyTorch."
            )
        return torch.device(req)
    raise ValueError(f"Unsupported device specification: '{requested}'. Expected 'auto', 'cpu', or 'cuda'.")


def supports_mixed_precision(device: torch.device) -> tuple[bool, Optional[torch.dtype]]:
    """Determine if automatic mixed precision is safe and beneficial for the device."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    props = torch.cuda.get_device_properties(device.index or 0)
    if props.major >= 7:
        return True, torch.float16
    return False, None


def get_memory_stats(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Return current process/system RAM and (if CUDA) GPU memory usage."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    stats: Dict[str, Any] = {
        "system_ram_total_mb": round(vm.total / (1024**2), 2),
        "system_ram_available_mb": round(vm.available / (1024**2), 2),
        "system_ram_percent": vm.percent,
        "process_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
    }
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        stats.update(
            {
                "gpu_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024**2), 2),
                "gpu_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024**2), 2),
                "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / (1024**2), 2),
                "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / (1024**2), 2),
                "gpu_free_mb": round(free_b / (1024**2), 2),
                "gpu_total_mb": round(total_b / (1024**2), 2),
            }
        )
    return stats
