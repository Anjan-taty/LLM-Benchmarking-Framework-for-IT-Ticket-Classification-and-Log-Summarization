import platform
from typing import Any, Dict, Tuple

import psutil
import torch


def select_device(preferred: str = "auto") -> torch.device:
    """Select CUDA GPU when available or fall back to CPU."""
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "cuda" or preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def get_device_info(device: torch.device = None) -> Dict[str, Any]:
    """Return hardware, CUDA, PyTorch, and Python environment specifications."""
    if device is None:
        device = select_device("auto")

    info: Dict[str, Any] = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "device_type": device.type,
        "device": "CPU",
        "total_gpu_mem_mb": 0.0,
        "available_gpu_mem_mb": 0.0,
    }

    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        info["device"] = props.name
        info["total_gpu_mem_mb"] = round(total_bytes / (1024 ** 2), 1)
        info["available_gpu_mem_mb"] = round(free_bytes / (1024 ** 2), 1)

    return info


def print_device_banner(device: torch.device = None) -> Dict[str, Any]:
    """Print hardware banner and return environment metadata dictionary."""
    info = get_device_info(device)
    print("=" * 68)
    print(f"Environment & Hardware Inspection")
    print(f"  Python Version      : {info['python']}")
    print(f"  PyTorch Version     : {info['torch']} (CUDA: {info['cuda_version']})")
    print(f"  Selected Device     : {info['device_type'].upper()} ({info['device']})")
    if info["device_type"] == "cuda":
        print(f"  Total GPU VRAM      : {info['total_gpu_mem_mb']:.1f} MB")
        print(f"  Available GPU VRAM  : {info['available_gpu_mem_mb']:.1f} MB")
    print("=" * 68)
    return info


def reset_peak_memory_stats(device: torch.device) -> None:
    """Reset CUDA peak memory tracker prior to training or evaluation."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_stats(device: torch.device) -> Dict[str, float]:
    """Return peak GPU VRAM (MB) and current host RAM (MB)."""
    peak_gpu_mb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_gpu_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)

    process = psutil.Process()
    host_ram_mb = round(process.memory_info().rss / (1024 ** 2), 1)
    return {
        "peak_gpu_mem_mb": peak_gpu_mb,
        "peak_host_ram_mb": host_ram_mb,
    }


def auto_batch_config(
    effective_batch_size: int,
    requested_physical_batch_size: int,
    device: torch.device,
    vocab_size: int = 8000,
    trainable_params: int = 1000000,
    **kwargs,
) -> Tuple[int, int]:
    """
    Determine physical_batch_size and grad_accum_steps so effective_batch_size
    is strictly preserved even on 4 GB VRAM laptops (e.g., RTX 3050).
    """
    phys = min(effective_batch_size, requested_physical_batch_size)
    if device.type == "cuda" and torch.cuda.is_available():
        info = get_device_info(device)
        total_mb = info["total_gpu_mem_mb"]
        # On 4GB VRAM GPUs with 8k-10k vocabulary logits, use micro-batch 16 or 32
        if total_mb > 0 and total_mb <= 4600 and vocab_size >= 5000 and phys > 16:
            phys = 16
        elif total_mb > 4600 and total_mb <= 8500 and vocab_size >= 8000 and phys > 32:
            phys = 32

    while effective_batch_size % phys != 0 and phys > 1:
        phys -= 1
    accum_steps = effective_batch_size // phys
    return phys, accum_steps

