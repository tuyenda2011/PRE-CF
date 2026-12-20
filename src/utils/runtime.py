"""Hardware runtime optimization helpers: TF32, bf16 AMP detection, CPU thread budgeting, VRAM cleanup."""
from __future__ import annotations

import gc
import os
from contextlib import nullcontext

import torch


def configure_runtime(device: torch.device, max_cpu_threads: int = 8) -> dict[str, object]:
    """Configure PyTorch CPU thread pool and CUDA Tensor Core (TF32/cuDNN) flags for peak throughput."""
    cpu_total = os.cpu_count() or 4
    threads = max(1, min(int(max_cpu_threads), cpu_total))
    torch.set_num_threads(threads)

    amp_dtype: torch.dtype | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    return {
        "cpu_threads": threads,
        "cuda_tf32": bool(device.type == "cuda" and torch.cuda.is_available()),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
    }


def amp_context(device: torch.device, enabled: bool = True):
    """Return a bfloat16/float16 autocast context on CUDA, or a zero-overhead nullcontext on CPU."""
    if not enabled or device.type != "cuda" or not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def release_gpu_memory(device: torch.device | None = None) -> None:
    """Force Python GC and release cached CUDA allocator blocks between model runs."""
    gc.collect()
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.empty_cache()
