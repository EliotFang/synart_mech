"""Platform guards for multi-process runs; single-process paths need no backend."""
from __future__ import annotations

import platform


def resolve_distributed_backend(device_type: str, requested: str | None = None) -> str:
    """Check support before group initialization, without changing the device."""
    import torch.distributed as dist

    if platform.system() == "Windows" and device_type == "cuda":
        raise RuntimeError(
            "Native Windows CUDA multi-GPU runs are not supported by synart_mech. "
            "Use Linux for CUDA DDP, or use a single GPU on Windows; "
            "do not change a resumed checkpoint's world size to bypass this check."
        )
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not provide torch.distributed")
    backend = requested or ("nccl" if device_type == "cuda" else "gloo")
    available = {"nccl": dist.is_nccl_available, "gloo": dist.is_gloo_available}
    if backend in available and not available[backend]():
        raise RuntimeError(f"This PyTorch build does not provide the requested {backend} backend")
    return backend
