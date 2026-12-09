"""Resolve retarget device names for CUDA, Intel XPU, or CPU."""

import torch


def resolve_device(name: str | None = None) -> torch.device:
    """Return a ``torch.device``; ``None`` or ``"auto"`` picks CUDA, then XPU, then CPU at index 0."""
    if name in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            return torch.device("xpu:0")
        return torch.device("cpu")

    device = torch.device(name)
    if device.type == "cpu":
        return device
    backend = getattr(torch, device.type, None)
    if backend is None or not backend.is_available():
        raise RuntimeError(f"device {name!r} requested but torch has no usable {device.type} backend")
    return device
