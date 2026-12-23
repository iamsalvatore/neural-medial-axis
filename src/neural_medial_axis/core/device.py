"""The hardware the computation runs on. This is the only module that knows about it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


def default_device() -> torch.device:
    """The GPU PyTorch finds, whoever made it, or else the processor."""
    return torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")


def random_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Random numbers; those drawn on the processor are the same on every machine."""
    return torch.Generator(device).manual_seed(seed)


@contextmanager
def fast_matrix_products() -> Iterator[None]:
    """Allow reduced-precision matrix products on GPUs that have them.

    They make the training a third faster at the same final accuracy.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)
