"""What the tracer and the skeleton need to know about a shape."""

from __future__ import annotations

from typing import Protocol

import torch


class DistanceField(Protocol):
    """Signed distance to a solid, negative inside.

    Both the neural SDF and the exact distance of a mesh have this interface, so every step after
    the training runs on either of them.
    """

    @property
    def device(self) -> torch.device:
        """Where the field expects its query points."""

    def value(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance ``(N,)`` at points ``(N, 3)``."""

    def value_and_gradient(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed distance ``(N,)`` and its spatial gradient ``(N, 3)``."""
