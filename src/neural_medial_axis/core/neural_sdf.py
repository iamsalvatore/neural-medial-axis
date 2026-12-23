"""The neural signed distance field: a sine-activated MLP mapping a 3D point to a distance."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .device import default_device


class SineLayer(nn.Module):
    """``x -> sin(frequency * (W x + b))`` with the initialisation of Sitzmann et al. (2020)."""

    def __init__(self, n_inputs: int, n_outputs: int, frequency: float, is_first: bool) -> None:
        super().__init__()
        self.frequency = frequency
        self.linear = nn.Linear(n_inputs, n_outputs)
        bound = 1.0 / n_inputs if is_first else math.sqrt(6.0 / n_inputs) / frequency
        nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.frequency * self.linear(x))


class SineMLP(nn.Module):
    """Fully connected network with sine activations, ``(N, 3) -> (N,)``."""

    def __init__(self, width: int = 256, depth: int = 5, frequency: float = 30.0) -> None:
        super().__init__()
        self.settings = {"width": width, "depth": depth, "frequency": frequency}
        layers = [SineLayer(3, width, frequency, is_first=True)]
        layers += [SineLayer(width, width, frequency, is_first=False) for _ in range(depth - 1)]
        output = nn.Linear(width, 1)
        bound = math.sqrt(6.0 / width) / frequency
        nn.init.uniform_(output.weight, -bound, bound)
        self.layers = nn.Sequential(*layers, output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


class NeuralSDF(nn.Module):
    """Signed distance in world units, negative inside, represented by a network.

    The network works in a normalised cube. Dividing the coordinates by ``scale`` and
    multiplying the output by it keeps the gradient at unit length.

    Parameters
    ----------
    network : nn.Module
        Maps normalised points ``(N, 3)`` to normalised distances ``(N,)``.
    center, scale :
        World position of the cube's centre, and world length of one normalised unit.
    """

    def __init__(self, network: nn.Module, center=(0.0, 0.0, 0.0), scale: float = 1.0) -> None:
        super().__init__()
        self.network = network
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    @classmethod
    def for_bounds(cls, network: nn.Module, bounds: np.ndarray, margin: float = 0.1) -> NeuralSDF:
        """Place the bounding box ``[lower, upper]`` in the cube, leaving a relative margin."""
        lower, upper = np.asarray(bounds, dtype=np.float64)
        return cls(network, (lower + upper) / 2, (1 + margin) * float((upper - lower).max()) / 2)

    @property
    def device(self) -> torch.device:
        return self.center.device

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.scale * self.network((points - self.center) / self.scale)

    @torch.no_grad()
    def value(self, points: torch.Tensor, batch_size: int = 65_536) -> torch.Tensor:
        """Signed distance at each point."""
        return torch.cat([self(batch) for batch in points.split(batch_size)])

    def value_and_gradient(
        self, points: torch.Tensor, batch_size: int = 65_536
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed distance and its spatial gradient, detached from the network parameters."""
        values, gradients = [], []
        for batch in points.split(batch_size):
            batch = batch.detach().requires_grad_(True)
            with torch.enable_grad():
                value = self(batch)
                (gradient,) = torch.autograd.grad(value.sum(), batch)
            values.append(value.detach())
            gradients.append(gradient)
        return torch.cat(values), torch.cat(gradients)

    # -- persistence -------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the weights and settings of a :class:`SineMLP` field."""
        torch.save({"network": self.network.settings, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> NeuralSDF:
        """Read a field written by :meth:`save`."""
        device = device or default_device()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        sdf = cls(SineMLP(**checkpoint["network"]))
        sdf.load_state_dict(checkpoint["state"])
        return sdf.to(device).eval()
