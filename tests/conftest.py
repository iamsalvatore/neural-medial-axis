from __future__ import annotations

import pytest
import torch

from neural_medial_axis.core.device import default_device, random_generator


@pytest.fixture(scope="session")
def device() -> str:
    return str(default_device())


@pytest.fixture()
def generator() -> torch.Generator:
    return random_generator(0)
