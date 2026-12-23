"""Captures a figure frame by frame and writes it as a GIF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from .style import INK


class Film:
    """Frames of one figure with a caption below its panels."""

    def __init__(self, figure: Figure) -> None:
        self._figure = figure
        self._caption = figure.text(0.5, 0.04, "", ha="center", fontsize=15, color=INK)
        self._frames: list[Image.Image] = []
        self._durations: list[int] = []

    def capture(self, caption: str, milliseconds: int) -> None:
        """Add the current state as a frame."""
        self._caption.set_text(caption)
        self._figure.canvas.draw()
        pixels = np.asarray(self._figure.canvas.buffer_rgba())
        self._frames.append(Image.fromarray(pixels).convert("RGB"))
        self._durations.append(milliseconds)

    def hold(self, milliseconds: int) -> None:
        """Show the latest frame for longer."""
        self._durations[-1] = milliseconds

    def write(self, path: str | Path) -> None:
        """Write the GIF with one palette for all frames, taken from an early and the last one."""
        plt.close(self._figure)
        width, height = self._frames[-1].size
        sample = Image.new("RGB", (width, 2 * height))
        sample.paste(self._frames[len(self._frames) // 3], (0, 0))
        sample.paste(self._frames[-1], (0, height))
        palette = sample.quantize(colors=255, kmeans=3)
        images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self._frames]
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=self._durations, loop=0
        )
