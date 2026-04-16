"""
coding/base.py — Abstract base class for all neural coding schemes.

Every coding scheme must implement encode_image(), which converts a single
normalised image pixel array into:
  • spike_trains  [T, 784] bool  — which neurons fire at each timestep
  • spike_weights [T]      float — weight multiplier for each timestep
                                   (captures timing/phase information for TTFS/phase)

Spike weight is 1.0 for rate and burst coding (information is in spike count),
and varies for TTFS (information is in TIMING of first spike) and phase (each
bit position has a different significance weight).
"""

import numpy as np
from abc import ABC, abstractmethod
import config as cfg


class CodingScheme(ABC):
    """Abstract base for neural coding schemes."""

    name: str = "base"

    def __init__(self, dt: float = cfg.DT):
        self.dt = dt

    @abstractmethod
    def encode_image(
        self,
        image:   np.ndarray,   # [784] float32, pixel values in [0, 1]
        T_steps: int,           # number of simulation timesteps
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Encode a single image into spike trains.

        Returns
        -------
        spike_trains  : bool  array [T_steps, 784]
        spike_weights : float array [T_steps]       (time-varying weight)
        """
        ...

    def get_spike_count(self, image: np.ndarray, T_steps: int) -> int:
        """Return total spike count for an image (useful for benchmarking)."""
        trains, _ = self.encode_image(image, T_steps)
        return int(trains.sum())

    @property
    def train_latency_ms(self) -> int:
        """Optimal training window in ms (from the paper)."""
        return cfg.TRAIN_LATENCY[self.name]

    @property
    def infer_latency_ms(self) -> int:
        """Optimal inference window in ms (from the paper)."""
        return cfg.INFER_LATENCY[self.name]

    def train_steps(self) -> int:
        return int(self.train_latency_ms / self.dt)

    def infer_steps(self) -> int:
        return int(self.infer_latency_ms / self.dt)
