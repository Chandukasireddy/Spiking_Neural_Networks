"""
coding/burst.py — Burst Coding

How it works
------------
Instead of single spikes, neurons fire a BURST of multiple spikes.
The burst encodes pixel intensity in two complementary ways:
  1. Number of spikes (N_s)  : more spikes → brighter pixel
  2. Inter-spike interval (ISI): shorter gaps → brighter pixel

For pixel p ∈ [0, 1]:
  N_s  = ⌈N_max · p⌉                           (eq. implied in paper)
  ISI  = ⌈-(T_max - T_min) · p + T_max⌉  if N_s > 1   (paper eq. 3)
       = T_max                             if N_s = 1

Parameters (Table 2):
  N_max = 5   (biological max: >5 spikes per burst is rare)
  T_max = 10ms (= full training window, so isolated spikes spread out)
  T_min = 2ms (= minimum biologically realistic ISI)

Example burst shapes:
  pixel=1.0  → N_s=5, ISI=2ms  → spikes at 0,2,4,6,8 ms (rapid burst)
  pixel=0.5  → N_s=3, ISI=6ms  → spikes at 0,6,12 ms
  pixel=0.1  → N_s=1, ISI=10ms → single spike at t=0

Reliability advantage
---------------------
A single spike may be lost; a burst of 5 spikes almost certainly
gets through.  This gives burst coding HIGH hardware fault tolerance.

Key numbers from the paper (Table 3):
  • Accuracy on MNIST: 88.39%  ← tied for 2nd best (just behind TTFS)
  • Fastest TRAINING convergence of all schemes
  • Best network compression (pruning + quantization)
  • Best hardware fault tolerance
"""

import numpy as np
from coding.base import CodingScheme
import config as cfg


class BurstCoding(CodingScheme):
    """
    Burst coding: pixel → number of spikes + inter-spike interval.

    Parameters
    ----------
    n_max : int   — maximum number of spikes per burst
    t_max : float — maximum ISI (ms)
    t_min : float — minimum ISI (ms)
    """

    name = "burst"

    def __init__(
        self,
        n_max: int   = None,
        t_max: float = None,
        t_min: float = None,
        dt:    float = cfg.DT,
    ):
        super().__init__(dt)
        p = cfg.CODING_PARAMS['burst']
        self.n_max = n_max if n_max is not None else p['n_max']
        self.t_max = t_max if t_max is not None else p['t_max']
        self.t_min = t_min if t_min is not None else p['t_min']

    def _compute_burst(self, pixel: float) -> list[int]:
        """
        Compute burst spike times (in timestep indices) for one pixel.

        Returns a list of integer timesteps (0-indexed) at which a spike occurs.
        Empty list if pixel ≈ 0.
        """
        if pixel < 1e-6:
            return []

        # Number of spikes: N_s = ceil(N_max * pixel)
        n_s = int(np.ceil(self.n_max * pixel))
        n_s = max(1, min(n_s, self.n_max))  # clamp to [1, N_max]

        if n_s == 1:
            # Single spike at the start of the window
            isi = int(self.t_max)
        else:
            # ISI = ceil(-(T_max - T_min) * pixel + T_max)   [paper eq. 3]
            isi_raw = -(self.t_max - self.t_min) * pixel + self.t_max
            isi = max(int(np.ceil(isi_raw)), int(self.t_min))

        # Spike times: 0, ISI, 2*ISI, ... (N_s-1)*ISI
        spike_steps = []
        for k in range(n_s):
            step = int(k * isi / self.dt)
            spike_steps.append(step)

        return spike_steps

    def encode_image(
        self,
        image:   np.ndarray,  # [784], values in [0, 1]
        T_steps: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate burst spike trains for each pixel.

        Returns spike_trains [T_steps, 784] and spike_weights [T_steps] (all 1.0).
        Burst coding uses uniform spike weight — information is in count + ISI,
        not in timing relative to a reference signal.
        """
        n_neurons    = len(image)
        spike_trains = np.zeros((T_steps, n_neurons), dtype=bool)

        # For each neuron, place its burst spikes into spike_trains
        for i, pixel in enumerate(image):
            spike_steps = self._compute_burst(float(pixel))
            for step in spike_steps:
                if step < T_steps:
                    spike_trains[step, i] = True

        # Uniform spike weight for burst coding
        spike_weights = np.ones(T_steps, dtype=np.float32)

        return spike_trains, spike_weights

    def encode_image_fast(
        self,
        image:   np.ndarray,  # [784], values in [0, 1]
        T_steps: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorised encoding (faster for large batches).

        Uses numpy broadcasting to avoid the Python for loop over neurons.
        """
        n_neurons = len(image)

        # Clamp pixel to [0, 1]
        p = np.clip(image, 0.0, 1.0).astype(np.float32)

        # Number of spikes per neuron: [784]
        n_s = np.ceil(self.n_max * p).astype(np.int32)
        n_s = np.clip(n_s, 0, self.n_max)

        # ISI per neuron: [784]
        isi_raw = -(self.t_max - self.t_min) * p + self.t_max
        isi     = np.where(n_s > 1,
                           np.maximum(np.ceil(isi_raw).astype(np.int32), int(self.t_min)),
                           int(self.t_max)).astype(np.int32)

        spike_trains = np.zeros((T_steps, n_neurons), dtype=bool)

        for k in range(self.n_max):
            # spike step for the k-th spike in each burst
            steps_k = (k * isi / self.dt).astype(np.int32)   # [784]
            active  = (k < n_s) & (steps_k < T_steps)        # [784] bool
            valid_neurons = np.where(active)[0]
            valid_steps   = steps_k[active]
            spike_trains[valid_steps, valid_neurons] = True

        spike_weights = np.ones(T_steps, dtype=np.float32)
        return spike_trains, spike_weights

    # Use the fast version by default
    encode_image = encode_image_fast   # type: ignore


# ─── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    coder = BurstCoding()

    print("Burst encoding examples:")
    print(f"{'Pixel':>8} {'N_spikes':>10} {'ISI(ms)':>10} {'Spike_steps':>30}")
    print("-" * 62)
    for px in [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]:
        steps = coder._compute_burst(px)
        n_s   = len(steps)
        isi   = (steps[1] - steps[0]) if n_s > 1 else int(coder.t_max)
        print(f"{px:>8.1f} {n_s:>10d} {isi:>10d} {str(steps):>30}")

    # Full image test
    test_image = np.random.rand(784).astype(np.float32)
    trains, weights = coder.encode_image(test_image, T_steps=20)
    print(f"\nFull image test:")
    print(f"  Total spikes : {trains.sum()}")
    print(f"  Neurons with spikes: {trains.any(axis=0).sum()} / 784")
