"""
coding/phase.py — Phase Coding

How it works
------------
Each pixel (0–255 integer) is converted to its 8-bit BINARY REPRESENTATION.
Each bit position corresponds to a time PHASE within a periodic 8-step cycle.

  pixel = 5 = 0b00000101 → bits: [0,0,0,0,0,1,0,1]
  At phase 7 (bit 1 from right): neuron fires (bit=1)
  At phase 8 (bit 0 from right, LSB): neuron fires (bit=1)

The SIGNIFICANCE of each spike is encoded in its weight:
  w_s(t) = 2^(-(1 + mod(t-1, 8)))

  Phase 1 (MSB): w = 2^(-1) = 0.5   ← most significant, highest weight
  Phase 2:       w = 2^(-2) = 0.25
  …
  Phase 8 (LSB): w = 2^(-8) ≈ 0.004 ← least significant, lowest weight

This is essentially binary-to-temporal conversion: the pixel's VALUE is
"read out" by summing the weighted spikes across phases.

Intuition
---------
Imagine a binary clock — each bit ticks at a different frequency, and
the combination of ticks encodes the time (= pixel value).

Strongest feature: phase coding is extremely resilient to input noise.
Why? Small noise corrupts only the least-significant bits (low-weight phases),
while the most-significant bits (high-weight phases) remain correct.

Key numbers from the paper (Table 3):
  • Accuracy on MNIST: 88.18%
  • Input spikes per image: MOST of all schemes — 20,325 in 100ms
    (every pixel generates up to 8 spikes per period!)
  • Best noise resilience of all 4 schemes
"""

import numpy as np
from coding.base import CodingScheme
import config as cfg


class PhaseCoding(CodingScheme):
    """
    Phase coding: pixel → 8-bit binary → periodic spike pattern with bit-weighted significance.

    Parameters
    ----------
    n_phases : int — number of phases per period (= bit depth, default 8)
    """

    name = "phase"

    def __init__(self, n_phases: int = None, dt: float = cfg.DT):
        super().__init__(dt)
        self.n_phases = n_phases if n_phases is not None else \
                        cfg.CODING_PARAMS['phase']['n_phases']

        # Precompute bit-extraction masks: bits[k] extracts bit position k
        # bit 0 = MSB (highest weight), bit 7 = LSB (lowest weight)
        self._bit_masks = np.array(
            [2 ** (self.n_phases - 1 - k) for k in range(self.n_phases)],
            dtype=np.int32
        )

        # Precompute spike weights per phase position
        # w_s(phase n) = 2^(-(n+1)), n=0..7
        # At timestep t (1-indexed): phase = mod(t-1, n_phases)
        # w_s = 2^(-(1 + phase))
        self._phase_weights = np.array(
            [2.0 ** (-(1 + n)) for n in range(self.n_phases)],
            dtype=np.float32
        )

    def _pixel_to_bits(self, image_255: np.ndarray) -> np.ndarray:
        """
        Convert [784] pixel values in 0-255 to [n_phases, 784] bit matrix.
        bit_matrix[k, i] = 1 if bit k of pixel i is set, else 0.
        """
        img_int = (image_255 * 255).astype(np.int32)  # [784] int 0-255
        # Extract each bit
        bit_matrix = np.zeros((self.n_phases, len(image_255)), dtype=bool)
        for k in range(self.n_phases):
            bit_matrix[k] = (img_int & self._bit_masks[k]) > 0
        return bit_matrix  # [8, 784] bool

    def encode_image(
        self,
        image:   np.ndarray,  # [784], values in [0, 1]
        T_steps: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate periodic phase-coded spike trains.

        At each timestep t, the phase is: phase = mod(t, n_phases)
        Neuron i fires if bit[phase][i] == 1.

        The corresponding spike weight is: w_s = 2^(-(phase+1))
        """
        n_neurons = len(image)

        # Convert pixel values to 8-bit binary representation
        bit_matrix = self._pixel_to_bits(image)  # [8, 784]

        # Build spike trains [T_steps, 784]
        spike_trains  = np.zeros((T_steps, n_neurons), dtype=bool)
        spike_weights = np.zeros(T_steps, dtype=np.float32)

        for t in range(T_steps):
            phase = t % self.n_phases            # 0, 1, 2, …, 7, 0, 1, …
            spike_trains[t]  = bit_matrix[phase] # fire if that bit is set
            spike_weights[t] = self._phase_weights[phase]

        return spike_trains, spike_weights

    def decode_pixel_value(self, weighted_spike_sum: float) -> float:
        """
        Show how weighted spikes reconstruct the original pixel.
        (For educational/verification purposes.)
        sum_{phase=0}^{7} bit[phase] * 2^(-(phase+1)) ≈ pixel / 256
        """
        return weighted_spike_sum


# ─── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    coder = PhaseCoding()

    # Test with pixel value 200 (= 0b11001000)
    test_pixel = 200 / 255.0
    test_image = np.full(784, test_pixel, dtype=np.float32)
    # Place one different pixel
    test_image[0] = 100 / 255.0   # = 0b01100100

    trains, weights = coder.encode_image(test_image, T_steps=24)  # 3 full periods

    print(f"Pixel 200/255 binary: {bin(200)}")
    print(f"Pixel 100/255 binary: {bin(100)}")
    print(f"Total spikes : {trains.sum()}")
    print()
    for t in range(8):
        phase = t % 8
        print(f"  t={t} phase={phase}: weight={weights[t]:.4f} | "
              f"neuron-0 fires={'YES' if trains[t, 0] else 'no'} | "
              f"neuron-1 fires={'YES' if trains[t, 1] else 'no'}")

    # Verify reconstruction
    for idx, px_val in [(0, 200), (1, 100)]:
        total = sum(trains[t, idx] * weights[t] for t in range(8))
        print(f"\n  Weighted sum for pixel {px_val}: {total:.4f}")
        print(f"  Expected (px/256)          : {px_val/256:.4f}")
