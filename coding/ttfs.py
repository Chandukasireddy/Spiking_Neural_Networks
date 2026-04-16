"""
coding/ttfs.py — Time-To-First-Spike (TTFS) Coding

How it works
------------
Information is encoded in WHEN the first spike occurs, not how many spikes.

An exponentially decaying threshold P_th(t) = θ₀ · exp(-t/τ_th) starts high
and falls over time.  Neuron i fires the FIRST time its pixel value exceeds
the threshold:

  fire at t* = τ_th · ln(θ₀ / pixel_i)

  → Bright pixel (high intensity): P_th hits pixel_i early → early spike
  → Dark  pixel (low  intensity):  P_th must fall longer  → late  spike
  → Black pixel (zero):            P_th never hits zero   → no spike

Spike weight (decoding the timing)
------------------------------------
Once a neuron fires at time t*, it contributes to postsynaptic neurons with a
weight that decreases the later it fires:

  w_s(t*) = exp(-t*/τ_s)

Early-firing neurons (bright pixels) carry MORE information (higher weight).
This converts the timing back into magnitude — the postsynaptic neurons see
larger PSPs from early-firing presynaptic inputs.

Why is this fast?
-----------------
Each neuron fires AT MOST ONCE per image → very sparse communication.
Only 20ms is needed (vs 80ms for rate coding).

Key numbers from the paper (Table 3):
  • Accuracy on MNIST: 88.57%  ← BEST
  • Effective training latency: 80ms  (4× lower than rate)
  • Input spikes per image: only ~166 in 20ms window (vs 689 for rate)
  • SOPs: 3.5× fewer than rate coding
"""

import numpy as np
from coding.base import CodingScheme
import config as cfg


class TTFSCoding(CodingScheme):
    """
    Time-To-First-Spike coding via exponentially decaying threshold.

    Parameters
    ----------
    tau_th : float — threshold decay time constant (ms)
    tau_s  : float — spike weight decay time constant (ms)
    theta0 : float — initial threshold value
    """

    name = "ttfs"

    def __init__(
        self,
        tau_th: float = None,
        tau_s:  float = None,
        theta0: float = None,
        dt:     float = cfg.DT,
    ):
        super().__init__(dt)
        p = cfg.CODING_PARAMS['ttfs']
        self.tau_th = tau_th if tau_th is not None else p['tau_th']
        self.tau_s  = tau_s  if tau_s  is not None else p['tau_s']
        self.theta0 = theta0 if theta0 is not None else p['theta0']

    def encode_image(
        self,
        image:   np.ndarray,  # [784], values in [0, 1]
        T_steps: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate first-spike patterns and associated spike weights.

        Algorithm
        ---------
        1. Compute decaying threshold at each timestep:
             P_th[t] = θ₀ · exp(-t·dt / τ_th)

        2. For each neuron i: find first t where pixel[i] > P_th[t]
           → fire exactly once at that step, inhibit further spikes

        3. Compute spike weight at that step:
             w_s[t] = exp(-t·dt / τ_s)

        Returns spike_trains [T, 784] and spike_weights [T].
        spike_weights[t] is the weight multiplier for ALL spikes at timestep t.
        """
        n_neurons = len(image)

        # ── Precompute threshold profile ──────────────────────────────────
        times  = np.arange(T_steps, dtype=np.float32) * self.dt  # [T] in ms
        P_th   = self.theta0 * np.exp(-times / self.tau_th)       # [T] decaying

        # ── Spike weights (used in postsynaptic decoding, eq. 2 in paper) ─
        spike_weights = np.exp(-times / self.tau_s).astype(np.float32)  # [T]

        # ── For each neuron, find its first-spike time ────────────────────
        # fired_yet[i] = True once neuron i has fired (prevents multiple spikes)
        spike_trains = np.zeros((T_steps, n_neurons), dtype=bool)
        fired_yet    = np.zeros(n_neurons, dtype=bool)

        for t in range(T_steps):
            threshold_now = P_th[t]
            # Neuron i fires if pixel[i] > P_th[t] AND it hasn't fired yet
            fires = (image > threshold_now) & (~fired_yet)
            spike_trains[t, fires] = True
            fired_yet |= fires   # mark as fired — won't fire again

            # Early exit: once all active neurons have fired
            # (pixels <= some tiny value will never exceed threshold anyway)
            if fired_yet[image > 1e-4].all():
                break

        return spike_trains, spike_weights

    def get_spike_times(self, image: np.ndarray, T_steps: int) -> np.ndarray:
        """
        Convenience: return first-spike time for each neuron (in ms).
        Returns np.inf for neurons that never fire.
        """
        trains, _ = self.encode_image(image, T_steps)
        spike_times = np.full(len(image), np.inf, dtype=np.float32)
        for t in range(T_steps):
            newly_fired = trains[t] & (spike_times == np.inf)
            spike_times[newly_fired] = t * self.dt
        return spike_times


# ─── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    test_image = np.array([0.9, 0.7, 0.5, 0.3, 0.1, 0.0] * 130 + [0.9, 0.7, 0.5, 0.7], dtype=np.float32)
    test_image = test_image[:784]

    coder = TTFSCoding()
    trains, weights = coder.encode_image(test_image, T_steps=20)

    print(f"Total spikes   : {trains.sum()} (one per active neuron)")
    print(f"Active neurons : {trains.any(axis=0).sum()} / 784")
    print(f"Spike weights  : {weights}")

    # Show that brighter pixels fire earlier
    spike_times = coder.get_spike_times(test_image, T_steps=20)
    print("\nSample spike times (ms):")
    for px, t in zip([0.9, 0.7, 0.5, 0.3, 0.1], spike_times[:5]):
        print(f"  pixel={px:.1f}  → spike at t={t:.1f}ms  weight={np.exp(-t/15):.3f}")
