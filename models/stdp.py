"""
models/stdp.py — Spike-Timing-Dependent Plasticity (STDP) learning rule.

STDP is the brain's Hebbian learning algorithm:
  "Neurons that fire together, wire together"
  — but with a crucial TIMING component.

Paper equation (1):
  Δw_ij = { +μ+ · w_ij · (1 - w_ij)   if t_pre - t_post < 0  (pre BEFORE post → potentiation)
           { -μ- · w_ij · (1 - w_ij)   if t_pre - t_post > 0  (pre AFTER  post → depression)

  where w_ij is the weight from presynaptic neuron j to postsynaptic neuron i.

The multiplicative factor w(1-w) keeps weights bounded in [0, 1] and slows
changes near the boundaries — this is "soft" weight bounding.

Trace-based implementation
--------------------------
Instead of comparing exact spike times, we use eligibility traces:
  • trace_pre[j]  : incremented when pre-neuron j fires, decays otherwise
  • trace_post[i] : incremented when post-neuron i fires, decays otherwise

Weight updates:
  • At a POST-synaptic spike:  Δw += μ+ · w(1-w) · trace_pre   (pre was recent → LTP)
  • At a PRE-synaptic  spike:  Δw -= μ- · w(1-w) · trace_post  (post was recent → LTD)

Notation in our code
---------------------
W[i, j] = weight from INPUT neuron i to EXCITATORY neuron j   (shape [784, 100])
"""

import numpy as np


class STDP:
    """
    Manages STDP traces and computes weight updates for one W matrix.

    Parameters
    ----------
    n_pre     : int   — number of pre-synaptic neurons  (784 for input layer)
    n_post    : int   — number of post-synaptic neurons (100 excitatory)
    mu_plus   : float — potentiation learning rate
    mu_minus  : float — depression learning rate
    tau_pre   : float — pre-synaptic trace decay constant  (ms)
    tau_post  : float — post-synaptic trace decay constant (ms)
    dt        : float — simulation timestep (ms)
    """

    def __init__(
        self,
        n_pre:   int,
        n_post:  int,
        mu_plus:  float = 0.02,
        mu_minus: float = 0.002,
        tau_pre:  float = 20.0,
        tau_post: float = 20.0,
        dt:       float = 1.0,
    ):
        self.mu_plus   = mu_plus
        self.mu_minus  = mu_minus
        self.n_pre     = n_pre
        self.n_post    = n_post

        # Precompute decay factors
        self._pre_decay  = np.exp(-dt / tau_pre)
        self._post_decay = np.exp(-dt / tau_post)

        # Eligibility traces
        self.trace_pre  = np.zeros(n_pre,  dtype=np.float32)
        self.trace_post = np.zeros(n_post, dtype=np.float32)

    def reset(self):
        """Zero out traces.  Call before each new training image."""
        self.trace_pre[:]  = 0.0
        self.trace_post[:] = 0.0

    def update(
        self,
        W:            np.ndarray,
        pre_spikes:   np.ndarray,
        post_spikes:  np.ndarray,
    ) -> np.ndarray:
        """
        Update eligibility traces and apply STDP weight changes.

        Call once per simulation timestep AFTER the neuron step.

        Parameters
        ----------
        W           : np.ndarray, shape [n_pre, n_post] — current weights (modified in place)
        pre_spikes  : np.ndarray (bool), shape [n_pre]  — input spikes this timestep
        post_spikes : np.ndarray (bool), shape [n_post] — excitatory spikes this timestep

        Returns
        -------
        W : updated weight matrix (same object, also modified in place)
        """
        # ── 1. Decay traces ────────────────────────────────────────────────
        self.trace_pre  *= self._pre_decay
        self.trace_post *= self._post_decay

        # ── 2. Update traces for this timestep's spikes ────────────────────
        self.trace_pre[pre_spikes]   += 1.0
        self.trace_post[post_spikes] += 1.0

        # ── 3. Potentiation (LTP) — fired post-neuron rewards recent pre ───
        #   Applied AT each post-synaptic spike
        #   For every fired post-neuron j, update W[:, j] using trace_pre
        #   Δw[i, j] += μ+ · w[i,j] · (1 - w[i,j]) · trace_pre[i]
        if post_spikes.any():
            dw_pot = (
                self.mu_plus
                * W[:, post_spikes]
                * (1.0 - W[:, post_spikes])
                * self.trace_pre[:, np.newaxis]   # broadcast over post dimension
            )
            W[:, post_spikes] += dw_pot

        # ── 4. Depression (LTD) — fired pre-neuron penalises recent post ───
        #   Applied AT each pre-synaptic spike
        #   For every fired pre-neuron i, update W[i, :] using trace_post
        #   Δw[i, j] -= μ- · w[i,j] · (1 - w[i,j]) · trace_post[j]
        if pre_spikes.any():
            dw_dep = (
                self.mu_minus
                * W[pre_spikes, :]
                * (1.0 - W[pre_spikes, :])
                * self.trace_post[np.newaxis, :]  # broadcast over pre dimension
            )
            W[pre_spikes, :] -= dw_dep

        # ── 5. Clip weights to valid range [0, 1] ─────────────────────────
        np.clip(W, 0.0, 1.0, out=W)

        return W
