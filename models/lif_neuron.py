"""
models/lif_neuron.py — Leaky Integrate-and-Fire (LIF) neuron layer.

The LIF model is the simplest biologically plausible spiking neuron.
It captures two core ideas:
  1. The membrane "leaks" charge over time  → voltage decays toward rest
  2. When voltage crosses threshold → neuron fires → voltage resets

Discrete-time update (Euler method, dt = 1 ms):
  v(t+dt) = v(t) + dt/τ_m · (-(v(t) - v_rest) + I(t))

After a spike, the neuron enters a refractory period τ_ref during which
it cannot fire again (modelling the action-potential recovery phase).

Threshold Adaptation (intrinsic plasticity):
  Whenever neuron i fires: v_th[i] += θ_plus
  Every timestep:          v_th[i] decays back toward v_th_base

This gives active neurons higher thresholds, ensuring all 100 neurons
compete fairly and learn different features (diversity).
"""

import numpy as np


class LIFLayer:
    """
    A vectorised layer of N LIF neurons sharing the same parameters.

    Parameters
    ----------
    n         : int   — number of neurons
    tau_m     : float — membrane time constant (ms)
    v_th_base : float — base firing threshold (mV, dimensionless in practice)
    tau_ref   : float — refractory period (ms)
    v_reset   : float — reset potential after spike
    v_rest    : float — resting potential (leak target)
    theta_plus: float — threshold adaptation step (fires → threshold up)
    tau_theta : float — threshold decay time constant (ms, very large → slow)
    dt        : float — simulation time step (ms)
    """

    def __init__(
        self,
        n: int,
        tau_m: float      = 10.0,
        v_th_base: float  = 0.5,
        tau_ref: float    = 5.0,
        v_reset: float    = 0.0,
        v_rest: float     = 0.0,
        theta_plus: float = 0.02,
        tau_theta: float  = 1e4,
        noise_std: float  = 0.0,
        dt: float         = 1.0,
    ):
        self.n          = n
        self.tau_m      = tau_m
        self.v_th_base  = v_th_base
        self.tau_ref    = tau_ref
        self.v_reset    = v_reset
        self.v_rest     = v_rest
        self.theta_plus = theta_plus
        self.noise_std  = noise_std
        self.dt         = dt

        # Precompute decay constants (used every timestep)
        self._v_decay     = 1.0 - dt / tau_m          # ≈ exp(-dt/τ_m) for small dt/τ_m
        self._theta_decay = np.exp(-dt / tau_theta)   # very close to 1.0

        # State variables (reset before each image)
        self.v         = np.zeros(n, dtype=np.float32)  # membrane potentials
        self.theta     = np.zeros(n, dtype=np.float32)  # adaptive threshold component
        self.refrac    = np.zeros(n, dtype=np.float32)  # remaining refractory time (ms)

    # ── Public API ───────────────────────────────────────────────────────────

    @property
    def v_th(self) -> np.ndarray:
        """Effective firing threshold = base + adaptive component."""
        return self.v_th_base + self.theta

    def reset(self):
        """Reset all state variables to resting state.  Call before each image."""
        self.v[:]      = self.v_rest
        self.refrac[:] = 0.0
        # NOTE: theta is NOT reset between images — it persists across training
        #       so neurons that fired a lot retain a higher threshold, enforcing
        #       diversity across the training set.

    def step(self, I_syn: np.ndarray) -> np.ndarray:
        """
        Advance the layer by one timestep dt.

        Parameters
        ----------
        I_syn : np.ndarray, shape [n]
            Net synaptic current into each neuron at this timestep.

        Returns
        -------
        spikes : np.ndarray (bool), shape [n]
            True for each neuron that fired this timestep.
        """
        # ── Membrane potential update (LIF differential equation, Euler) ──
        #   τ_m · dv/dt = -(v - v_rest) + I
        #   Discrete: v += dt/τ_m · (-(v - v_rest) + I)
        #   Factored: v = v · (1 - dt/τ_m) + I · dt/τ_m   (v_rest = 0)
        self.v = self.v * self._v_decay + I_syn * (self.dt / self.tau_m)

        # ── Optional membrane noise (breaks symmetry in deterministic codings) ─
        if self.noise_std > 0.0:
            self.v += (self.noise_std * np.random.randn(self.n)).astype(np.float32)

        # ── Enforce refractory period ──────────────────────────────────────
        self.v[self.refrac > 0] = self.v_reset

        # ── Detect spikes ──────────────────────────────────────────────────
        spikes = (self.v >= self.v_th) & (self.refrac <= 0)

        # ── Reset fired neurons ────────────────────────────────────────────
        self.v[spikes]     = self.v_reset
        self.refrac[spikes] = self.tau_ref

        # ── Decay refractory counter ───────────────────────────────────────
        self.refrac = np.maximum(0.0, self.refrac - self.dt)

        # ── Threshold adaptation ───────────────────────────────────────────
        self.theta[spikes] += self.theta_plus          # raise threshold on fire
        self.theta          *= self._theta_decay       # slow decay back toward 0

        return spikes

    def get_state(self) -> dict:
        """Return a snapshot of current internal state (useful for visualisation)."""
        return {
            'v':      self.v.copy(),
            'v_th':   self.v_th.copy(),
            'theta':  self.theta.copy(),
            'refrac': self.refrac.copy(),
        }
