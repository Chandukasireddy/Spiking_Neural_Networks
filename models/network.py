"""
models/network.py — 2-Layer SNN with Winner-Take-All (WTA) lateral inhibition.

Architecture (from the paper, Figure 1):
  Input layer (784) ──[W: 784×100]──► Excitatory layer (100)
                                             │  one-to-one
                                        Inhibitory layer (100)
                                             │  all-to-all (except self)
                                        Excitatory layer (100) ◄── (inhibition)

Winner-Take-All mechanism
--------------------------
When excitatory neuron i fires:
  • Its paired inhibitory neuron fires immediately.
  • That inhibitory neuron sends strong inhibitory current to all OTHER
    excitatory neurons (all except i).
  → This forces neurons to compete: only the "winner(s)" fire per image,
    and each neuron learns a different feature.

Label assignment (unsupervised → supervised readout)
------------------------------------------------------
After training, we run each training image through the (frozen) network,
record which neurons fired most for each class, and assign a label to
every neuron.  During inference we sum spike-counts per class and pick
the class with the highest average.

Pruning & Quantization
-----------------------
We expose apply_pruning() and apply_quantization() methods that alter W
in place, enabling the compression experiments from the paper.
"""

import numpy as np
from models.lif_neuron import LIFLayer
from models.stdp import STDP
import config as cfg


class SNNNetwork:
    """
    Complete 2-layer SNN for unsupervised STDP learning + classification.

    Parameters
    ----------
    coding_scheme : str  — one of 'rate', 'ttfs', 'phase', 'burst'
    seed          : int  — random seed for reproducibility
    """

    def __init__(self, coding_scheme: str, seed: int = 42):
        assert coding_scheme in cfg.CODING_SCHEMES, \
            f"Unknown coding scheme '{coding_scheme}'. Choose from {cfg.CODING_SCHEMES}"

        self.coding_scheme = coding_scheme
        self.rng           = np.random.default_rng(seed)

        # ── Grab parameters for this coding scheme ──────────────────────
        p = cfg.SNN_PARAMS[coding_scheme]
        self.synapse_scale = cfg.SYNAPSE_SCALE[coding_scheme]

        # ── Synaptic weight matrix W[input, exc]: [784, 100] ─────────────
        # Initialise uniformly in [W_INIT_MIN, W_INIT_MAX]
        self.W = self.rng.uniform(
            cfg.W_INIT_MIN, cfg.W_INIT_MAX,
            size=(cfg.N_INPUT, cfg.N_EXCITATORY)
        ).astype(np.float32)

        # Mask to track which weights have been pruned (for connectivity metric)
        self.prune_mask = np.ones_like(self.W, dtype=bool)

        # ── Excitatory neuron layer ──────────────────────────────────────
        self.exc_layer = LIFLayer(
            n          = cfg.N_EXCITATORY,
            tau_m      = p['tau_m'],
            v_th_base  = p['v_th'],
            tau_ref    = cfg.TAU_REF,
            theta_plus = p['theta_plus'],
            tau_theta  = p.get('tau_theta', cfg.TAU_THETA),
            noise_std  = p.get('noise_std', 0.0),
            dt         = cfg.DT,
        )

        # ── Synaptic conductance state ───────────────────────────────────
        # g_exc[j] accumulates weighted spike contributions from input layer
        self.tau_g = p['tau_g']
        self._g_decay = np.exp(-cfg.DT / self.tau_g)
        self.g_exc = np.zeros(cfg.N_EXCITATORY, dtype=np.float32)

        # ── Inhibitory conductance for WTA ───────────────────────────────
        # g_inh[j] is raised when other excitatory neurons fire
        self.g_inh = np.zeros(cfg.N_EXCITATORY, dtype=np.float32)
        # Precompute WTA mask: inh_matrix[i,j] = 1 if i≠j (i inhibits j)
        self._inh_matrix = (1 - np.eye(cfg.N_EXCITATORY, dtype=np.float32))

        # ── STDP learning rule ───────────────────────────────────────────
        self.stdp = STDP(
            n_pre    = cfg.N_INPUT,
            n_post   = cfg.N_EXCITATORY,
            mu_plus  = p['mu_plus'],
            mu_minus = p['mu_minus'],
            tau_pre  = cfg.TAU_TRACE_PRE,
            tau_post = cfg.TAU_TRACE_POST,
            dt       = cfg.DT,
        )

        # ── Classification state ─────────────────────────────────────────
        # neuron_labels[j] = the class that neuron j fires most for
        self.neuron_labels: np.ndarray | None = None

    # ── Core simulation ──────────────────────────────────────────────────────

    def reset_state(self):
        """Reset per-image neuron state (NOT thresholds, NOT weights)."""
        self.exc_layer.reset()
        self.g_exc[:] = 0.0
        self.g_inh[:] = 0.0
        self.stdp.reset()

    def run_image(
        self,
        spike_trains:  np.ndarray,  # [T, 784] bool
        spike_weights: np.ndarray,  # [T]       float  (1.0 for rate/burst; varies for ttfs/phase)
        training: bool = True,
    ) -> dict:
        """
        Simulate the network for one image over T timesteps.

        Parameters
        ----------
        spike_trains  : bool array [T, 784] — which input neurons spike at each step
        spike_weights : float array [T]     — weight multiplier for each timestep
                                              (encodes timing/phase information)
        training      : bool — if True, apply STDP weight updates

        Returns
        -------
        dict with keys:
          'spike_count'  : int array [100] — total spikes per excitatory neuron
          'n_input_spikes': int  — total input spikes
          'n_exc_spikes'  : int  — total excitatory spikes
          'n_sops'        : int  — synaptic operations (input spikes × 100)
          'spike_history' : bool array [T, 100] — exc spike raster (for visualisation)
        """
        T = spike_trains.shape[0]
        self.reset_state()

        spike_count    = np.zeros(cfg.N_EXCITATORY, dtype=np.int32)
        spike_history  = np.zeros((T, cfg.N_EXCITATORY), dtype=bool)
        n_input_spikes = 0
        n_exc_spikes   = 0
        n_sops         = 0

        for t in range(T):
            inp_spikes = spike_trains[t]       # [784] bool
            w_t        = spike_weights[t]      # scalar — spike weight this step

            # ── 1. Update excitatory synaptic conductance ─────────────────
            # g decays each step; spikes add weighted contributions.
            # self.synapse_scale normalises the input magnitude so that
            # the raw weight-sum (~784×0.5≈392) does not overwhelm the
            # LIF threshold (~0.5), allowing WTA competition to work.
            self.g_exc *= self._g_decay
            if inp_spikes.any():
                # Synaptic current = sum_i w[i,j] * spike[i] * spike_weight(t)
                self.g_exc += (w_t * inp_spikes.astype(np.float32)) @ self.W \
                              * self.synapse_scale
                # Shape: [784] @ [784, 100] = [100]

            # ── 2. Inhibitory conductance decays each step ─────────────────
            self.g_inh *= self._g_decay

            # ── 3. Net current = excitatory − inhibitory ───────────────────
            I_net = self.g_exc - self.g_inh * (cfg.W_INH / 100.0)
            # (W_INH/100 scales inhibition to a reasonable magnitude)

            # ── 4. Advance LIF neurons ─────────────────────────────────────
            exc_fired = self.exc_layer.step(I_net)

            # ── 5. WTA lateral inhibition ──────────────────────────────────
            # Fired excitatory neurons → paired inhibitory neurons fire →
            # send inhibitory conductance to all OTHER excitatory neurons
            if exc_fired.any():
                # For each fired neuron i: add W_INH to g_inh of all j ≠ i
                # Compact form: sum over fired rows of _inh_matrix
                self.g_inh += self._inh_matrix.T @ exc_fired.astype(np.float32)
                # Each non-fired neuron gets inhibition proportional to how
                # many neurons fired this step.

            # ── 6. STDP weight update (training only) ─────────────────────
            if training:
                self.W = self.stdp.update(self.W, inp_spikes, exc_fired)
                # Re-apply prune mask to keep pruned weights at zero
                self.W *= self.prune_mask

            # ── 7. Bookkeeping ─────────────────────────────────────────────
            spike_count   += exc_fired.astype(np.int32)
            spike_history[t] = exc_fired
            n_inp         = int(inp_spikes.sum())
            n_exc         = int(exc_fired.sum())
            n_input_spikes += n_inp
            n_exc_spikes   += n_exc
            n_sops         += n_inp * cfg.N_EXCITATORY  # each inp spike → 100 synapse ops

        return {
            'spike_count':    spike_count,
            'n_input_spikes': n_input_spikes,
            'n_exc_spikes':   n_exc_spikes,
            'n_sops':         n_sops,
            'spike_history':  spike_history,
        }

    # ── Label assignment ──────────────────────────────────────────────────────

    def assign_labels(
        self,
        spike_counts: np.ndarray,  # [N_images, 100]
        true_labels:  np.ndarray,  # [N_images]
    ):
        """
        Assign each excitatory neuron the class label it fires most for.

        Parameters
        ----------
        spike_counts : array [N, 100] — spike count per neuron per image
        true_labels  : array [N]      — ground-truth labels
        """
        n_classes = cfg.N_CLASSES
        # class_rates[c, j] = mean spike count of neuron j for class c
        class_rates = np.zeros((n_classes, cfg.N_EXCITATORY), dtype=np.float32)
        class_counts = np.zeros(n_classes, dtype=np.int32)

        for c in range(n_classes):
            mask = true_labels == c
            if mask.sum() > 0:
                class_rates[c] = spike_counts[mask].mean(axis=0)
                class_counts[c] = mask.sum()

        # Each neuron gets the label of the class it fires most for
        self.neuron_labels = np.argmax(class_rates, axis=0)  # [100]

    def classify(self, spike_counts: np.ndarray) -> np.ndarray:
        """
        Predict class labels from spike counts.

        For each test image, sum the spike counts of neurons assigned to each
        class and pick the class with the highest average activity.

        Parameters
        ----------
        spike_counts : array [N, 100]

        Returns
        -------
        predictions : array [N]
        """
        assert self.neuron_labels is not None, \
            "Call assign_labels() before classify()."

        n_images  = spike_counts.shape[0]
        n_classes = cfg.N_CLASSES
        predictions = np.zeros(n_images, dtype=np.int32)

        for img_idx in range(n_images):
            counts = spike_counts[img_idx]  # [100]
            # For each class c: average spike count of neurons labelled c
            class_activity = np.zeros(n_classes)
            for c in range(n_classes):
                neurons_c = self.neuron_labels == c
                if neurons_c.sum() > 0:
                    class_activity[c] = counts[neurons_c].mean()
                else:
                    class_activity[c] = 0.0
            predictions[img_idx] = np.argmax(class_activity)

        return predictions

    # ── Compression methods ───────────────────────────────────────────────────

    def apply_pruning(self, threshold: float):
        """
        Zero out all weights with magnitude below threshold.
        Updates internal prune_mask so future STDP updates respect it.

        Returns connectivity (fraction of surviving weights).
        """
        self.prune_mask = self.W >= threshold
        self.W         *= self.prune_mask.astype(np.float32)
        connectivity    = self.prune_mask.mean()
        return float(connectivity)

    def apply_quantization(self, n_bits: int):
        """
        Quantize weights to n_bits fixed-point using stochastic rounding.

        Stochastic rounding (from paper): rounds x to floor or ceil with
        probability proportional to fractional part, ensuring unbiased updates.

        Returns mean quantization error.
        """
        if n_bits >= 16:
            return 0.0   # effectively full precision

        n_levels  = 2 ** n_bits
        precision = 1.0 / (n_levels - 1)   # step size ε

        W_scaled = self.W / precision       # scale to [0, n_levels-1]
        W_floor  = np.floor(W_scaled)
        frac     = W_scaled - W_floor       # fractional part

        # Stochastic rounding: round UP with probability = frac
        rand     = self.rng.random(self.W.shape).astype(np.float32)
        W_quant  = np.where(rand < frac, W_floor + 1.0, W_floor) * precision
        W_quant  = np.clip(W_quant, 0.0, 1.0).astype(np.float32)

        error    = float(np.mean(np.abs(self.W - W_quant)))
        self.W   = W_quant
        return error

    def get_weight_stats(self) -> dict:
        """Return statistics about current weight matrix."""
        return {
            'mean':        float(self.W.mean()),
            'std':         float(self.W.std()),
            'min':         float(self.W.min()),
            'max':         float(self.W.max()),
            'connectivity': float(self.prune_mask.mean()),
            'n_nonzero':   int((self.W > 0).sum()),
        }

    def save_weights(self, path: str):
        np.save(path, self.W)

    def load_weights(self, path: str):
        self.W = np.load(path).astype(np.float32)
        self.prune_mask = self.W > 0
