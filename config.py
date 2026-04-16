"""
config.py — Central configuration for SNN Neural Coding simulation.

All parameters are taken directly from:
  Guo et al. (2021) "Neural Coding in Spiking Neural Networks:
  A Comparative Study for Robust Neuromorphic Systems"
  Tables 1 & 2, and text descriptions.

Units: time in ms, potential in mV (though treated as dimensionless scalars
       in our simplified implementation).
"""

# ─────────────────────────────────────────────
#  Network Architecture
# ─────────────────────────────────────────────
N_INPUT      = 784   # 28×28 MNIST pixels → 784 input neurons
N_EXCITATORY = 100   # excitatory neurons in processing layer
N_INHIBITORY = 100   # one inhibitory neuron per excitatory (WTA)
N_CLASSES    = 10    # digits 0-9

# ─────────────────────────────────────────────
#  Simulation Time-Step
# ─────────────────────────────────────────────
DT = 1.0  # ms — discrete time step

# ─────────────────────────────────────────────
#  LIF Neuron & STDP Parameters  (Table 1)
#
#  v_th    : firing threshold (mV)
#  tau_m   : membrane time constant (ms)
#  tau_g   : synaptic conductance time constant (ms)
#  mu_plus : STDP potentiation learning rate
#  mu_minus: STDP depression learning rate
#  theta_plus: threshold adaptation increment (mV)
# ─────────────────────────────────────────────
SNN_PARAMS = {
    'rate': {
        'tau_m':      10.0,
        'v_th':        0.6,
        'tau_g':      30.0,
        'mu_plus':    0.02,
        'mu_minus':   0.002,
        'theta_plus': 0.008,
        'tau_theta':  10000.0,
        'noise_std':  0.0,    # rate coding is stochastic — no noise needed
    },
    'ttfs': {
        'tau_m':      10.0,
        'v_th':        0.5,
        'tau_g':      10.0,
        'mu_plus':    0.09,
        'mu_minus':   0.0004,
        'theta_plus': 0.04,
        'tau_theta':   200.0,
        'noise_std':  0.02,   # breaks symmetry in deterministic TTFS encoding
    },
    'phase': {
        'tau_m':      10.0,
        'v_th':        0.8,
        'tau_g':      30.0,
        'mu_plus':    0.004,
        'mu_minus':   0.006,
        'theta_plus': 0.008,
        'tau_theta':   500.0,
        'noise_std':  0.03,   # breaks symmetry in deterministic phase encoding
    },
    'burst': {
        'tau_m':      10.0,
        'v_th':        0.4,
        'tau_g':      30.0,
        'mu_plus':    0.07,
        'mu_minus':   0.001,
        'theta_plus': 0.005,
        'tau_theta':  1000.0,
        'noise_std':  0.02,   # breaks symmetry in deterministic burst encoding
    },
}

# ─────────────────────────────────────────────
#  Coding Scheme Parameters  (Table 2)
# ─────────────────────────────────────────────
CODING_PARAMS = {
    'rate': {
        'lam': 4,          # scaling factor λ; rate = pixel / lam  (Hz)
    },
    'ttfs': {
        'tau_th': 6.0,     # threshold decay time constant (ms)
        'tau_s':  15.0,    # spike-weight decay time constant (ms)
        'theta0': 1.0,     # initial threshold value
    },
    'phase': {
        'n_phases': 8,     # 8-bit binary representation → 8 phases
    },
    'burst': {
        't_max':  10.0,    # maximum ISI (ms)
        't_min':   2.0,    # minimum ISI (ms)
        'n_max':   5,      # maximum number of spikes per burst
    },
}

# ─────────────────────────────────────────────
#  Optimal Training / Inference Latency (ms)
#  From Table 3 (per image latency)
# ─────────────────────────────────────────────
TRAIN_LATENCY = {
    'rate':  80,
    'ttfs':  20,
    'phase': 30,
    'burst': 20,
}
INFER_LATENCY = {
    'rate':  150,
    'ttfs':   20,
    'phase':  30,
    'burst':  30,
}

# ─────────────────────────────────────────────
#  Training Hyper-parameters
# ─────────────────────────────────────────────
N_EPOCHS        = 10    # maximum epochs (paper uses 10)
N_TRAIN         = 60000 # full MNIST training set
N_TEST          = 10000 # full MNIST test set
FAST_TRAIN      = 3000  # "demo mode" — fewer images for speed

# Threshold adaptation decay — NOTE: each scheme now has its own tau_theta
# inside SNN_PARAMS, calibrated so theta_ss = theta_plus*tau_theta/T stays
# below v_max for that scheme.  This global constant is kept as a fallback
# only; SNNNetwork reads p['tau_theta'] directly.
TAU_THETA       = 10000.0  # ms  (paper default; overridden per-scheme via SNN_PARAMS)

# Refractory period (ms)
TAU_REF         = 5.0

# Inhibitory weight for WTA lateral inhibition
W_INH           = 120.0

# STDP trace time constants (ms)
TAU_TRACE_PRE   = 20.0
TAU_TRACE_POST  = 20.0

# Weight initialization range [w_min, w_max]
W_INIT_MIN      = 0.3
W_INIT_MAX      = 0.7

# ─────────────────────────────────────────────
#  Synaptic Input Scale  (critical for WTA)
#
#  Scales the synaptic current INTO each excitatory neuron.
#  Without this, raw weight sums (up to 784 * 0.7 ≈ 550) far exceed
#  the LIF threshold (~0.5), so ALL neurons fire simultaneously and
#  WTA cannot select winners.
#
#  Values are calibrated per scheme so that:
#   - Average-weight neuron fires after ~T/2 steps (not immediately)
#   - Max-weight specialist fires a few steps earlier (becomes winner)
#   - WTA inhibition then suppresses the remaining neurons
#
#  Formula used: SCALE ≈ v_th / (peak_input_rate × avg_weight × tau_g)
# ─────────────────────────────────────────────
SYNAPSE_SCALE = {
    'rate':  0.003,   # calibrated: avg ~10 distinct exc neurons fire per image
    'ttfs':  0.030,   # increased from 0.021: gives v_max ≈ 0.7 > v_th after theta_adapt
    'phase': 0.009,   # calibrated: avg ~13 distinct exc neurons fire per image
    'burst': 0.0022,  # calibrated: avg ~7 distinct exc neurons fire per image
}

# ─────────────────────────────────────────────
#  Noise Experiment Parameters
# ─────────────────────────────────────────────
AWGN_STD        = 0.3   # Gaussian noise std (normalised pixel 0-1)
BLUR_SIGMA      = 1.5   # Gaussian blur sigma (pixels)
RAWGN_STD       = 0.2   # Reduced-contrast AWGN std

# ─────────────────────────────────────────────
#  Pruning Parameters
# ─────────────────────────────────────────────
PRUNE_THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# ─────────────────────────────────────────────
#  Quantization Parameters
# ─────────────────────────────────────────────
QUANT_BIT_WIDTHS = [1, 2, 4, 6, 8, 10, 12, 16]

# ─────────────────────────────────────────────
#  Output Paths
# ─────────────────────────────────────────────
PLOT_DIR  = "outputs/plots"
LOG_DIR   = "outputs/logs"

# ─────────────────────────────────────────────
#  Supported Coding Schemes
# ─────────────────────────────────────────────
CODING_SCHEMES = ['rate', 'ttfs', 'phase', 'burst']
SCHEME_COLORS  = {
    'rate':  '#2196F3',   # blue
    'ttfs':  '#F44336',   # red
    'phase': '#4CAF50',   # green
    'burst': '#FF9800',   # orange
}
SCHEME_LABELS  = {
    'rate':  'Rate Coding',
    'ttfs':  'TTFS Coding',
    'phase': 'Phase Coding',
    'burst': 'Burst Coding',
}
