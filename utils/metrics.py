"""
utils/metrics.py — Metric computation utilities.

Computes the performance metrics compared in the paper:
  • Classification accuracy
  • Processing latency
  • Spike counts
  • Synaptic operations (SOPs)
  • Figure of Merit (FOM) used in the paper for hyperparameter selection
"""

import numpy as np
import config as cfg


def compute_accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Simple classification accuracy."""
    return float((predictions == labels).mean())


def compute_sops(n_input_spikes: int, n_excitatory: int = cfg.N_EXCITATORY) -> int:
    """
    Approximate synaptic operations (SOPs).

    Each input spike × number of output neurons = one SOP.
    This assumes a fully connected input→excitatory layer.
    """
    return n_input_spikes * n_excitatory


def compute_figure_of_merit(
    accuracy:         float,
    total_latency_ms: float,
    total_spikes:     int,
    total_sops:       int,
    max_latency:      float = 1.0,  # normalization denominators
    max_spikes:       float = 1.0,
    max_sops:         float = 1.0,
) -> float:
    """
    Figure of Merit (FOM) from the paper (used for hyperparameter selection).

    FOM = Accuracy / (Total_Latency × #Total_Spikes × #Total_SOPs)

    where each quantity is normalized by its maximum value across candidates.
    Higher FOM → better trade-off between accuracy and computational cost.
    """
    norm_latency = total_latency_ms / max(max_latency, 1e-8)
    norm_spikes  = total_spikes     / max(max_spikes,  1e-8)
    norm_sops    = total_sops       / max(max_sops,    1e-8)
    denominator  = norm_latency * norm_spikes * norm_sops
    if denominator < 1e-10:
        return 0.0
    return accuracy / denominator


def compute_effective_latency(
    latency_per_image_ms: float,
    n_epochs: int,
) -> float:
    """Effective training latency = per-image latency × number of epochs."""
    return latency_per_image_ms * n_epochs


def summarise_comparison(training_results: dict) -> dict:
    """
    Build a comparison table from a dict of TrainingResults.

    Returns a dict suitable for display / plotting.
    """
    summary = {}
    for scheme, res in training_results.items():
        params    = cfg.SNN_PARAMS[scheme]
        t_latency = cfg.TRAIN_LATENCY[scheme]
        i_latency = cfg.INFER_LATENCY[scheme]
        n_epochs  = cfg.N_EPOCHS

        summary[scheme] = {
            'label':           cfg.SCHEME_LABELS[scheme],
            'color':           cfg.SCHEME_COLORS[scheme],
            'best_accuracy':   res.best_accuracy() * 100,
            'final_accuracy':  res.final_accuracy  * 100,
            'effective_train_latency': compute_effective_latency(t_latency, n_epochs),
            'inference_latency': i_latency,
            'total_train_spikes': sum(res.train_spikes),
            'total_train_sops':   sum(res.train_sops),
            'ms_per_image':       np.mean(res.train_time_per_img) if res.train_time_per_img else 0,
        }
    return summary


def compute_connectivity(W: np.ndarray, threshold: float = 0.0) -> float:
    """Fraction of non-zero (non-pruned) weights."""
    return float((W > threshold).mean())


def spike_count_statistics(spike_counts: np.ndarray) -> dict:
    """
    Compute statistics over spike counts.

    Parameters
    ----------
    spike_counts : [N_images, N_neurons] array
    """
    return {
        'mean_spikes_per_image': float(spike_counts.sum(axis=1).mean()),
        'std_spikes_per_image':  float(spike_counts.sum(axis=1).std()),
        'mean_active_neurons':   float((spike_counts > 0).sum(axis=1).mean()),
        'silent_neurons':        int((spike_counts.sum(axis=0) == 0).sum()),
    }


def normalise_min_max(arr: np.ndarray) -> np.ndarray:
    """
    Min-max normalisation used in paper's radar chart (Figure 15).
    After normalisation: 1.0 = best performance, 0.0 = worst.

    For "loss" metrics (lower is better), we flip:  (max-x)/(max-min)
    """
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.ones_like(arr)
    return (hi - arr) / (hi - lo)   # higher normalised value = better
