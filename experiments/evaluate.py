"""
experiments/evaluate.py — Inference evaluation utilities.

Provides detailed evaluation beyond just accuracy:
  • Per-class accuracy
  • Spike counts and SOPs during inference
  • Simulation timing
  • Neuron label distribution
"""

import time
import numpy as np
from tqdm import tqdm
from dataclasses import dataclass, field

from models.network import SNNNetwork
from coding.base    import CodingScheme
import config as cfg


@dataclass
class EvaluationResult:
    scheme:         str
    accuracy:       float       = 0.0
    per_class_acc:  np.ndarray  = field(default_factory=lambda: np.zeros(10))
    n_input_spikes: int         = 0
    n_exc_spikes:   int         = 0
    n_sops:         int         = 0
    inference_ms_per_img: float = 0.0
    n_images:       int         = 0
    predictions:    np.ndarray  = field(default_factory=lambda: np.array([]))
    true_labels:    np.ndarray  = field(default_factory=lambda: np.array([]))
    neuron_label_dist: np.ndarray = field(default_factory=lambda: np.zeros(10))

    def summary(self) -> str:
        lines = [
            f"  Scheme     : {cfg.SCHEME_LABELS.get(self.scheme, self.scheme)}",
            f"  Accuracy   : {self.accuracy*100:.2f}%",
            f"  Input spikes (total) : {self.n_input_spikes:,}",
            f"  Exc spikes (total)   : {self.n_exc_spikes:,}",
            f"  SOPs (total)         : {self.n_sops:,}",
            f"  Time / image : {self.inference_ms_per_img:.3f} ms",
        ]
        return "\n".join(lines)


def evaluate_detailed(
    network:  SNNNetwork,
    coding:   CodingScheme,
    X:        np.ndarray,    # [N, 784]
    y:        np.ndarray,    # [N]
    T_steps:  int = None,
    verbose:  bool = True,
) -> EvaluationResult:
    """
    Full inference evaluation with detailed statistics.

    Parameters
    ----------
    network  : trained SNNNetwork (with labels already assigned)
    coding   : CodingScheme matching the network's training scheme
    X        : test images [N, 784]
    y        : true labels [N]
    T_steps  : inference window (None → use scheme default)
    """
    if T_steps is None:
        T_steps = coding.infer_steps()

    n_images     = len(X)
    spike_counts = np.zeros((n_images, cfg.N_EXCITATORY), dtype=np.int32)

    total_input_spikes = 0
    total_exc_spikes   = 0
    total_sops         = 0
    t_start = time.perf_counter()

    if verbose:
        pbar = tqdm(range(n_images), desc="  Inference", ncols=72)
    else:
        pbar = range(n_images)

    for i in pbar:
        trains, weights = coding.encode_image(X[i], T_steps)
        res = network.run_image(trains, weights, training=False)

        spike_counts[i]        = res['spike_count']
        total_input_spikes    += res['n_input_spikes']
        total_exc_spikes      += res['n_exc_spikes']
        total_sops            += res['n_sops']

    elapsed = time.perf_counter() - t_start

    # ── Classify ─────────────────────────────────────────────────────────
    predictions = network.classify(spike_counts)
    accuracy    = float((predictions == y).mean())

    # ── Per-class accuracy ────────────────────────────────────────────────
    per_class = np.zeros(cfg.N_CLASSES)
    for c in range(cfg.N_CLASSES):
        mask = y == c
        if mask.sum() > 0:
            per_class[c] = (predictions[mask] == y[mask]).mean()

    # ── Neuron label distribution ─────────────────────────────────────────
    if network.neuron_labels is not None:
        label_dist = np.bincount(network.neuron_labels, minlength=cfg.N_CLASSES).astype(float)
    else:
        label_dist = np.zeros(cfg.N_CLASSES)

    result = EvaluationResult(
        scheme        = network.coding_scheme,
        accuracy      = accuracy,
        per_class_acc = per_class,
        n_input_spikes= total_input_spikes,
        n_exc_spikes  = total_exc_spikes,
        n_sops        = total_sops,
        inference_ms_per_img = elapsed * 1000 / n_images,
        n_images      = n_images,
        predictions   = predictions,
        true_labels   = y,
        neuron_label_dist = label_dist,
    )

    if verbose:
        print(result.summary())

    return result


def compute_confusion_matrix(result: EvaluationResult) -> np.ndarray:
    """Return 10×10 confusion matrix (rows=true, cols=predicted)."""
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(result.true_labels, result.predictions,
                            labels=list(range(cfg.N_CLASSES)))


def spike_statistics(
    coding:  CodingScheme,
    images:  np.ndarray,   # [N, 784]
    T_steps: int,
    n_sample: int = 100,
) -> dict:
    """
    Compute spike statistics for a sample of images with a given coding scheme.
    Used to reproduce Table 3 / Figure 3 from the paper.
    """
    sample = images[:n_sample]
    total_spikes = 0
    avg_profile  = np.zeros(T_steps)   # average spike count per timestep

    for img in sample:
        trains, weights = coding.encode_image(img, T_steps)
        total_spikes  += int(trains.sum())
        avg_profile   += trains.sum(axis=1)   # [T] spikes per step

    avg_profile /= n_sample

    return {
        'mean_spikes_per_image': total_spikes / n_sample,
        'avg_spike_profile':     avg_profile,
        'total_spikes':          total_spikes,
    }
