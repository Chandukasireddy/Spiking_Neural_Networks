"""
experiments/train.py — Training pipeline for SNN with STDP.

The unsupervised training loop:
  1. For each image, encode into spike trains using the chosen coding scheme
  2. Run the SNN simulation → excitatory neurons respond
  3. STDP automatically updates weights (wired into network.run_image)
  4. After each epoch, assign labels and evaluate accuracy

No gradient descent — pure Hebbian (STDP) learning!

Returns a TrainingResult object that contains:
  • accuracy per epoch
  • total spikes and SOPs
  • training time
  • final weight matrix
"""

import time
import numpy as np
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional

from models.network import SNNNetwork
from coding.rate   import RateCoding
from coding.ttfs   import TTFSCoding
from coding.phase  import PhaseCoding
from coding.burst  import BurstCoding
from coding.base   import CodingScheme
import config as cfg


# ─── Helper to build a coding scheme ──────────────────────────────────────────

def make_coding(scheme_name: str) -> CodingScheme:
    """Factory: return the right CodingScheme for the given name."""
    if scheme_name == 'rate':
        return RateCoding()
    elif scheme_name == 'ttfs':
        return TTFSCoding()
    elif scheme_name == 'phase':
        return PhaseCoding()
    elif scheme_name == 'burst':
        return BurstCoding()
    else:
        raise ValueError(f"Unknown coding scheme: {scheme_name}")


# ─── Result container ──────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    scheme:             str
    accuracy_per_epoch: list  = field(default_factory=list)
    train_spikes:       list  = field(default_factory=list)  # total input spikes per epoch
    train_sops:         list  = field(default_factory=list)  # SOPs per epoch
    train_time_per_img: list  = field(default_factory=list)  # ms per image
    n_images_per_epoch: int   = 0
    n_epochs_run:       int   = 0
    final_accuracy:     float = 0.0

    def best_accuracy(self) -> float:
        return max(self.accuracy_per_epoch) if self.accuracy_per_epoch else 0.0


# ─── Core training function ────────────────────────────────────────────────────

def train_network(
    network:      SNNNetwork,
    coding:       CodingScheme,
    X_train:      np.ndarray,      # [N, 784] float32
    y_train:      np.ndarray,      # [N]      int
    X_test:       np.ndarray,      # [M, 784] float32
    y_test:       np.ndarray,      # [M]      int
    n_epochs:     int = cfg.N_EPOCHS,
    n_images:     Optional[int] = None,  # None → use full training set
    eval_every:   int = 1,               # evaluate accuracy every N epochs
    verbose:      bool = True,
    callback      = None,                # optional fn(epoch, accuracy) for live updates
) -> TrainingResult:
    """
    Train the SNN for n_epochs using unsupervised STDP.

    Parameters
    ----------
    network    : SNNNetwork — the SNN to train (weights modified in place)
    coding     : CodingScheme — encodes images into spike trains
    X_train    : training images
    y_train    : training labels
    X_test     : test images (for accuracy evaluation)
    y_test     : test labels
    n_epochs   : number of full passes through training data
    n_images   : if set, only use first n_images training images (fast demo mode)
    eval_every : evaluate accuracy every N epochs
    verbose    : print progress
    callback   : optional callable(epoch: int, accuracy: float) — for live UI updates

    Returns
    -------
    TrainingResult
    """
    result = TrainingResult(scheme=network.coding_scheme)

    # Subset for fast demo mode
    if n_images is not None and n_images < len(X_train):
        X_tr = X_train[:n_images]
        y_tr = y_train[:n_images]
    else:
        X_tr = X_train
        y_tr = y_train

    result.n_images_per_epoch = len(X_tr)

    T_train = coding.train_steps()   # simulation timesteps per training image
    T_infer = coding.infer_steps()   # timesteps for inference

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Training SNN - {cfg.SCHEME_LABELS[network.coding_scheme]}")
        print(f"  Training images : {len(X_tr)} x {n_epochs} epochs")
        print(f"  Training window : {T_train} ms per image")
        print(f"  Inference window: {T_infer} ms per image")
        print(f"{'='*60}")

    # ── Prepare evaluation subsets ──────────────────────────────────────
    # Label assignment uses a TRAINING subset (same distribution as training).
    # Classification is then evaluated on the TEST subset (held-out).
    # Using test data for label assignment is circular and inflates accuracy.
    n_label   = min(1000, len(X_tr))  # images for label assignment
    X_lb_sub  = X_tr[:n_label]
    y_lb_sub  = y_tr[:n_label]
    n_eval    = min(500, len(X_test))
    X_te_sub  = X_test[:n_eval]
    y_te_sub  = y_test[:n_eval]

    for epoch in range(n_epochs):
        epoch_start  = time.perf_counter()
        total_spikes = 0
        total_sops   = 0
        n_img_processed = 0

        # Shuffle training data each epoch
        perm = np.random.permutation(len(X_tr))

        if verbose:
            pbar = tqdm(perm, desc=f"  Epoch {epoch+1}/{n_epochs}", ncols=72)
        else:
            pbar = perm

        for idx in pbar:
            image = X_tr[idx]

            # ── Encode image into spike trains ─────────────────────────
            trains, weights = coding.encode_image(image, T_train)

            # ── Run SNN simulation (with STDP) ─────────────────────────
            result_img = network.run_image(trains, weights, training=True)

            total_spikes += result_img['n_input_spikes']
            total_sops   += result_img['n_sops']
            n_img_processed += 1

        epoch_elapsed = time.perf_counter() - epoch_start
        ms_per_img    = (epoch_elapsed * 1000) / max(n_img_processed, 1)

        result.train_spikes.append(total_spikes)
        result.train_sops.append(total_sops)
        result.train_time_per_img.append(ms_per_img)
        result.n_epochs_run += 1

        # ── Label assignment + accuracy evaluation ─────────────────────
        if (epoch + 1) % eval_every == 0 or epoch == n_epochs - 1:
            acc = evaluate_accuracy(
                network, coding, X_te_sub, y_te_sub, T_infer, verbose=False,
                X_label=X_lb_sub, y_label=y_lb_sub,
            )
            result.accuracy_per_epoch.append(acc)
            result.final_accuracy = acc

            if verbose:
                print(f"  -> Epoch {epoch+1:2d} | "
                      f"Acc: {acc*100:.2f}% | "
                      f"Spikes: {total_spikes:,} | "
                      f"SOPs: {total_sops:,} | "
                      f"{ms_per_img:.2f}ms/img")

            if callback is not None:
                callback(epoch + 1, acc)

    if verbose:
        print(f"\n  Best accuracy: {result.best_accuracy()*100:.2f}%")

    return result


# ─── Accuracy evaluation ───────────────────────────────────────────────────────

def evaluate_accuracy(
    network:   SNNNetwork,
    coding:    CodingScheme,
    X:         np.ndarray,          # [N_test, 784] — test images for classification
    y:         np.ndarray,          # [N_test]      — test labels
    T_steps:   Optional[int] = None,
    verbose:   bool = True,
    X_label:   Optional[np.ndarray] = None,  # [N_label, 784] — training images for label assignment
    y_label:   Optional[np.ndarray] = None,  # [N_label]
) -> float:
    """
    Evaluate classification accuracy.

    Correct procedure (avoids circular evaluation):
      Step 1: Run TRAINING images through network → assign class labels to neurons
      Step 2: Run TEST images through network → classify using assigned labels

    If X_label / y_label are None, falls back to using X / y for both
    (useful for quick debug, but gives slightly inflated accuracy).
    """
    if T_steps is None:
        T_steps = coding.infer_steps()

    # ── Step 1: label assignment from training images ─────────────────
    if X_label is not None and y_label is not None:
        n_label = len(X_label)
        label_counts = np.zeros((n_label, cfg.N_EXCITATORY), dtype=np.int32)
        for i, image in enumerate(X_label):
            trains, weights = coding.encode_image(image, T_steps)
            res = network.run_image(trains, weights, training=False)
            label_counts[i] = res['spike_count']
        network.assign_labels(label_counts, y_label)
    else:
        # Fallback: assign from test data (circular but acceptable for quick checks)
        pass  # will be assigned below alongside classification

    # ── Step 2: collect test spike counts ──────────────────────────────
    n_images     = len(X)
    spike_counts = np.zeros((n_images, cfg.N_EXCITATORY), dtype=np.int32)
    for i, image in enumerate(X):
        trains, weights = coding.encode_image(image, T_steps)
        res = network.run_image(trains, weights, training=False)
        spike_counts[i] = res['spike_count']

    # ── Assign labels from test data if no training data was given ────
    if X_label is None or y_label is None:
        network.assign_labels(spike_counts, y)

    # ── Classify ───────────────────────────────────────────────────────
    predictions = network.classify(spike_counts)
    accuracy    = float((predictions == y).mean())

    if verbose:
        print(f"  Accuracy: {accuracy*100:.2f}%  ({int(accuracy*n_images)}/{n_images})")

    return accuracy


# ─── Comparison experiment ────────────────────────────────────────────────────

def run_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    schemes: list = None,
    n_images: int = None,
    n_epochs: int = cfg.N_EPOCHS,
    verbose: bool = True,
) -> dict:
    """
    Train all (or selected) coding schemes and return comparison results.

    Returns
    -------
    dict mapping scheme_name → TrainingResult
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES

    results = {}
    for scheme in schemes:
        if verbose:
            print(f"\n>>> Running {cfg.SCHEME_LABELS[scheme]} <<<")
        net    = SNNNetwork(scheme, seed=42)
        coding = make_coding(scheme)
        res    = train_network(
            net, coding, X_train, y_train, X_test, y_test,
            n_epochs=n_epochs, n_images=n_images, verbose=verbose
        )
        results[scheme] = res

    return results
