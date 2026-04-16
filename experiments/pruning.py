"""
experiments/pruning.py — Weight pruning experiments.

Reproduces Section "Weight Pruning" and Figure 9 from the paper.

Two pruning strategies:
  1. Online pruning  : remove weights during training (threshold on weight value)
  2. Post-training   : train normally, then prune before inference

Metric: connectivity = fraction of unpruned weights
The paper shows ~85% weights can be pruned without significant accuracy loss.

Key finding:
  Burst coding has the BEST compression (maintains accuracy at low connectivity).
  TTFS coding is WORST at online pruning (most sensitive to weight removal).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from models.network    import SNNNetwork
from coding.base       import CodingScheme
from experiments.train import train_network, make_coding, evaluate_accuracy
import config as cfg


@dataclass
class PruningResult:
    scheme:         str
    method:         str         # 'online' or 'post_training'
    thresholds:     list = field(default_factory=list)
    connectivities: list = field(default_factory=list)
    accuracies:     list = field(default_factory=list)
    accuracy_losses: list = field(default_factory=list)

    def best_accuracy(self) -> float:
        return max(self.accuracies) if self.accuracies else 0.0


def run_online_pruning(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    schemes:    list = None,
    thresholds: list = None,
    n_images:   int  = cfg.FAST_TRAIN,
    n_epochs:   int  = 5,
    verbose:    bool = True,
) -> dict:
    """
    Online pruning: apply threshold during STDP training.
    Weights below threshold are zeroed before each weight update.

    Returns { scheme: PruningResult }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES
    if thresholds is None:
        thresholds = cfg.PRUNE_THRESHOLDS

    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:500]
    yte = y_test[:500]

    results = {}

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] Online pruning sweep …")

        coding  = make_coding(scheme)
        T_infer = coding.infer_steps()
        T_train = coding.train_steps()

        # Baseline (no pruning)
        net_base = SNNNetwork(scheme, seed=42)
        train_network(net_base, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        base_acc = evaluate_accuracy(net_base, coding, Xte, yte,
                                     T_infer, verbose=False)

        result = PruningResult(scheme=scheme, method='online')
        result.thresholds.append(0.0)
        result.connectivities.append(1.0)
        result.accuracies.append(base_acc)
        result.accuracy_losses.append(0.0)

        for thresh in thresholds[1:]:   # skip 0.0 (done above)
            net = SNNNetwork(scheme, seed=42)
            # Train with online pruning: zero weights < threshold after each update
            _train_with_online_pruning(
                net, coding, Xtr, ytr, Xte, yte,
                n_epochs=n_epochs, prune_threshold=thresh
            )
            acc  = evaluate_accuracy(net, coding, Xte, yte, T_infer, verbose=False)
            conn = float(net.prune_mask.mean())

            result.thresholds.append(thresh)
            result.connectivities.append(conn)
            result.accuracies.append(acc)
            result.accuracy_losses.append(base_acc - acc)

            if verbose:
                print(f"    threshold={thresh:.2f} | "
                      f"connectivity={conn*100:.1f}% | "
                      f"acc={acc*100:.2f}% | "
                      f"loss={base_acc-acc:.4f}")

        results[scheme] = result

    return results


def _train_with_online_pruning(
    network:   SNNNetwork,
    coding:    CodingScheme,
    X_train:   np.ndarray,
    y_train:   np.ndarray,
    X_test:    np.ndarray,
    y_test:    np.ndarray,
    n_epochs:  int,
    prune_threshold: float,
    pretrain_n: int = 500,  # pre-train without pruning first (like the paper)
):
    """Train with a constant pruning threshold applied after each weight update."""
    T_train = coding.train_steps()
    T_infer = coding.infer_steps()

    # Phase 1: pre-train without pruning (network learns major features first)
    for img in X_train[:pretrain_n]:
        trains, weights = coding.encode_image(img, T_train)
        network.run_image(trains, weights, training=True)

    # Apply initial pruning mask
    network.prune_mask = network.W >= prune_threshold
    network.W *= network.prune_mask.astype(np.float32)

    # Phase 2: continue training with online pruning
    perm = np.random.permutation(len(X_train))
    for epoch in range(n_epochs):
        for idx in perm:
            trains, weights = coding.encode_image(X_train[idx], T_train)
            network.run_image(trains, weights, training=True)
            # The run_image method already re-applies prune_mask after STDP

        # Update prune mask each epoch
        network.prune_mask = network.W >= prune_threshold
        network.W *= network.prune_mask.astype(np.float32)


def run_posttraining_pruning(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    schemes:    list = None,
    thresholds: list = None,
    n_images:   int  = cfg.FAST_TRAIN,
    n_epochs:   int  = 5,
    verbose:    bool = True,
) -> dict:
    """
    Post-training pruning: train normally, then prune at various thresholds.

    Returns { scheme: PruningResult }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES
    if thresholds is None:
        thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:500]
    yte = y_test[:500]

    results = {}

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] Post-training pruning sweep …")

        coding  = make_coding(scheme)
        T_infer = coding.infer_steps()

        # Train fully (no pruning)
        net = SNNNetwork(scheme, seed=42)
        train_network(net, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        saved_weights = net.W.copy()  # save original weights

        result = PruningResult(scheme=scheme, method='post_training')

        for thresh in thresholds:
            # Restore original weights, then prune
            net.W = saved_weights.copy()
            net.prune_mask = np.ones_like(net.W, dtype=bool)

            conn = net.apply_pruning(thresh)
            acc  = evaluate_accuracy(net, coding, Xte, yte, T_infer, verbose=False)

            # Also re-do label assignment with pruned network
            # (Labels were set during training, now we update for pruned net)
            result.thresholds.append(thresh)
            result.connectivities.append(conn)
            result.accuracies.append(acc)

            base_acc = result.accuracies[0] if result.accuracies else acc
            result.accuracy_losses.append(result.accuracies[0] - acc)

            if verbose:
                print(f"    threshold={thresh:.2f} | "
                      f"connectivity={conn*100:.1f}% | "
                      f"acc={acc*100:.2f}%")

        # Fix accuracy_losses (compute relative to thresh=0 baseline)
        base = result.accuracies[0]
        result.accuracy_losses = [base - a for a in result.accuracies]

        results[scheme] = result

    return results
