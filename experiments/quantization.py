"""
experiments/quantization.py — Weight quantization experiments.

Reproduces Section "Weight Quantization" and Figure 10 from the paper.

Quantization reduces weight precision to n bits, saving memory and energy.
The paper uses stochastic rounding (SR) — unbiased rounding that ensures
small weight updates are never permanently lost.

Two scenarios:
  1. During training: quantize weights after each STDP update
  2. Post-training:   train normally, then quantize the final weights

Key finding:
  Rate coding has the WORST accuracy under low-bit quantization.
  Burst coding has the BEST accuracy when quantized to < 4 bits.
"""

import numpy as np
from dataclasses import dataclass, field

from models.network    import SNNNetwork
from coding.base       import CodingScheme
from experiments.train import train_network, make_coding, evaluate_accuracy
import config as cfg


@dataclass
class QuantizationResult:
    scheme:         str
    scenario:       str    # 'training' or 'post_training'
    bit_widths:     list = field(default_factory=list)
    accuracies:     list = field(default_factory=list)
    accuracy_losses: list = field(default_factory=list)

    def best_accuracy(self) -> float:
        return max(self.accuracies) if self.accuracies else 0.0


def stochastic_round(W: np.ndarray, n_bits: int, rng) -> np.ndarray:
    """
    Apply stochastic rounding to weight matrix at n_bits precision.

    For n_bits, the fixed-point step size ε = 1 / (2^n_bits - 1).
    Each weight x is rounded to floor(x/ε)*ε with probability 1 - frac,
    or to (floor(x/ε)+1)*ε with probability frac,
    where frac = (x/ε - floor(x/ε)).
    """
    if n_bits >= 16:
        return W.copy()

    n_levels  = 2 ** n_bits
    precision = 1.0 / (n_levels - 1)

    W_scaled = W / precision
    W_floor  = np.floor(W_scaled)
    frac     = (W_scaled - W_floor).astype(np.float32)

    rand     = rng.random(W.shape).astype(np.float32)
    W_quant  = np.where(rand < frac, W_floor + 1.0, W_floor) * precision
    return np.clip(W_quant, 0.0, 1.0).astype(np.float32)


def run_quantization_during_training(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    schemes:    list = None,
    bit_widths: list = None,
    n_images:   int  = cfg.FAST_TRAIN,
    n_epochs:   int  = 5,
    verbose:    bool = True,
) -> dict:
    """
    Training with weight quantization applied after each STDP update.

    Returns { scheme: QuantizationResult }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES
    if bit_widths is None:
        bit_widths = cfg.QUANT_BIT_WIDTHS

    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:500]
    yte = y_test[:500]

    results = {}

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] Quantization-during-training sweep …")

        coding  = make_coding(scheme)
        T_infer = coding.infer_steps()
        T_train = coding.train_steps()

        # Baseline (no quantization = full precision)
        net_base = SNNNetwork(scheme, seed=42)
        train_network(net_base, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        base_acc = evaluate_accuracy(net_base, coding, Xte, yte,
                                     T_infer, verbose=False)

        result = QuantizationResult(scheme=scheme, scenario='training')

        for n_bits in bit_widths:
            if n_bits >= 16:
                # Treat as baseline
                result.bit_widths.append(n_bits)
                result.accuracies.append(base_acc)
                result.accuracy_losses.append(0.0)
                continue

            net = SNNNetwork(scheme, seed=42)
            rng = np.random.default_rng(42)

            # Train with quantization after each weight update
            _train_with_quantization(net, coding, Xtr, ytr, n_epochs, n_bits, rng)

            # Evaluate
            acc = evaluate_accuracy(net, coding, Xte, yte, T_infer, verbose=False)

            result.bit_widths.append(n_bits)
            result.accuracies.append(acc)
            result.accuracy_losses.append(base_acc - acc)

            if verbose:
                print(f"    {n_bits:2d} bits | acc={acc*100:.2f}% | "
                      f"loss={base_acc-acc:.4f}")

        results[scheme] = result

    return results


def _train_with_quantization(
    network:  SNNNetwork,
    coding:   CodingScheme,
    X_train:  np.ndarray,
    y_train:  np.ndarray,
    n_epochs: int,
    n_bits:   int,
    rng,
):
    """
    Train with stochastic rounding applied after every STDP weight update.
    This simulates analog device programming noise during online training.
    """
    T_train = coding.train_steps()
    perm    = np.random.permutation(len(X_train))

    for epoch in range(n_epochs):
        for idx in perm:
            trains, weights = coding.encode_image(X_train[idx], T_train)
            network.run_image(trains, weights, training=True)
            # Apply quantization after each image
            network.W = stochastic_round(network.W, n_bits, rng)


def run_posttraining_quantization(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    schemes:    list = None,
    bit_widths: list = None,
    n_images:   int  = cfg.FAST_TRAIN,
    n_epochs:   int  = 5,
    verbose:    bool = True,
) -> dict:
    """
    Post-training quantization: train normally, then quantize.

    Returns { scheme: QuantizationResult }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES
    if bit_widths is None:
        bit_widths = [1, 2, 3, 4, 6, 8, 10, 16]

    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:500]
    yte = y_test[:500]

    results = {}
    rng = np.random.default_rng(42)

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] Post-training quantization sweep …")

        coding  = make_coding(scheme)
        T_infer = coding.infer_steps()

        # Train normally
        net = SNNNetwork(scheme, seed=42)
        train_network(net, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        saved_W = net.W.copy()

        result = QuantizationResult(scheme=scheme, scenario='post_training')

        for n_bits in bit_widths:
            # Restore weights, apply quantization
            net.W = saved_W.copy()
            if n_bits < 16:
                net.W = stochastic_round(net.W, n_bits, rng)

            acc = evaluate_accuracy(net, coding, Xte, yte, T_infer, verbose=False)

            # Re-compute labels after quantization
            result.bit_widths.append(n_bits)
            result.accuracies.append(acc)

            if verbose:
                print(f"    {n_bits:2d} bits | acc={acc*100:.2f}%")

        base = result.accuracies[-1]  # highest bit width ≈ baseline
        result.accuracy_losses = [base - a for a in result.accuracies]

        results[scheme] = result

    return results
