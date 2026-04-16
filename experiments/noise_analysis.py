"""
experiments/noise_analysis.py — Input noise robustness experiments.

Reproduces Section "Input Noise Study" from the paper (Figure 7 & 8).

Three noise types applied to MNIST:
  1. AWGN  — additive white Gaussian noise (SNR ≈ 9.5 dB)
             Models background clutter
  2. Blur  — Gaussian motion blur (5 pixels, 15° angle)
             Models camera motion
  3. R-AWGN — reduced contrast + AWGN
             Models bad lighting + clutter

Two scenarios:
  A. Noisy training + clean inference   → measures training robustness
  B. Clean training  + noisy inference  → measures inference robustness

Key result: Phase coding is most resilient because noise corrupts only
the least-significant bits (low-weight phases), while the MSB phases
(high weight, most information) are preserved.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from models.network    import SNNNetwork
from coding.base       import CodingScheme
from experiments.train import train_network, make_coding, evaluate_accuracy
from data.loader       import add_awgn, add_motion_blur, add_reduced_contrast_awgn
import config as cfg


@dataclass
class NoiseResult:
    scheme:              str
    noise_type:          str
    scenario:            str    # 'train_noisy' or 'infer_noisy'
    clean_accuracy:      float = 0.0
    noisy_accuracy:      float = 0.0
    accuracy_loss:       float = 0.0   # clean - noisy (lower is better)
    noise_std_results:   dict  = field(default_factory=dict)  # std → acc_loss


NOISE_TYPES = {
    'awgn':  'AWGN',
    'blur':  'Motion Blur',
    'rawgn': 'R-AWGN',
}


def apply_noise(X: np.ndarray, noise_type: str, std: float = 0.3) -> np.ndarray:
    """Apply specified noise type to image array."""
    if noise_type == 'awgn':
        return add_awgn(X, std=std)
    elif noise_type == 'blur':
        return add_motion_blur(X, sigma=std)
    elif noise_type == 'rawgn':
        return add_reduced_contrast_awgn(X, std=std)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")


def run_noise_experiment(
    X_train:  np.ndarray,
    y_train:  np.ndarray,
    X_test:   np.ndarray,
    y_test:   np.ndarray,
    schemes:  list = None,
    n_images: int  = cfg.FAST_TRAIN,
    n_epochs: int  = 3,
    verbose:  bool = True,
) -> dict:
    """
    Run noise robustness experiments for all coding schemes.

    Scenario A: train on noisy data, evaluate on clean data
    Scenario B: train on clean data, evaluate on noisy data

    Returns
    -------
    dict: { scheme: { noise_type: { 'A': NoiseResult, 'B': NoiseResult } } }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES

    results = {s: {nt: {} for nt in NOISE_TYPES} for s in schemes}

    # Subset for speed
    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:500]
    yte = y_test[:500]

    # Noisy versions of training/test data
    noisy_train = {
        'awgn':  apply_noise(Xtr, 'awgn',  std=cfg.AWGN_STD),
        'blur':  apply_noise(Xtr, 'blur',  std=cfg.BLUR_SIGMA),
        'rawgn': apply_noise(Xtr, 'rawgn', std=cfg.RAWGN_STD),
    }
    noisy_test = {
        'awgn':  apply_noise(Xte, 'awgn',  std=cfg.AWGN_STD),
        'blur':  apply_noise(Xte, 'blur',  std=cfg.BLUR_SIGMA),
        'rawgn': apply_noise(Xte, 'rawgn', std=cfg.RAWGN_STD),
    }

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] Running noise analysis …")

        coding = make_coding(scheme)
        T_infer = coding.infer_steps()

        # ── Baseline: train clean, evaluate clean ─────────────────────────
        net_clean = SNNNetwork(scheme, seed=42)
        train_network(net_clean, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        clean_acc = evaluate_accuracy(net_clean, coding, Xte, yte,
                                      T_infer, verbose=False)

        # ── Scenario A: train noisy, evaluate clean ───────────────────────
        for noise_type in NOISE_TYPES:
            net_noisy_train = SNNNetwork(scheme, seed=42)
            train_network(net_noisy_train, coding,
                          noisy_train[noise_type], ytr,
                          Xte, yte, n_epochs=n_epochs, verbose=False)
            noisy_train_acc = evaluate_accuracy(
                net_noisy_train, coding, Xte, yte, T_infer, verbose=False
            )
            res_A = NoiseResult(
                scheme         = scheme,
                noise_type     = noise_type,
                scenario       = 'train_noisy',
                clean_accuracy = clean_acc,
                noisy_accuracy = noisy_train_acc,
                accuracy_loss  = clean_acc - noisy_train_acc,
            )
            results[scheme][noise_type]['A'] = res_A

        # ── Scenario B: train clean, evaluate noisy ───────────────────────
        for noise_type in NOISE_TYPES:
            noisy_test_acc = evaluate_accuracy(
                net_clean, coding,
                noisy_test[noise_type], yte,
                T_infer, verbose=False
            )
            res_B = NoiseResult(
                scheme         = scheme,
                noise_type     = noise_type,
                scenario       = 'infer_noisy',
                clean_accuracy = clean_acc,
                noisy_accuracy = noisy_test_acc,
                accuracy_loss  = clean_acc - noisy_test_acc,
            )
            results[scheme][noise_type]['B'] = res_B

            if verbose:
                print(f"    {NOISE_TYPES[noise_type]:12s} | "
                      f"Train-noisy loss: {res_A.accuracy_loss*100:5.2f}% | "
                      f"Infer-noisy loss: {res_B.accuracy_loss*100:5.2f}%")

    return results


def run_awgn_std_sweep(
    X_train:  np.ndarray,
    y_train:  np.ndarray,
    X_test:   np.ndarray,
    y_test:   np.ndarray,
    schemes:  list = None,
    std_values: list = None,
    n_images: int = cfg.FAST_TRAIN,
    n_epochs: int = 3,
    verbose:  bool = True,
) -> dict:
    """
    Sweep AWGN standard deviation to reproduce Figure 8.

    Returns
    -------
    dict: { scheme: { std: { 'train': acc_loss, 'infer': acc_loss } } }
    """
    if schemes is None:
        schemes = cfg.CODING_SCHEMES
    if std_values is None:
        std_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]

    results = {s: {} for s in schemes}

    Xtr = X_train[:n_images]
    ytr = y_train[:n_images]
    Xte = X_test[:300]
    yte = y_test[:300]

    for scheme in schemes:
        if verbose:
            print(f"\n  [{scheme}] AWGN std sweep …")

        coding  = make_coding(scheme)
        T_infer = coding.infer_steps()

        # Clean baseline
        net = SNNNetwork(scheme, seed=42)
        train_network(net, coding, Xtr, ytr, Xte, yte,
                      n_epochs=n_epochs, verbose=False)
        clean_acc = evaluate_accuracy(net, coding, Xte, yte, T_infer, verbose=False)

        for std in std_values:
            if std == 0.0:
                results[scheme][std] = {'train': 0.0, 'infer': 0.0,
                                        'train_acc': clean_acc,
                                        'infer_acc': clean_acc}
                continue

            # Training noise scenario
            Xtr_noisy = add_awgn(Xtr, std=std)
            net_t = SNNNetwork(scheme, seed=42)
            train_network(net_t, coding, Xtr_noisy, ytr, Xte, yte,
                          n_epochs=n_epochs, verbose=False)
            acc_train = evaluate_accuracy(net_t, coding, Xte, yte,
                                          T_infer, verbose=False)

            # Inference noise scenario
            Xte_noisy = add_awgn(Xte, std=std)
            acc_infer = evaluate_accuracy(net, coding, Xte_noisy, yte,
                                          T_infer, verbose=False)

            results[scheme][std] = {
                'train':      clean_acc - acc_train,
                'infer':      clean_acc - acc_infer,
                'train_acc':  acc_train,
                'infer_acc':  acc_infer,
            }
            if verbose:
                print(f"    std={std:.1f}  | train-loss={clean_acc-acc_train:.3f} "
                      f"| infer-loss={clean_acc-acc_infer:.3f}")

    return results
