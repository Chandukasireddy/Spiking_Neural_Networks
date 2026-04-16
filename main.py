"""
main.py — Command-line entry point for SNN Neural Coding experiments.

Usage
-----
# Quick demo: compare all 4 coding schemes on 500 MNIST images
python main.py compare --n-images 500 --epochs 3

# Full paper reproduction (slow, ~30-60 minutes)
python main.py compare --n-images 60000 --epochs 10

# Train a single scheme
python main.py train --scheme ttfs --n-images 1000 --epochs 5

# Noise robustness experiment
python main.py noise --n-images 500 --epochs 3

# Pruning experiment
python main.py prune --n-images 500 --epochs 3

# Quantization experiment
python main.py quantize --n-images 500 --epochs 3

# All experiments (slow)
python main.py all --n-images 1000 --epochs 5

# Show coding scheme illustrations
python main.py visualise

# Launch Streamlit dashboard
python main.py dashboard
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="SNN Neural Coding — Paper Simulation\n"
                    "Guo et al. (2021), Front. Neurosci. 15:638474",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── Shared arguments ────────────────────────────────────────────────────
    def add_common(p):
        p.add_argument("--n-images", type=int, default=500,
                       help="Number of training images (default: 500 for quick demo)")
        p.add_argument("--epochs",   type=int, default=3,
                       help="Training epochs (default: 3)")
        p.add_argument("--dataset",  choices=["mnist", "fashion"], default="mnist",
                       help="Dataset to use (default: mnist)")
        p.add_argument("--no-plots", action="store_true",
                       help="Skip saving plots")
        return p

    # ── Subcommands ─────────────────────────────────────────────────────────
    p_compare = sub.add_parser("compare", help="Compare all 4 coding schemes")
    add_common(p_compare)

    p_train = sub.add_parser("train", help="Train a single coding scheme")
    add_common(p_train)
    p_train.add_argument("--scheme", choices=["rate","ttfs","phase","burst"],
                         default="ttfs", help="Coding scheme to train")

    p_noise = sub.add_parser("noise", help="Run noise robustness experiments")
    add_common(p_noise)

    p_prune = sub.add_parser("prune", help="Run pruning experiments")
    add_common(p_prune)

    p_quant = sub.add_parser("quantize", help="Run quantization experiments")
    add_common(p_quant)

    p_all = sub.add_parser("all", help="Run ALL experiments sequentially")
    add_common(p_all)

    p_vis = sub.add_parser("visualise", help="Show coding scheme illustrations")
    p_vis.add_argument("--pixel", type=float, default=0.7,
                       help="Pixel value to illustrate (0-1, default 0.7)")

    p_dash = sub.add_parser("dashboard", help="Launch Streamlit dashboard")

    args = parser.parse_args()

    # ── Launch dashboard ────────────────────────────────────────────────────
    if args.command == "dashboard":
        import subprocess
        dash_path = Path(__file__).parent / "ui" / "dashboard.py"
        print("Launching Streamlit dashboard…")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(dash_path)])
        return

    # ── Visualise only ──────────────────────────────────────────────────────
    if args.command == "visualise":
        from utils.visualization import plot_coding_illustration
        print(f"Generating coding illustration for pixel={args.pixel}…")
        fig = plot_coding_illustration(pixel_value=args.pixel, save=True)
        import matplotlib.pyplot as plt
        plt.show()
        print("Done.")
        return

    # ── Load data ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SNN Neural Coding Simulation")
    print(f"  Paper: Guo et al. (2021), Front. Neurosci. 15:638474")
    print(f"{'='*60}\n")

    from data.loader import load_mnist, load_fashion_mnist
    print(f"Loading {args.dataset.upper()}…")
    if args.dataset == "fashion":
        X_train, y_train, X_test, y_test = load_fashion_mnist()
    else:
        X_train, y_train, X_test, y_test = load_mnist()
    print(f"  Train: {len(X_train):,} images   Test: {len(X_test):,} images\n")

    # ── Run selected command ─────────────────────────────────────────────────

    if args.command == "train":
        _run_single_train(args, X_train, y_train, X_test, y_test)

    elif args.command == "compare":
        _run_compare(args, X_train, y_train, X_test, y_test)

    elif args.command == "noise":
        _run_noise(args, X_train, y_train, X_test, y_test)

    elif args.command == "prune":
        _run_prune(args, X_train, y_train, X_test, y_test)

    elif args.command == "quantize":
        _run_quantize(args, X_train, y_train, X_test, y_test)

    elif args.command == "all":
        print("Running ALL experiments. This will take a while…\n")
        _run_compare(args, X_train, y_train, X_test, y_test)
        _run_noise(args, X_train, y_train, X_test, y_test)
        _run_prune(args, X_train, y_train, X_test, y_test)
        _run_quantize(args, X_train, y_train, X_test, y_test)


# ─── Experiment runners ─────────────────────────────────────────────────────────

def _run_single_train(args, X_train, y_train, X_test, y_test):
    """Train a single coding scheme and report results."""
    from models.network    import SNNNetwork
    from experiments.train import make_coding, train_network
    from experiments.evaluate import evaluate_detailed
    from utils.visualization import plot_accuracy_curves, plot_weight_heatmap

    import config as cfg

    scheme = args.scheme
    print(f"Training {cfg.SCHEME_LABELS[scheme]} …\n")

    net    = SNNNetwork(scheme, seed=42)
    coding = make_coding(scheme)

    t0  = time.time()
    res = train_network(
        net, coding, X_train, y_train, X_test, y_test,
        n_epochs=args.epochs,
        n_images=args.n_images,
        verbose=True,
    )
    elapsed = time.time() - t0

    print(f"\n{'-'*40}")
    print(f"  Best accuracy : {res.best_accuracy()*100:.2f}%")
    print(f"  Wall time     : {elapsed:.1f}s")
    print(f"  Avg train spikes/epoch : {np.mean(res.train_spikes):,.0f}")
    print(f"  Avg SOPs/epoch         : {np.mean(res.train_sops):,.0f}")

    if not args.no_plots:
        plot_accuracy_curves({scheme: res}, save=True)
        plot_weight_heatmap(net.W, scheme, save=True)
        print(f"\nPlots saved to {cfg.PLOT_DIR}/")


def _run_compare(args, X_train, y_train, X_test, y_test):
    """Compare all 4 coding schemes."""
    import config as cfg
    from experiments.train    import run_comparison
    from utils.visualization  import plot_accuracy_curves, plot_comparison_bars, plot_spike_rasters
    from utils.metrics        import summarise_comparison
    from utils.logger         import save_results_json

    results = run_comparison(
        X_train, y_train, X_test, y_test,
        n_images=args.n_images,
        n_epochs=args.epochs,
        verbose=True,
    )

    # Print summary table
    print(f"\n{'='*60}")
    print("  COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"{'Scheme':>12} | {'Best Acc':>10} | {'Train Spikes':>14} | {'SOPs':>14}")
    print("-" * 60)
    for scheme, res in results.items():
        print(f"{cfg.SCHEME_LABELS[scheme]:>12} | "
              f"{res.best_accuracy()*100:>9.2f}% | "
              f"{sum(res.train_spikes):>14,} | "
              f"{sum(res.train_sops):>14,}")

    # Save results
    summary = summarise_comparison(results)
    save_results_json(
        {s: {'accuracy': r.accuracy_per_epoch,
             'spikes':   r.train_spikes}
         for s, r in results.items()},
        "comparison_results.json"
    )

    if not args.no_plots:
        plot_accuracy_curves(results, save=True)
        plot_comparison_bars(summary, 'best_accuracy', 'Accuracy (%)',
                             'Best Accuracy — All Schemes', save=True)

        # Spike raster for a sample image
        from data.loader import load_mnist
        from coding.rate  import RateCoding
        from coding.ttfs  import TTFSCoding
        from coding.phase import PhaseCoding
        from coding.burst import BurstCoding
        coders = {
            'rate':  RateCoding(seed=0),
            'ttfs':  TTFSCoding(),
            'phase': PhaseCoding(),
            'burst': BurstCoding(),
        }
        sample_img = X_test[0]
        spike_data = {}
        for s, c in coders.items():
            T = cfg.TRAIN_LATENCY[s]
            spike_data[s] = c.encode_image(sample_img, T)
        plot_spike_rasters(spike_data, save=True)

        print(f"\nPlots saved to {cfg.PLOT_DIR}/")


def _run_noise(args, X_train, y_train, X_test, y_test):
    """Run noise robustness experiments."""
    from experiments.noise_analysis import run_noise_experiment
    from utils.visualization import plot_noise_bars

    print("\n[Noise Robustness Experiment]")
    results = run_noise_experiment(
        X_train, y_train, X_test, y_test,
        n_images=args.n_images,
        n_epochs=args.epochs,
        verbose=True,
    )

    if not args.no_plots:
        plot_noise_bars(results, scenario='A', save=True)
        plot_noise_bars(results, scenario='B', save=True)
        print("Noise plots saved.")


def _run_prune(args, X_train, y_train, X_test, y_test):
    """Run pruning experiments."""
    from experiments.pruning  import run_posttraining_pruning
    from utils.visualization  import plot_pruning_curves

    print("\n[Pruning Experiment]")
    results = run_posttraining_pruning(
        X_train, y_train, X_test, y_test,
        n_images=args.n_images,
        n_epochs=args.epochs,
        verbose=True,
    )

    if not args.no_plots:
        plot_pruning_curves(results, save=True)
        print("Pruning plots saved.")


def _run_quantize(args, X_train, y_train, X_test, y_test):
    """Run quantization experiments."""
    from experiments.quantization import run_posttraining_quantization
    from utils.visualization      import plot_quantization_curves

    print("\n[Quantization Experiment]")
    results = run_posttraining_quantization(
        X_train, y_train, X_test, y_test,
        n_images=args.n_images,
        n_epochs=args.epochs,
        verbose=True,
    )

    if not args.no_plots:
        plot_quantization_curves(results, save=True)
        print("Quantization plots saved.")


if __name__ == "__main__":
    main()
