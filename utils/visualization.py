"""
utils/visualization.py — All plotting functions.

Generates publication-quality figures reproducing key results from the paper.

Plots available:
  plot_spike_rasters()        — Figure 3: input spike patterns
  plot_accuracy_curves()      — Figure 4/5: accuracy vs epochs/latency
  plot_comparison_table()     — Table 3: scheme comparison
  plot_weight_heatmap()       — learned weight visualisation
  plot_noise_bar()            — Figure 7: accuracy loss under noise
  plot_pruning_curves()       — Figure 9: accuracy vs connectivity
  plot_quantization_curves()  — Figure 10: accuracy vs bit-width
  plot_radar_chart()          — Figure 15: multi-dimensional comparison
  plot_coding_examples()      — Illustrative spike patterns for one pixel
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from pathlib import Path
import config as cfg

# Nicer default style
plt.rcParams.update({
    'font.size':       11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid':       True,
    'grid.alpha':      0.3,
    'figure.dpi':      100,
})

Path(cfg.PLOT_DIR).mkdir(parents=True, exist_ok=True)


# ─── Colour helpers ────────────────────────────────────────────────────────────

def _scheme_colors(schemes):
    return [cfg.SCHEME_COLORS[s] for s in schemes]

def _scheme_labels(schemes):
    return [cfg.SCHEME_LABELS[s] for s in schemes]


# ─── 1. Spike raster & average spike count profile ────────────────────────────

def plot_spike_rasters(
    spike_data: dict,    # { scheme: (spike_trains [T,784], spike_weights [T]) }
    pixel_image: np.ndarray = None,
    save: bool = True,
) -> plt.Figure:
    """
    Reproduce Figure 3: spike raster + average spike count per timestep.
    spike_data keys: 'rate', 'ttfs', 'phase', 'burst'
    """
    schemes = list(spike_data.keys())
    n       = len(schemes)
    fig, axes = plt.subplots(2, n, figsize=(4*n, 6))
    if n == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle("Input Spike Patterns (one digit example)", fontsize=13, fontweight='bold')

    for col, scheme in enumerate(schemes):
        trains, weights = spike_data[scheme]
        T, N = trains.shape

        # ── Row 0: raster plot ──────────────────────────────────────────
        ax = axes[0, col]
        times, neurons = np.where(trains)
        ax.scatter(times, neurons, s=0.3, c='black', rasterized=True)
        ax.set_xlim(0, T)
        ax.set_ylim(0, N)
        ax.set_title(cfg.SCHEME_LABELS[scheme], color=cfg.SCHEME_COLORS[scheme],
                     fontweight='bold')
        ax.set_xlabel("Time (ms)" if col == n//2 else "")
        ax.set_ylabel("Input neuron" if col == 0 else "")

        # ── Row 1: average spike count per timestep ─────────────────────
        ax2 = axes[1, col]
        avg_count = trains.sum(axis=1)  # [T] total spikes per step
        ax2.plot(np.arange(T), avg_count, color=cfg.SCHEME_COLORS[scheme], lw=1.5)
        ax2.fill_between(np.arange(T), 0, avg_count,
                         color=cfg.SCHEME_COLORS[scheme], alpha=0.2)
        ax2.set_xlabel("Time (ms)")
        ax2.set_ylabel("Spike count" if col == 0 else "")
        ax2.set_xlim(0, T)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "spike_rasters.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 2. Accuracy vs epochs ─────────────────────────────────────────────────────

def plot_accuracy_curves(
    results: dict,   # { scheme: TrainingResult }
    title:   str = "Accuracy vs Training Epochs",
    save:    bool = True,
) -> plt.Figure:
    """Reproduce Figure 4/5A: accuracy per epoch for all coding schemes."""
    fig, ax = plt.subplots(figsize=(7, 4))

    for scheme, res in results.items():
        if not res.accuracy_per_epoch:
            continue
        epochs = list(range(1, len(res.accuracy_per_epoch) + 1))
        accs   = [a * 100 for a in res.accuracy_per_epoch]
        ax.plot(epochs, accs,
                marker='o', markersize=5,
                color=cfg.SCHEME_COLORS[scheme],
                label=cfg.SCHEME_LABELS[scheme])

    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 100)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "accuracy_curves.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 3. Comparison bar chart ───────────────────────────────────────────────────

def plot_comparison_bars(
    summary: dict,    # output of metrics.summarise_comparison()
    metric:  str = 'best_accuracy',
    ylabel:  str = 'Accuracy (%)',
    title:   str = 'Coding Scheme Comparison',
    save:    bool = True,
    save_name: str = "comparison_bars.png",
) -> plt.Figure:
    """Bar chart comparing a single metric across all coding schemes."""
    schemes = list(summary.keys())
    values  = [summary[s][metric] for s in schemes]
    colors  = _scheme_colors(schemes)
    labels  = _scheme_labels(schemes)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars    = ax.bar(labels, values, color=colors, edgecolor='white', linewidth=1.5)
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, save_name)
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 4. Weight heatmap ─────────────────────────────────────────────────────────

def plot_weight_heatmap(
    W:      np.ndarray,   # [784, 100]
    scheme: str,
    n_show: int = 25,
    save:   bool = True,
) -> plt.Figure:
    """Visualise learned synaptic weights as 28×28 receptive fields."""
    n_cols = 5
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(2.5*n_cols, 2.5*n_rows))
    fig.suptitle(f"Learned Weight Patterns — {cfg.SCHEME_LABELS[scheme]}",
                 fontsize=12, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        if i < n_show and i < W.shape[1]:
            rf = W[:, i].reshape(28, 28)
            ax.imshow(rf, cmap='viridis', vmin=0, vmax=1)
            ax.axis('off')
        else:
            ax.axis('off')

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, f"weights_{scheme}.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 5. Noise bar chart ────────────────────────────────────────────────────────

def plot_noise_bars(
    noise_results: dict,   # { scheme: { noise_type: { 'A': NoiseResult, 'B': ... } } }
    scenario:      str = 'B',   # 'A' = train noisy, 'B' = infer noisy
    save:          bool = True,
) -> plt.Figure:
    """Reproduce Figure 7: accuracy loss under different noise types."""
    from experiments.noise_analysis import NOISE_TYPES

    noise_types = list(NOISE_TYPES.keys())
    schemes     = list(noise_results.keys())
    x           = np.arange(len(noise_types))
    width       = 0.8 / len(schemes)

    fig, ax = plt.subplots(figsize=(7, 4))
    scenario_label = "Noisy Training → Clean Inference" if scenario == 'A' \
                     else "Clean Training → Noisy Inference"

    for i, scheme in enumerate(schemes):
        losses = []
        for nt in noise_types:
            try:
                res = noise_results[scheme][nt][scenario]
                losses.append(max(0, res.accuracy_loss * 100))
            except KeyError:
                losses.append(0.0)

        offset = (i - len(schemes)/2 + 0.5) * width
        ax.bar(x + offset, losses, width*0.9,
               label=cfg.SCHEME_LABELS[scheme],
               color=cfg.SCHEME_COLORS[scheme],
               edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels([NOISE_TYPES[nt] for nt in noise_types])
    ax.set_ylabel("Accuracy loss (%)")
    ax.set_title(f"Noise Robustness — {scenario_label}")
    ax.legend(loc='upper left', fontsize=9)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, f"noise_bars_{scenario}.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 6. Pruning curves ─────────────────────────────────────────────────────────

def plot_pruning_curves(
    pruning_results: dict,   # { scheme: PruningResult }
    title:   str  = "Accuracy vs Network Connectivity (Pruning)",
    save:    bool = True,
) -> plt.Figure:
    """Reproduce Figure 9: accuracy loss vs connectivity."""
    fig, ax = plt.subplots(figsize=(7, 4))

    for scheme, res in pruning_results.items():
        conn   = [c * 100 for c in res.connectivities]
        losses = [l * 100 for l in res.accuracy_losses]
        ax.plot(conn, losses,
                marker='o', markersize=4,
                color=cfg.SCHEME_COLORS[scheme],
                label=cfg.SCHEME_LABELS[scheme])

    ax.set_xlabel("Network connectivity (%)")
    ax.set_ylabel("Accuracy loss (%)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.invert_xaxis()   # 100% → 0% (more pruning to the right)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "pruning_curves.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 7. Quantization curves ────────────────────────────────────────────────────

def plot_quantization_curves(
    quant_results: dict,    # { scheme: QuantizationResult }
    title:  str  = "Accuracy vs Bit-Width (Quantization)",
    save:   bool = True,
) -> plt.Figure:
    """Reproduce Figure 10: accuracy vs bit width."""
    fig, ax = plt.subplots(figsize=(7, 4))

    for scheme, res in quant_results.items():
        bits   = res.bit_widths
        losses = [l * 100 for l in res.accuracy_losses]
        ax.plot(bits, losses,
                marker='s', markersize=5,
                color=cfg.SCHEME_COLORS[scheme],
                label=cfg.SCHEME_LABELS[scheme])

    ax.set_xlabel("Bit width")
    ax.set_ylabel("Accuracy loss (%)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set_xticks(cfg.QUANT_BIT_WIDTHS)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "quantization_curves.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 8. Radar chart ────────────────────────────────────────────────────────────

def plot_radar_chart(
    radar_data: dict,    # { scheme: [val1, val2, ...] }, values in [0,1]
    categories: list,   # axis labels
    title:      str  = "Multi-Dimensional Comparison",
    save:       bool = True,
) -> plt.Figure:
    """Reproduce Figure 15: multi-dimensional spider / radar chart."""
    n_cats   = len(categories)
    angles   = np.linspace(0, 2*np.pi, n_cats, endpoint=False).tolist()
    angles  += angles[:1]   # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7),
                            subplot_kw=dict(polar=True))

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=7)

    for scheme, values in radar_data.items():
        vals = list(values) + [values[0]]   # close polygon
        ax.plot(angles, vals,
                color=cfg.SCHEME_COLORS[scheme],
                linewidth=2,
                label=cfg.SCHEME_LABELS[scheme])
        ax.fill(angles, vals,
                color=cfg.SCHEME_COLORS[scheme],
                alpha=0.1)

    ax.set_title(title, pad=20, fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "radar_chart.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 9. Coding scheme illustration ─────────────────────────────────────────────

def plot_coding_illustration(
    pixel_value: float = 0.7,
    save: bool = True,
) -> plt.Figure:
    """
    Illustrative figure: show how a single pixel value is encoded by each
    coding scheme (similar to Figure 2 in the paper).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from coding.rate   import RateCoding
    from coding.ttfs   import TTFSCoding
    from coding.phase  import PhaseCoding
    from coding.burst  import BurstCoding

    T = 20
    image = np.full(784, pixel_value, dtype=np.float32)

    schemes_obj = {
        'rate':  RateCoding(seed=0),
        'ttfs':  TTFSCoding(),
        'phase': PhaseCoding(),
        'burst': BurstCoding(),
    }

    fig, axes = plt.subplots(4, 1, figsize=(10, 8))
    fig.suptitle(
        f"Neural Coding Illustration (pixel={pixel_value:.2f})",
        fontsize=13, fontweight='bold'
    )

    for ax, (scheme, coder) in zip(axes, schemes_obj.items()):
        trains, weights = coder.encode_image(image, T)
        # Show only 10 representative neurons
        sample_neurons = [0, 100, 200, 300, 400, 500, 600, 700]
        for ni, nidx in enumerate(sample_neurons):
            times = np.where(trains[:, nidx])[0]
            for t in times:
                ax.plot([t, t], [ni+0.1, ni+0.9], color=cfg.SCHEME_COLORS[scheme], lw=2)

        ax.set_xlim(-1, T)
        ax.set_ylim(-0.5, len(sample_neurons) - 0.5)
        ax.set_yticks(range(len(sample_neurons)))
        ax.set_yticklabels([f'N{n}' for n in sample_neurons], fontsize=7)
        ax.set_title(cfg.SCHEME_LABELS[scheme], color=cfg.SCHEME_COLORS[scheme],
                     fontweight='bold', fontsize=10)
        ax.set_xlabel("Time (ms)" if scheme == 'burst' else "")

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "coding_illustration.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig


# ─── 10. Spike statistics comparison ──────────────────────────────────────────

def plot_spike_stats_comparison(stats: dict, save: bool = True) -> plt.Figure:
    """Bar chart of mean spike counts per image for each coding scheme."""
    schemes = list(stats.keys())
    counts  = [stats[s]['mean_spikes_per_image'] for s in schemes]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(_scheme_labels(schemes), counts,
                  color=_scheme_colors(schemes),
                  edgecolor='white', linewidth=1.5)
    ax.bar_label(bars, fmt='%.0f', padding=3)
    ax.set_ylabel("Mean input spikes per image")
    ax.set_title("Input Spike Count Comparison")

    plt.tight_layout()
    if save:
        path = os.path.join(cfg.PLOT_DIR, "spike_stats.png")
        fig.savefig(path, dpi=120, bbox_inches='tight')
        print(f"[viz] Saved {path}")
    return fig
