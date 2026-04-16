"""
ui/dashboard.py — Interactive Streamlit dashboard.

Run with:  streamlit run ui/dashboard.py

Tabs:
  1. 🧠 Coding Explorer   — visualise how each scheme encodes one digit
  2. 🏋️ Train & Compare   — run training on N images, see accuracy
  3. 📊 Comparison Chart  — radar + bar charts comparing all 4 schemes
  4. 🔊 Noise Robustness  — test noisy images
  5. ✂️  Pruning          — weight sparsity vs accuracy
  6. 🔢 Quantization      — bit-width vs accuracy
"""

import sys
import os

# Allow imports from the project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SNN Neural Coding Explorer",
    page_icon="🧠",
    layout="wide",
)

# ── Lazy imports (avoid loading heavy modules at startup) ─────────────────────
@st.cache_resource
def load_data(dataset='mnist'):
    from data.loader import load_mnist, load_fashion_mnist
    if dataset == 'mnist':
        return load_mnist()
    else:
        return load_fashion_mnist()

@st.cache_resource
def get_coding(scheme_name: str):
    from experiments.train import make_coding
    return make_coding(scheme_name)

import config as cfg


# ── Sidebar ────────────────────────────────────────────────────────────────────

st.sidebar.title("🧠 SNN Neural Coding")
st.sidebar.caption("Based on Guo et al. (2021)")
st.sidebar.markdown("---")

dataset_choice = st.sidebar.selectbox(
    "Dataset",
    ["MNIST", "Fashion-MNIST"],
    help="MNIST: handwritten digits 0-9. Fashion-MNIST: clothing items."
)
dataset_key = 'mnist' if dataset_choice == 'MNIST' else 'fashion'

scheme_choice = st.sidebar.selectbox(
    "Coding Scheme",
    options=list(cfg.SCHEME_LABELS.keys()),
    format_func=lambda s: cfg.SCHEME_LABELS[s],
    help="Select neural coding scheme to explore."
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Quick demo settings**")
n_train_images = st.sidebar.slider(
    "Training images", min_value=100, max_value=3000, value=500, step=100,
    help="More images → better accuracy but slower training."
)
n_epochs = st.sidebar.slider(
    "Epochs", min_value=1, max_value=10, value=3,
    help="Number of passes through training data."
)

st.sidebar.markdown("---")
st.sidebar.info(
    "⏱ Quick demo (500 imgs, 3 epochs) takes ~2–5 min per scheme.\n\n"
    "Full paper training: 60 000 images × 10 epochs (~30–60 min)."
)


# ── Main tabs ──────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🧠 Coding Explorer",
    "🏋️ Train & Compare",
    "📊 Radar Comparison",
    "🔊 Noise Robustness",
    "✂️ Pruning",
    "🔢 Quantization",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Coding Explorer
# ═══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("🧠 Coding Scheme Explorer")
    st.markdown(
        "Pick a digit from the MNIST dataset and see how each neural coding "
        "scheme converts pixel values into spike trains."
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        digit_class = st.selectbox("Choose digit (0–9)", list(range(10)), index=5)
        sample_idx  = st.number_input("Sample index", 0, 59999, 0)
        T_vis       = st.slider("Window (ms)", 5, 50, 20)
        n_neurons_show = st.slider("Neurons to show", 10, 200, 100)

    with col2:
        try:
            X_tr, y_tr, X_te, y_te = load_data(dataset_key)
            # Find a sample with the chosen digit
            mask  = np.where(y_tr == digit_class)[0]
            idx   = mask[sample_idx % len(mask)]
            image = X_tr[idx]

            # Show the image
            fig_img, ax_img = plt.subplots(1, 1, figsize=(2, 2))
            ax_img.imshow(image.reshape(28, 28), cmap='gray')
            ax_img.axis('off')
            ax_img.set_title(f"Digit: {digit_class}", fontsize=10)
            st.pyplot(fig_img, use_container_width=False)
            plt.close(fig_img)
        except Exception as e:
            st.error(f"Data loading error: {e}")
            st.stop()

    # Generate spike rasters for all 4 schemes
    st.markdown("---")
    st.subheader("Spike Rasters — all 4 coding schemes")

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

    fig_raster, axes_raster = plt.subplots(2, 4, figsize=(16, 6))
    fig_raster.suptitle(f"Digit '{digit_class}' — Input Spike Patterns ({T_vis}ms window)",
                        fontsize=12)

    for col_i, (scheme, coder) in enumerate(coders.items()):
        T_steps = min(T_vis, cfg.TRAIN_LATENCY[scheme])
        trains, weights = coder.encode_image(image, T_steps)

        # Row 0: raster
        ax = axes_raster[0, col_i]
        t_idx, n_idx = np.where(trains[:, :n_neurons_show])
        ax.scatter(t_idx, n_idx, s=0.5, c=cfg.SCHEME_COLORS[scheme], rasterized=True)
        ax.set_xlim(0, T_steps)
        ax.set_ylim(0, n_neurons_show)
        ax.set_title(cfg.SCHEME_LABELS[scheme], color=cfg.SCHEME_COLORS[scheme],
                     fontweight='bold', fontsize=9)
        ax.set_xlabel("ms")
        if col_i == 0:
            ax.set_ylabel("Neuron")

        # Row 1: spike count per timestep
        ax2 = axes_raster[1, col_i]
        counts = trains.sum(axis=1)
        ax2.bar(np.arange(len(counts)), counts,
                color=cfg.SCHEME_COLORS[scheme], alpha=0.8)
        ax2.set_xlabel("ms")
        ax2.set_ylabel("Spikes/ms" if col_i == 0 else "")
        # Annotate total
        ax2.set_title(f"Total: {int(trains.sum())} spikes", fontsize=8)

    plt.tight_layout()
    st.pyplot(fig_raster, use_container_width=True)
    plt.close(fig_raster)

    # Stats table
    st.markdown("#### Spike Statistics for this image")
    stats_rows = []
    for scheme, coder in coders.items():
        T_steps = cfg.TRAIN_LATENCY[scheme]
        trains, _ = coder.encode_image(image, T_steps)
        stats_rows.append({
            'Scheme':       cfg.SCHEME_LABELS[scheme],
            'Window (ms)':  T_steps,
            'Total Spikes': int(trains.sum()),
            'Active Neurons': int(trains.any(axis=0).sum()),
            'Avg spikes/ms': f"{trains.sum()/T_steps:.1f}",
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Train & Compare
# ═══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("🏋️ Train & Compare")
    st.markdown(
        "Train the SNN with your selected coding scheme using STDP (unsupervised learning). "
        "Watch accuracy improve over epochs."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        run_all   = st.checkbox("Compare ALL 4 schemes", value=False,
                                help="Runs all 4 schemes — takes ~4× longer.")
    with col_b:
        run_btn = st.button("▶  Start Training", type="primary")

    if run_btn:
        from experiments.train import train_network, make_coding
        from models.network import SNNNetwork

        X_tr, y_tr, X_te, y_te = load_data(dataset_key)
        Xtr = X_tr[:n_train_images]
        ytr = y_tr[:n_train_images]
        Xte = X_te[:500]
        yte = y_te[:500]

        schemes_to_run = list(cfg.CODING_SCHEMES) if run_all else [scheme_choice]

        progress = st.progress(0.0, text="Initialising…")
        results  = {}
        acc_placeholder = st.empty()

        for s_idx, scheme in enumerate(schemes_to_run):
            progress.progress(
                s_idx / len(schemes_to_run),
                text=f"Training {cfg.SCHEME_LABELS[scheme]}…"
            )
            net    = SNNNetwork(scheme, seed=42)
            coding = make_coding(scheme)

            epoch_accs = []

            # Epoch-by-epoch training with live accuracy update
            for ep in range(n_epochs):
                from experiments.train import train_network as _train
                from experiments.evaluate import evaluate_accuracy as _eval

                T_train = coding.train_steps()
                T_infer = coding.infer_steps()

                perm = np.random.permutation(len(Xtr))
                for idx in perm:
                    trains, weights = coding.encode_image(Xtr[idx], T_train)
                    net.run_image(trains, weights, training=True)

                acc = _eval(net, coding, Xte, yte, T_infer, verbose=False)
                epoch_accs.append(acc * 100)

                # Live plot update
                fig_live, ax_live = plt.subplots(figsize=(6, 3))
                for prev_s, prev_accs in results.items():
                    ax_live.plot(range(1, len(prev_accs)+1), prev_accs,
                                 color=cfg.SCHEME_COLORS[prev_s],
                                 label=cfg.SCHEME_LABELS[prev_s], marker='o')
                ax_live.plot(range(1, len(epoch_accs)+1), epoch_accs,
                             color=cfg.SCHEME_COLORS[scheme],
                             label=cfg.SCHEME_LABELS[scheme] + " (live)",
                             marker='o', linewidth=2.5)
                ax_live.set_xlabel("Epoch")
                ax_live.set_ylabel("Accuracy (%)")
                ax_live.set_title("Live Training Progress")
                ax_live.legend(fontsize=8)
                ax_live.set_ylim(0, 100)
                acc_placeholder.pyplot(fig_live, use_container_width=True)
                plt.close(fig_live)

            results[scheme] = epoch_accs

        progress.progress(1.0, text="Done!")
        st.success("Training complete!")

        # Final summary table
        st.subheader("Results Summary")
        rows = []
        for scheme, accs in results.items():
            rows.append({
                'Scheme':          cfg.SCHEME_LABELS[scheme],
                'Best Accuracy':   f"{max(accs):.2f}%",
                'Final Accuracy':  f"{accs[-1]:.2f}%",
                'Train Images':    n_train_images,
                'Epochs':          n_epochs,
                'Train Window(ms)':cfg.TRAIN_LATENCY[scheme],
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Store in session state for other tabs
        st.session_state['training_results'] = results


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Radar Comparison (pre-computed from paper data)
# ═══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("📊 Multi-Dimensional Comparison")
    st.markdown(
        "This radar chart reproduces Figure 15 from the paper. "
        "Each axis shows a normalised performance metric (higher = better). "
        "Values are from the paper's published results on MNIST."
    )

    # Hard-coded normalised values from paper (Tables 8 & 9, Figure 15)
    # Dimensions: Accuracy, Latency, #SOPs, Area, Power,
    #             Pruning, Quantization, Input noise, Synaptic noise, Synaptic fault
    # Normalised so that 1.0 = best, 0.0 = worst (per the paper's method)
    paper_radar = {
        'rate':  [0.25, 0.25, 0.50, 0.75, 0.75, 0.75, 0.25, 0.75, 0.75, 0.25],
        'ttfs':  [1.00, 0.75, 1.00, 0.50, 1.00, 0.25, 0.75, 0.25, 1.00, 0.50],
        'phase': [0.50, 0.50, 0.25, 1.00, 0.25, 0.50, 0.50, 1.00, 0.25, 0.75],
        'burst': [0.75, 1.00, 0.75, 0.25, 0.50, 1.00, 1.00, 0.50, 0.50, 1.00],
    }
    categories = [
        'Accuracy', 'Latency', '# SOPs', 'Area', 'Power',
        'Pruning', 'Quantization', 'Input\nNoise', 'Synaptic\nNoise', 'Synaptic\nFault'
    ]

    from utils.visualization import plot_radar_chart
    fig_radar = plot_radar_chart(paper_radar, categories,
                                  title="Coding Scheme — Training Phase (from paper)",
                                  save=False)
    st.pyplot(fig_radar, use_container_width=True)
    plt.close(fig_radar)

    # Qualitative summary table
    st.subheader("Qualitative Summary (Tables 8 & 9 from paper)")
    import pandas as pd
    table_data = {
        'Metric':           ['Accuracy', 'Latency', '# SOPs', 'Area', 'Power',
                             'Pruning', 'Quantization', 'Input Noise',
                             'Synaptic Noise', 'Synaptic Fault'],
        'Rate':             ['⭐', '⭐', '⭐⭐', '⭐⭐⭐', '⭐⭐⭐',
                             '⭐⭐⭐', '⭐', '⭐⭐⭐', '⭐⭐⭐', '⭐'],
        'TTFS':             ['⭐⭐⭐⭐', '⭐⭐⭐', '⭐⭐⭐⭐', '⭐⭐', '⭐⭐⭐⭐',
                             '⭐', '⭐⭐⭐', '⭐', '⭐⭐⭐⭐', '⭐⭐'],
        'Phase':            ['⭐⭐', '⭐⭐', '⭐', '⭐⭐⭐⭐', '⭐',
                             '⭐⭐', '⭐⭐', '⭐⭐⭐⭐', '⭐', '⭐⭐⭐'],
        'Burst':            ['⭐⭐⭐', '⭐⭐⭐⭐', '⭐⭐⭐', '⭐', '⭐⭐',
                             '⭐⭐⭐⭐', '⭐⭐⭐', '⭐⭐', '⭐⭐', '⭐⭐⭐⭐'],
    }
    st.dataframe(pd.DataFrame(table_data).set_index('Metric'), use_container_width=True)
    st.caption("⭐⭐⭐⭐ = best,  ⭐ = worst  (in this category)")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Noise Robustness
# ═══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.header("🔊 Noise Robustness")
    st.markdown(
        "Apply noise to MNIST images and see how much accuracy drops for each scheme. "
        "Phase coding is the most noise-resilient because small noise only corrupts "
        "the low-weight (LSB) phases."
    )

    noise_type = st.selectbox("Noise type",
                              ["AWGN (Gaussian noise)", "Motion Blur", "R-AWGN (low contrast + AWGN)"])
    noise_std  = st.slider("Noise level (std / sigma)", 0.0, 1.0, 0.3, 0.05)
    show_noisy = st.checkbox("Show noisy image examples", True)

    X_tr2, y_tr2, X_te2, y_te2 = load_data(dataset_key)

    if show_noisy:
        from data.loader import add_awgn, add_motion_blur, add_reduced_contrast_awgn
        sample_img = X_te2[0].reshape(28, 28)

        if "Blur" in noise_type:
            noisy_img = add_motion_blur(X_te2[:1], noise_std).reshape(28, 28)
        elif "R-AWGN" in noise_type:
            noisy_img = add_reduced_contrast_awgn(X_te2[:1], noise_std).reshape(28, 28)
        else:
            noisy_img = add_awgn(X_te2[:1], noise_std).reshape(28, 28)

        col_n1, col_n2 = st.columns(2)
        with col_n1:
            fig_c, ax_c = plt.subplots(figsize=(3, 3))
            ax_c.imshow(sample_img, cmap='gray', vmin=0, vmax=1)
            ax_c.set_title("Original", fontsize=11)
            ax_c.axis('off')
            st.pyplot(fig_c)
            plt.close(fig_c)
        with col_n2:
            fig_n, ax_n = plt.subplots(figsize=(3, 3))
            ax_n.imshow(noisy_img, cmap='gray', vmin=0, vmax=1)
            ax_n.set_title(f"Noisy (std={noise_std:.2f})", fontsize=11)
            ax_n.axis('off')
            st.pyplot(fig_n)
            plt.close(fig_n)

    st.info(
        "**Key finding from paper:** Phase coding is most resilient to noise.\n\n"
        "Why? Noise corrupts small pixel variations → only affects low-significance "
        "phases (small weights). The MSB phase (weight=0.5) carries most information "
        "and is usually unaffected by small noise."
    )

    # Show accuracy loss estimates per scheme (conceptual values)
    st.subheader("Expected Accuracy Loss (from paper, Figure 7)")
    import pandas as pd
    loss_table = pd.DataFrame({
        'Scheme':  ['Rate', 'TTFS', 'Phase', 'Burst'],
        'AWGN':    ['~0.5%', '~0.5%', '~0.3%', '~0.8%'],
        'Blur':    ['~2%',   '~3.5%', '~1.5%', '~1.5%'],
        'R-AWGN':  ['~1.5%', '~3.2%', '~0.8%', '~1.2%'],
    })
    st.dataframe(loss_table.set_index('Scheme'), use_container_width=True)
    st.caption("Values are approximate accuracy losses during inference with noisy data.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Pruning
# ═══════════════════════════════════════════════════════════════════════════════

with tab5:
    st.header("✂️ Weight Pruning")
    st.markdown(
        "Remove small weights from the trained network and observe how accuracy changes. "
        "The paper shows **~85%** of weights can be removed without significant accuracy loss."
    )

    st.subheader("Conceptual Pruning Curves (from paper Figure 9)")
    # Show the paper's key results conceptually
    connectivity = np.array([100, 80, 60, 40, 30, 20, 15, 12, 10, 8, 5, 2])

    # Approximate accuracy loss curves from the paper
    approx_losses = {
        'rate':  np.array([0, 0.2, 0.5, 0.8, 1.2, 2.0, 3.5, 5.0, 8.0, 15, 35, 60]),
        'ttfs':  np.array([0, 0.1, 0.3, 0.5, 0.8, 1.5, 2.5, 4.0, 7.0, 12, 30, 55]),
        'phase': np.array([0, 0.2, 0.4, 0.6, 1.0, 1.8, 3.0, 4.5, 7.5, 13, 32, 57]),
        'burst': np.array([0, 0.1, 0.2, 0.4, 0.6, 1.2, 2.0, 3.0, 5.5, 10, 25, 50]),
    }

    fig_prune, ax_prune = plt.subplots(figsize=(8, 4))
    for scheme in cfg.CODING_SCHEMES:
        ax_prune.plot(connectivity, approx_losses[scheme],
                      marker='o', markersize=4,
                      color=cfg.SCHEME_COLORS[scheme],
                      label=cfg.SCHEME_LABELS[scheme])

    ax_prune.set_xlabel("Network Connectivity (%)")
    ax_prune.set_ylabel("Accuracy Loss (%)")
    ax_prune.set_title("Accuracy Loss vs Weight Pruning (approximate from paper)")
    ax_prune.legend()
    ax_prune.invert_xaxis()
    ax_prune.axvline(x=15, color='gray', linestyle='--', alpha=0.5,
                     label='~85% pruned')
    st.pyplot(fig_prune, use_container_width=True)
    plt.close(fig_prune)

    st.info(
        "**Key finding:** Burst coding achieves the best compression. "
        "~85% of weights can be pruned (connectivity=15%) before accuracy "
        "drops significantly. TTFS is least compressible during online training."
    )

    # Interactive: show what pruning looks like on a weight matrix
    st.subheader("Interactive: Weight Pruning Visualisation")
    prune_thresh = st.slider("Pruning threshold", 0.0, 0.8, 0.3, 0.05)
    dummy_W = np.random.uniform(0.3, 0.7, (784, 100)).astype(np.float32)
    pruned_W = dummy_W * (dummy_W >= prune_thresh)
    connectivity_val = (pruned_W > 0).mean() * 100

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        fig_w1, ax_w1 = plt.subplots(figsize=(4, 3))
        ax_w1.imshow(dummy_W[:100, :25].T, cmap='viridis', aspect='auto')
        ax_w1.set_title("Before pruning", fontsize=10)
        ax_w1.set_xlabel("Input neurons")
        ax_w1.set_ylabel("Excitatory neurons")
        st.pyplot(fig_w1)
        plt.close(fig_w1)
    with col_p2:
        fig_w2, ax_w2 = plt.subplots(figsize=(4, 3))
        ax_w2.imshow(pruned_W[:100, :25].T, cmap='viridis', aspect='auto')
        ax_w2.set_title(f"After pruning (thresh={prune_thresh:.2f})\nConnectivity: {connectivity_val:.1f}%", fontsize=10)
        ax_w2.set_xlabel("Input neurons")
        ax_w2.set_ylabel("Excitatory neurons")
        st.pyplot(fig_w2)
        plt.close(fig_w2)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Quantization
# ═══════════════════════════════════════════════════════════════════════════════

with tab6:
    st.header("🔢 Weight Quantization")
    st.markdown(
        "Reduce weight precision from 32-bit float to fewer bits. "
        "This reduces memory by 8-32× but degrades accuracy, especially at very low bits."
    )

    bit_widths = [1, 2, 4, 6, 8, 10, 12, 16]
    # Approximate post-training accuracy losses from paper (Figure 10B)
    quant_losses = {
        'rate':  [65, 15, 3.5, 1.0, 0.2, 0.0, 0.0, 0.0],
        'ttfs':  [60, 12, 3.0, 0.8, 0.1, 0.0, 0.0, 0.0],
        'phase': [62, 13, 3.2, 0.9, 0.15, 0.0, 0.0, 0.0],
        'burst': [50, 8,  2.0, 0.5, 0.05, 0.0, 0.0, 0.0],
    }

    fig_quant, ax_quant = plt.subplots(figsize=(8, 4))
    for scheme in cfg.CODING_SCHEMES:
        ax_quant.plot(bit_widths, quant_losses[scheme],
                      marker='s', markersize=5,
                      color=cfg.SCHEME_COLORS[scheme],
                      label=cfg.SCHEME_LABELS[scheme])

    ax_quant.set_xlabel("Bit width")
    ax_quant.set_ylabel("Accuracy loss (%)")
    ax_quant.set_title("Accuracy Loss vs Weight Precision (post-training, from paper)")
    ax_quant.legend()
    ax_quant.axvline(x=6, color='gray', linestyle='--', alpha=0.5)
    ax_quant.annotate('6 bits: good\ntrade-off',
                      xy=(6, 2), xytext=(8, 20),
                      arrowprops=dict(arrowstyle='->', color='gray'),
                      fontsize=9, color='gray')
    st.pyplot(fig_quant, use_container_width=True)
    plt.close(fig_quant)

    st.info(
        "**Key finding:** Burst coding has the LOWEST accuracy loss at low bit widths. "
        "This makes it ideal for energy-efficient neuromorphic hardware where "
        "weights are stored in analog memory devices with limited precision.\n\n"
        "Rate coding has the WORST quantization sensitivity — it needs more bits "
        "because stochastic spikes require precise weight values to accumulate correctly."
    )

    # Show stochastic rounding concept
    st.subheader("Stochastic Rounding — How It Works")
    st.markdown("""
    The paper uses **stochastic rounding** (SR) to quantize weights:

    For a weight value `x` and precision `ε = 1/(2^n - 1)`:
    - Round DOWN to `floor(x/ε) × ε` with probability `1 - frac`
    - Round UP to `(floor(x/ε) + 1) × ε` with probability `frac`

    where `frac = x/ε - floor(x/ε)` is the fractional part.

    **Why?** Regular rounding always floors/ceilings, creating systematic bias.
    SR ensures the expected value of the rounded weight equals the true weight,
    so small STDP updates are never permanently lost even at low bit widths.
    """)

    # Demo: show quantization of a sample weight value
    w_val = st.slider("Weight value", 0.0, 1.0, 0.347, 0.001)
    n_bits_demo = st.selectbox("Bit width", [1, 2, 4, 8], index=1)
    precision = 1.0 / (2**n_bits_demo - 1)
    floor_val = np.floor(w_val / precision) * precision
    ceil_val  = floor_val + precision
    frac      = (w_val - floor_val) / precision

    col_q1, col_q2, col_q3 = st.columns(3)
    col_q1.metric("Original weight", f"{w_val:.4f}")
    col_q2.metric("P(round up)", f"{frac:.4f}")
    col_q3.metric(f"Level size (ε at {n_bits_demo}b)", f"{precision:.4f}")
    st.write(f"Rounds to **{floor_val:.4f}** (down) or **{ceil_val:.4f}** (up)")


# ── Footer ─────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Based on: Guo W, Fouda ME, Eltawil AM and Salama KN (2021). "
    "*Neural Coding in Spiking Neural Networks: A Comparative Study for Robust Neuromorphic Systems.* "
    "Front. Neurosci. 15:638474."
)
