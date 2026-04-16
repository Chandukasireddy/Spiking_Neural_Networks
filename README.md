# SNN Neural Coding — Paper Simulation

**Reverse-engineering and simulating:**
> Guo W, Fouda ME, Eltawil AM and Salama KN (2021).
> *Neural Coding in Spiking Neural Networks: A Comparative Study for Robust Neuromorphic Systems.*
> Front. Neurosci. 15:638474. doi: 10.3389/fnins.2021.638474

---

## What Is This Project?

This project implements the complete pipeline from the paper above in clean, modular Python.
It lets you **understand spiking neural networks (SNNs) by running them yourself** — not just reading about them.

The paper compares four ways the brain might encode information as spikes, tested on a biologically-inspired neural network that learns digit recognition **without any gradient descent** — purely through Hebbian timing-based plasticity (STDP).

---

## Project Structure

```
snn-neural-coding/
├── main.py              ← CLI entry point (run experiments here)
├── config.py            ← All parameters from the paper (Tables 1 & 2)
├── requirements.txt
│
├── data/
│   └── loader.py        ← MNIST / Fashion-MNIST download & noise injection
│
├── models/
│   ├── lif_neuron.py    ← Leaky Integrate-and-Fire neuron layer
│   ├── stdp.py          ← STDP learning rule (paper eq. 1)
│   └── network.py       ← 2-layer SNN with WTA lateral inhibition
│
├── coding/
│   ├── rate.py          ← Rate coding (Poisson spike trains)
│   ├── ttfs.py          ← Time-To-First-Spike coding
│   ├── phase.py         ← Phase coding (binary phases)
│   └── burst.py         ← Burst coding (spike count + ISI)
│
├── experiments/
│   ├── train.py         ← STDP training loop
│   ├── evaluate.py      ← Accuracy + spike statistics
│   ├── noise_analysis.py← Input noise robustness (Figures 7 & 8)
│   ├── pruning.py       ← Weight pruning (Figure 9)
│   └── quantization.py  ← Weight quantization (Figure 10)
│
├── utils/
│   ├── metrics.py       ← Accuracy, SOPs, FOM computation
│   ├── visualization.py ← All plotting functions (Figures 3-15)
│   └── logger.py        ← Logging and JSON result saving
│
├── ui/
│   └── dashboard.py     ← Interactive Streamlit web dashboard
│
└── outputs/
    ├── plots/           ← Saved figures
    └── logs/            ← JSON results + log files
```

---

## Installation

### 1. Clone / download this project

```bash
cd snn-neural-coding
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Dependencies:** numpy, matplotlib, scipy, scikit-learn, tqdm, streamlit, pandas, seaborn, Pillow

> No PyTorch or TensorFlow required! The SNN runs entirely on NumPy.

---

## Quick Start

### Option A — Interactive Dashboard (easiest)

```bash
streamlit run ui/dashboard.py
```

Open your browser at http://localhost:8501

### Option B — Command Line

**Quick demo (500 images, ~2-5 minutes):**

```bash
python main.py compare --n-images 500 --epochs 3
```

**Train a single coding scheme:**

```bash
python main.py train --scheme ttfs --n-images 1000 --epochs 5
```

**Full paper reproduction (~30-60 minutes per scheme):**

```bash
python main.py compare --n-images 60000 --epochs 10
```

**All experiments:**

```bash
python main.py all --n-images 1000 --epochs 5
```

---

## Switching Coding Schemes

All schemes use identical network architecture — only the input encoding changes.

**Via CLI:**
```bash
python main.py train --scheme rate    # Rate coding
python main.py train --scheme ttfs   # Time-To-First-Spike (fastest)
python main.py train --scheme phase  # Phase coding (most noise-resilient)
python main.py train --scheme burst  # Burst coding (best compression)
```

**In Python:**
```python
from experiments.train import make_coding, train_network
from models.network import SNNNetwork

net    = SNNNetwork('ttfs', seed=42)
coding = make_coding('ttfs')
# ... run training
```

---

## Reproducing Key Paper Results

| Experiment | Command | Paper Figure |
|------------|---------|--------------|
| Accuracy comparison | `python main.py compare` | Tables 3 & 4 |
| Spike rasters | `python main.py compare` | Figure 3 |
| Accuracy vs epochs | `python main.py compare` | Figures 4 & 5 |
| Noise robustness | `python main.py noise` | Figures 7 & 8 |
| Pruning curves | `python main.py prune` | Figure 9 |
| Quantization curves | `python main.py quantize` | Figure 10 |
| Coding illustration | `python main.py visualise` | Figure 2 |

---

## Expected Results (MNIST, full training)

| Scheme | Accuracy | Train Latency | Input Spikes |
|--------|----------|---------------|--------------|
| Rate   | ~87.5%   | 320ms         | ~689 / image |
| TTFS   | ~88.6%   | 80ms ← best   | ~166 / image ← fewest |
| Phase  | ~88.2%   | 90ms          | ~20,325 / image |
| Burst  | ~88.4%   | 60ms          | ~598 / image |

> **Note:** With the quick demo (500 images), accuracy will be lower (~50-75%).
> Full MNIST training (60,000 images) reproduces the paper's numbers.

---

## Key Concepts

- **SNN** — Spiking Neural Network: neurons communicate via discrete spikes (0/1 events)
- **LIF** — Leaky Integrate-and-Fire: simplest biological neuron model
- **STDP** — Spike-Timing-Dependent Plasticity: unsupervised Hebbian learning
- **WTA** — Winner-Take-All: lateral inhibition ensures neurons learn different features
- **SOPs** — Synaptic Operations: energy cost metric (each spike × each synapse = 1 SOP)

See [INFO.md](INFO.md) for detailed plain-English explanations.

---

## Files to Read First

1. `config.py` — all parameters from the paper
2. `coding/rate.py` — simplest coding scheme, best starting point
3. `models/lif_neuron.py` — the neuron model
4. `models/stdp.py` — the learning rule
5. `models/network.py` — how everything connects

---

## Troubleshooting

**MNIST download fails:**
The first run downloads MNIST via scikit-learn (~20MB). If you're offline,
manually place `mnist.pkl` in `outputs/data_cache/`.

**Slow training:**
Use `--n-images 200 --epochs 2` for a very quick sanity check.
The network won't converge but you'll see all the machinery working.

**Import errors:**
Make sure you run from the `snn-neural-coding/` directory:
```bash
cd snn-neural-coding
python main.py compare
```
