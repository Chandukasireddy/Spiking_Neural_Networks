# Claude.md — Experiment State, Tracking & Scaling

This file describes what the system stores, how to track experiments,
and how to scale training to cloud resources.

---

## What the System Persists

### 1. Experiment Results (`outputs/logs/`)

Every experiment run saves a JSON file with:

```json
{
  "scheme": "ttfs",
  "dataset": "mnist",
  "n_images": 3000,
  "n_epochs": 10,
  "timestamp": "2024-01-15T14:32:00",
  "accuracy_per_epoch": [0.72, 0.81, 0.85, 0.87, 0.88, ...],
  "train_spikes": [356000, 354200, ...],
  "train_sops": [35600000, ...],
  "final_accuracy": 0.8857,
  "ms_per_image": 1.10
}
```

**Load results:**
```python
from utils.logger import load_results_json
results = load_results_json("comparison_results.json")
```

### 2. Trained Weights (`outputs/`)

Save/load trained network weights:
```python
# Save
network.save_weights("outputs/weights_ttfs_mnist.npy")

# Load into new network
net2 = SNNNetwork('ttfs')
net2.load_weights("outputs/weights_ttfs_mnist.npy")
```

### 3. Plots (`outputs/plots/`)

All figures are saved as PNG files:
- `spike_rasters.png` — Figure 3 reproduction
- `accuracy_curves.png` — Figure 4/5 reproduction
- `weights_ttfs.png` — Learned receptive fields
- `noise_bars_A.png`, `noise_bars_B.png` — Figure 7 reproduction
- `pruning_curves.png` — Figure 9 reproduction
- `quantization_curves.png` — Figure 10 reproduction
- `radar_chart.png` — Figure 15 reproduction

### 4. Cached Dataset (`outputs/data_cache/`)

MNIST and Fashion-MNIST are downloaded once and cached as pickle files:
- `outputs/data_cache/mnist.pkl` (~50MB)
- `outputs/data_cache/fashion_mnist.pkl` (~50MB)

---

## Hyperparameter Tracking

All hyperparameters are centralised in `config.py`. To run a hyperparameter sweep:

```python
import config as cfg
from experiments.train import run_comparison

# Override a parameter
cfg.SNN_PARAMS['ttfs']['mu_plus'] = 0.05  # change learning rate
results = run_comparison(X_train, y_train, X_test, y_test)
```

For systematic sweeps, use a script like:

```python
from experiments.train import train_network, make_coding
from models.network import SNNNetwork
import config as cfg

learning_rates = [0.01, 0.05, 0.09, 0.15]
results = {}

for lr in learning_rates:
    cfg.SNN_PARAMS['ttfs']['mu_plus'] = lr
    net    = SNNNetwork('ttfs', seed=42)
    coding = make_coding('ttfs')
    res    = train_network(net, coding, X_tr, y_tr, X_te, y_te,
                           n_epochs=5, n_images=2000, verbose=False)
    results[lr] = res.best_accuracy()
    print(f"lr={lr:.3f} → acc={res.best_accuracy()*100:.2f}%")
```

---

## Running on a Cloud GPU/CPU Instance

The SNN itself uses **NumPy only** — no GPU needed. But training is slow on a single
CPU for full MNIST. Cloud CPU instances (e.g., AWS c5.2xlarge, 8 vCPUs) will be
significantly faster due to multithreaded NumPy (OpenBLAS).

### Google Colab (free, easiest)

```python
# In a Colab cell:
!git clone <your_repo>
%cd snn-neural-coding
!pip install -r requirements.txt

# Then run:
import subprocess
subprocess.Popen(["streamlit", "run", "ui/dashboard.py",
                  "--server.port", "8501"])
# Use localtunnel or ngrok to expose the port
```

### AWS / GCP / Azure

```bash
# On any Linux instance:
pip install -r requirements.txt
python main.py compare --n-images 60000 --epochs 10

# Run in background and save output:
nohup python main.py compare --n-images 60000 --epochs 10 > run.log 2>&1 &
```

### Parallel Training (multiple schemes simultaneously)

Since each scheme is independent, run them in parallel:

```bash
# Linux/macOS:
python main.py train --scheme rate  --n-images 60000 --epochs 10 &
python main.py train --scheme ttfs  --n-images 60000 --epochs 10 &
python main.py train --scheme phase --n-images 60000 --epochs 10 &
python main.py train --scheme burst --n-images 60000 --epochs 10 &
wait   # waits for all to finish
```

Or with Python's multiprocessing:

```python
from multiprocessing import Pool
from experiments.train import make_coding, train_network
from models.network import SNNNetwork
from data.loader import load_mnist

def train_scheme(scheme):
    X_tr, y_tr, X_te, y_te = load_mnist()
    net    = SNNNetwork(scheme, seed=42)
    coding = make_coding(scheme)
    return train_network(net, coding, X_tr, y_tr, X_te, y_te,
                         n_epochs=10, verbose=False)

with Pool(4) as p:
    results = dict(zip(['rate','ttfs','phase','burst'],
                       p.map(train_scheme, ['rate','ttfs','phase','burst'])))
```

---

## Experiment Configuration Templates

### Minimal Debug Run (< 30 seconds)
```bash
python main.py compare --n-images 100 --epochs 1
```
Expected: Low accuracy (~40-60%), but all machinery runs without errors.

### Quick Demo (2-5 minutes per scheme)
```bash
python main.py compare --n-images 500 --epochs 3
```
Expected: ~60-75% accuracy. Shows relative ordering of schemes.

### Research Mode (paper results)
```bash
python main.py compare --n-images 60000 --epochs 10
```
Expected: ~87-89% accuracy. Reproduces Tables 3 & 4.

---

## Monitoring Long Runs

The training loop outputs:
```
Epoch  1 | Acc: 72.40% | Spikes: 356,000 | SOPs: 35,600,000 | 1.12ms/img
Epoch  2 | Acc: 81.20% | Spikes: 354,200 | SOPs: 35,420,000 | 1.08ms/img
...
```

To monitor from another terminal:
```bash
tail -f outputs/logs/snn_*.log
```

---

## Key Metrics to Watch

| Metric | What it tells you |
|--------|-------------------|
| Accuracy | How well the network classifies (higher = better) |
| ms/image | Training speed (TTFS should be ~3× faster than Rate) |
| Total spikes | Energy cost proxy (TTFS << Rate << Burst << Phase) |
| Total SOPs | Hardware operations (same ordering as spikes) |
| Connectivity | % non-zero weights (relevant for pruning experiments) |

---

## Re-running the Exact Paper Experiments

The paper reports results on 60,000 MNIST training images × 10 epochs,
with parameters exactly as in config.py (Tables 1 & 2 of the paper).

```bash
# Full reproduction (~60 minutes total for all 4 schemes)
python main.py all --n-images 60000 --epochs 10 --dataset mnist
```

Expected results (from paper Table 3):
```
Rate  coding: 87.46% accuracy, 320ms effective training latency
TTFS  coding: 88.57% accuracy, 80ms  effective training latency ← BEST accuracy
Phase coding: 88.18% accuracy, 90ms  effective training latency
Burst coding: 88.39% accuracy, 60ms  effective training latency ← FASTEST training
```

> **Note:** Small differences from the paper are expected due to:
> - Random weight initialization (fixed with seed=42 but not identical to authors')
> - Simplified synaptic model (conductance-based vs. current-based)
> - Single random seed (paper ran 10 seeds with error bars)
