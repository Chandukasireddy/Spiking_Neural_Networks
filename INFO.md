# INFO.md — The Paper Explained in Plain English

> Guo et al. (2021). *Neural Coding in Spiking Neural Networks: A Comparative Study
> for Robust Neuromorphic Systems.* Front. Neurosci. 15:638474.

---

## The Big Question

**How does the brain encode information in spikes?**

Your brain's neurons communicate by firing brief electrical pulses called *spikes*
(or *action potentials*). There are roughly 86 billion neurons in the human brain,
each firing between 0 and ~100 times per second.

The mystery is: **what does a spike mean?** Is it the *rate* of firing that matters?
Or the precise *timing*? Or the *pattern*?

Scientists have proposed different "neural coding" theories for decades. This paper
takes four of the most important theories and runs them head-to-head in a spiking
neural network, testing which is best for real AI hardware.

---

## Why Does This Matter for AI?

Traditional AI (deep learning) uses **floating-point multiply-accumulate** operations,
consuming enormous energy. A single ChatGPT query uses ~10 watt-hours — equivalent
to charging a phone.

**Spiking Neural Networks (SNNs)** are different:
- Neurons only "compute" when a spike arrives (event-driven)
- Spikes are binary (1 or 0) — no multiplication needed, just addition
- Most neurons are silent most of the time (sparse activity)

Result: SNNs on dedicated neuromorphic chips can be **100–1000× more energy efficient**
than conventional deep learning.

The catch: the choice of *how you encode information* (neural coding) massively
affects performance, speed, and hardware efficiency. That's exactly what this paper studies.

---

## The Four Coding Schemes

### 1. Rate Coding ← The Classic
```
Bright pixel → high firing rate → many spikes in the time window
Dark pixel   → low firing rate  → few spikes
```

**Analogy:** Think of a dripping faucet.
- Fast dripping = strong signal
- Slow dripping = weak signal
- You need to count drips over time → **slow but reliable**

**Implementation:** At each 1ms step, neuron fires randomly with probability
proportional to pixel intensity. This generates a *Poisson spike train*.

**Strengths:** Simple, robust, widely used in real brains (motor cortex, visual cortex)
**Weakness:** Needs ~80ms to transmit information reliably. Slow!

---

### 2. Time-To-First-Spike (TTFS) ← The Speed Champion
```
Bright pixel → fires EARLY  (information arrives fast)
Dark pixel   → fires LATE   (or not at all)
```

**Analogy:** Think of runners in a race.
- Fast runner (bright pixel) = finishes early
- Slow runner (dark pixel) = finishes late
- You learn the ranking from just the FIRST to cross the line

**Implementation:** An exponentially decaying threshold P_th(t) = e^(-t/τ) starts high
and falls. The first moment a pixel value exceeds the threshold, that neuron fires —
and fires only once. Brighter pixels exceed the threshold sooner.

The timing of the spike *is* the information. Earlier = more important.

A spike weight w_s(t) = e^(-t/τ) ensures early spikes have more impact downstream.

**Strengths:** FASTEST scheme. Only 20ms needed. Each neuron fires AT MOST ONCE.
             Fewest spikes of all → lowest energy cost
**Weakness:** Sensitive to noise (small pixel changes = large timing errors)

---

### 3. Phase Coding ← The Noise Fighter
```
Pixel value = 200 = 0b11001000 (8-bit binary)
Phase 1 (MSB, weight 0.5): FIRE   ← most important bit
Phase 2 (weight 0.25):     FIRE
Phase 3 (weight 0.125):    NO
Phase 4 (weight 0.0625):   NO
Phase 5:                   YES
...
```

**Analogy:** Think of binary clocks.
- Each "clock hand" (phase) ticks at a different speed
- The combination of which hands are pointing where encodes the time (= pixel value)
- The fastest hand (MSB) is most important

**Implementation:** Convert pixel to 8-bit binary. At each phase slot (1ms each),
fire if that bit is 1. Weight each phase by its binary significance: MSB gets
weight 0.5, LSB gets weight ~0.004.

**Why noise-resilient?** Noise is usually small. Small noise corrupts only the
lowest-significance bits (tiny weights → tiny effect on output). The
high-significance MSB bits are left intact.

**Strengths:** Best noise robustness of all schemes
**Weakness:** Most spikes of all schemes (~20,000 per image!) → high energy cost

---

### 4. Burst Coding ← The Reliable Compressor
```
Bright pixel → many spikes with SHORT gaps (ISI = inter-spike interval)
Dark pixel   → few spikes with LONG gaps
```

**Analogy:** Think of Morse code.
- A quick burst of dots = urgent/important
- A slow single dot = minor signal
- Information is in BOTH the count and the rhythm

**Implementation:**
- N_spikes = ceil(N_max × pixel)  ← more spikes = brighter
- ISI = -(T_max - T_min) × pixel + T_max  ← smaller gap = brighter

With N_max=5: a bright pixel (p=1.0) fires 5 spikes at 2ms intervals.
              A dim pixel (p=0.2) fires 1 spike.

**Why robust to hardware?** A single spike can be lost (stuck-at-fault defect).
A burst of 5 spikes → much harder to lose all of them!

**Strengths:** Best hardware fault tolerance. Best network compression.
             Fastest training convergence
**Weakness:** Large area on chip (needs counters for burst generation)

---

## The Network Architecture

```
Input Layer (784 neurons)
    │  each neuron = one pixel
    │  encodes pixel as spikes via chosen coding scheme
    │
    │ [W: 784 × 100 weights, learned by STDP]
    ▼
Excitatory Layer (100 neurons)
    │  Leaky Integrate-and-Fire neurons
    │  Accumulate weighted spike inputs
    │  Fire when membrane potential ≥ threshold
    │
    ├─── one-to-one ──► Inhibitory Layer (100 neurons)
    │                       │
    │    ◄── all-to-all ────┘  (except self)
    │    (lateral inhibition)
    ▼
Winner-Take-All Competition
    └── Most active neuron "wins", others suppressed
        → Each neuron learns ONE feature
```

**Key mechanisms:**

**LIF Neurons:** Like a leaky capacitor. Incoming spikes charge the membrane.
The charge leaks away over time (τ_m = 10ms). When it reaches threshold → SPIKE, RESET.

**WTA (Winner-Take-All):** When neuron i fires, it triggers inhibitory neurons that
suppress all OTHER excitatory neurons. This forces 100 neurons to learn 100 DIFFERENT
digit features (not all learn the same "5"-detector).

**Threshold Adaptation:** Neurons that fire a lot get a higher threshold,
making them harder to fire again. This encourages quiet neurons to learn new features.

---

## STDP Learning — No Backpropagation!

**Hebbian rule:** "Neurons that fire together, wire together"

**STDP adds timing:**
- Pre fires BEFORE post → **strengthen** the synapse (the pre "caused" the post)
- Pre fires AFTER post → **weaken** the synapse (the pre arrived too late to matter)

```
Δw = +μ+ · w · (1-w)    if pre fires before post   [potentiation]
Δw = -μ- · w · (1-w)    if pre fires after  post   [depression]
```

The w(1-w) factor keeps weights bounded in [0,1] and makes changes smaller near the
boundaries — preventing runaway weight growth.

After training:
1. We run each training image and record which of the 100 neurons fired most
2. Assign each neuron the label of the class it "preferred" most
3. During inference: sum activity per class → pick winner

**This is 100% unsupervised** — the network never sees the labels during training!

---

## Key Findings

### Speed & Efficiency
| Scheme | Inference latency | Input spikes | Relative SOPs |
|--------|-------------------|--------------|---------------|
| Rate   | 150ms (baseline)  | 689 / image  | 1× (baseline) |
| **TTFS** | **20ms (7.5× faster)** | **166 / image** | **6.5× fewer** |
| Phase  | 30ms              | 20,325 / image | 5.8× MORE |
| Burst  | 30ms              | 598 / image  | 1.75× fewer |

**→ TTFS is the fastest and most efficient for inference**

### Noise Robustness
Phase coding wins because: small noise only affects LSB phases (low weight → low impact).

### Hardware Compression
Burst coding wins because:
- Multiple spikes per neuron → weights need to be "remembered" precisely
- This forces weights to cluster → better compression (pruning)
- Burst pattern is redundant → survives bit flips (fault tolerance)

### The Big Takeaway
**There is no single "best" coding scheme.** Each has a niche:
- Speed-critical, energy-limited? → **TTFS**
- Noisy real-world sensors?       → **Phase**
- Edge device, compressed model?  → **Burst**
- Simple baseline?                → **Rate**

---

## How This Code Maps to the Paper

| Paper Section | Our Code |
|---------------|----------|
| Section 2: Neural Models | `models/lif_neuron.py`, `models/stdp.py` |
| Fig 1: Network Architecture | `models/network.py` |
| Section 2: Coding Schemes | `coding/rate.py`, `coding/ttfs.py`, `coding/phase.py`, `coding/burst.py` |
| Table 1: SNN Parameters | `config.py: SNN_PARAMS` |
| Table 2: Coding Parameters | `config.py: CODING_PARAMS` |
| Section 3: Classification | `experiments/train.py`, `experiments/evaluate.py` |
| Section 3: Input Noise | `experiments/noise_analysis.py` |
| Section 3: Pruning | `experiments/pruning.py` |
| Section 3: Quantization | `experiments/quantization.py` |
| Figure 3: Rasters | `utils/visualization.py: plot_spike_rasters()` |
| Figure 15: Radar | `utils/visualization.py: plot_radar_chart()` |

---

## Glossary

| Term | Meaning |
|------|---------|
| Spike | A brief electrical pulse fired by a neuron (binary event) |
| Membrane potential | The neuron's "charge level" — accumulates until threshold |
| Threshold | The charge level at which a neuron fires |
| Refractory period | "Rest time" after firing during which a neuron can't fire again |
| STDP | Learning rule based on precise spike timing (not just rates) |
| WTA | Lateral inhibition — competition forces feature diversity |
| LIF | Leaky Integrate-and-Fire — simplest realistic neuron model |
| SOP | Synaptic Operation: one spike × one synapse = 1 energy unit |
| Pruning | Removing small weights to compress the network |
| Quantization | Reducing weight precision (32-bit → 4-bit, etc.) |
| ISI | Inter-Spike Interval: time gap between consecutive spikes |
| TTFS | Time-To-First-Spike: information encoded in when first spike occurs |
| Neuromorphic | Brain-inspired computing hardware (e.g., Intel Loihi, IBM TrueNorth) |
