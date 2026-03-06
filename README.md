# GenZ A+B — Intent Coupling Benchmark v1

> **Cognitive-Motor Coupling: Does a simple cognitive intent layer modulate a frozen physical controller without retuning it?**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/physics-MuJoCo%20MJX-orange.svg)](https://mujoco.org/)

---

## What is this?

**GenZ A+B** is a benchmark that evaluates the integration of two distinct AI layers for robotics:

| Layer | Role | Implementation |
|:-----:|:----:|:--------------:|
| **GenZ-A** | Physical motor controller (GRN/VRL) | Frozen 30-float genome, KUKA iiwa 7DOF |
| **GenZ-B** | Cognitive intent layer (stub) | `IntentModulator` — semantic → physical parameter map |

The key question: **can a high-level cognitive label (`gentle`, `medium`, `firm`) produce measurably distinct, stable contact behaviours in the physical layer — without changing a single weight in the controller?**

```
GenZ-B  [IntentModulator]
    ↓  target_z + kp/kd biases (±5-12%) + v_max_cap
GenZ-A  [GRN/VRL — genome FROZEN, 30 floats]
    ↓  torque commands
MuJoCo  [physics — 4 surface conditions]
```

---

## Results (960 episodes, 20 seeds)

### Rigid Surface

| Intent | Force (N) | Stability (s) | p95_clip |
|:------:|:---------:|:-------------:|:--------:|
| gentle | 26.9 ± 0.1 | 0.95 ⚠️ | **0.000** |
| medium | 32.4 ± 0.0 | 2.75 ✅ | **0.000** |
| firm   | 35.4 ± 0.0 | 4.93 ✅ | **0.000** |

**Force separation per step: +5.5N (gentle→medium), +3.1N (medium→firm)**  
**p95_clip = 0.000 universally** — VRL torque limiter never saturated across all 960 episodes.

### Key Findings

- ✅ **Q1 — Intents are distinguishable**: 3 clearly separated force profiles on rigid surface
- ⚠️ **Q2 — Stability preserved**: medium & firm stable everywhere; `gentle` is at the gravitational floor (feather-touch)
- ✅ **Q3 — Semantic response**: force ordering G<M<F holds on 3/4 surfaces
- 🔬 **Q4 — Emergent corporal vocabulary**: Partially confirmed; tilted surface shows interesting geometry effects

### Tilted Surface Highlight

`firm` on 10° tilted surface → **46.9N / 6.74s** (most stable result in entire benchmark).  
The tilt increases the effective normal force component — the controller naturally amplifies contact without any reprogramming.

---

## Architecture Deep-Dive

### Intent Modulator (GenZ-B stub)

The `IntentModulator` translates a semantic label into physics parameters:

```python
IntentModulator("gentle")  # → target_z=0.790m, kp_bias=0.85, kd_bias=1.08, v_max=0.45
IntentModulator("medium")  # → target_z=0.744m, kp_bias=0.95, kd_bias=1.02, v_max=0.75
IntentModulator("firm")    # → target_z=0.680m, kp_bias=1.05, kd_bias=0.97, v_max=1.00
```

Force emerges from impedance physics, not a force controller:
```
F_contact ≈ F_gravity_baseline + K_eff × (SURFACE_Z − target_z)
          ≈ 32N + 109 N/m × Δz
```

### What GenZ-B Does NOT Touch
- GRN genome weights (30 floats — frozen)
- VRL (Variable Rate Limiter) — never bypassed
- MAX_TORQUE hard clamp — unchanged
- Any internal GRN state or epigenetic variables

### GenZ-A Controller (D2v14 — Frozen)

- **Architecture:** Gene Regulatory Network (GRN) + Variable Rate Limiter (VRL)
- **Genome:** 30 floats × 3 genes (θ×6, bias, dkdf, dcap, dkpc per gene)
- **Training:** MuJoCo MJX, Gen 60 native adaptation, RobustFit = 540.3
- **Validated capabilities:**
  - 100% Success@3cm zero-shot in MJX
  - Generalisation: 10/10 physical conditions (payload, friction, mass, latency)
  - Contact stability: 4.72s @ 42N, p95_clip=0.000
  - Force window: 30–40N functional band

---

## Surfaces Tested

| Surface | Physics | Notes |
|:-------:|:-------:|:-----:|
| `rigid_surface` | solref=-2000, solimp=0.9 | Baseline |
| `soft_surface` | solref=-100, solimp=0.6 | Compliant contact |
| `noisy_surface_pose` | rigid + position noise ±5mm | Pose uncertainty |
| `tilted_surface_10deg` | rigid + 10° Y-axis tilt | Geometry variation |

---

## Usage

```bash
# Prerequisites
pip install mujoco numpy matplotlib

# Quick validation (2 seeds, ~3 min)
python -m genz.genz_ab_intent_coupling_v1 \
    --genome logs_mjx_d2v14_adapt_short/best_genome.json \
    --seeds 2 --no_plots

# Full benchmark (20 seeds, ~28 min, includes plots)
python -m genz.genz_ab_intent_coupling_v1 \
    --genome logs_mjx_d2v14_adapt_short/best_genome.json \
    --seeds 20
```

### Outputs

| File | Description |
|:-----|:------------|
| `logs_mjx_intent_coupling/intent_coupling_v1_raw.csv` | All episode rows (960 rows at 20 seeds) |
| `logs_mjx_intent_coupling/intent_coupling_v1_summary.json` | Aggregated per intent×surface |
| `logs_mjx_intent_coupling/figures/*.png` | 6 plots (force vs time × 4, stability bar, heatmap) |
| `docs/D2v14_INTENT_COUPLING_V1.md` | Full benchmark report with tables |

---

## Repository Structure

```
GenZ-A+B/
├── genz/
│   ├── genz_ab_intent_coupling_v1.py   ← Main benchmark script
│   ├── grn_lite.py                      ← GRN controller core
│   ├── mjx_env.py                       ← MuJoCo environment
│   └── intent.py                        ← IntentPacket schema
├── logs_mjx_d2v14_adapt_short/
│   └── best_genome.json                 ← Frozen D2v14 genome (30 floats)
├── logs_mjx_intent_coupling/
│   ├── intent_coupling_v1_raw.csv
│   ├── intent_coupling_v1_summary.json
│   └── figures/
├── docs/
│   ├── D2v14_BITACORA.md               ← Full engineering log
│   ├── D2v14_INTENT_COUPLING_V1.md     ← Benchmark report
│   └── ...
└── README.md
```

---

## Background: GenZ-A Validated Capabilities

Before this benchmark, GenZ-A had demonstrated:

| Benchmark | Result |
|:----------|:------:|
| Success@3cm reach/hold | **100%** zero-shot in MJX |
| Physical generalisation (payload, friction, mass, latency) | **10/10** conditions PASS |
| Contact surface stability | **4.72s** @ 42N, p95_clip=0.000 |
| Force targeting window (30–40N) | **Functional** on 5/5 surfaces |
| Industry comparison vs PD/Smith | **17× more torque-efficient** |

This benchmark extends those results into **semantic intent modulation** — the first step toward a full cognitive-motor hierarchy.

---

## Roadmap

- [x] v1: Intent Coupling (gentle/medium/firm) — target_z modulation
- [ ] v2: Gravity-compensated gentle mode (expand operating window below 26N)
- [ ] v3: Dynamic intent transitions (mid-episode intent switching)
- [ ] v4: Real GenZ-B cognitive layer (LLM-driven intent from task description)
- [ ] v5: Multi-robot generalisation

---

## Citation

```bibtex
@misc{genza_plus_b_2026,
  title   = {GenZ A+B: Intent Coupling Benchmark v1 — Cognitive-Motor Integration for Robotic Contact Control},
  author  = {L. Geo},
  year    = {2026},
  url     = {https://github.com/lgeo-dev/genz-ab-intent-coupling}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
