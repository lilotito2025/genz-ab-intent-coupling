# GenZ A+B Intent Coupling Benchmark — v1

**Genome:** `logs_mjx_d2v14_adapt_short/best_genome.json`  
**Seeds:** 20 per intent per surface  
**Intents:** gentle, medium, firm  
**Surfaces:** rigid_surface, soft_surface, noisy_surface_pose, tilted_surface_10deg  

## GenZ-B Semantic Map

| Intent | z-offset (cm) | Expected Force (N) | kp_bias | kd_bias | v_max_cap |
|:------:|:-------------:|:------------------:|:-------:|:-------:|:---------:|
| gentle | +11.0 cm above | 28 N | 0.85 | 1.08 | 0.45 |
| medium | +6.4 cm above | 32 N | 0.95 | 1.02 | 0.75 |
| firm | +0.0 cm above | 36 N | 1.05 | 0.97 | 1.00 |

## Surface: rigid_surface

| Intent | Force Mean ± Std (N) | Expected (N) | Error (N) | Stability (s) | Settling (s) | Band Exits | P95 Clip |
|:------:|:-------------------:|:------------:|:---------:|:------------:|:------------:|:----------:|:--------:|
| gentle | 26.9 ± 0.1 | 28 | 1.1 | ⚠️ 0.95 | 9.05 | 0.0 | 0.0000 |
| medium | 32.4 ± 0.0 | 32 | 1.1 | ✅ 2.75 | 7.36 | 0.0 | 0.0000 |
| firm | 35.4 ± 0.0 | 36 | 4.2 | ✅ 4.93 | 5.59 | 0.0 | 0.0000 |

## Surface: soft_surface

| Intent | Force Mean ± Std (N) | Expected (N) | Error (N) | Stability (s) | Settling (s) | Band Exits | P95 Clip |
|:------:|:-------------------:|:------------:|:---------:|:------------:|:------------:|:----------:|:--------:|
| gentle | 25.3 ± 0.0 | 28 | 2.7 | ⚠️ 0.95 | 9.07 | 64.4 | 0.0000 |
| medium | 31.0 ± 0.0 | 32 | 0.1 | ✅ 3.23 | 7.11 | 0.0 | 0.0000 |
| firm | 34.3 ± 0.0 | 36 | 4.0 | ✅ 5.76 | 5.69 | 0.0 | 0.0000 |

## Surface: noisy_surface_pose

| Intent | Force Mean ± Std (N) | Expected (N) | Error (N) | Stability (s) | Settling (s) | Band Exits | P95 Clip |
|:------:|:-------------------:|:------------:|:---------:|:------------:|:------------:|:----------:|:--------:|
| gentle | 26.6 ± 0.6 | 28 | 1.4 | ⚠️ 0.91 | 9.10 | 49.0 | 0.0000 |
| medium | 31.0 ± 2.9 | 32 | 2.7 | ✅ 2.85 | 7.81 | 0.0 | 0.0000 |
| firm | 35.2 ± 0.5 | 36 | 3.9 | ✅ 4.89 | 5.66 | 0.0 | 0.0000 |

## Surface: tilted_surface_10deg

| Intent | Force Mean ± Std (N) | Expected (N) | Error (N) | Stability (s) | Settling (s) | Band Exits | P95 Clip |
|:------:|:-------------------:|:------------:|:---------:|:------------:|:------------:|:----------:|:--------:|
| gentle | 31.2 ± 0.0 | 28 | 3.2 | ✅ 2.04 | 7.96 | 0.0 | 0.0000 |
| medium | 28.0 ± 0.0 | 32 | 2.0 | ✅ 3.61 | 7.47 | 0.0 | 0.0000 |
| firm | 46.9 ± 0.0 | 36 | 14.2 | ✅ 6.74 | 10.00 | 0.0 | 0.0000 |

## Figures

### Force vs Time — rigid_surface

![rigid_surface](logs_mjx_intent_coupling\figures\force_vs_time_rigid_surface.png)

### Force vs Time — soft_surface

![soft_surface](logs_mjx_intent_coupling\figures\force_vs_time_soft_surface.png)

### Force vs Time — noisy_surface_pose

![noisy_surface_pose](logs_mjx_intent_coupling\figures\force_vs_time_noisy_surface_pose.png)

### Force vs Time — tilted_surface_10deg

![tilted_surface_10deg](logs_mjx_intent_coupling\figures\force_vs_time_tilted_surface_10deg.png)

### Stability Distribution

![stability](logs_mjx_intent_coupling\figures\stability_distribution.png)

### Force Distribution

![force_dist](logs_mjx_intent_coupling\figures\force_distribution.png)

### Intent × Surface Heatmap

![heatmap](logs_mjx_intent_coupling\figures\intent_surface_heatmap.png)

---

## Automated Conclusion

### Q1 — Do intents produce distinguishable contact profiles?

  **YES** ✅

  Rigid surface forces: gentle=26.9N, medium=32.4N, firm=35.4N

### Q2 — Is GenZ-A stability preserved?

  **NO** ❌

  (Pass threshold: ≥2.0s contact stability)

### Q3 — Does the system respond semantically to intent?

  **YES** ✅

  Force ordering (gentle<medium<firm) holds on 3/4 surfaces:

  - `rigid_surface`: MONOTONE ✓  (26.9 < 32.4 < 35.4 N)
  - `soft_surface`: MONOTONE ✓  (25.3 < 31.0 < 34.3 N)
  - `noisy_surface_pose`: MONOTONE ✓  (26.6 < 31.0 < 35.2 N)
  - `tilted_surface_10deg`: NON-MONOTONE  (31.2 / 28.0 / 46.9 N)

### Q4 — Is an emergent corporal vocabulary observed?

  **NO** ❌

  Partial or insufficient coupling detected. Review surface monotonicity
  details above. The z-offset map may need recalibration for specific surfaces.

---

## Physical Note

GenZ-B modulates the **virtual target position** (`target_z`) along the gravity axis and applies ±5–12% post-GRN gain biases. The force emerges from the arm's impedance interacting with the surface — the controller never receives an explicit force command.

This is consistent with the D2v14 operational map:

| Intent | z-offset | Mechanism | Expected Force |
|:------:|:--------:|:---------:|:--------------:|
| gentle | +11.0 cm above surface | Impedance + gravity bias | ~28 N |
| medium | +6.4 cm above surface | Impedance + gravity bias | ~32 N |
| firm | +0.0 cm above surface | Impedance + gravity bias | ~36 N |

