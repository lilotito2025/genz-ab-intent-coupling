"""
GRN-Lite v1 — Compact Gene Regulatory Network for robot controller modulation.

Architecture:
- 3 genes: G0=FAR, G1=CAPTURE, G2=TRACK
- 6 sensors: d_norm, ddot_norm, clip_norm, gv_norm, task_norm, style_norm
- Epigenetic smoothing: m_j[t] = (1-alpha)*m_j[t-1] + alpha*sigmoid(theta_j·s + bias_j)
- Outputs: kd_factor, kd_cap_eff (per simulation step). kp_factor fixed at 0.50.
"""
import math
from dataclasses import dataclass, field
from typing import List

# --- Constants ---
N_GENES   = 3
N_SENSORS = 6
GRN_GENOME_LEN = N_GENES * 10   # 6 weights + 1 bias + 3 output weights (dkdf, dcap, dkpc) = 10 per gene
KP_FACTOR_FIXED = 0.80          # raised from 0.50; effective KP = 120×0.80 = 96 N/m

ALPHA_EPI = 0.05   # epigenetic smoothing factor

# Output weight bounds (used for clamping during mutation)
BOUNDS = {
    "theta": (-6.0, 6.0),
    "bias":  (-3.0, 3.0),
    "dkdf":  (-2.0, 5.0),
    "dcap":  (0.0, 10.0),
    "dkpc":  (-5.0, 3.0),   # near-field kp boost (negative = no boost initially)
}

# Sensor encoding for task/style
TASK_ENC  = {"reach": 0.0, "hold": 0.5, "track": 1.0}
STYLE_ENC = {"soft": 0.0, "precise": 0.5, "firm": 1.0}


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def _softplus(x: float) -> float:
    """Softplus activation — ensures non-negative output."""
    if x > 20.0: return x
    return math.log(1.0 + math.exp(x))


@dataclass
class GRNGene:
    theta: List[float]   # N_SENSORS weights
    bias:  float
    dkdf:  float         # delta kd_factor contribution
    dcap:  float         # delta kd_cap_eff contribution
    dkpc:  float         # delta kp_cap_eff contribution (near-field only)


@dataclass
class GRNLiteGenome:
    genes: List[GRNGene]
    # Epigenetic state — reset each episode, NOT evolved
    m: List[float] = field(default_factory=lambda: [0.0] * N_GENES)

    def reset_epi_state(self):
        """Call at start of each episode."""
        self.m = [0.0] * N_GENES


# ---------------------------------------------------------------------------
# Pack / Unpack helpers
# ---------------------------------------------------------------------------

def vector_to_grn(vec: List[float]) -> GRNLiteGenome:
    """Pack flat 30-float vector into GRNLiteGenome."""
    assert len(vec) == GRN_GENOME_LEN, f"Expected {GRN_GENOME_LEN} floats, got {len(vec)}"
    genes = []
    for j in range(N_GENES):
        base = j * 10
        gene = GRNGene(
            theta = list(vec[base:base+6]),
            bias  = vec[base+6],
            dkdf  = vec[base+7],
            dcap  = vec[base+8],
            dkpc  = vec[base+9],
        )
        genes.append(gene)
    return GRNLiteGenome(genes=genes)


def grn_to_vector(genome: GRNLiteGenome) -> List[float]:
    """Unpack GRNLiteGenome to flat 30-float vector."""
    vec = []
    for gene in genome.genes:
        vec.extend(gene.theta)
        vec.append(gene.bias)
        vec.append(gene.dkdf)
        vec.append(gene.dcap)
        vec.append(gene.dkpc)
    return vec


# ---------------------------------------------------------------------------
# Sensor extraction
# ---------------------------------------------------------------------------

def extract_sensors(
    d: float,
    d_dot: float,
    max_ratio: float,
    goal_vel_mag: float,
    task: str,
    style: str,
) -> List[float]:
    """
    Compute the 6 normalized sensors from current sim state.

    s0 = d_norm      : distance (0.5m ref)
    s1 = ddot_norm   : radial speed mapped to [0,1] ([-1,1] m/s range)
    s2 = clip_norm   : torque overshoot ratio (1.0 = at MAX_TORQUE)
    s3 = gv_norm     : goal speed (1 m/s ref)
    s4 = task_norm   : reach=0, hold=0.5, track=1
    s5 = style_norm  : soft=0, precise=0.5, firm=1
    """
    s0 = max(0.0, min(1.0, d / 0.50))
    s1 = max(0.0, min(1.0, (d_dot + 1.0) / 2.0))
    s2 = max(0.0, min(1.0, max_ratio / 1.10))
    s3 = max(0.0, min(1.0, goal_vel_mag / 1.0))
    s4 = TASK_ENC.get(task, 0.5)
    s5 = STYLE_ENC.get(style, 1.0)
    return [s0, s1, s2, s3, s4, s5]


# ---------------------------------------------------------------------------
# GRN Forward Pass (called each sim step)
# ---------------------------------------------------------------------------

def grn_step(
    genome: GRNLiteGenome,
    sensors: List[float],
) -> dict:
    """
    One GRN forward pass with epigenetic smoothing.

    Updates genome.m in-place.
    Returns dict with kp_factor (fixed), kd_factor, kd_cap_eff, kp_cap_eff.
    """
    m = genome.m
    for j, gene in enumerate(genome.genes):
        # Gene expression: sigmoid(theta·s + bias)
        z = sum(gene.theta[i] * sensors[i] for i in range(N_SENSORS)) + gene.bias
        e_j = _sigmoid(z)
        # Epigenetic smoothing
        m[j] = (1.0 - ALPHA_EPI) * m[j] + ALPHA_EPI * e_j

    # Aggregate modulation outputs (global kp_factor is FIXED)
    kd_delta  = sum(m[j] * genome.genes[j].dkdf for j in range(N_GENES))
    cap_raw   = sum(m[j] * genome.genes[j].dcap  for j in range(N_GENES))
    kpc_raw   = sum(m[j] * genome.genes[j].dkpc  for j in range(N_GENES))

    kd_factor   = max(0.1, min(15.0, 1.0 + kd_delta))   # clamped to [0.1, 15.0]
    kd_cap_eff  = _softplus(cap_raw)   # non-negative; extra kd inside capture zone
    kp_cap_eff  = _softplus(kpc_raw)   # non-negative; extra kp inside capture zone

    return {
        "kp_factor":  KP_FACTOR_FIXED,
        "kd_factor":  kd_factor,
        "kd_cap_eff": kd_cap_eff,
        "kp_cap_eff": kp_cap_eff,   # near-field only — applied in mjx_env
    }


# ---------------------------------------------------------------------------
# Teacher seed vector (derived from flat D1 best genome)
# Flat D1 best: kd_near=26.41, d0=0.0104, w=194.5, kp_near=0.281, kd_cap=15.9
# ---------------------------------------------------------------------------

def make_teacher_seed_vector() -> List[float]:
    """
    Construct a GRN vector that emulates flat-genome D1 behavior in the capture zone.

    Sensor layout: [d_norm, ddot_norm, clip_norm, gv_norm, task_norm, style_norm]
                   indices:  s0         s1          s2        s3        s4          s5

    G0=FAR  : mostly OFF in capture regime → zero outputs
    G1=CAPTURE: ON when d small AND style=firm → match D1's near-field behavior
    G2=TRACK : OFF for hold regime → zero outputs

    Design:
    - G1 fires high (e~0.9) when: s0 small (d<0.05), s5=1.0 (firm), s4=0.5 (hold)
      theta_1 = [-6, 0, 0, 0, 0, +3]  + bias = +1.0
      → at s0=0.1, s5=1.0: z = -0.6 + 3.0 + 1.0 = 3.4 → sigmoid = 0.97  ✓
      → at s0=0.9, s5=0.0: z = -5.4 + 0.0 + 1.0 = -4.4 → sigmoid = 0.01 ✓

    - G1 output params match D1's near-field: kp slightly reduced, kd_cap moderate
      dkpf=-0.5: kp_factor = 1 + 0.97*(-0.5) ≈ 0.51 (moderate stiffness reduction)
      dkdf=+0.5: kd_factor = 1 + 0.97*(0.50) ≈ 1.48 (slight damping increase)
      dcap=5.0 : kd_cap_eff = softplus(0.97*5.0) = softplus(4.85) ≈ 4.9 (moderate capture boost)

    Note: effective capture damping = KD_SERVO*kd_factor*(1+beta*kd_cap_eff)
          At d=0: 6.0 * 1.48 * (1 + 1.0 * 4.9) = 6.0 * 1.48 * 5.9 ≈ 52 Nm·s/rad
          D1 achieved dwell with net damping ~34 → this is slightly higher but in range.
    """
    # G0 = FAR: OFF in capture regime, zero outputs
    g0_theta = [-1.0, 0.0, 0.0, 0.0, -3.0, 0.0]
    g0_bias  = -2.0
    g0_dkdf  = 0.0
    g0_dcap  = 0.0
    g0_dkpc  = -5.0   # no kp boost from FAR gene

    # G1 = CAPTURE: fires when d small AND style=firm
    g1_theta = [-6.0, 0.0, 0.0, 0.0, 0.0, 3.0]
    g1_bias  = 1.0
    g1_dkdf  = 3.4    # kd_factor → 4.4 = D1's kd_near(26.4) / KD_SERVO(6.0)
    g1_dcap  = 9.0    # kd_cap_eff via softplus(0.97*9) ≈ 8.7
    g1_dkpc  = 1.5    # kp_cap_eff via softplus(0.97*1.5) ≈ 1.3 → effective kp×2.3 inside 5cm

    # G2 = TRACK: fires when goal velocity is high
    g2_theta = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0]
    g2_bias  = -2.0
    g2_dkdf  = 2.0
    g2_dcap  = 0.0
    g2_dkpc  = -5.0   # no kp boost from TRACK gene

    vec = (
        g0_theta + [g0_bias, g0_dkdf, g0_dcap, g0_dkpc] +
        g1_theta + [g1_bias, g1_dkdf, g1_dcap, g1_dkpc] +
        g2_theta + [g2_bias, g2_dkdf, g2_dcap, g2_dkpc]
    )
    assert len(vec) == GRN_GENOME_LEN, f"Teacher seed length mismatch: {len(vec)}"
    return vec
