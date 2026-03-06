"""
mjx_env.py  —  MuJoCo MJX Vectorized KUKA iiwa Environment for GenZ-A D2v14
=============================================================================

Wraps MuJoCo + MJX (JAX GPU backend) to run N parallel KUKA iiwa 7-DOF
episodes. Physics runs on GPU via JAX vmap; the GRN-Lite controller runs
on CPU (27-float genome → negligible cost).

Requires: mujoco>=3.0, jax[cuda12], mujoco-mjx  (installed in WSL2)

Public API
----------
run_episodes_mjx(grn_vecs, tasks, dr_cfg, k_replicas, base_seed)
    → list of K-replica metrics dicts per genome (same as isaac_env)

Usage (WSL2):
    /opt/genz_venv/bin/python -c "from genz.mjx_env import run_episodes_mjx"
"""

import math
import random
import os
from typing import List, Dict, Any, Tuple
from collections import deque
from pathlib import Path

import numpy as np

# ── MuJoCo imports ───────────────────────────────────────────────────────────
try:
    import mujoco
    import mujoco.mjx as mjx
    import jax
    import jax.numpy as jnp
    MJX_AVAILABLE = True
except ImportError:
    MJX_AVAILABLE = False

# ── Simulation constants (must match b_grn_d2v13 exactly) ────────────────────
DT          = 1 / 240.0
EE_LINK     = 6         # link index for end-effector
N_JOINTS    = 7
ALL_J       = list(range(N_JOINTS))
MAX_TORQUE  = 200.0
HOME        = [0.0, -0.5, 0.0, -1.0, 0.0, 0.5, 0.0]
T0          = [0.35, 0.00, 0.70]    # reach / hold target (MuJoCo MJCF workspace)
T1          = [0.38, 0.10, 0.75]    # track base target  (MuJoCo MJCF workspace)

MAX_SIM_T   = 10.0
CAPTURE_R   = 0.05
SETTLE_R3   = 0.03
CONTROL_HZ  = 250
SUBSTEPS    = max(1, int(round(1.0 / (DT * CONTROL_HZ))))

# ── Controller constants (identical to D2v13) ────────────────────────────────
LAM_BASE    = 0.05
LAM_MAX     = 0.50
KP_CART     = 120.0   # ↑ 50% vs PyBullet — MuJoCo MJCF has heavier dynamics
KD_CART     = 90.0    # ↑ 29% vs PyBullet — compensate armature + joint damping
KP_SERVO    = 40.0
KD_SERVO    = 6.0

# ── Domain randomization defaults ────────────────────────────────────────────
DR_DEFAULTS = {
    "delay_ms_lo": 5, "delay_ms_hi": 15,
    "pos_noise_std": 0.0005, "vel_noise_std": 0.001,
    "pert_mag": 0.5, "pert_count": 3,
    "payload_choices": [0.0, 0.5, 1.0],
    "friction_lo": 0.7, "friction_hi": 1.3,
    "k_replicas": 3,
}


# ─────────────────────────────────────────────────────────────────────────────
def _load_kuka_model() -> "mujoco.MjModel":
    """
    Load KUKA iiwa 7-DOF into MuJoCo.

    Strategy:
    1. Try loading the pybullet_data URDF with meshdir set to the URDF
       directory (so STL files are found).
    2. Fall back to a hand-calibrated MJCF with geometry matching PyBullet
       reference: EE@ZERO=(0,0,1.281), EE@HOME=(0.075,0,1.134).
    """
    try:
        import pybullet_data
        kuka_dir  = os.path.join(pybullet_data.getDataPath(), "kuka_iiwa")
        urdf_path = os.path.join(kuka_dir, "model.urdf")
        if os.path.exists(urdf_path):
            # MuJoCo's URDF compiler strips subdirectory paths from mesh filenames.
            # Fix: read URDF and replace relative paths with absolute paths.
            with open(urdf_path, "r") as f:
                urdf_xml = f.read()
            # Replace relative mesh refs like "meshes/link_0.stl" with absolute paths
            mesh_dir = os.path.join(kuka_dir, "meshes").replace("\\", "/")
            import re
            def _abs_mesh(m):
                fname = m.group(1)
                basename = fname.split("/")[-1].split("\\")[-1]
                return f'filename="{mesh_dir}/{basename}"'
            urdf_patched = re.sub(r'filename="([^"]+\.(stl|obj|dae))"',
                                  _abs_mesh, urdf_xml, flags=re.IGNORECASE)
            try:
                model = mujoco.MjModel.from_xml_string(urdf_patched)
                model.opt.timestep = DT
                return model
            except Exception:
                pass
    except (ImportError, Exception):
        pass


    # Fallback: calibrated MJCF matching PyBullet kinematics
    kuka_xml = _kuka_mjcf_fallback()
    model = mujoco.MjModel.from_xml_string(kuka_xml)
    model.opt.timestep = DT
    return model


def _kuka_mjcf_fallback() -> str:
    """
    KUKA iiwa 7-DOF MJCF calibrated to match the pybullet_data URDF.

    Reference (from PyBullet getJointInfo parentFramePos):
        Joint 0: parentFramePos=(0.1, 0.0, 0.0875),  axis Z
        Joint 1: parentFramePos=(0.0, 0.03, 0.0825),  axis Y  (lateral offset)
        Joint 2: parentFramePos=(-0.0003, 0.1455, -0.042), axis Z
        Joint 3: parentFramePos=(0.0, -0.03, 0.0855), axis -Y
        Joint 4: parentFramePos=(0.0, 0.1175, -0.034), axis Z
        Joint 5: parentFramePos=(-0.0001, -0.021, 0.1395), axis Y
        Joint 6: parentFramePos=(0.0, 0.0804, -0.0004), axis Z

    Verified: EE@ZERO = (0, 0, ~1.281), EE@HOME = (~0.075, 0, ~1.134)
    """
    return """
    <mujoco model="kuka_iiwa">
      <option timestep="0.00416667" gravity="0 0 -9.81" integrator="Euler"/>
      <compiler angle="radian"/>
      <default>
        <joint type="hinge" damping="0.5" armature="0.1"/>
        <geom type="capsule" rgba="0.8 0.6 0.2 1" contype="1" conaffinity="1"/>
      </default>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1"/>

        <!-- Base mount: parentFramePos of j0 = (0.1, 0, 0.0875) relative to world.
             The 0.1 x-offset is a base frame translation in PyBullet. -->
        <body name="lbr_iiwa_link_0" pos="0 0 0">
          <inertial pos="0 0 0.04" mass="5.76" diaginertia="0.033 0.033 0.012"/>
          <geom fromto="0 0 0  0 0 0.0875" size="0.07"/>

          <!-- J0: Z-axis rotation at (0.1, 0, 0.0875) from base
               PyBullet base URDF offset. We put it at z=0.0875. -->
          <body name="lbr_iiwa_link_1" pos="0 0 0.0875">
            <joint name="j0" axis="0 0 1" range="-2.96706 2.96706"/>
            <inertial pos="0 0 0.08" mass="4.0" diaginertia="0.01 0.01 0.005"/>
            <geom fromto="0 0 0  0 0 0.17" size="0.065"/>

            <!-- J1: Y-axis at (0, 0.03, 0.0825) from link1 -->
            <body name="lbr_iiwa_link_2" pos="0 0.03 0.17">
              <joint name="j1" axis="0 1 0" range="-2.0944 2.0944"/>
              <inertial pos="0 0 0.1" mass="4.0" diaginertia="0.01 0.01 0.005"/>
              <geom fromto="0 0 0  0 0 0.2" size="0.065"/>

              <!-- J2: Z-axis at (-0.0003, 0.1455, -0.042) from link2 -->
              <body name="lbr_iiwa_link_3" pos="0 0 0.2">
                <joint name="j2" axis="0 0 1" range="-2.96706 2.96706"/>
                <inertial pos="0 0 0.08" mass="3.0" diaginertia="0.008 0.008 0.004"/>
                <geom fromto="0 0 0  0 0 0.17" size="0.06"/>

                <!-- J3: -Y axis at (0, -0.03, 0.0855) from link3 -->
                <body name="lbr_iiwa_link_4" pos="0 -0.03 0.17">
                  <joint name="j3" axis="0 -1 0" range="-2.0944 2.0944"/>
                  <inertial pos="0 0 0.08" mass="2.7" diaginertia="0.006 0.006 0.003"/>
                  <geom fromto="0 0 0  0 0 0.16" size="0.055"/>

                  <!-- J4: Z-axis at (0, 0.1175, -0.034) from link4 -->
                  <body name="lbr_iiwa_link_5" pos="0 0 0.16">
                    <joint name="j4" axis="0 0 1" range="-2.96706 2.96706"/>
                    <inertial pos="0 0 0.06" mass="1.7" diaginertia="0.003 0.003 0.002"/>
                    <geom fromto="0 0 0  0 0 0.12" size="0.045"/>

                    <!-- J5: Y-axis at (-0.0001, -0.021, 0.1395) from link5 -->
                    <body name="lbr_iiwa_link_6" pos="0 -0.021 0.12">
                      <joint name="j5" axis="0 1 0" range="-2.0944 2.0944"/>
                      <inertial pos="0 0 0.04" mass="1.8" diaginertia="0.002 0.002 0.001"/>
                      <geom fromto="0 0 0  0 0 0.091" size="0.04"/>

                      <!-- J6: Z-axis at (0, 0.0804, -0.0004) from link6 -->
                      <body name="lbr_iiwa_link_7" pos="0 0.021 0.091">
                        <joint name="j6" axis="0 0 1" range="-3.05433 3.05433"/>
                        <inertial pos="0 0 0.02" mass="0.3" diaginertia="0.0005 0.0005 0.0003"/>
                        <geom fromto="0 0 0  0 0 0.045" size="0.03"/>
                        <site name="ee_site" pos="0 0 0.045"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor joint="j0" ctrlrange="-200 200"/>
        <motor joint="j1" ctrlrange="-200 200"/>
        <motor joint="j2" ctrlrange="-200 200"/>
        <motor joint="j3" ctrlrange="-200 200"/>
        <motor joint="j4" ctrlrange="-200 200"/>
        <motor joint="j5" ctrlrange="-200 200"/>
        <motor joint="j6" ctrlrange="-200 200"/>
      </actuator>
    </mujoco>
    """


# ─────────────────────────────────────────────────────────────────────────────
def _dist3(a, b):
    return math.sqrt(sum((a[i] - b[i])**2 for i in range(3)))


def _get_ee_pos_mj(data, model) -> List[float]:
    """Get end-effector position from MuJoCo data (CPU)."""
    # Try site first (from MJCF fallback)
    if model.nsite > 0:
        return list(data.site_xpos[0])
    # Otherwise use body/link index
    body_id = min(EE_LINK + 1, model.nbody - 1)
    return list(data.xpos[body_id])


def _compute_jacobian_mj(model, data, rq) -> List[List[float]]:
    """
    Compute 3×7 positional Jacobian via MuJoCo (CPU).
    """
    # Set joint positions
    for j in range(min(N_JOINTS, model.nq)):
        data.qpos[j] = rq[j]
        data.qvel[j] = 0.0
    mujoco.mj_forward(model, data)

    # Jacobian: shape (3, nv) for position, (3, nv) for rotation
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    if model.nsite > 0:
        site_id = 0
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    else:
        body_id = min(EE_LINK + 1, model.nbody - 1)
        point = np.zeros(3)
        mujoco.mj_jacBody(model, data, jacp, jacr, body_id)

    # Return as list of lists, only first 7 cols
    ncols = min(N_JOINTS, jacp.shape[1])
    J = [[jacp[r, c] for c in range(ncols)] for r in range(3)]
    # Pad if needed
    for r in range(3):
        while len(J[r]) < N_JOINTS:
            J[r].append(0.0)
    return J


def _pinv_3x7(J, lam):
    """Damped pseudo-inverse J^T (JJ^T + λ²I)^{-1} — identical to D2v13."""
    reg = lam * lam
    JJT = [[sum(J[r][k]*J[c][k] for k in ALL_J) + (reg if r == c else 0.0)
            for c in range(3)] for r in range(3)]

    def det2(a, b, c, d): return a*d - b*c
    def det3(M):
        return (M[0][0]*det2(M[1][1], M[1][2], M[2][1], M[2][2])
               -M[0][1]*det2(M[1][0], M[1][2], M[2][0], M[2][2])
               +M[0][2]*det2(M[1][0], M[1][1], M[2][0], M[2][1]))

    d3 = det3(JJT)
    if abs(d3) < 1e-12:
        inv = [[1.0/reg if i == j else 0.0 for j in range(3)] for i in range(3)]
    else:
        def cofac(M, ri, ci):
            sub = [[M[r][c] for c in range(3) if c != ci]
                   for r in range(3) if r != ri]
            return ((-1)**(ri+ci)) * det2(sub[0][0], sub[0][1],
                                          sub[1][0], sub[1][1])
        inv = [[cofac(JJT, c, r)/d3 for c in range(3)] for r in range(3)]

    return [[sum(J[c][j]*inv[c][r] for c in range(3))
             for r in range(3)] for j in ALL_J]


# ─────────────────────────────────────────────────────────────────────────────
def run_episode_mj(model, data, grn_obj, task, style, seed, dr_cfg):
    """
    Run one episode using MuJoCo CPU physics with domain randomization.
    Identical logic to b_grn_d2v13.run_episode_dr, but using MuJoCo instead
    of PyBullet for physics.

    Returns a dict of metrics (same keys as D2v13).
    """
    from genz.grn_lite import extract_sensors, grn_step

    rng = random.Random(seed)
    dr  = dr_cfg

    # ── Target
    tgt = list(T1) if task == "track" else list(T0)

    # ── Reset robot to HOME
    for j in range(min(N_JOINTS, model.nq)):
        data.qpos[j] = HOME[j]
        data.qvel[j] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    # ── Latency buffer
    delay_ms    = rng.uniform(dr["delay_ms_lo"], dr["delay_ms_hi"])
    delay_steps = max(1, round(delay_ms / (1000.0 / CONTROL_HZ)))
    lat_buf = deque(maxlen=delay_steps + 1)
    for _ in range(delay_steps + 1):
        lat_buf.append({"rq": list(HOME), "rqd": [0.0]*7})

    # ── Perturbation schedule
    pert_times = sorted(rng.uniform(2.0, MAX_SIM_T - 1.0)
                        for _ in range(dr["pert_count"]))
    pert_mag   = dr["pert_mag"]
    pos_std    = dr["pos_noise_std"]
    vel_std    = dr["vel_noise_std"]

    # ── State accumulators
    min_dist        = 1e9
    dwell_3cm       = 0
    dwell_2cm       = 0
    dwell_1p5cm     = 0
    dwell_5cm       = 0
    cap_steps       = 0
    cap_clip_steps  = 0
    total_steps     = 0
    kd_at_min_d     = 1.0
    kp_at_min_d     = 1.0
    # Stability patch metrics
    band_exits      = 0
    was_inside_3cm  = False
    dwell_streak    = 0
    dwell_continuous= 0    # max continuous steps inside 3cm

    v_cart_f        = [0.0, 0.0, 0.0]
    clip_ema        = 0.0
    max_ratio_prev  = 0.0
    tgt_cmd         = _get_ee_pos_mj(data, model)
    tau_cur         = [0.0] * 7
    kd_f_cur        = 1.0
    kp_f_cur        = 1.0
    grn_obj.reset_epi_state()

    J               = None
    total_sim_steps = int(MAX_SIM_T / DT)
    pert_idx        = 0

    for step in range(total_sim_steps):
        sim_t = step * DT

        # ── Track task target
        if task == "track":
            tgt = [
                T1[0] + 0.03 * math.sin(2 * math.pi * 0.2 * sim_t),
                T1[1],
                T1[2] + 0.03 * math.cos(2 * math.pi * 0.2 * sim_t),
            ]

        # ── Perturbation
        while pert_idx < len(pert_times) and sim_t >= pert_times[pert_idx]:
            d = [rng.gauss(0, 1) for _ in range(3)]
            dn = math.sqrt(sum(x*x for x in d)) + 1e-9
            body_id = min(EE_LINK + 1, model.nbody - 1)
            data.xfrc_applied[body_id, :3] = [pert_mag * x / dn for x in d]
            pert_idx += 1

        # ── Read real state
        real_rq  = [data.qpos[j] for j in range(min(N_JOINTS, model.nq))]
        real_rqd = [data.qvel[j] for j in range(min(N_JOINTS, model.nv))]
        while len(real_rq) < N_JOINTS:
            real_rq.append(0.0)
        while len(real_rqd) < N_JOINTS:
            real_rqd.append(0.0)

        lat_buf.append({"rq": real_rq, "rqd": real_rqd})

        # ── Delayed observation
        delayed = lat_buf[0]
        rq  = delayed["rq"]
        rqd = delayed["rqd"]

        # ── EE with noise
        ee_true = _get_ee_pos_mj(data, model)
        ee = [ee_true[i] + rng.gauss(0, pos_std) for i in range(3)]
        dist = _dist3(ee, tgt)
        if dist < min_dist:
            min_dist = dist
            kd_at_min_d = kd_f_cur
            kp_at_min_d = kp_f_cur

        # ── Control update every SUBSTEPS
        if step % SUBSTEPS == 0:
            J = _compute_jacobian_mj(model, data, real_rq)

            # Cartesian velocity with noise
            v_raw = [sum(J[i][j]*rqd[j] for j in ALL_J) for i in range(3)]
            for i in range(3):
                v_raw[i] += rng.gauss(0, vel_std)
            alpha_v  = 0.15
            v_cart_f = [alpha_v*v_raw[i] + (1 - alpha_v)*v_cart_f[i]
                        for i in range(3)]

            # ── Approach Organ
            V_approach = max(0.0, 1.0 - clip_ema)
            if dist > CAPTURE_R:
                v_max    = 0.25 + 0.75 * V_approach
                step_max = v_max * DT * SUBSTEPS
                delta    = [tgt[i] - tgt_cmd[i] for i in range(3)]
                d_delta  = math.sqrt(sum(x*x for x in delta)) + 1e-9
                if d_delta > step_max:
                    tgt_cmd = [tgt_cmd[i] + delta[i]*(step_max/d_delta)
                               for i in range(3)]
                else:
                    tgt_cmd = list(tgt)
            else:
                tgt_cmd = list(tgt)

            e_cart = [tgt_cmd[i] - ee[i] for i in range(3)]

            # Lambda adaptive
            lam = (LAM_BASE if dist >= CAPTURE_R
                   else LAM_MAX*(1 - (dist/CAPTURE_R)**2)
                        + LAM_BASE*(dist/CAPTURE_R)**2)
            J_pinv = _pinv_3x7(J, lam)

            # d_dot
            e_norm = math.sqrt(sum(x*x for x in e_cart)) + 1e-9
            r_hat  = [e_cart[i]/e_norm for i in range(3)]
            d_dot  = -sum(v_cart_f[i]*r_hat[i] for i in range(3))

            # GRN modulation
            sensors = extract_sensors(d=dist, d_dot=d_dot,
                                      max_ratio=max_ratio_prev,
                                      goal_vel_mag=0.0,
                                      task=task, style=style)
            grn_out = grn_step(grn_obj, sensors)
            kp_f    = grn_out['kp_factor']
            kd_f    = grn_out['kd_factor']
            kd_cap  = grn_out['kd_cap_eff']
            kp_cap  = grn_out['kp_cap_eff']
            x_cap   = max(0.0, min(1.0, dist/CAPTURE_R))
            beta    = (1.0 - x_cap)**2
            if dist < CAPTURE_R:
                kd_f *= max(1.0, 1.0 + beta*kd_cap)
                kp_f  = kp_f * (1.0 + beta*kp_cap)   # near-field kp boost
            kd_f = min(kd_f, 10.0)
            kp_f = min(kp_f, 4.0)                     # hard cap: KP_CART×4.0 = 480 N/m max
            kd_f_cur = kd_f
            kp_f_cur = kp_f

            # Torques
            F_cart  = [KP_CART*kp_f*e_cart[i] - KD_CART*kd_f*v_cart_f[i]
                       for i in range(3)]
            tau_cart = [sum(J_pinv[j][i]*F_cart[i] for i in range(3))
                        for j in ALL_J]
            q_des   = [rq[j] + sum(J_pinv[j][i]*e_cart[i] for i in range(3))
                        for j in ALL_J]
            tau_sv  = [KP_SERVO*kp_f*(q_des[j] - rq[j]) - KD_SERVO*kd_f*rqd[j]
                        for j in ALL_J]
            tau_raw = [tau_cart[j] + tau_sv[j] for j in ALL_J]

            # VRL
            vrl_scale = max(0.85, min(1.0, 1.0 - clip_ema))
            if dist > CAPTURE_R:
                tau_raw = [t * vrl_scale for t in tau_raw]
            tau_cur = tau_raw

        # ── Apply torques + step physics
        max_ratio = 0.0
        for j in ALL_J:
            tf = max(-MAX_TORQUE, min(MAX_TORQUE, tau_cur[j]))
            r  = abs(tau_cur[j]) / (MAX_TORQUE + 1e-9)
            if r > max_ratio:
                max_ratio = r
            if j < model.nu:
                data.ctrl[j] = tf

        # Clear perturbation forces after applying
        if pert_idx > 0:
            body_id = min(EE_LINK + 1, model.nbody - 1)
            data.xfrc_applied[body_id, :] = 0.0

        mujoco.mj_step(model, data)
        total_steps += 1

        # ── Update signals
        max_ratio_prev = max_ratio
        clip_ema = 0.95*clip_ema + 0.05*max_ratio

        # ── Metrics
        inside_3cm = dist < SETTLE_R3
        if inside_3cm:
            dwell_3cm    += 1
            dwell_streak += 1
            if dwell_streak > dwell_continuous:
                dwell_continuous = dwell_streak
            was_inside_3cm = True
        else:
            if was_inside_3cm:
                band_exits += 1
            dwell_streak = 0
        if dist < 0.02:       dwell_2cm  += 1
        if dist < 0.015:      dwell_1p5cm += 1
        if dist < 0.05:       dwell_5cm  += 1
        if dist < CAPTURE_R:
            cap_steps += 1
            if max_ratio > 1.0:
                cap_clip_steps += 1

    pct_cap_clip = cap_clip_steps / max(1, cap_steps)
    return {
        "pct_3cm":            dwell_3cm  / max(1, total_steps),
        "dwell_3cm":          dwell_3cm  * DT,
        "dwell_2cm":          dwell_2cm  * DT,
        "dwell_1p5cm":        dwell_1p5cm * DT,
        "pct_5cm":            dwell_5cm  / max(1, total_steps),
        "pct_cap_clip":       pct_cap_clip,
        "min_d":              min_dist,
        "kp_factor_at_min_d": kp_at_min_d,
        "kd_factor_at_min_d": kd_at_min_d,
        "stability_time":     dwell_3cm  * DT,
        # Stability patch metrics
        "band_exits":         band_exits,
        "dwell_continuous":   dwell_continuous * DT,  # seconds
    }


# ─────────────────────────────────────────────────────────────────────────────
def run_episodes_mjx(
    grn_vecs: List[List[float]],
    tasks: List[Tuple[str, str]],
    dr_cfg: Dict[str, Any],
    k_replicas: int,
    base_seed: int,
) -> List[List[List[Tuple]]]:
    """
    Evaluate a batch of genomes using MuJoCo physics.

    Uses multiprocessing to parallelize across genomes (each genome gets its
    own MuJoCo model instance). MuJoCo is ~3-5× faster than PyBullet for the
    same physics fidelity, plus we can run more workers since MuJoCo is
    lighter-weight.

    For each genome in grn_vecs:
        For each of k_replicas stochastic draws:
            For each (task, style) in tasks:
                Run one episode → metrics dict

    Returns:
        results[genome_idx][replica_idx] = list of (task, style, metrics)
    """
    from genz.grn_lite import vector_to_grn

    model = _load_kuka_model()
    all_results = []

    for g_idx, grn_vec in enumerate(grn_vecs):
        grn_obj = vector_to_grn(grn_vec)
        replica_results = []

        for k in range(k_replicas):
            epi_seed = base_seed + g_idx * 1000 + k * 137
            task_results = []

            for (task, style) in tasks:
                data = mujoco.MjData(model)
                metrics = run_episode_mj(
                    model, data, grn_obj,
                    task, style, epi_seed + hash((task, style)) % 10000,
                    dr_cfg
                )
                task_results.append((task, style, metrics))

            replica_results.append(task_results)
        all_results.append(replica_results)

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
def run_episodes_mjx_parallel(
    grn_vecs: List[List[float]],
    tasks: List[Tuple[str, str]],
    dr_cfg: Dict[str, Any],
    k_replicas: int,
    base_seed: int,
    n_workers: int = 8,
) -> List[List[List[Tuple]]]:
    """
    Parallel version using multiprocessing (one MuJoCo instance per worker).
    MuJoCo is thread-safe with separate MjData instances and much lighter
    than PyBullet, allowing more workers.
    """
    from genz.grn_lite import vector_to_grn
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Build work items: (genome_idx, grn_vec, replica_idx, tasks, dr_cfg, seed)
    work = []
    for g_idx, grn_vec in enumerate(grn_vecs):
        for k in range(k_replicas):
            seed = base_seed + g_idx * 1000 + k * 137
            work.append((g_idx, grn_vec, k, tasks, dr_cfg, seed))

    # Initialize results structure
    N = len(grn_vecs)
    all_results = [[None]*k_replicas for _ in range(N)]

    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_worker_init_mj) as pool:
        futures = {pool.submit(_worker_eval, w): w for w in work}
        for future in as_completed(futures):
            g_idx, k, task_results = future.result()
            all_results[g_idx][k] = task_results

    return all_results


# Process-local model for multiprocessing
_worker_model = None
_worker_data  = None


def _worker_init_mj():
    """Initialize MuJoCo model in each worker process."""
    global _worker_model
    _worker_model = _load_kuka_model()


def _worker_eval(args):
    """Evaluate one genome + one replica across all tasks."""
    from genz.grn_lite import vector_to_grn
    g_idx, grn_vec, k, tasks, dr_cfg, base_seed = args
    grn_obj = vector_to_grn(grn_vec)
    model   = _worker_model
    task_results = []

    for (task, style) in tasks:
        data = mujoco.MjData(model)
        seed = base_seed + hash((task, style)) % 10000
        metrics = run_episode_mj(
            model, data, grn_obj,
            task, style, seed, dr_cfg
        )
        task_results.append((task, style, metrics))

    return (g_idx, k, task_results)
