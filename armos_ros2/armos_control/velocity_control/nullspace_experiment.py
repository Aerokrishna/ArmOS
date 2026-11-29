#!/usr/bin/env python3
"""Does gradient-based nullspace resolution help? DLS tracking of random SE(3) trajectories in MuJoCo.

The FR3 + hand in armos_sim, position-actuated, in JOINT_VEL mode: the joint velocity commanded each
tick is integrated into the servo reference (the role of franka_custom_control's joint velocity
controller on the robot). The joint velocity comes from the same control step dls_ik runs
(velocity_control.clik + armos_core.kinematics.dls), nothing from the simulator's own IK:

    twist = clamp(v_ff + kp [e_pos, e_rot])        feed-forward + CLIK on the reference pose
    z     = gain_obj * objective gradient           (|z| <= MAX_NULL_VEL)
    q_dot = J# twist + N z                          DampedLeastSquares.solve
    q_dot = scale to MAX_JOINT_VEL, limit guard     as in dls_ik

FK and J are evaluated on a separate MjModel/MjData of the same scene at the measured q (the
objectives' finite differences on a third MjData). Each trajectory is run once per mode:
none (pure DLS), joint_limits, singularity, manipulability, posture (q_ref = home). Every objective
has one constant gain (GAINS) for every trajectory and every step.

Trajectories (seeded, all start at home, T_MOVE of motion then a hold):
  p2p-linear / p2p-cosine  home -> FK(random q), s(t) linear or (1 - cos(pi t / T)) / 2, slerp
  sine                     drift to a random centre + per-axis sine (Lissajous) + rotation wobble
Half of them are "hard": goals picked for a low sigma_min / sigma_max or close to joint limits, sine
centres near the edge of the workspace.

    python nullspace_experiment.py                 # run all, write results/ (csv, npz, png)
    python nullspace_experiment.py --plot-only     # re-plot from results/runs.npz
    python nullspace_experiment.py --calibrate     # suggest GAINS from the pure-DLS runs
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

try:
    from velocity_control.clik import limit_guard, null_z, pose_twist, quat_error, scale_joint_vel
except ImportError:                     # run as a script from the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from velocity_control.clik import limit_guard, null_z, pose_twist, quat_error, scale_joint_vel

from armos_core.kinematics.dls import DampedLeastSquares, NullSpaceObjectives
from armos_core.math.so3 import rot_to_quat, rot_to_rotvec, rotvec_to_rot
from armos_sim import ArmosSimulator
from armos_sim.types import ControlMode

ARM = 'left'
MODES = ['none', 'joint_limits', 'singularity', 'manipulability', 'posture']

# --- control step (dls_ik's, with limits that let the feed-forward through)
DAMPING = 0.05
KP_LIN = KP_ROT = 4.0             # [1/s]
MAX_LIN_VEL = 0.3                 # [m/s]
MAX_ANG_VEL = 1.0                 # [rad/s]
MAX_JOINT_VEL = 1.0               # [rad/s]
LIMIT_MARGIN = 0.1                # [rad]
MAX_NULL_VEL = 10.0               # [rad/s], |z| clamp before projection (MAX_JOINT_VEL limits q_dot)
# Constant per-objective gains, each giving a median self-motion |N z| of ~0.15 rad/s over the
# configurations the pure-DLS runs visit (--calibrate). Calibrated on |N z|, not |z|: with a 6-D task
# the nullspace of the 7-joint arm is 1-D and only ~6 % of a gradient survives the projection.
GAINS = {
    'joint_limits': 9.0,
    'singularity': 45.0,
    'manipulability': 50.0,
    'posture': 2.2,               # [1/s]
}

# --- experiment
T_MOVE = 8.0                      # [s] motion
T_HOLD = 1.0                      # [s] hold at the end
FAIL_POS = 0.02                   # [m]   tracking lost if |e_pos| ever exceeds this
FAIL_ROT = 0.1                    # [rad] or |e_rot| this
SHOULDER = np.array([0.0, 0.0, 0.333])
SINE_MAX_LIN = 0.2                # [m/s]   peak reference speeds of the sine trajectories, below the
SINE_MAX_ANG = 0.6                # [rad/s] twist clamps so a clamp never causes the tracking error


# ===================================================================== kinematics
class MjKinematics:
    """FK and Jacobian of the TCP site on its own MjModel/MjData (world = arm base frame)."""

    def __init__(self, scene: Path, joint_names, site: str):
        self.m = mujoco.MjModel.from_xml_path(str(scene))
        self.d = mujoco.MjData(self.m)
        self.d_obj = mujoco.MjData(self.m)        # for the objectives' finite differences
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in joint_names])
        self.dadr = np.array([self.m.jnt_dofadr[self.m.joint(j).id] for j in joint_names])
        self.site = self.m.site(site).id
        self._jacp = np.zeros((3, self.m.nv))
        self._jacr = np.zeros((3, self.m.nv))

    def _set(self, d, q):
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def _jac(self, d) -> np.ndarray:
        mujoco.mj_jacSite(self.m, d, self._jacp, self._jacr, self.site)
        return np.vstack((self._jacp[:, self.dadr], self._jacr[:, self.dadr]))

    def fk_jac(self, q):
        """TCP position, rotation (3, 3) and Jacobian (6, 7) [v; w], world-aligned."""
        self._set(self.d, q)
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy(),
                self._jac(self.d))

    def fk(self, q):
        p, R, _ = self.fk_jac(q)
        return p, R

    def jac_fn(self, q) -> np.ndarray:
        self._set(self.d_obj, q)
        return self._jac(self.d_obj)


# ===================================================================== trajectories
def s_linear(t, T):
    return np.clip(t / T, 0.0, 1.0)


def s_cosine(t, T):
    return 0.5 * (1.0 - np.cos(np.pi * np.clip(t / T, 0.0, 1.0)))


class Trajectory:
    """Reference TCP pose ref(t) -> (p, R) and its feed-forward twist (central difference)."""

    def __init__(self, name: str, kind: str, hard: bool, ref):
        self.name, self.kind, self.hard, self.ref = name, kind, hard, ref

    def twist_ff(self, t: float, h: float = 1e-3) -> np.ndarray:
        p1, R1 = self.ref(t + h)
        p0, R0 = self.ref(max(t - h, 0.0))
        dt = (t + h) - max(t - h, 0.0)
        return np.concatenate(((p1 - p0) / dt, rot_to_rotvec(R1 @ R0.T) / dt))


def make_p2p(name, kind, hard, p0, R0, p1, R1):
    s = s_linear if kind == 'p2p-linear' else s_cosine
    dphi = rot_to_rotvec(R1 @ R0.T)                   # world-frame rotation taking R0 to R1

    def ref(t):
        k = s(t, T_MOVE)
        return p0 + k * (p1 - p0), rotvec_to_rot(k * dphi) @ R0
    return Trajectory(name, kind, hard, ref)


def make_sine(name, hard, p0, R0, delta, amp, freq, phi, wob_axis, wob_amp, wob_freq):
    def ref(t):
        tau = min(t, T_MOVE)
        k = s_cosine(t, T_MOVE)
        p = p0 + k * delta + amp * np.sin(2.0 * np.pi * freq * tau)
        rv = k * phi + wob_amp * np.sin(2.0 * np.pi * wob_freq * tau) * wob_axis
        return p, rotvec_to_rot(rv) @ R0
    return Trajectory(name, 'sine', hard, ref)


def generate_trajectories(kin: MjKinematics, q_home, q_lo, q_hi, n: int, seed: int):
    """n trajectories: n/4 p2p-linear, n/4 p2p-cosine, n/2 sine; every other one hard."""
    rng = np.random.default_rng(seed)
    p_home, R_home = kin.fk(q_home)
    rng_q = q_hi - q_lo

    # Candidate goal configurations with their conditioning and limit margin.
    cands = []
    while len(cands) < 4000:
        q = q_lo + 0.05 * rng_q + rng.random(7) * 0.9 * rng_q
        p, R, J = kin.fk_jac(q)
        if p[2] < 0.15 or np.linalg.norm(p[:2]) < 0.3:     # above the floor, away from the base
            continue
        margin = np.min(np.minimum(q - q_lo, q_hi - q) / rng_q)
        cands.append((q, p, R, DampedLeastSquares.singularity_distance(J), margin))
    reach = max(np.linalg.norm(c[1] - SHOULDER) for c in cands)
    sd = np.array([c[3] for c in cands])
    mg = np.array([c[4] for c in cands])
    easy_idx = np.flatnonzero((sd > np.quantile(sd, 0.4)) & (mg > 0.15)
                              & (np.array([np.linalg.norm(c[1] - SHOULDER) for c in cands]) < 0.8 * reach))
    hard_idx = np.flatnonzero((sd < np.quantile(sd, 0.15)) | (mg < 0.05))

    def wobble_axis():
        a = rng.normal(size=3)
        return a / np.linalg.norm(a)

    trajs = []
    n_p2p = n // 2
    for i in range(n):
        hard = i % 2 == 1
        if i < n_p2p:
            kind = 'p2p-linear' if i < n_p2p // 2 else 'p2p-cosine'
            q_goal, p1, R1, _, _ = cands[rng.choice(hard_idx if hard else easy_idx)]
            trajs.append(make_p2p(f'T{i:02d}', kind, hard, p_home, R_home, p1, R1))
            continue
        # Sine: centre drift + Lissajous; hard centres sit near the edge of the reach. Resampled until
        # the path stays above the floor, inside the reach and below the speed limits.
        for _ in range(1000):
            amp = rng.uniform(0.04, 0.12, 3)
            freq = rng.choice([1, 2, 3], 3) / T_MOVE
            if hard:
                d = rng.normal(size=3)
                d[2] = abs(d[2]) * 0.3 - 0.2
                d /= np.linalg.norm(d)
                delta = SHOULDER + d * rng.uniform(0.82, 0.88) * reach - p_home
            else:
                delta = rng.uniform([-0.15, -0.25, -0.15], [0.15, 0.25, 0.15])
            phi = wobble_axis() * rng.uniform(0.2, 0.8)
            traj = make_sine(f'T{i:02d}', hard, p_home, R_home, delta, amp, freq, phi,
                             wobble_axis(), rng.uniform(0.15, 0.4), rng.choice([1, 2]) / T_MOVE)
            ts = np.linspace(0.0, T_MOVE, 400)
            pts = np.array([traj.ref(t)[0] for t in ts])
            ff = np.array([traj.twist_ff(t) for t in ts])
            if (pts[:, 2].min() > 0.12 and np.linalg.norm(pts - SHOULDER, axis=1).max() < 0.97 * reach
                    and np.linalg.norm(pts[:, :2], axis=1).min() > 0.25
                    and np.linalg.norm(ff[:, :3], axis=1).max() < SINE_MAX_LIN
                    and np.linalg.norm(ff[:, 3:], axis=1).max() < SINE_MAX_ANG):
                break
        trajs.append(traj)
    return trajs, reach


# ===================================================================== simulation
LOG_KEYS = ['t', 'q', 'qd', 'e_pos', 'e_rot', 'manip', 'sdist', 'sigma_min', 'jl_cost', 'margin',
            'posture', 'z', 'nz', 'scaled', 'held', 'p', 'p_ref']


def run_one(sim: ArmosSimulator, kin: MjKinematics, obj: NullSpaceObjectives, traj: Trajectory,
            mode: str, q_home: np.ndarray, q_lo, q_hi) -> dict:
    dls = DampedLeastSquares(6, 7, DAMPING)
    sim.reset()                                       # home, JOINT_VEL stays the mode
    sim.set_joint_vel(ARM, np.zeros(7))
    dt = sim._dt
    steps = int(round((T_MOVE + T_HOLD) / dt))
    log = {k: [] for k in LOG_KEYS}
    q = q_home.copy()
    rng_q = q_hi - q_lo
    for k in range(steps):
        t = k * dt
        p, R, J = kin.fk_jac(q)
        p_ref, R_ref = traj.ref(t)
        e_pos = p_ref - p
        e_rot = quat_error(rot_to_quat(R_ref), rot_to_quat(R))
        twist = pose_twist(e_pos, e_rot, KP_LIN, KP_ROT, MAX_LIN_VEL, MAX_ANG_VEL, traj.twist_ff(t))
        if mode == 'none':
            z = np.zeros(7)
            qd = dls.solve(J, twist)
        else:
            z = null_z(obj, mode, q, GAINS[mode], MAX_NULL_VEL, q_ref=q_home)
            qd = dls.solve(J, twist, z)
        qd_s = scale_joint_vel(qd, MAX_JOINT_VEL)
        qd_cmd, held = limit_guard(q, qd_s, q_lo, q_hi, LIMIT_MARGIN)
        sv = np.linalg.svd(J, compute_uv=False)
        nz = (np.eye(7) - np.linalg.pinv(J) @ J) @ z

        log['t'].append(t)
        log['q'].append(q.copy())
        log['qd'].append(qd_cmd)
        log['e_pos'].append(np.linalg.norm(e_pos))
        log['e_rot'].append(np.linalg.norm(e_rot))
        log['manip'].append(np.prod(sv))
        log['sdist'].append(sv[-1] / sv[0])
        log['sigma_min'].append(sv[-1])
        log['jl_cost'].append(obj.joint_limit_cost(q))
        log['margin'].append(np.min(np.minimum(q - q_lo, q_hi - q) / rng_q))
        log['posture'].append(np.linalg.norm(q - q_home))
        log['z'].append(np.linalg.norm(z))
        log['nz'].append(np.linalg.norm(nz))
        log['scaled'].append(np.max(np.abs(qd)) > MAX_JOINT_VEL)
        log['held'].append(bool(np.any(held)))
        log['p'].append(p)
        log['p_ref'].append(p_ref)

        sim.set_joint_vel(ARM, qd_cmd)
        tel = sim.step()
        q = np.asarray(tel.joint_pos[ARM], dtype=float)
    return {k: np.asarray(v) for k, v in log.items()}


def summarise(log: dict, dt: float) -> dict:
    return {
        'min_manip': log['manip'].min(),
        'mean_manip': log['manip'].mean(),
        'min_sdist': log['sdist'].min(),
        'mean_sdist': log['sdist'].mean(),
        'min_sigma': log['sigma_min'].min(),
        'max_jl_cost': log['jl_cost'].max(),
        'mean_jl_cost': log['jl_cost'].mean(),
        'min_margin': log['margin'].min(),
        'rms_pos_mm': 1e3 * np.sqrt(np.mean(log['e_pos'] ** 2)),
        'max_pos_mm': 1e3 * log['e_pos'].max(),
        'max_rot_mrad': 1e3 * log['e_rot'].max(),
        'joint_path': np.sum(np.abs(log['qd'])) * dt,
        'peak_qd': np.abs(log['qd']).max(),
        'mean_posture': log['posture'].mean(),
        'max_posture': log['posture'].max(),
        'mean_nz': log['nz'].mean(),
        'z_ratio': log['nz'].sum() / max(log['z'].sum(), 1e-12),
        'scaled_frac': log['scaled'].mean(),
        'held_frac': log['held'].mean(),
        'failed': bool(log['e_pos'].max() > FAIL_POS or log['e_rot'].max() > FAIL_ROT),
    }


def calibrate(logs, kin, obj, q_home, target=0.15):
    """Gains giving a median self-motion |N z| of `target` over the configurations of the pure-DLS runs."""
    qs = np.concatenate([lg['q'][::25] for (name, mode), lg in logs.items() if mode == 'none'])
    out = {}
    for mode in MODES[1:]:
        norms = []
        for q in qs:
            _, _, J = kin.fk_jac(q)
            z = null_z(obj, mode, q, 1.0, np.inf, q_ref=q_home)
            norms.append(np.linalg.norm((np.eye(7) - np.linalg.pinv(J) @ J) @ z))
        out[mode] = target / np.median(norms)
    return out


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=20, help='number of trajectories')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    ap.add_argument('--plot-only', action='store_true', help='re-plot from <out>/runs.npz')
    ap.add_argument('--calibrate', action='store_true', help='run pure DLS only and print suggested GAINS')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        from velocity_control.nullspace_plots import plot_all
        plot_all(args.out)
        return

    sim = ArmosSimulator(actuation='position', control_decimation=2, realtime_factor=0.0)
    # set_mode latches the q of the last tick: step once first, or it latches the zeros the sync
    # starts with. The mode-switch blend is over long before the first run starts (reset keeps it).
    sim.step()
    sim.set_mode(ARM, ControlMode.JOINT_VEL)
    for _ in range(100):
        sim.step()
    cfg = sim.arm_config(ARM)
    assert np.allclose(cfg.base_world, 0.0) and np.allclose(cfg.base_world_rot, np.eye(3)), \
        'the experiment assumes the arm base at the world origin'
    kin = MjKinematics(sim._xml_path, cfg.joint_names, cfg.ee_site)
    q_home, q_lo, q_hi = cfg.q_home.copy(), cfg.q_lo.copy(), cfg.q_hi.copy()
    obj = NullSpaceObjectives(q_lo, q_hi, kin.jac_fn)
    trajs, reach = generate_trajectories(kin, q_home, q_lo, q_hi, args.n, args.seed)
    print(f'{len(trajs)} trajectories, TCP reach from the shoulder {reach:.3f} m, dt {sim._dt * 1e3:.0f} ms')

    modes = ['none'] if args.calibrate else MODES
    logs, rows = {}, []
    for traj in trajs:
        for mode in modes:
            t0 = time.perf_counter()
            lg = run_one(sim, kin, obj, traj, mode, q_home, q_lo, q_hi)
            logs[(traj.name, mode)] = lg
            s = summarise(lg, sim._dt)
            rows.append({'traj': traj.name, 'kind': traj.kind, 'hard': traj.hard, 'mode': mode, **s})
            print(f'{traj.name} {traj.kind:10s} {"hard" if traj.hard else "easy"} {mode:14s} '
                  f'min sdist {s["min_sdist"]:.4f}  min manip {s["min_manip"]:.4f}  '
                  f'min margin {s["min_margin"]:.3f}  rms {s["rms_pos_mm"]:6.2f} mm  '
                  f'max {s["max_pos_mm"]:6.2f} mm  |q-q_home| {s["mean_posture"]:.3f}  '
                  f'{"FAIL" if s["failed"] else "ok"}  ({time.perf_counter() - t0:.1f} s)')

    if args.calibrate:
        print('suggested GAINS:', {k: round(v, 3) for k, v in calibrate(logs, kin, obj, q_home).items()})
        return

    with open(args.out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    arrays = {f'{name}|{mode}|{k}': v for (name, mode), lg in logs.items() for k, v in lg.items()}
    np.savez_compressed(
        args.out / 'runs.npz', **arrays,
        meta_traj=np.array([t.name for t in trajs]), meta_kind=np.array([t.kind for t in trajs]),
        meta_hard=np.array([t.hard for t in trajs]), meta_modes=np.array(MODES),
        meta_q_lo=q_lo, meta_q_hi=q_hi, meta_q_home=q_home,
        meta_gains=np.array([GAINS[m] for m in MODES[1:]]))
    print(f'wrote {args.out / "summary.csv"} and {args.out / "runs.npz"}')

    from velocity_control.nullspace_plots import plot_all
    plot_all(args.out)


if __name__ == '__main__':
    main()
