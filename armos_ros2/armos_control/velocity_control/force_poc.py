#!/usr/bin/env python3
"""PoC: joint torques while pushing on the floor / a wall, pure DLS vs DLS + force nullspace objectives.

MuJoCo FR3 + hand (armos_sim scene_hand.xml + a wall at x = WALL_X), position servos driven like
armos_sim's JOINT_VEL (setpoint integrates q_dot, leads by kv/kp q_dot). Each run starts 1.5 cm in
front of the surface, the tool normal to it, and pushes along u (floor: [0, 0, -1], wall: [1, 0, 0]):

    F_target   5 N until T_RAMP0, ramp to F_END by T_RAMP1, hold to T_END
    twist      position + orientation held (kp), except along u: v_u = clip((F_target - F) / D_FORCE)
    q_dot      DLS(J, twist) + N z,  z = 0 | force_distribution | force_max  (clik.null_z, u in base)

F is the contact force robot -> surface along u (sum of MuJoCo contacts, low-passed). The joint torque
is the arm actuators' force: the motor torque, gravity included (no gravcomp in the model), like
the FR3's tau_J. The same random start configuration (IK from a random seed) is used for all modes.

    python force_poc.py            # 10 floor + 10 wall starts x 3 modes -> results/force_poc/
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

try:
    from velocity_control.clik import limit_guard, null_z, quat_error, scale_joint_vel
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from velocity_control.clik import limit_guard, null_z, quat_error, scale_joint_vel

from armos_core.kinematics.dls import DampedLeastSquares, NullSpaceObjectives  # noqa: E402
from armos_core.math.so3 import rot_to_quat  # noqa: E402

SCENE = Path(__file__).resolve().parents[3] / 'armos_sim/armos_sim/assets/franka_fr3/scene_hand.xml'
OUT = Path(__file__).resolve().parent / 'results' / 'force_poc'
JOINTS = [f'fr3_joint{i}' for i in range(1, 8)]
TAU_MAX = np.array([87.0] * 4 + [12.0] * 3)
MODES = ['none', 'force_distribution', 'force_max']
LABEL = {'none': 'pure DLS', 'force_distribution': 'DLS + force_distribution', 'force_max': 'DLS + force_max'}
COLOR = {'none': '0.45', 'force_distribution': 'tab:blue', 'force_max': 'tab:orange'}

WALL_X = 0.65                       # wall face [m]
DT = 0.004                          # control period (2 physics steps)
T_RAMP0, T_RAMP1, T_END = 2.5, 12.5, 14.0
F_START, F_END = 5.0, 60.0          # [N]
D_FORCE = 1500.0                    # [N s/m] force loop: v_u = (F_target - F) / D; 400 oscillates on the wall
V_FORCE_MAX = 0.03                  # [m/s]
V_APPROACH = 0.02                   # [m/s] towards the surface until the first contact
F_FILTER_HZ = 20.0
KP = 4.0                            # [1/s] pose hold on the other axes
DAMPING = 0.05
MAX_JOINT_VEL = 1.0
LIMIT_MARGIN = 0.1
NULL_TARGET = 0.15                  # [rad/s] median |N z| at the start configurations sets the gains
FORCE_P = 8.0
N_RUNS = 10


# ===================================================================== model
def build_model():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    wall = spec.worldbody.add_geom()
    wall.name = 'wall'
    wall.type = mujoco.mjtGeom.mjGEOM_BOX
    wall.size = [0.05, 0.6, 0.5]
    wall.pos = [WALL_X + 0.05, 0.0, 0.5]
    wall.rgba = [0.7, 0.7, 0.75, 1.0]
    return spec.compile()


class Arm:
    def __init__(self, m):
        self.m = m
        self.d_kin = mujoco.MjData(m)
        self.d_obj = mujoco.MjData(m)
        self.d_g = mujoco.MjData(m)
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS])
        self.act = np.array([m.actuator(j).id for j in JOINTS])
        self.site = m.site('fr3_hand_tcp').id
        self.q_lo, self.q_hi = m.jnt_range[[m.joint(j).id for j in JOINTS]].T.copy()
        kp = m.actuator_gainprm[self.act, 0]
        self.vel_lead = -m.actuator_biasprm[self.act, 2] / kp          # kv / kp
        self.env = {m.geom('floor').id, m.geom('wall').id}
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self._rne = np.zeros(m.nv)

    def _set(self, d, q):
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def _jac(self, d):
        mujoco.mj_jacSite(self.m, d, self._jp, self._jr, self.site)
        return np.vstack((self._jp[:, self.dadr], self._jr[:, self.dadr]))

    def fk_jac(self, q):
        self._set(self.d_kin, q)
        return (self.d_kin.site_xpos[self.site].copy(), self.d_kin.site_xmat[self.site].reshape(3, 3).copy(),
                self._jac(self.d_kin))

    def jac_fn(self, q):
        self._set(self.d_obj, q)
        return self._jac(self.d_obj)

    def gravity(self, q):
        """Holding torque g(q) (qvel = 0, so RNE gives gravity only)."""
        self._set(self.d_g, q)
        mujoco.mj_rne(self.m, self.d_g, 0, self._rne)
        return self._rne[self.dadr].copy()

    def objectives(self):
        return NullSpaceObjectives(self.q_lo, self.q_hi, self.jac_fn, tau_max=TAU_MAX, gravity_fn=self.gravity)

    def contact_force(self, d):
        """Total force the robot applies to the floor / wall (world frame), and the number of contacts."""
        f6 = np.zeros(6)
        total = np.zeros(3)
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.env and c.geom2 not in self.env:
                sign = -1.0                # force on geom2 (robot) -> the robot pushes geom1 the other way
            elif c.geom2 in self.env and c.geom1 not in self.env:
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(self.m, d, i, f6)
            # contact frame rows: normal (geom1 -> geom2), tangents; f6[:3] acts on geom2.
            total += sign * (c.frame.reshape(3, 3).T @ f6[:3])
            n += 1
        return total, n


# ===================================================================== start configurations
def ik(arm, p, R, q0, iters=300):
    q = q0.copy()
    for _ in range(iters):
        pc, Rc, J = arm.fk_jac(q)
        e = np.concatenate((p - pc, quat_error(rot_to_quat(R), rot_to_quat(Rc))))
        if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
            return q
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), arm.q_lo, arm.q_hi)
    return None


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sample_starts(arm, surface, n, seed):
    """n start configurations 1.5 cm from the surface, tool normal to it, from random IK seeds."""
    rng = np.random.default_rng(seed)
    m, d = arm.m, mujoco.MjData(arm.m)
    starts = []
    while len(starts) < n:
        if surface == 'floor':
            r, az = rng.uniform(0.35, 0.65), rng.uniform(-1.0, 1.0)
            p = np.array([r * np.cos(az), r * np.sin(az), 0.015])
            R = rotz(rng.uniform(-np.pi, np.pi)) @ np.diag([1.0, -1.0, -1.0])     # tool z down
            u = np.array([0.0, 0.0, -1.0])
        else:
            p = np.array([WALL_X - 0.015, rng.uniform(-0.25, 0.25), rng.uniform(0.15, 0.5)])
            R_tool = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])           # tool z = +x
            R = R_tool @ rotz(rng.uniform(-np.pi, np.pi))
            u = np.array([1.0, 0.0, 0.0])
        q_seed = arm.q_lo + rng.uniform(0.1, 0.9, 7) * (arm.q_hi - arm.q_lo)
        q = ik(arm, p, R, q_seed)
        if q is None or np.min(np.minimum(q - arm.q_lo, arm.q_hi - q)) < 0.2:
            continue
        d.qpos[:] = 0.0
        d.qpos[arm.qadr] = q
        mujoco.mj_forward(m, d)
        if d.ncon:                          # nothing touching yet: no floor/wall/self contact at start
            continue
        if any(np.linalg.norm(q - s[0]) < 0.3 for s in starts):
            continue
        starts.append((q, p, R, u))
    return starts


# ===================================================================== run
def f_target(t):
    if t < T_RAMP0:
        return F_START
    return F_START + (F_END - F_START) * min((t - T_RAMP0) / (T_RAMP1 - T_RAMP0), 1.0)


def run(args):
    name, q0, p0, R0, u, mode, gain = args
    m = build_model()
    arm = Arm(m)
    obj = arm.objectives()
    d = mujoco.MjData(m)
    d.qpos[arm.qadr] = q0
    d.ctrl[arm.act] = q0
    mujoco.mj_forward(m, d)
    dls = DampedLeastSquares(6, 7, DAMPING)
    q_ref = q0.copy()
    nsub = int(round(DT / m.opt.timestep))
    for _ in range(int(0.3 / DT) * nsub):      # settle the gravity sag of the servos
        mujoco.mj_step(m, d)
    p_hold, quat_hold = p0.copy(), rot_to_quat(R0)
    alpha = 1.0 - np.exp(-2 * np.pi * F_FILTER_HZ * DT)
    f_filt = 0.0
    log = {k: [] for k in ('t', 'F', 'F_t', 'tau', 'tau_pred', 'q', 'drift', 'nz', 'ncon')}
    for k in range(int(round(T_END / DT))):
        t = k * DT
        q = d.qpos[arm.qadr].copy()
        p, R, J = arm.fk_jac(q)
        fvec, ncon = arm.contact_force(d)
        f_filt += alpha * (fvec @ u - f_filt)
        ft = f_target(t)
        e_pos = p_hold - p
        e_pos -= u * (u @ e_pos)                             # u is force-controlled, not position
        if ncon == 0 and f_filt < 0.5:                       # free space: approach at constant speed
            v_u = V_APPROACH
        else:
            v_u = np.clip((ft - f_filt) / D_FORCE, -V_FORCE_MAX, V_FORCE_MAX)
        v = KP * e_pos + u * v_u
        w = KP * quat_error(quat_hold, rot_to_quat(R))
        twist = np.concatenate((v, w))
        if mode == 'none':
            z = np.zeros(7)
            qd = dls.solve(J, twist)
        else:
            z = null_z(obj, mode, q, gain, np.inf, force_dir=u, force_p=FORCE_P)
            qd = dls.solve(J, twist, z)
        qd = scale_joint_vel(qd, MAX_JOINT_VEL)
        qd, _ = limit_guard(q, qd, arm.q_lo, arm.q_hi, LIMIT_MARGIN)
        q_ref = q_ref + qd * DT
        d.ctrl[arm.act] = q_ref + arm.vel_lead * qd
        for _ in range(nsub):
            mujoco.mj_step(m, d)

        log['t'].append(t)
        log['F'].append(f_filt)
        log['F_t'].append(ft)
        log['tau'].append(d.actuator_force[arm.act].copy())
        log['tau_pred'].append(arm.gravity(q) + J[:3].T @ fvec)
        log['q'].append(q)
        lat = (p - p0) - u * (u @ (p - p0))
        log['drift'].append(np.linalg.norm(lat))
        log['nz'].append(np.linalg.norm(z - np.linalg.pinv(J) @ (J @ z)))
        log['ncon'].append(ncon)
    return name, mode, {k: np.asarray(v) for k, v in log.items()}


def calibrate(arm, starts):
    """Gain per objective: median |N z| over the start configurations = NULL_TARGET."""
    obj = arm.objectives()
    gains = {}
    for mode in MODES[1:]:
        nz = []
        for q, _, _, u in starts:
            J = arm.jac_fn(q)
            z = null_z(obj, mode, q, 1.0, np.inf, force_dir=u, force_p=FORCE_P)
            nz.append(np.linalg.norm(z - np.linalg.pinv(J) @ (J @ z)))
        gains[mode] = NULL_TARGET / np.median(nz)
    return gains


# ===================================================================== report
def hold_mask(lg):
    return lg['t'] >= T_RAMP1 + 0.5


def summarise(lg, q0):
    h = hold_mask(lg)
    tau = np.abs(lg['tau'][h]).mean(axis=0)
    load = tau / TAU_MAX
    return {
        'F_hold': lg['F'][h].mean(),
        'max_load': load.max(),
        'bottleneck': int(np.argmax(load)) + 1,
        'w_load': np.sqrt(np.mean(load ** 2)),
        'tau_hold': tau,
        'first_limit_N': next((f for f, tt in zip(lg['F'], lg['tau']) if np.any(np.abs(tt) > TAU_MAX)), None),
        'peak_load': (np.abs(lg['tau']) / TAU_MAX)[lg['t'] >= T_RAMP0].max(),
        'posture': np.linalg.norm(lg['q'][-1] - q0),
        'drift_mm': 1e3 * lg['drift'][lg['t'] >= 1.0].max(),
        'f_rms': np.sqrt(np.mean((lg['F'] - lg['F_t'])[lg['t'] >= T_RAMP0] ** 2)),
        'pred_err': np.sqrt(np.mean((lg['tau'][h] - lg['tau_pred'][h]) ** 2, axis=0)),
    }


def plot_run(name, logs, gains):
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    ax = axes[0, 0]
    ax.plot(logs['none']['t'], logs['none']['F_t'], 'k--', lw=1, label='target')
    for mode in MODES:
        ax.plot(logs[mode]['t'], logs[mode]['F'], color=COLOR[mode], lw=1.2)
    ax.set_ylabel('contact force along u [N]')
    ax.legend(loc='upper left', fontsize=8)
    for i in range(7):
        ax = axes.flat[i + 1]
        for mode in MODES:
            lab = LABEL[mode] + ('' if mode == 'none' else f' (k = {gains[mode]:.2g})')
            ax.plot(logs[mode]['t'], logs[mode]['tau'][:, i], color=COLOR[mode], lw=1.2, label=lab)
        lo, hi = ax.get_ylim()
        for s in (-1, 1):                  # torque limit, when it is in sight
            if lo - 0.5 * (hi - lo) < s * TAU_MAX[i] < hi + 0.5 * (hi - lo):
                ax.axhline(s * TAU_MAX[i], color='r', ls=':', lw=1)
        ax.set_ylabel(f'tau{i + 1} [N m]')
        ax.grid(True, alpha=0.3)
    axes[0, 0].grid(True, alpha=0.3)
    axes.flat[1].legend(loc='best', fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('t [s]')
    fig.suptitle(f'{name}: joint torques, 5 -> {F_END:.0f} N ramp from t = {T_RAMP0} to {T_RAMP1} s '
                 f'(red dotted: torque limit)', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f'{name}.png', dpi=110)
    plt.close(fig)


def plot_summary(names, summ):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, surface in zip(axes, ('floor', 'wall')):
        ns = [n for n in names if n.startswith(surface)]
        x = np.arange(len(ns))
        for j, mode in enumerate(MODES):
            ax.plot(x + (j - 1) * 0.2, [summ[(n, mode)]['max_load'] for n in ns], 'o', color=COLOR[mode],
                    label=LABEL[mode])
        ax.axhline(1.0, color='r', ls=':', lw=1)
        ax.set_xticks(x, [n.split('_')[1] for n in ns])
        ax.set_xlabel(f'{surface} run')
        ax.set_title(f'{surface}: worst joint load at {F_END:.0f} N (max_i |tau_i| / tau_max_i)', fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('max_i |tau_i| / tau_max_i')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'summary_max_load.png', dpi=110)
    plt.close(fig)


def write_summary(names, summ, gains):
    md = ['# Force PoC: joint torques pushing on the floor / a wall', '',
          f'Push along u (floor [0, 0, -1], wall [1, 0, 0]), {F_START:.0f} N then ramp to {F_END:.0f} N. '
          f'Gains (median |N z| = {NULL_TARGET} rad/s at the starts): '
          + ', '.join(f'{k} {v:.3g}' for k, v in gains.items()) + '. '
          f'Load = |tau_i| / tau_max_i averaged over the {F_END:.0f} N hold; tau_max = {TAU_MAX.tolist()}.', '']
    for surface in ('floor', 'wall'):
        ns = [n for n in names if n.startswith(surface)]
        md += [f'## {surface}', '',
               '| run | mode | F hold [N] | max load (joint) | rms load | first > limit at F [N] '
               '| ‖q_end − q0‖ [rad] | TCP drift [mm] | F rms err [N] |',
               '|---|---|---|---|---|---|---|---|---|']
        for n in ns:
            for mode in MODES:
                s = summ[(n, mode)]
                fl = '–' if s['first_limit_N'] is None else f'{s["first_limit_N"]:.0f}'
                md.append(f'| {n} | {mode} | {s["F_hold"]:.1f} | {s["max_load"]:.2f} (j{s["bottleneck"]}) | '
                          f'{s["w_load"]:.2f} | {fl} | {s["posture"]:.2f} | {s["drift_mm"]:.1f} | '
                          f'{s["f_rms"]:.2f} |')
        md += ['', '| mode | median max load | max load lower than pure DLS | median rms load | '
               'runs over a limit | median posture change [rad] |', '|---|---|---|---|---|---|']
        for mode in MODES:
            ml = [summ[(n, mode)]['max_load'] for n in ns]
            better = sum(summ[(n, mode)]['max_load'] < summ[(n, 'none')]['max_load'] for n in ns)
            over = sum(summ[(n, mode)]['first_limit_N'] is not None for n in ns)
            md.append(f'| {mode} | {np.median(ml):.2f} | {"–" if mode == "none" else f"{better}/{len(ns)}"} | '
                      f'{np.median([summ[(n, mode)]["w_load"] for n in ns]):.2f} | {over}/{len(ns)} | '
                      f'{np.median([summ[(n, mode)]["posture"] for n in ns]):.2f} |')
        md.append('')
    pe = np.array([summ[k]['pred_err'] for k in summ])
    md += [f'Check: RMS(measured actuator torque − (g(q) + J_vᵀ F_contact)) over the hold, median per joint '
           f'{np.round(np.median(pe, axis=0), 2).tolist()} N m.', '']
    (OUT / 'summary.md').write_text('\n'.join(md))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = build_model()
    arm = Arm(m)
    starts = {}
    for surface, seed in (('floor', 0), ('wall', 1)):
        for i, s in enumerate(sample_starts(arm, surface, N_RUNS, seed)):
            starts[f'{surface}_{i:02d}'] = s
    gains = calibrate(arm, list(starts.values()))
    print('gains', {k: round(v, 3) for k, v in gains.items()})
    jobs = [(n, q, p, R, u, mode, gains.get(mode, 0.0)) for n, (q, p, R, u) in starts.items() for mode in MODES]
    with Pool(min(12, len(jobs))) as pool:
        res = pool.map(run, jobs)
    logs = {}
    for name, mode, lg in res:
        logs.setdefault(name, {})[mode] = lg
    names = sorted(logs)
    summ = {(n, mode): summarise(logs[n][mode], starts[n][0]) for n in names for mode in MODES}
    for n in names:
        plot_run(n, logs[n], gains)
        print(n, '  '.join(f'{mode}: load {summ[(n, mode)]["max_load"]:.2f} (j{summ[(n, mode)]["bottleneck"]}) '
                           f'F {summ[(n, mode)]["F_hold"]:.1f}' for mode in MODES))
    plot_summary(names, summ)
    write_summary(names, summ, gains)
    np.savez_compressed(OUT / 'runs.npz', **{f'{n}|{mode}|{k}': v for n in names for mode in MODES
                                             for k, v in logs[n][mode].items()})
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
