#!/usr/bin/env python3
"""Evaluation of the force nullspace objectives on many floor / wall pushes (scores, no per-run plots).

Same scene, servo law, force loop and objectives as force_poc.py. Each start configuration (random IK
seed) sits REACH_DIST in front of the contact point, the tool normal to the surface. Per run:

    0 .. T_REACH        reach to 1.5 cm from the surface (min-jerk, all 6 axes position-controlled)
    T_REACH .. T_PRE    hold there (no contact)
    T_PRE ..            force control along u: approach, 5 N, ramp to F_END by T_RAMP1, hold to T_END

Modes (the same start for all five):
    none            pure DLS (z = 0) throughout
    during_dist     z = force_distribution the whole run (force_poc's setting)
    during_max      z = force_max the whole run
    pre_dist        z = force_distribution while reaching and holding, off from T_PRE: the arm arrives
                    in the shaped posture and pushes with plain DLS
    pre_max         the same with force_max
z is faded in over the first T_FADE s (and out over T_FADE before T_PRE for pre_*), so the nullspace
does not start with a velocity step.

Scores per run (paired against `none` from the same start):
    F_cap      static force capacity at the start of the ramp: largest push along u before a joint
               torque limit, gravity included (NullSpaceObjectives.max_force)
    load60     worst joint |tau_i| / tau_max_i, measured actuator torque, mean over the 60 N hold
    f_err      RMS(F - F_target) from the first contact on; lost = |F - F_target| > 5 N after settling
    slip       max TCP motion across u in contact [mm]
    peak       max_i |tau_i| / tau_max_i over the run after T_FADE (transients included)

    python force_eval.py [--n 50]       -> results/force_eval/{scores.csv, summary.md, summary.png}
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')        # one thread per worker: the pool is the parallelism
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from velocity_control import force_poc as fp  # noqa: E402
from velocity_control.clik import limit_guard, null_z, quat_error, scale_joint_vel  # noqa: E402

from armos_core.kinematics.dls import DampedLeastSquares, NullSpaceObjectives  # noqa: E402
from armos_core.math.so3 import rot_to_quat, rotvec_to_rot  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results' / 'force_eval'
MODES = ['none', 'during_dist', 'during_max', 'pre_dist', 'pre_max']
OBJECTIVE = {'during_dist': 'force_distribution', 'during_max': 'force_max',
             'pre_dist': 'force_distribution', 'pre_max': 'force_max'}

REACH_DIST = 0.15                    # [m] start distance from the contact point (along -u)
STANDOFF = 0.015                     # [m] where the reach ends
T_REACH, T_PRE = 2.0, 5.0
T_SETTLE = 1.0                       # [s] at 5 N after T_PRE + approach, before the ramp
T_RAMP_LEN, T_HOLD = 6.0, 1.5
T_FADE = 0.5
F_LOST = 5.0                         # [N]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def z_scale(mode, t):
    if mode == 'none':
        return 0.0
    s = smooth(t / T_FADE)
    if mode.startswith('pre'):
        s *= smooth((T_PRE - t) / T_FADE)
    return s


def sample_starts(arm, surface, n, seed):
    """n starts REACH_DIST in front of a contact point, tool normal to the surface, random IK seeds."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(arm.m)
    out = []
    tries = 0
    while len(out) < n:
        tries += 1
        if surface == 'floor':
            r, az = rng.uniform(0.3, 0.7), rng.uniform(-1.3, 1.3)
            pc = np.array([r * np.cos(az), r * np.sin(az), 0.0])
            R = fp.rotz(rng.uniform(-np.pi, np.pi)) @ np.diag([1.0, -1.0, -1.0])      # tool z down
            u = np.array([0.0, 0.0, -1.0])
        elif surface.startswith('tilt'):
            # Floor push straight down with the tool tilted by tiltNN degrees about a random horizontal
            # axis: the force is at that angle to the tool axis (normal force only, no friction needed).
            r, az = rng.uniform(0.3, 0.7), rng.uniform(-1.3, 1.3)
            pc = np.array([r * np.cos(az), r * np.sin(az), 0.0])
            ax_az = rng.uniform(-np.pi, np.pi)
            tilt = np.deg2rad(float(surface[4:])) * np.array([np.cos(ax_az), np.sin(ax_az), 0.0])
            R = rotvec_to_rot(tilt) @ fp.rotz(rng.uniform(-np.pi, np.pi)) @ np.diag([1.0, -1.0, -1.0])
            u = np.array([0.0, 0.0, -1.0])
        else:
            pc = np.array([fp.WALL_X, rng.uniform(-0.3, 0.3), rng.uniform(0.1, 0.55)])
            R = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]) @ fp.rotz(rng.uniform(-np.pi, np.pi))
            u = np.array([1.0, 0.0, 0.0])
        p_start, p_end = pc - REACH_DIST * u, pc - STANDOFF * u
        q_seed = arm.q_lo + rng.uniform(0.1, 0.9, 7) * (arm.q_hi - arm.q_lo)
        q = fp.ik(arm, p_start, R, q_seed)
        if q is None or np.min(np.minimum(q - arm.q_lo, arm.q_hi - q)) < 0.25:
            continue
        # The standoff pose must be reachable from this branch too (IK warm-started from q).
        q_end = fp.ik(arm, p_end, R, q)
        if q_end is None or np.min(np.minimum(q_end - arm.q_lo, arm.q_hi - q_end)) < 0.15:
            continue
        ok = True
        for qq in (q, q_end):
            d.qpos[:] = 0.0
            d.qpos[arm.qadr] = qq
            mujoco.mj_forward(arm.m, d)
            ok &= d.ncon == 0
        if not ok or any(np.linalg.norm(q - s[0]) < 0.3 for s in out):
            continue
        out.append((q, p_start, p_end, R, u))
    return out


def run(args, record=False):
    """One run; record=True also returns the full qpos, contact force and TCP per step (s['_rec'])."""
    name, q0, p_start, p_end, R0, u, mode, gain = args
    m = fp.build_model()
    arm = fp.Arm(m)
    obj = arm.objectives()
    d = mujoco.MjData(m)
    d.qpos[arm.qadr] = q0
    d.ctrl[arm.act] = q0
    mujoco.mj_forward(m, d)
    dls = DampedLeastSquares(6, 7, fp.DAMPING)
    q_ref = q0.copy()
    nsub = int(round(fp.DT / m.opt.timestep))
    for _ in range(int(0.3 / fp.DT) * nsub):
        mujoco.mj_step(m, d)
    quat_hold = rot_to_quat(R0)
    alpha = 1.0 - np.exp(-2 * np.pi * fp.F_FILTER_HZ * fp.DT)
    f_filt = 0.0
    t_contact = None
    t_ramp0 = None
    q_ramp0 = None
    log = {k: [] for k in ('t', 'F', 'F_t', 'tau', 'slip', 'phase')}
    t_end_max = 40.0                                         # safety stop only
    guard = []
    pre_err = None
    rec = {'qpos': [], 'fvec': [], 'tcp': []}
    k = 0
    while True:
        t = k * fp.DT
        k += 1
        q = d.qpos[arm.qadr].copy()
        p, R, J = arm.fk_jac(q)
        fvec, ncon = arm.contact_force(d)
        f_filt += alpha * (fvec @ u - f_filt)
        if t < T_PRE:                                        # reach + hold, all axes position-controlled
            s = smooth(t / T_REACH)
            sd = 0.0 if t >= T_REACH else 6.0 * (t / T_REACH) * (1 - t / T_REACH) / T_REACH
            p_des = p_start + s * (p_end - p_start)
            v = sd * (p_end - p_start) + fp.KP * (p_des - p)
            ft = 0.0
            phase = 0
        else:
            if t_contact is None and (ncon > 0 or f_filt > 0.5):
                t_contact = t
            if t_contact is None:
                ft, v_u, phase = fp.F_START, fp.V_APPROACH, 1
            else:
                if t_ramp0 is None and t >= t_contact + T_SETTLE:
                    t_ramp0, q_ramp0 = t, q.copy()
                if t_ramp0 is None:
                    ft = fp.F_START
                else:
                    ft = fp.F_START + (fp.F_END - fp.F_START) * min((t - t_ramp0) / T_RAMP_LEN, 1.0)
                v_u = np.clip((ft - f_filt) / fp.D_FORCE, -fp.V_FORCE_MAX, fp.V_FORCE_MAX)
                phase = 2 if t_ramp0 is None else (3 if t < t_ramp0 + T_RAMP_LEN else 4)
            e_pos = p_end - p
            e_pos -= u * (u @ e_pos)
            v = fp.KP * e_pos + u * v_u
        w = fp.KP * quat_error(quat_hold, rot_to_quat(R))
        twist = np.concatenate((v, w))
        sc = z_scale(mode, t)
        if sc > 0.0:
            z = sc * null_z(obj, OBJECTIVE[mode], q, gain, np.inf, force_dir=u, force_p=fp.FORCE_P)
            qd = dls.solve(J, twist, z)
        else:
            qd = dls.solve(J, twist)
        qd = scale_joint_vel(qd, fp.MAX_JOINT_VEL)
        qd, held = limit_guard(q, qd, arm.q_lo, arm.q_hi, fp.LIMIT_MARGIN)
        guard.append(bool(np.any(held)))
        if pre_err is None and t >= T_PRE - fp.DT:
            pre_err = (1e3 * np.linalg.norm(p_end - p), np.linalg.norm(quat_error(quat_hold, rot_to_quat(R))))
        q_ref = q_ref + qd * fp.DT
        d.ctrl[arm.act] = q_ref + arm.vel_lead * qd
        for _ in range(nsub):
            mujoco.mj_step(m, d)

        lat = (p - p_end) - u * (u @ (p - p_end))
        log['t'].append(t)
        log['F'].append(f_filt)
        log['F_t'].append(ft)
        log['tau'].append(d.actuator_force[arm.act].copy())
        log['slip'].append(np.linalg.norm(lat))
        log['phase'].append(phase)
        if record:
            rec['qpos'].append(d.qpos.copy())
            rec['fvec'].append(fvec)
            rec['tcp'].append(p)
        if (t_ramp0 is not None and t >= t_ramp0 + T_RAMP_LEN + T_HOLD) or t >= t_end_max:
            break
    lg = {k: np.asarray(v) for k, v in log.items()}
    s = score(arm, lg, u, q0, q_ramp0, t_contact, t_ramp0)
    s['guard_frac'] = float(np.mean(guard))
    s['pre_err_mm'], s['pre_err_rad'] = pre_err
    s['t_contact'] = np.nan if t_contact is None else t_contact - T_PRE
    if record:
        s['_rec'] = {**{k: np.asarray(v) for k, v in rec.items()}, **lg}
    return name, mode, s


def surface_seed(surface):
    return {'floor': 10, 'wall': 11}.get(surface, 100 + int(surface[4:]) if surface.startswith('tilt') else 99)


def calibrate_gains(arm, starts):
    """Gains of one surface's starts: median |N z| at the start configurations = NULL_TARGET."""
    obj = arm.objectives()
    gains = {}
    for name in ('force_distribution', 'force_max'):
        nz = []
        for q, _, _, _, u in starts:
            J = arm.jac_fn(q)
            z = null_z(obj, name, q, 1.0, np.inf, force_dir=u, force_p=fp.FORCE_P)
            nz.append(np.linalg.norm(z - np.linalg.pinv(J) @ (J @ z)))
        gains[name] = fp.NULL_TARGET / np.median(nz)
    return gains


def score(arm, lg, u, q0, q_ramp0, t_contact, t_ramp0):
    if t_ramp0 is None:                                      # never touched / never got to the ramp
        return {'ok': False}
    def f_cap(q):
        return NullSpaceObjectives.max_force(arm.jac_fn(q), u, fp.TAU_MAX, arm.gravity(q))
    t = lg['t']
    hold = t >= t_ramp0 + T_RAMP_LEN + 0.3
    contact = t >= t_contact + 0.3
    load = np.abs(lg['tau']) / fp.TAU_MAX
    err = lg['F'] - lg['F_t']
    return {
        'ok': True,
        'F_cap_start': f_cap(q0),
        'F_cap': f_cap(q_ramp0),
        'load60': load[hold].mean(axis=0).max(),
        'bottleneck': int(np.argmax(load[hold].mean(axis=0))) + 1,
        'rms_load60': np.sqrt(np.mean(load[hold].mean(axis=0) ** 2)),
        'F_hold': lg['F'][hold].mean(),
        'f_err': np.sqrt(np.mean(err[contact] ** 2)),
        'f_err_max': np.abs(err[contact]).max(),
        'lost': bool(np.abs(err[contact]).max() > F_LOST),
        'slip_mm': 1e3 * lg['slip'][contact].max(),
        'peak': load[t >= T_FADE].max(),
        'peak_contact': load[contact].max(),
        'posture_pre': np.linalg.norm(q_ramp0 - q0),
    }


# ===================================================================== report
def paired(scores, names, mode, key, rel=False):
    """Paired differences mode - none over runs that both completed."""
    out = []
    for n in names:
        a, b = scores[(n, mode)], scores[(n, 'none')]
        if a['ok'] and b['ok']:
            out.append(100.0 * (a[key] - b[key]) / b[key] if rel else a[key] - b[key])
    return np.array(out)


def p_value(x):
    x = x[np.abs(x) > 1e-9]
    return wilcoxon(x).pvalue if len(x) >= 6 else float('nan')


def report(scores, starts, gains, wall_s):
    md = ['# Force nullspace objectives: evaluation', '',
          ', '.join(f'{sum(n.startswith(sf + "_") for n in starts)} {sf}' for sf in sorted({n.split("_")[0] for n in starts}))
          + ' starts (floor / tiltNN: push [0, 0, -1], tiltNN = tool NN deg off vertical; wall: push [1, 0, 0]), random IK seeds, '
          f'{REACH_DIST * 100:.0f} cm reach to the surface, then 5 N → {fp.F_END:.0f} N in {T_RAMP_LEN:.0f} s. '
          f'Gains (median |N z| = {fp.NULL_TARGET} rad/s at the starts): '
          + ', '.join(f'{k} {v:.3g}' for k, v in gains.items()) + f'. Runtime {wall_s / 60:.1f} min.', '',
          '- **F_cap**: static force capacity along u at the start of the ramp (largest push before a joint '
          'torque limit, gravity included). Higher is better.',
          '- **load60**: worst joint |τ|/τ_max at the 60 N hold (measured). Lower is better.',
          '- **lost**: |F − F_target| > 5 N at some point in contact. **slip**: TCP motion across u in contact.',
          '- **peak**: worst |τ|/τ_max anywhere after the fade-in (transients). > 1 = over a torque limit.',
          '- Δ are paired against `none` from the same start; p = Wilcoxon signed-rank on the paired Δ.', '']
    rows_csv = []
    for surface in sorted({n.split('_')[0] for n in starts}):
        names = sorted(n for n in starts if n.startswith(surface))
        md += [f'## {surface} ({len(names)} starts)', '',
               '| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | '
               'load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | '
               'f_err median [N] | peak median | peak > 1 | posture change [rad] | limit guard on >1 % | '
               'pose err at contact > 5 mm |',
               '|' + '---|' * 18]
        for mode in MODES:
            ok = [n for n in names if scores[(n, mode)]['ok']]
            S = {k: np.array([scores[(n, mode)][k] for n in ok]) for k in scores[(ok[0], mode)] if k != 'ok'}
            if mode == 'none':
                dcap = dl = np.array([])
                cap_s = load_s = '–'
                pc = pl = '–'
                dcap_s = dl_s = '–'
            else:
                dcap = paired(scores, names, mode, 'F_cap', rel=True)
                dl = paired(scores, names, mode, 'load60')
                dcap_s = f'{np.median(dcap):+.1f} ({np.percentile(dcap, 25):+.1f}, {np.percentile(dcap, 75):+.1f})'
                cap_s = f'{np.sum(dcap > 5)} / {np.sum(dcap < -5)}'
                dl_s = f'{np.median(dl):+.3f}'
                load_s = f'{np.sum(dl < -0.02)} / {np.sum(dl > 0.02)}'
                pc, pl = f'{p_value(dcap):.2g}', f'{p_value(dl):.2g}'
            md.append(f'| {mode} | {len(ok)}/{len(names)} | {np.median(S["F_cap"]):.0f} | {dcap_s} | {cap_s} | {pc} | '
                      f'{np.median(S["load60"]):.3f} | {dl_s} | {load_s} | {pl} | {int(S["lost"].sum())} | '
                      f'{int(np.sum(S["slip_mm"] > 5))} | {np.median(S["f_err"]):.2f} | {np.median(S["peak"]):.2f} | '
                      f'{int(np.sum(S["peak"] > 1))} | {np.median(S["posture_pre"]):.2f} | '
                      f'{int(np.sum(S["guard_frac"] > 0.01))} | {int(np.sum(S["pre_err_mm"] > 5))} |')
        # where it helps: the weak starts
        base = np.array([scores[(n, 'none')]['F_cap'] for n in names if scores[(n, 'none')]['ok']])
        thr = np.percentile(base, 25)
        weak = [n for n in names if scores[(n, 'none')]['ok'] and scores[(n, 'none')]['F_cap'] <= thr]
        md += ['', f'Weakest quarter of the starts (pure-DLS F_cap ≤ {thr:.0f} N, {len(weak)} starts):', '',
               '| mode | ΔF_cap median [%] | Δload60 median | lost |', '|---|---|---|---|']
        for mode in MODES[1:]:
            dcap = paired(scores, weak, mode, 'F_cap', rel=True)
            dl = paired(scores, weak, mode, 'load60')
            lost = sum(scores[(n, mode)].get('lost', False) for n in weak)
            md.append(f'| {mode} | {np.median(dcap):+.1f} | {np.median(dl):+.3f} | {lost} |')
        bott = {}
        for n in names:
            if scores[(n, 'none')]['ok']:
                bott[scores[(n, 'none')]['bottleneck']] = bott.get(scores[(n, 'none')]['bottleneck'], 0) + 1
        md += ['', f'Bottleneck joint at 60 N with pure DLS: '
               + ', '.join(f'j{j}: {c}' for j, c in sorted(bott.items())) + '.', '']
        for n in names:
            for mode in MODES:
                rows_csv.append({'run': n, 'mode': mode, **scores[(n, mode)]})
    tag = '_'.join(sorted({n.split('_')[0] for n in starts}))
    (OUT / f'summary_{tag}.md').write_text('\n'.join(md))
    keys = sorted({k for r in rows_csv for k in r})
    with open(OUT / f'scores_{tag}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['run', 'mode'] + [k for k in keys if k not in ('run', 'mode')])
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in r.items()})
    return md


def plot(scores, starts):
    surfaces = sorted({n.split('_')[0] for n in starts})
    fig, axes = plt.subplots(2, len(surfaces), figsize=(5.5 * len(surfaces), 7), squeeze=False)
    for col, surface in enumerate(surfaces):
        names = sorted(n for n in starts if n.startswith(surface))
        for row, (key, rel, lab) in enumerate((('F_cap', True, 'ΔF_cap vs pure DLS [%]'),
                                                ('load60', False, 'Δ worst-joint load at 60 N vs pure DLS'))):
            ax = axes[row, col]
            data = [(lambda x: x[np.isfinite(x)])(paired(scores, names, mode, key, rel)) for mode in MODES[1:]]
            ax.boxplot(data, labels=MODES[1:], showfliers=True)
            ax.axhline(0, color='0.5', lw=1)
            ax.set_ylabel(lab)
            ax.set_title(f'{surface} ({len(names)} starts)', fontsize=10)
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f'summary_{"_".join(surfaces)}.png', dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=50, help='starts per surface')
    ap.add_argument('--surfaces', nargs='+', default=['floor', 'wall'],
                    help='floor, wall, or tiltNN (floor push, tool tilted NN deg from vertical)')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = fp.build_model()
    arm = fp.Arm(m)
    starts = {}
    gains = {}
    for surface in args.surfaces:
        ss = sample_starts(arm, surface, args.n, surface_seed(surface))
        for i, s in enumerate(ss):
            starts[f'{surface}_{i:02d}'] = s
        # Gains per surface: the median projected gradient differs ~3x between floor and wall, and one
        # pooled gain is far too high for the wall.
        gains.update({f'{surface}/{k}': v for k, v in calibrate_gains(arm, ss).items()})
    print('gains', {k: round(v, 3) for k, v in gains.items()}, flush=True)
    jobs = [(n, q, ps, pe, R, u, mode, gains.get(f'{n.split("_")[0]}/{OBJECTIVE.get(mode, "")}', 0.0))
            for n, (q, ps, pe, R, u) in starts.items() for mode in MODES]
    t0 = time.time()
    scores = {}
    with Pool(12) as pool:
        for i, (n, mode, s) in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            scores[(n, mode)] = s
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(jobs)} runs, {time.time() - t0:.0f} s', flush=True)
    md = report(scores, starts, gains, time.time() - t0)
    plot(scores, starts)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
