#!/usr/bin/env python3
"""Pure DLS (z = 0) vs DLS + one nullspace objective, per trajectory, from nullspace_experiment's runs.

Reads <out>/runs.npz (written by nullspace_experiment.py; nothing is re-simulated) and, for each
objective, plots that objective's own metric along the trajectory for the two runs:

    manipulability   w = sqrt(det(J J^T))                    higher is better
    singularity      sigma_min / sigma_max of J              higher is better
    joint_limits     f(q) = sum((q - q_mid) / range)^2       lower is better
                     + min normalised distance to a limit    higher is better
    posture          ||q - q_home||                          lower is better

The 10 trajectories are picked from the pure-DLS runs only: drop those pure DLS fails to track, keep
the 10 with the longest TCP path. Same 10 for every objective.

Writes <out>/compare/<objective>/<traj>.png (one plot per trajectory) and <out>/compare/summary.md.

    python nullspace_compare.py [--out results]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from velocity_control.nullspace_plots import load
except ImportError:                     # run as a script from the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from velocity_control.nullspace_plots import load

N_TRAJ = 10
OBJECTIVES = ['manipulability', 'singularity', 'joint_limits', 'posture']
# objective -> [(log key, axis label, higher is better)]; the first entry is the headline metric.
METRICS = {
    'manipulability': [('manip', r'manipulability $w=\sqrt{\det(JJ^T)}$', True)],
    'singularity': [('sdist', r'singularity distance $\sigma_{min}/\sigma_{max}$', True)],
    'joint_limits': [('jl_cost', r'joint-limit cost $f(q)$', False),
                     ('margin', 'min distance to a limit\n(fraction of range)', True)],
    'posture': [('posture', r'$\|q - q_{home}\|$ [rad]', False)],
}
LABEL = {'manipulability': 'manipulability', 'singularity': 'singularity distance',
         'joint_limits': 'joint limits', 'posture': 'posture (q_ref = home)'}


def pick_trajectories(meta, logs, rows):
    """The N_TRAJ longest TCP paths among the trajectories pure DLS tracks."""
    failed = {r['traj'] for r in rows if r['mode'] == 'none' and r['failed']}
    ok = [str(n) for n in meta['traj'] if str(n) not in failed]
    length = {n: np.sum(np.linalg.norm(np.diff(logs[(n, 'none')]['p_ref'], axis=0), axis=1)) for n in ok}
    return sorted(sorted(ok, key=lambda n: -length[n])[:N_TRAJ]), length, sorted(failed)


def pct(new, base, higher_better):
    """Change in %, signed so that + is an improvement."""
    d = 100.0 * (new - base) / abs(base)
    return d if higher_better else -d


def plot_one(path, traj, kind, obj, gain, base, opt, row_b, row_o):
    metrics = METRICS[obj]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(6.4, 2.6 + 1.6 * len(metrics)), sharex=True,
                             squeeze=False)
    for ax, (key, ylabel, _) in zip(axes[:, 0], metrics):
        ax.plot(base['t'], base[key], color='0.45', lw=1.5, label='pure DLS (z = 0)')
        ax.plot(opt['t'], opt[key], color='tab:blue', lw=1.5, label=f'DLS + {LABEL[obj]} (k = {gain:g})')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(loc='best', fontsize=8)
    axes[-1, 0].set_xlabel('t [s]')
    key, _, hb = metrics[0]
    note = ''
    if row_o['failed']:
        note = f'\ntracking LOST with the objective (max |e_pos| {row_o["max_pos_mm"]:.0f} mm)'
    axes[0, 0].set_title(
        f'{traj} ({kind}): {LABEL[obj]}\n'
        f'mean {pct(opt[key].mean(), base[key].mean(), hb):+.1f} %, '
        f'{"min" if hb else "max"} {pct((opt[key].min() if hb else opt[key].max()), (base[key].min() if hb else base[key].max()), hb):+.1f} %'
        f'   |   RMS e_pos {row_b["rms_pos_mm"]:.1f} -> {row_o["rms_pos_mm"]:.1f} mm{note}',
        fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = ap.parse_args()

    meta, logs, rows = load(args.out)
    row = {(r['traj'], r['mode']): r for r in rows}
    kind = dict(zip(map(str, meta['traj']), map(str, meta['kind'])))
    gains = dict(zip([str(m) for m in meta['modes'][1:]], meta['gains']))
    trajs, length, failed = pick_trajectories(meta, logs, rows)

    md = ['# Pure DLS vs DLS + nullspace objective', '',
          f'Data: `runs.npz` from `nullspace_experiment.py` (MuJoCo FR3, 250 Hz, 8 s motion + 1 s hold). '
          f'Trajectories: the {N_TRAJ} longest TCP paths among those pure DLS tracks '
          f'(excluded, pure DLS fails them: {", ".join(failed)}).', '',
          'Change is signed so that **+ is better** for the objective. "Tracking lost": |e_pos| > 20 mm '
          'or |e_rot| > 0.1 rad at some point.', '']
    for obj in OBJECTIVES:
        d = args.out / 'compare' / obj
        d.mkdir(parents=True, exist_ok=True)
        key, name, hb = METRICS[obj][0]
        agg = 'min' if hb else 'max'
        md += [f'## {LABEL[obj]} (k = {gains[obj]:g})', '',
               f'| traj | kind | path [m] | mean {key}: DLS | +obj | change | {agg} {key}: DLS | +obj | change '
               f'| RMS e_pos DLS [mm] | +obj [mm] |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        means, worsts, better, lost = [], [], 0, []
        for n in trajs:
            b, o = logs[(n, 'none')], logs[(n, obj)]
            rb, ro = row[(n, 'none')], row[(n, obj)]
            plot_one(d / f'{n}.png', n, kind[n], obj, gains[obj], b, o, rb, ro)
            wb, wo = (b[key].min(), o[key].min()) if hb else (b[key].max(), o[key].max())
            cm, cw = pct(o[key].mean(), b[key].mean(), hb), pct(wo, wb, hb)
            means.append(cm)
            worsts.append(cw)
            better += cm > 0
            if ro['failed']:
                lost.append(n)
            md.append(f'| {n} | {kind[n]} | {length[n]:.2f} | {b[key].mean():.4g} | {o[key].mean():.4g} | '
                      f'{cm:+.1f} % | {wb:.4g} | {wo:.4g} | {cw:+.1f} % | {rb["rms_pos_mm"]:.1f} | '
                      f'{ro["rms_pos_mm"]:.1f}{" LOST" if ro["failed"] else ""} |')
        md += ['', f'Mean improved on **{better}/{len(trajs)}**; median change of the mean '
               f'{np.median(means):+.1f} %, of the {agg} {np.median(worsts):+.1f} %. '
               f'Tracking lost with the objective: {", ".join(lost) if lost else "none"}.', '']
        print(f'{obj:15s} k={gains[obj]:<5g} mean better on {better}/{len(trajs)}, '
              f'median change mean {np.median(means):+6.1f} %, {agg} {np.median(worsts):+6.1f} %, '
              f'tracking lost: {lost or "none"}')
    (args.out / 'compare' / 'summary.md').write_text('\n'.join(md))
    print(f'trajectories: {trajs}\nwrote {args.out / "compare"}')


if __name__ == '__main__':
    main()
