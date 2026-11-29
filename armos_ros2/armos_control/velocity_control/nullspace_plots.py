"""Figures and the summary table of nullspace_experiment.py, from <out>/runs.npz and <out>/summary.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODES = ['none', 'joint_limits', 'singularity', 'manipulability', 'posture']
# none is the neutral baseline; the objectives take categorical slots 1-4 (validated order).
COLOR = {'none': '#52514e', 'joint_limits': '#2a78d6', 'singularity': '#eb6834',
         'manipulability': '#1baf7a', 'posture': '#eda100'}
STYLE = {'none': (0, (4, 2)), 'joint_limits': '-', 'singularity': '-', 'manipulability': '-', 'posture': '-'}
MARKER = {'none': 'o', 'joint_limits': 's', 'singularity': '^', 'manipulability': 'D', 'posture': 'v'}
TICK = {'none': 'none', 'joint_limits': 'joint\nlimits', 'singularity': 'singu-\nlarity',
        'manipulability': 'manipu-\nlability', 'posture': 'posture'}
KIND_COLOR = {'p2p-linear': '#2a78d6', 'p2p-cosine': '#eb6834', 'sine': '#1baf7a'}
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
# Each objective's own metric, and whether larger is better.
OWN_METRIC = {
    'joint_limits': ('min_margin', 'min limit margin', True),
    'singularity': ('min_sdist', r'min $\sigma_{min}/\sigma_{max}$', True),
    'manipulability': ('min_manip', r'min manipulability $w$', True),
    'posture': ('mean_posture', r'mean $\|q - q_{home}\|$ [rad]', False),
}


def _style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
        'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9,
        'axes.titlesize': 10, 'axes.titleweight': 'bold', 'legend.frameon': False, 'lines.linewidth': 1.6,
    })


def load(out: Path):
    z = np.load(out / 'runs.npz')
    meta = {k[5:]: z[k] for k in z.files if k.startswith('meta_')}
    logs = {}
    for k in z.files:
        if k.startswith('meta_'):
            continue
        name, mode, key = k.split('|')
        logs.setdefault((name, mode), {})[key] = z[k]
    with open(out / 'summary.csv') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ('traj', 'kind', 'mode'):
                continue
            r[k] = v == 'True' if v in ('True', 'False') else float(v)
    return meta, logs, rows


def table(rows, traj_names, key, mode):
    by = {(r['traj'], r['mode']): r for r in rows}
    return np.array([by[(t, mode)][key] for t in traj_names])


# ===================================================================== figures
def fig_trajectories(meta, logs, out):
    fig = plt.figure(figsize=(7.5, 6))
    ax = fig.add_subplot(projection='3d')
    for name, kind, hard in zip(meta['traj'], meta['kind'], meta['hard']):
        p = logs[(str(name), 'none')]['p_ref']
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=KIND_COLOR[str(kind)], lw=1.4,
                ls='-' if hard else (0, (3, 2)))
        ax.text(*p[-1], str(name), fontsize=7, color=INK2)
    p0 = logs[(str(meta['traj'][0]), 'none')]['p_ref'][0]
    ax.scatter(*p0, color=INK, s=30, zorder=5)
    ax.text(*p0, '  home', fontsize=8)
    for kind, c in KIND_COLOR.items():
        ax.plot([], [], color=c, label=kind)
    ax.plot([], [], color=INK2, ls='-', label='hard')
    ax.plot([], [], color=INK2, ls=(0, (3, 2)), label='easy')
    ax.legend(loc='upper left', fontsize=8)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_title('Reference TCP paths (20 trajectories, base frame)')
    fig.tight_layout()
    fig.savefig(out / 'fig1_trajectories.png', dpi=150)
    plt.close(fig)


def fig_summary(meta, rows, out):
    names = [str(t) for t in meta['traj']]
    hard = meta['hard'].astype(bool)
    panels = [
        ('min_sdist', r'min $\sigma_{min}/\sigma_{max}$ (higher = further from singular)', False),
        ('min_manip', r'min manipulability $w$ (higher better)', False),
        ('min_margin', 'min joint-limit margin (fraction of range)', False),
        ('mean_posture', r'mean $\|q-q_{home}\|$ [rad]', False),
        ('rms_pos_mm', 'RMS position error [mm] (log)', True),
        ('joint_path', r'joint path length $\int\|\dot q\|_1 dt$ [rad]', False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    rng = np.random.default_rng(0)
    for ax, (key, title, log) in zip(axes.flat, panels):
        for i, mode in enumerate(MODES):
            v = table(rows, names, key, mode)
            x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x[hard], v[hard], s=22, color=COLOR[mode], marker=MARKER[mode], zorder=3,
                       edgecolor=SURFACE, linewidth=0.6)
            ax.scatter(x[~hard], v[~hard], s=22, facecolor='none', edgecolor=COLOR[mode],
                       marker=MARKER[mode], linewidth=1.0, zorder=3)
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color=INK, lw=2, zorder=4)
        ax.set_xticks(range(len(MODES)), [TICK[m] for m in MODES])
        ax.set_title(title, loc='left', fontsize=9)
        if log:
            ax.set_yscale('log')
    axes[0, 0].scatter([], [], color=INK2, s=22, label='hard trajectory')
    axes[0, 0].scatter([], [], facecolor='none', edgecolor=INK2, s=22, label='easy trajectory')
    axes[0, 0].plot([], [], color=INK, lw=2, label='median')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right', ncol=3, fontsize=8)
    fig.suptitle('Per-trajectory summary, 20 trajectories x 5 modes', fontweight='bold', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / 'fig2_summary.png', dpi=150)
    plt.close(fig)


def fig_paired(meta, rows, out):
    """Each objective against pure DLS, on its own metric and on tracking, trajectory by trajectory."""
    names = [str(t) for t in meta['traj']]
    hard = meta['hard'].astype(bool)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    x = np.arange(len(names))
    for j, (mode, (key, label, higher)) in enumerate(OWN_METRIC.items()):
        base, val = table(rows, names, key, 'none'), table(rows, names, key, mode)
        d = val - base
        good = d > 0 if higher else d < 0
        ax = axes[0, j]
        ax.bar(x, d, color=np.where(good, COLOR[mode], '#c3c2b7'), width=0.75)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f'{mode}\nchange in {label}', loc='left', fontsize=9)
        ax.text(0.98, 0.04 if higher else 0.96, f'better on {good.sum()}/{len(good)}', transform=ax.transAxes,
                ha='right', va='bottom' if higher else 'top', fontsize=8, color=INK2)
        e0, e1 = table(rows, names, 'rms_pos_mm', 'none'), table(rows, names, 'rms_pos_mm', mode)
        ax = axes[1, j]
        r = np.log10(e1 / e0)
        ax.bar(x, r, color=np.where(r < 0, COLOR[mode], '#c3c2b7'), width=0.75)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f'{mode}\nlog10(RMS pos. error / pure DLS)', loc='left', fontsize=9)
        ax.text(0.98, 0.95, f'lower on {(r < 0).sum()}/{len(r)}', transform=ax.transAxes, ha='right',
                va='top', fontsize=8, color=INK2)
        ax.set_xticks(x, [n + ('*' if h else '') for n, h in zip(names, hard)], rotation=90, fontsize=7)
    fig.suptitle('Objective vs pure DLS per trajectory (coloured = better, grey = worse; * = hard)',
                 fontweight='bold', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / 'fig3_paired.png', dpi=150)
    plt.close(fig)


def fig_timeseries(name, logs, out, tag):
    rows = [
        ('sdist', r'$\sigma_{min}/\sigma_{max}$', False),
        ('manip', r'manipulability $w$', False),
        ('margin', 'min limit margin', False),
        ('e_pos', r'$\|e_{pos}\|$ [mm]', True),
        ('posture', r'$\|q - q_{home}\|$ [rad]', False),
        ('nz', r'$\|N z\|$ [rad/s]', False),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 11), sharex=True)
    for ax, (key, label, log) in zip(axes, rows):
        for mode in MODES:
            lg = logs[(name, mode)]
            y = lg[key] * (1e3 if key == 'e_pos' else 1.0)
            ax.plot(lg['t'], y, color=COLOR[mode], ls=STYLE[mode], label=mode)
        ax.set_ylabel(label)
        if log:
            ax.set_yscale('log')
    axes[0].legend(ncol=5, loc='lower left', bbox_to_anchor=(0, 1.02), fontsize=8)
    axes[-1].set_xlabel('t [s]')
    fig.suptitle(f'{name}: {tag}', fontweight='bold', x=0.01, ha='left', y=0.995)
    fig.tight_layout()
    fig.savefig(out / f'fig4_timeseries_{name}.png', dpi=150)
    plt.close(fig)


def fig_joints(name, logs, meta, out):
    q_lo, q_hi, q_home = meta['q_lo'], meta['q_hi'], meta['q_home']
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    for i in range(7):
        ax = axes.flat[i]
        lo, hi = q_lo[i], q_hi[i]
        pad = 0.1 * (hi - lo)
        ax.axhspan(lo - pad, lo + 0.1, color='#e66767', alpha=0.15, lw=0)
        ax.axhspan(hi - 0.1, hi + pad, color='#e66767', alpha=0.15, lw=0)
        ax.axhline(q_home[i], color=INK2, lw=0.8, ls=':')
        for mode in MODES:
            lg = logs[(name, mode)]
            ax.plot(lg['t'], lg['q'][:, i], color=COLOR[mode], ls=STYLE[mode], label=mode)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(f'q{i + 1} [rad]')
    ax = axes.flat[7]
    ax.axis('off')
    h, lab = axes.flat[0].get_legend_handles_labels()
    ax.legend(h, lab, loc='center', fontsize=9)
    ax.text(0.5, 0.05, 'shaded: within 0.1 rad of a limit (limit guard)\ndotted: q_home', ha='center',
            transform=ax.transAxes, fontsize=8, color=INK2)
    axes.flat[6].set_xlabel('t [s]')
    axes.flat[5].set_xlabel('t [s]')
    fig.suptitle(f'{name}: joint positions', fontweight='bold', x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / f'fig5_joints_{name}.png', dpi=150)
    plt.close(fig)


def fig_posture(meta, logs, out):
    names = [str(t) for t in meta['traj']]
    q_home = meta['q_home']
    dev = {m: np.array([np.mean(np.abs(logs[(n, m)]['q'] - q_home), axis=0) for n in names]) for m in MODES}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.arange(7)
    w = 0.16
    for k, mode in enumerate(MODES):
        ax.bar(x + (k - 2) * w, dev[mode].mean(axis=0), width=w * 0.9, color=COLOR[mode], label=mode)
    ax.set_xticks(x, [f'q{i + 1}' for i in range(7)])
    ax.set_ylabel(r'mean $|q_i - q_{home,i}|$ [rad]')
    ax.set_title('Per-joint deviation from home, averaged over 20 trajectories', loc='left', fontsize=9,
                 pad=24)
    ax.legend(fontsize=8, ncol=5, loc='lower left', bbox_to_anchor=(0, 1.0), handlelength=1.2,
              columnspacing=1.0)
    ax = axes[1]
    for mode in ('none', 'posture'):
        allp = np.array([logs[(n, mode)]['posture'] for n in names])
        t = logs[(names[0], mode)]['t']
        ax.fill_between(t, np.quantile(allp, 0.25, axis=0), np.quantile(allp, 0.75, axis=0),
                        color=COLOR[mode], alpha=0.2, lw=0)
        ax.plot(t, np.median(allp, axis=0), color=COLOR[mode], ls=STYLE[mode], label=f'{mode} (median, IQR)')
    ax.set_xlabel('t [s]')
    ax.set_ylabel(r'$\|q - q_{home}\|$ [rad]')
    ax.set_title('Distance from home over time, all trajectories', loc='left', fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fig6_posture.png', dpi=150)
    plt.close(fig)


# ===================================================================== table
def summary_markdown(meta, rows, out):
    names = [str(t) for t in meta['traj']]
    hard = meta['hard'].astype(bool)
    cols = [('min_sdist', 'min σ ratio', '{:.4f}'), ('min_manip', 'min w', '{:.4f}'),
            ('min_margin', 'min limit margin', '{:.3f}'), ('mean_posture', 'mean ‖q−q_home‖', '{:.2f}'),
            ('rms_pos_mm', 'RMS e_pos [mm]', '{:.2f}'), ('max_pos_mm', 'max e_pos [mm]', '{:.1f}'),
            ('joint_path', 'joint path [rad]', '{:.2f}'), ('held_frac', 'limit guard on', '{:.1%}'),
            ('scaled_frac', 'q̇ scaled', '{:.1%}'),
            ('z_ratio', '‖Nz‖/‖z‖', '{:.2f}')]
    lines = []
    for subset, mask in (('all 20', np.ones_like(hard)), ('hard 10', hard), ('easy 10', ~hard)):
        lines.append(f'**Median over {subset} trajectories**\n')
        lines.append('| mode | ' + ' | '.join(c[1] for c in cols) + ' | failed |')
        lines.append('|---' * (len(cols) + 2) + '|')
        for mode in MODES:
            cells = []
            for key, _, fmt in cols:
                v = table(rows, names, key, mode)[mask]
                cells.append(fmt.format(np.median(v)) if mode != 'none' or key != 'z_ratio' else '–')
            failed = table(rows, names, 'failed', mode)[mask].astype(bool).sum()
            lines.append(f'| {mode} | ' + ' | '.join(cells) + f' | {failed}/{mask.sum()} |')
        lines.append('')
    lines.append('**Per trajectory: RMS position error [mm] (FAIL = |e_pos| > 20 mm or |e_rot| > 0.1 rad at '
                 'some point)**\n')
    lines.append('| traj | kind | hard | ' + ' | '.join(MODES) + ' |')
    lines.append('|---' * (len(MODES) + 3) + '|')
    by = {(r['traj'], r['mode']): r for r in rows}
    for n, k, h in zip(names, meta['kind'], hard):
        cells = [f"{by[(n, m)]['rms_pos_mm']:.1f}" + (' FAIL' if by[(n, m)]['failed'] else '') for m in MODES]
        lines.append(f'| {n} | {k} | {"yes" if h else ""} | ' + ' | '.join(cells) + ' |')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')


def plot_all(out: Path):
    _style()
    meta, logs, rows = load(out)
    names = [str(t) for t in meta['traj']]
    fig_trajectories(meta, logs, out)
    fig_summary(meta, rows, out)
    fig_paired(meta, rows, out)
    fig_posture(meta, logs, out)
    # The pure-DLS run closest to a singularity, and the one closest to a joint limit.
    sing = names[int(np.argmin(table(rows, names, 'min_sdist', 'none')))]
    lim = names[int(np.argmin(table(rows, names, 'min_margin', 'none')))]
    fig_timeseries(sing, logs, out, 'closest pure-DLS approach to a singularity')
    fig_joints(sing, logs, meta, out)
    if lim != sing:
        fig_timeseries(lim, logs, out, 'closest pure-DLS approach to a joint limit')
        fig_joints(lim, logs, meta, out)
    summary_markdown(meta, rows, out)
    print(f'figures in {out}: singular case {sing}, limit case {lim}')
