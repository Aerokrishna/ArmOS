#!/usr/bin/env python3
"""Watch one force_eval start in the MuJoCo viewer: a nullspace mode vs pure DLS, overlaid.

Regenerates the start (same seed and gain calibration as force_eval.py with the same --n), simulates
pure DLS and the chosen mode, then replays both:
    solid arm          the chosen mode
    transparent ghost  pure DLS from the same start
    arrows             contact force the robot applies (blue: chosen mode, gray: pure DLS), 1 cm per 5 N
    top-left text      phase, force, worst joint |tau| / tau_max and the static force capacity F_cap

    python force_view.py tilt40_07                    # pre_max vs pure DLS (n = 10 for tiltNN)
    python force_view.py wall_03 during_max --n 50 --speed 2
Space pauses (MuJoCo's own key); close the window to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from velocity_control import force_eval as fe  # noqa: E402
from velocity_control import force_poc as fp  # noqa: E402

from armos_core.kinematics.dls import NullSpaceObjectives  # noqa: E402

GHOST_RGBA = (0.6, 0.6, 0.6, 0.3)
ARROW = {'main': (0.16, 0.47, 0.84, 1.0), 'ghost': (0.4, 0.4, 0.4, 0.8)}
PHASE = {0: 'reach / pre-shape', 1: 'approach', 2: 'settle 5 N', 3: 'ramp', 4: 'hold 60 N'}


def add_arrow(scn, a, f, rgba, scale=0.002):
    """Arrow from a along the force f (robot on the surface), scale m per N."""
    if scn.ngeom >= scn.maxgeom or np.linalg.norm(f) < 0.5:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, a, a + scale * f)
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='start name as in force_eval, e.g. tilt40_07, wall_03, floor_12')
    ap.add_argument('mode', nargs='?', default='pre_max', choices=fe.MODES[1:])
    ap.add_argument('--n', type=int, default=None, help='starts per surface used in force_eval '
                    '(default: 10 for tiltNN, 50 for floor / wall); must match to get the same start')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--loop', action='store_true')
    args = ap.parse_args()

    surface, idx = args.run.rsplit('_', 1)
    n = args.n or (10 if surface.startswith('tilt') else 50)
    m = fp.build_model()
    arm = fp.Arm(m)
    print(f'sampling the {n} {surface} starts ...', flush=True)
    starts = fe.sample_starts(arm, surface, n, fe.surface_seed(surface))
    gains = fe.calibrate_gains(arm, starts)
    q0, ps, pe, R0, u = starts[int(idx)]
    gain = gains[fe.OBJECTIVE[args.mode]]
    print(f'simulating pure DLS and {args.mode} (k = {gain:.3g}) ...', flush=True)
    runs = {}
    for key, mode in (('ghost', 'none'), ('main', args.mode)):
        _, _, s = fe.run((args.run, q0, ps, pe, R0, u, mode, gain if mode != 'none' else 0.0), record=True)
        runs[key] = s
        print(f'  {mode:12s} F_cap {s.get("F_cap", float("nan")):6.0f} N   load at 60 N {s.get("load60", float("nan")):.2f}'
              f'   lost {s.get("lost")}   slip {s.get("slip_mm", float("nan")):.1f} mm', flush=True)
    rec = {k: runs[k]['_rec'] for k in runs}
    nmax = max(len(r['t']) for r in rec.values())

    d, d_ghost = mujoco.MjData(m), mujoco.MjData(m)
    cap_cache = {}

    def f_cap(key, k):
        kk = (key, k // 25)                                  # F_cap every 0.1 s is plenty
        if kk not in cap_cache:
            q = rec[key]['qpos'][min(k, len(rec[key]['t']) - 1)][arm.qadr]
            cap_cache[kk] = NullSpaceObjectives.max_force(arm.jac_fn(q), u, fp.TAU_MAX, arm.gravity(q))
        return cap_cache[kk]

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 140, -15, 1.8
        viewer.cam.lookat[:] = pe
        t0 = time.perf_counter()
        while viewer.is_running():
            k = int((time.perf_counter() - t0) * args.speed / fp.DT)
            if k >= nmax:
                if args.loop:
                    t0 = time.perf_counter()
                    continue
                k = nmax - 1
            ks = {key: min(k, len(rec[key]['t']) - 1) for key in rec}
            d.qpos[:] = rec['main']['qpos'][ks['main']]
            mujoco.mj_forward(m, d)
            d_ghost.qpos[:] = rec['ghost']['qpos'][ks['ghost']]
            mujoco.mj_forward(m, d_ghost)
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                first = scn.ngeom
                mujoco.mjv_addGeoms(m, d_ghost, viewer.opt, viewer.perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
                for i in range(first, scn.ngeom):
                    scn.geoms[i].rgba[:] = GHOST_RGBA
                    scn.geoms[i].segid = -1
                for key in ('main', 'ghost'):
                    add_arrow(scn, rec[key]['tcp'][ks[key]], rec[key]['fvec'][ks[key]], ARROW[key])
                lines = []
                for key, lab in (('main', args.mode), ('ghost', 'pure DLS')):
                    r, kk = rec[key], ks[key]
                    load = np.abs(r['tau'][kk]) / fp.TAU_MAX
                    lines.append(f'{lab}: {PHASE[int(r["phase"][kk])]}, F {r["F"][kk]:5.1f} / {r["F_t"][kk]:4.1f} N, '
                                 f'worst joint j{np.argmax(load) + 1} {load.max():.2f}, F_cap {f_cap(key, kk):4.0f} N')
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              f't {k * fp.DT:5.1f} s', '\n'.join(lines)))
            viewer.sync()
            time.sleep(1.0 / 60.0)


if __name__ == '__main__':
    main()
