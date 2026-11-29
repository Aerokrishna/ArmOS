#!/usr/bin/env python3
"""Replay nullspace_experiment runs in the MuJoCo viewer (from results/runs.npz, no re-simulation).

The logged q is the measured joint position of each MuJoCo run, so this shows exactly what the sim did.
Solid arm: DLS + the chosen objective. Transparent ghost: pure DLS (z = 0) on the same trajectory.
Green line: reference TCP path; blue / gray dots: TCP path of the solid / ghost arm so far.

    python nullspace_replay.py T03 manipulability           # objective vs pure DLS
    python nullspace_replay.py T03 none                     # pure DLS only
    python nullspace_replay.py T12 posture --speed 0.5 --loop

Viewer: space pauses (MuJoCo's own key), close the window to quit.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from armos_sim import ArmosSimulator

MODES = ['none', 'joint_limits', 'singularity', 'manipulability', 'posture']
GHOST_RGBA = (0.6, 0.6, 0.6, 0.25)
REF_RGBA = (0.1, 0.7, 0.3, 1.0)
TRACE_RGBA = {'main': (0.16, 0.47, 0.84, 1.0), 'ghost': (0.45, 0.45, 0.45, 0.8)}


def load_run(npz, traj: str, mode: str) -> dict:
    keys = [k for k in npz.files if k.startswith(f'{traj}|{mode}|')]
    if not keys:
        raise SystemExit(f'no run {traj}|{mode} in runs.npz (trajectories: {list(npz["meta_traj"])}, '
                         f'modes: {MODES})')
    return {k.split('|')[2]: npz[k] for k in keys}


def add_line(scn, a, b, rgba, width=3.0):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, a, b)
    scn.ngeom += 1


def add_dot(scn, p, rgba, r=0.004):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), p,
                        np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traj', help='trajectory name, e.g. T03')
    ap.add_argument('mode', choices=MODES, help='run shown as the solid arm (none = pure DLS only)')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed (1 = real time)')
    ap.add_argument('--loop', action='store_true', help='restart at the end')
    ap.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = ap.parse_args()

    npz = np.load(args.results / 'runs.npz')
    main_run = load_run(npz, args.traj, args.mode)
    ghost_run = None if args.mode == 'none' else load_run(npz, args.traj, 'none')

    # The scene the experiment ran in (bundled FR3 + hand config), loaded for display only.
    sim = ArmosSimulator(actuation='position', realtime_factor=0.0)
    cfg = sim.arm_config('left')
    m = mujoco.MjModel.from_xml_path(str(sim._xml_path))
    d, d_ghost = mujoco.MjData(m), mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in cfg.joint_names])

    t_log, dt = main_run['t'], float(main_run['t'][1] - main_run['t'][0])
    n = len(t_log)
    ref = main_run['p_ref'][::10]
    stride = 15                                   # TCP trace: one dot every 60 ms
    print(f'{args.traj} {args.mode}: {t_log[-1]:.1f} s, max |e_pos| {1e3 * main_run["e_pos"].max():.1f} mm'
          + ('' if ghost_run is None else
             f' (pure DLS ghost: {1e3 * ghost_run["e_pos"].max():.1f} mm)'))

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 135, -20, 2.2
        viewer.cam.lookat[:] = [0.3, 0.0, 0.4]
        t0 = time.perf_counter()
        while viewer.is_running():
            k = int((time.perf_counter() - t0) * args.speed / dt)
            if k >= n:
                if args.loop:
                    t0 = time.perf_counter()
                    continue
                k = n - 1
            d.qpos[qadr] = main_run['q'][k]
            mujoco.mj_forward(m, d)

            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                if ghost_run is not None:
                    d_ghost.qpos[qadr] = ghost_run['q'][k]
                    mujoco.mj_forward(m, d_ghost)
                    first = scn.ngeom
                    mujoco.mjv_addGeoms(m, d_ghost, viewer.opt, viewer.perturb,
                                        mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
                    for i in range(first, scn.ngeom):
                        scn.geoms[i].rgba[:] = GHOST_RGBA
                        scn.geoms[i].segid = -1
                for a, b in zip(ref[:-1], ref[1:]):
                    add_line(scn, a, b, REF_RGBA)
                for j in range(0, k + 1, stride):
                    add_dot(scn, main_run['p'][j], TRACE_RGBA['main'])
                    if ghost_run is not None:
                        add_dot(scn, ghost_run['p'][j], TRACE_RGBA['ghost'])
            viewer.sync()
            time.sleep(1.0 / 60.0)


if __name__ == '__main__':
    main()
