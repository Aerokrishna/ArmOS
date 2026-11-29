#!/usr/bin/env python3
"""Pick-and-insert demo with the spiral search + hole trigger + learned local x, y, yaw correction.

spiral_demo.py (same setup, calibration, options and steps: pick within --pick-tol, pre-place pose --hover above
the opening, tare there, descend until 2 N, spiral) with the local policy of the `spiral_rl_combo` method of the
MuJoCo test bed (mujoco_rl_bed/projects/benchmark/compare.py) in the search phase:

    SEARCH  the spiral; every step (from 25 steps after a local phase) the catch rule (|F_xy| > --catch-force,
            3.5 N, for --catch-steps, 3) watches the contact force. With --trigger, the hole classifier
            (--trigger-model, p > 0.7 for 3 steps) also watches. Either one starts, right where the TCP is:
    LOCAL   up to --t-local s: the spiral keeps searching xy and the recurrent PPO policy (--run,
            `compliant_peg_s3_mixed`) sets only the yaw target (within +-12 deg), pushing --f-local. The policy
            still sees an xy action: the spiral's offset from the anchor (where the catch left the TCP) / --local-max,
            clipped to +-1. A drop inserts; a timeout goes back to plain SEARCH, keeping the yaw target.
            --rl-xy: the policy also moves xy (target within +-1.5 mm of the anchor) and the spiral pauses.
    (--push-first: the old combo push_all sequence instead: PUSH 0.6 s at --f-try (a drop inserts), then RETARE
            --tare-lift above the touchdown and RETOUCH at the anchor, then LOCAL.)
    INSERT  as spiral_demo.py, with the yaw axis compliant (zero torque target; --no-compliant-yaw holds it)

The policy's LSTM runs every step from the start of the approach (as in training); its action is used in LOCAL.
Its 20 inputs are rebuilt from the real robot at 25 Hz (DT), in the command frame R_f (TCP frame at the hover pose):
    contact wrench on the peg (6, TCP frame, = -(admittance/wrench - baseline)), spring deflection (2, TCP xy minus
    the commanded xy, x --defl-scale), TCP lateral velocity (2), roll / pitch (2), depth below touchdown (1), offset
    from the local-phase anchor (2), yaw (1), time in the local phase (1), previous smoothed action (3)
Sim-to-real gaps to keep in mind: trained on an 8 mm cuboid at 0.5 mm clearance with a 1.5 N search push (real
default 3 N, Franka's joint friction), a 2000 N/m lateral spring (real: admittance pose axes in series with crisp's
impedance) and exact joint-encoder velocities; never run on hardware before. Use spiral_demo.py as the fallback.

Run (ROS terminal; python with rclpy + torch + sb3_contrib + scikit-learn 1.7 + mujoco_rl_bed, e.g. conda env dqn):
    conda activate dqn
    source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash && source ~/armos_ws/install/setup.bash
    python ~/armos_ws/demos/spiral_demo/spiral_rl_demo.py                       # every peg in the calibration file, once
    python ~/armos_ws/demos/spiral_demo/spiral_rl_demo.py --pegs cuboid --yaw-error 4
    python ~/armos_ws/demos/spiral_demo/spiral_rl_demo.py --catch-force 2.5     # switch to the policy at a lower lateral force
    python ~/armos_ws/demos/spiral_demo/spiral_rl_demo.py --trigger             # also use the hole classifier
"""

import math
import os
import pickle
from collections import deque

import numpy as np

from spiral_demo import DT, Z_FORCE_MODE, SpiralInsertion, build_parser, qmat, run_demo

PROJECT = os.path.expanduser('~/mujoco_RL/RL_Mujoco/mujoco_rl_bed/projects/compliant_RL')
DEFAULT_RUN = os.path.join(PROJECT, 'runs/spiral_RL_yaw')
DEFAULT_TRIGGER = os.path.join(PROJECT, 'models/hole_trigger_classifier_tilt.pkl')
ACTOR_DIM = 20
TRIGGER_ZEROED = slice(16, 21)       # try state (2) + previous action (3) in the trigger inputs (zero in training)
YAW_COMPLIANT_INSERT = [1, 1, 0, 1, 1, 0]


# ---------------------------------------------------------------- policy, trigger
class LocalPolicy:
    """Recurrent PPO local policy (asymmetric: the actor reads the first ACTOR_DIM inputs, the critic block is 0)."""

    def __init__(self, run, deterministic):
        import torch
        from sb3_contrib import RecurrentPPO
        torch.set_num_threads(2)
        self.model = RecurrentPPO.load(os.path.join(run, 'final_model.zip'), device='cpu')
        with open(os.path.join(run, 'vecnormalize.pkl'), 'rb') as f:
            v = pickle.load(f)
        self.mean, self.std, self.clip = v.obs_rms.mean, np.sqrt(v.obs_rms.var + v.epsilon), v.clip_obs
        self.n_obs = self.model.observation_space.shape[0]
        self.det = deterministic
        self.reset()
        self.act(np.zeros(ACTOR_DIM))      # warm-up (first pass imports more of torch)
        self.reset()

    def reset(self):
        self.state, self.start = None, np.ones((1,), dtype=bool)

    def act(self, obs):
        full = np.zeros(self.n_obs)
        full[:ACTOR_DIM] = obs
        x = np.clip((full - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)
        a, self.state = self.model.predict(x[None], state=self.state, episode_start=self.start,
                                           deterministic=self.det)
        self.start = np.zeros((1,), dtype=bool)
        return np.clip(a[0], -1.0, 1.0)


class HoleTrigger:
    """compliant_RL/hole_trigger.py: gradient-boosted classifier on a window of the 21 trigger inputs; fires when
    p > th for k consecutive search steps."""

    def __init__(self, path, th=None, k=None):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.clf, self.w = d['clf'], int(d['W'])
        self.th = float(d['TH'] if th is None else th)
        self.k = int(d['K'] if k is None else k)
        self.reset()

    def reset(self):
        self.win, self.run, self.p = deque(maxlen=self.w), 0, 0.0

    def __call__(self, obs):
        o = np.array(obs, dtype=np.float64)
        o[TRIGGER_ZEROED] = 0.0
        self.win.append(o)
        w = list(self.win)
        stack = np.stack([w[0]] * (self.w - len(w)) + w)       # oldest first
        x = np.concatenate([stack[-1], stack.mean(0), stack.std(0), stack[-1] - stack[0]])
        self.p = float(self.clf.predict_proba(x[None])[0, 1])
        self.run = self.run + 1 if self.p > self.th else 0
        if self.run >= self.k:
            self.run = 0
            return True
        return False


# ---------------------------------------------------------------- insertion
class SpiralRL(SpiralInsertion):
    """SpiralInsertion with the trigger -> PUSH -> LOCAL phases of `spiral_rl_combo`."""

    def __init__(self, r, a, center, q_ref, c, pol, trig):
        super().__init__(r, a, center, q_ref, c)
        self.pol, self.trig = pol, trig
        pol.reset()
        if trig is not None:
            trig.reset()
        self.loc = np.zeros(3)                  # smoothed local action (x, y, yaw), the policy's previous action
        self.anchor = self.center.copy()
        self.n_local, self.local_t = 0, 0.0
        self.yaw_max = math.radians(a.yaw_max)

    def contact_obs(self):
        """Inputs shared by the policy and the trigger: wrench (6), spring deflection (2), lateral velocity (2),
        roll / pitch (2), yaw (1), all in R_f. The deflection is the TCP minus the commanded position: the sim's
        virtual frame minus its anchor, with its stiff inner loop keeping the TCP on the virtual frame."""
        R2 = self.R[:, :2]
        Rr = self.R.T @ qmat(self.quat)
        return (-self.w,                                         # wrench on the peg (sim: socket on peg)
                self.a.defl_scale * (R2.T @ (self.pos - self.cmd_p)),
                R2.T @ self.r.velocity(self.a.vel_window),
                np.array([0.5 * (Rr[2, 1] - Rr[1, 2]), 0.5 * (Rr[0, 2] - Rr[2, 0])]),
                0.5 * (Rr[1, 0] - Rr[0, 1]))

    def policy_obs(self):
        w, defl, vel, tilt, yaw = self.contact_obs()
        off = self.R[:, :2].T @ (self.pos - self.anchor) if self.n_local else np.zeros(2)
        t_loc = self.local_t if self.phase == 'LOCAL' else 0.0
        return np.r_[w, defl, vel, tilt, self.depth, off, yaw, t_loc, self.loc]

    def trigger_obs(self):
        w, defl, vel, tilt, _ = self.contact_obs()
        return np.r_[w, defl, vel, tilt, self.offset, self.depth, 0.5, 0.0, 0.0, np.zeros(3)]

    def step(self):
        obs = self.policy_obs()
        act = self.pol.act(obs)                 # every step, so the LSTM sees the whole episode
        if self.phase == 'LOCAL':
            self.since += 1
            return self.local(act)
        return super().step()

    def triggered(self):
        """Catch rule (always updated) or the hole classifier (--trigger)."""
        caught = super().triggered()
        fired = self.trig is not None and self.trig(self.trigger_obs())
        if fired and not caught:
            self.r.get_logger().info(f'hole trigger (p {self.trig.p:.2f})')
        return caught or fired

    def start_push(self):
        """Catch (or hole trigger): straight into the local phase, anchored here (--push-first: PUSH first)."""
        if self.a.push_first:
            return super().start_push()
        self.r.get_logger().info(f'catch (|F_xy| {math.hypot(self.w[0], self.w[1]):.1f} N) at r '
                                 f'{self.spiral.r * 1e3:.1f} mm -> LOCAL')
        self.catch, self.since = 0, 0
        self.set_anchor()
        self.start_local()
        return None

    def end_push(self):
        """--push-first, no drop after the push: local phase anchored where the push left the TCP."""
        self.set_anchor()
        if self.a.tare_lift > 0.0:
            self.start_retare(self.anchor, self.start_local)
        else:
            self.start_local()

    def set_anchor(self):
        """Local-phase anchor: where the catch (or the push) left the TCP (lateral only)."""
        R2 = self.R[:, :2]
        base = self.center + self.lateral(self.offset)
        self.anchor = base + R2 @ (R2.T @ (self.pos - base))

    def start_local(self):
        """Local phase from the anchor."""
        self.n_local += 1
        self.local_t = 0.0
        self.loc[:2] = 0.0
        self.loc[2] = self.yaw_cmd / self.yaw_max
        self.set_phase('LOCAL')
        self.r.get_logger().info(f'LOCAL #{self.n_local}: anchor {np.linalg.norm(self.anchor[:2] - self.hole_xy) * 1e3:.1f}'
                                 ' mm from the hole')

    def local(self, act):
        a = self.a
        self.local_t += DT
        if self.depth > a.drop_th:
            return self.start_insert()
        if self.local_t >= a.t_local:
            self.r.get_logger().info(f'LOCAL #{self.n_local}: no drop in {a.t_local:.0f} s, yaw '
                                     f'{math.degrees(self.yaw_cmd):+.1f} deg -> SEARCH')
            self.set_phase('SEARCH')
            self.since = 0
            return self.search()
        self.loc += a.ema * (act - self.loc)
        self.yaw_cmd = float(self.loc[2]) * self.yaw_max
        if a.rl_xy:
            self.command(Z_FORCE_MODE, self.anchor + self.lateral(self.loc[:2] * a.local_max), a.f_local)
            return None
        # yaw only: xy from the spiral, fed back to the policy as its xy action relative to the anchor
        if self.t - self.t_touch > a.t_search:
            return 'not_found'
        self.offset[:] = self.spiral.step(DT)
        target = self.center + self.lateral(self.offset)
        self.loc[:2] = np.clip(self.R[:, :2].T @ (target - self.anchor) / a.local_max, -1.0, 1.0)
        self.command(Z_FORCE_MODE, target, a.f_local)
        return None

    def insert_mode(self):
        return YAW_COMPLIANT_INSERT if self.a.compliant_yaw else Z_FORCE_MODE


def main():
    ap = build_parser(__doc__)
    g = ap.add_argument_group('spiral + RL (compare.yaml spiral_rl_combo defaults)')
    g.add_argument('--run', default=DEFAULT_RUN, help='local policy run folder (final_model.zip, vecnormalize.pkl)')
    g.add_argument('--trigger-model', default=DEFAULT_TRIGGER, help='hole classifier (pickle)')
    g.add_argument('--trigger-th', type=float, help='probability threshold (default: the model\'s, 0.7)')
    g.add_argument('--trigger-k', type=int, help='consecutive steps above it (default: the model\'s, 3)')
    g.add_argument('--trigger', action='store_true', help='also use the hole classifier (default: catch rule only)')
    g.add_argument('--t-local', type=float, default=6.0, help='local phase length [s]')
    g.add_argument('--local-max', type=float, default=0.0015, help='local xy range around the anchor [m]')
    g.add_argument('--yaw-max', type=float, default=12.0, help='local yaw range [deg]')
    g.add_argument('--ema', type=float, default=0.5, help='local action smoothing (trained 0.5)')
    g.add_argument('--f-local', type=float, help='push in the local phase [N] (default --f-search; sim 1.5)')
    g.add_argument('--defl-scale', type=float, default=1.0, help='scale of the spring-deflection input')
    g.add_argument('--vel-window', type=float, default=0.04, help='lateral velocity finite-difference window [s]')
    g.add_argument('--no-compliant-yaw', dest='compliant_yaw', action='store_false',
                   help='hold yaw in the insert (default: compliant, as trained)')
    g.add_argument('--stochastic', action='store_true', help='sampled actions (default: mean actions)')
    g.add_argument('--rl-xy', action='store_true',
                   help='the policy also moves xy in the local phase, with the spiral paused (default: yaw only, '
                   'the spiral keeps searching)')
    g.add_argument('--push-first', action='store_true',
                   help='on a catch, push --f-try and re-tare before the policy (default: the policy right away)')
    a = ap.parse_args()
    if a.f_local is None:
        a.f_local = a.f_search

    print(f'loading the local policy from {a.run} ...')
    pol = LocalPolicy(a.run, deterministic=not a.stochastic)
    trig = HoleTrigger(a.trigger_model, a.trigger_th, a.trigger_k) if a.trigger else None
    run_demo(a, lambda r, a, hover, q_ref, c: SpiralRL(r, a, hover, q_ref, c, pol, trig))


if __name__ == '__main__':
    main()
