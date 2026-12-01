"""Bimanual DLS motion core: two arms, one tick, one world frame (pure numpy, no ROS).

Per tick (`BimanualDls.step`):
  1. measured TCP poses: FK per arm in its base, mapped to world with the calibrated T_world_base;
  2. targets + feedforward twists (world) from the active generator:
       independent / temporal -> `BimanualSync` (shared phase in temporal, error-aware rate),
       spatial                -> `RigidPair` (both TCPs rigid to one moving object frame, plus the
                                 relative-pose correction);
  3. per arm: targets back into its base, `PoseTracker` (DLS) -> joint velocities;
  4. safety, for both arms together: tracking error, joint-limit margin, arm-to-arm sphere clearance.
     Any violation raises `SafetyStop`; the caller then stops BOTH arms.

A motion is a list of `Leg`s, each a set of offsets from the poses measured at `start` (world axes):
arm offsets (independent / temporal: one (dp, drot) per arm) or one object offset (spatial). Legs run
in order, with `hold_time` s between them. `preflight` runs the same code on the models with perfect
velocity tracking and reports (or rejects) the motion before anything moves.

Arm kinematics are duck-typed: `fk_jacobian(q) -> (p, R, J)` in the arm base (J LOCAL_WORLD_ALIGNED,
6 x n), `points(q) -> (N, 3)` clearance-sphere centers in the arm base, and arrays `q_lo`, `q_hi`
(e.g. `armos_core.kinematics.pinocchio_arm.PinocchioArm`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from armos_core.control.bimanual import BimanualCfg, BimanualSync
from armos_core.control.pose_tracking import (PoseTracker, PoseTrackingCfg, joint_limit_distance,
                                              joint_limit_violation)
from armos_core.control.rigid_pair import RigidPair
from armos_core.math.geometry import sphere_clearance
from armos_core.math.so3 import rotvec_to_rot

DLS_MODES = ("independent", "temporal", "spatial")


class SafetyStop(RuntimeError):
    """A safety limit was hit; stop both arms."""


@dataclass
class Leg:
    """One move: offsets (world axes) from the start poses.

    offsets: independent / temporal: [(dp_L, drot_L), (dp_R, drot_R)] per arm;
             spatial: [(dp, drot)] for the object frame (rotation about the object origin).
             dp [m] (3,), drot rotation vector [rad] (3,).
    """

    label: str
    offsets: list


@dataclass
class BimanualDlsCfg:
    """Bimanual DLS configuration.

    Attributes:
        mode: "independent", "temporal" or "spatial".
        sync: Path limits, phase coupling and error-aware rate thresholds.
        tracking: Per-arm DLS gains and limits.
        error_feedback: Scale the phase rate with the tracking errors (`BimanualSync` docstring).
        relative_gain: Spatial mode: relative-pose correction gain [1/s] (0 = off).
        hold_time: Pause after each leg [s].
        max_pos_error, max_rot_error: Abort above these tracking errors [m, rad].
        joint_limit_margin: Abort when a joint moves into this margin of its limit [rad].
        min_clearance: Abort when the arms' clearance spheres come closer than this [m].
        sphere_radius: Radius of every clearance sphere [m].
    """

    mode: str = "temporal"
    sync: BimanualCfg = field(default_factory=lambda: BimanualCfg(
        mode="temporal", max_lin_vel=0.05, max_ang_vel=0.3, max_lin_acc=0.1, max_ang_acc=0.5))
    tracking: PoseTrackingCfg = field(default_factory=PoseTrackingCfg)
    error_feedback: bool = True
    relative_gain: float = 1.0
    hold_time: float = 1.0
    max_pos_error: float = 0.03
    max_rot_error: float = math.radians(8.0)
    joint_limit_margin: float = 0.05
    min_clearance: float = 0.15
    sphere_radius: float = 0.08

    def __post_init__(self):
        if self.mode not in DLS_MODES:
            raise ValueError(f"mode must be one of {DLS_MODES}, got '{self.mode}'")


@dataclass
class Status:
    leg: int
    label: str
    finished: bool
    phase: np.ndarray
    speed_scale: np.ndarray
    pos_err: np.ndarray
    rot_err: np.ndarray
    clearance: float


def _to_world(T_wb, p, R):
    return T_wb[:3, :3] @ p + T_wb[:3, 3], T_wb[:3, :3] @ R


def _to_base(T_wb, p, R):
    Rt = T_wb[:3, :3].T
    return Rt @ (p - T_wb[:3, 3]), Rt @ R


class BimanualDls:
    """Two-arm DLS motion: generator + per-arm trackers + joint safety (see module docstring)."""

    def __init__(self, cfg: BimanualDlsCfg, arms, T_world_base, enabled=(True, True),
                 names=("left", "right")):
        if len(arms) != 2 or len(T_world_base) != 2:
            raise ValueError("BimanualDls needs two arms and two base transforms")
        self.cfg = cfg
        self.arms = list(arms)
        self.T_wb = [np.asarray(T, dtype=float).reshape(4, 4) for T in T_world_base]
        self.enabled = [bool(e) for e in enabled]
        self.names = list(names)
        if not any(self.enabled):
            raise ValueError("enable at least one arm")
        if cfg.mode == "spatial" and not all(self.enabled):
            raise ValueError("spatial mode needs both arms enabled")
        self.trackers = [PoseTracker(cfg.tracking, a.q_lo, a.q_hi) for a in self.arms]
        self.legs: list[Leg] = []
        self.leg_i = -1
        self.finished = False
        self._hold_t = 0.0
        self._started = False
        self._ep = np.zeros(2)
        self._er = np.zeros(2)

    # ------------------------------------------------------------------ setup
    def clone(self) -> "BimanualDls":
        """Same configuration and arms, fresh motion state (used by `preflight`)."""
        return BimanualDls(self.cfg, self.arms, self.T_wb, self.enabled, self.names)

    def measured(self, qs):
        """[(p, R, J) per arm in its base], [(p, R) per arm in world]."""
        base = [arm.fk_jacobian(np.asarray(q, dtype=float)) for arm, q in zip(self.arms, qs)]
        world = [_to_world(T, p, R) for T, (p, R, _) in zip(self.T_wb, base)]
        return base, world

    def clearance(self, qs) -> float:
        """Smallest arm-to-arm sphere clearance [m] at joint positions qs."""
        pts = []
        for arm, T, q in zip(self.arms, self.T_wb, qs):
            c = np.asarray(arm.points(np.asarray(q, dtype=float)), dtype=float).reshape(-1, 3)
            pts.append(c @ T[:3, :3].T + T[:3, 3])
        r = self.cfg.sphere_radius
        return sphere_clearance(pts[0], r, pts[1], r)

    def start(self, qs, legs) -> None:
        """Anchor the motion at the measured poses and load the legs (none moves until `step`)."""
        if not legs:
            raise ValueError("no legs")
        _, world = self.measured(qs)
        self.start_poses = world
        c = self.cfg
        if c.mode == "spatial":
            self.gen = RigidPair(c.sync)
            self.start_object = self.gen.engage(world)
        else:
            sync_cfg = BimanualCfg(**{**c.sync.__dict__, "mode": c.mode})
            self.gen = BimanualSync(sync_cfg, n_arms=2)
            self.gen.reset(world)
        self.legs = list(legs)
        self.leg_i = -1
        self.finished = False
        self._hold_t = c.hold_time       # start the first leg on the first step
        self._ep[:] = 0.0
        self._er[:] = 0.0
        self._started = True

    def _goal(self, base_pose, offset):
        p, R = base_pose
        dp, drot = offset
        return np.asarray(p) + np.asarray(dp, dtype=float), rotvec_to_rot(np.asarray(drot, dtype=float)) @ R

    def _begin_leg(self, leg: Leg) -> None:
        if self.cfg.mode == "spatial":
            if len(leg.offsets) != 1:
                raise ValueError(f"spatial leg '{leg.label}' needs one object offset")
            self.gen.set_object_goal(*self._goal(self.start_object, leg.offsets[0]))
        else:
            if len(leg.offsets) != 2:
                raise ValueError(f"leg '{leg.label}' needs one offset per arm")
            goals = [self._goal(sp, off) if en else sp
                     for sp, off, en in zip(self.start_poses, leg.offsets, self.enabled)]
            self.gen.set_targets(goals)

    # ------------------------------------------------------------------ tick
    def step(self, qs, dt: float):
        """One control tick. Returns ([q_dot_L, q_dot_R], Status); raises SafetyStop.

        Disabled arms get zero velocity. After the last leg the arms keep tracking (holding) the
        final targets and `finished` is True.
        """
        if not self._started:
            raise RuntimeError("call start() first")
        c = self.cfg
        qs = [np.asarray(q, dtype=float) for q in qs]
        base, world = self.measured(qs)

        # legs: run the next one once the current one is done and the hold has elapsed
        if self.gen.done and not self.finished:
            self._hold_t += dt
            if self._hold_t >= c.hold_time:
                if self.leg_i + 1 < len(self.legs):
                    self.leg_i += 1
                    self._hold_t = 0.0
                    self._begin_leg(self.legs[self.leg_i])
                else:
                    self.finished = True

        if c.error_feedback:
            en = np.array(self.enabled, dtype=float)
            self.gen.set_tracking_errors(self._ep * en, self._er * en)
        targets = self.gen.step(dt)
        twists = self.gen.twists()
        if c.mode == "spatial" and c.relative_gain > 0.0:
            corr = self.gen.relative_correction(world, c.relative_gain)
            twists = [(v + cv, w + cw) for (v, w), (cv, cw) in zip(twists, corr)]

        qds = []
        for i in range(2):
            arm, q = self.arms[i], qs[i]
            if not self.enabled[i]:
                qds.append(np.zeros_like(q))
                self._ep[i] = self._er[i] = 0.0
                continue
            p, R, J = base[i]
            p_d, R_d = _to_base(self.T_wb[i], *targets[i])
            Rt = self.T_wb[i][:3, :3].T
            v, w = twists[i]
            qd, ep, er = self.trackers[i].command(q, p, R, J, p_d, R_d, Rt @ v, Rt @ w)
            self._ep[i], self._er[i] = ep, er
            if ep > c.max_pos_error or er > c.max_rot_error:
                raise SafetyStop(f"{self.names[i]}: tracking error {ep * 1000:.1f} mm / "
                                 f"{math.degrees(er):.1f} deg")
            j = joint_limit_violation(q, qd, arm.q_lo, arm.q_hi, c.joint_limit_margin)
            if j is not None:
                raise SafetyStop(f"{self.names[i]}: joint {j + 1} within joint_limit_margin of its limit")
            qds.append(qd)

        clear = self.clearance(qs)
        if clear < c.min_clearance:
            raise SafetyStop(f"arm clearance {clear * 100:.1f} cm < min_clearance "
                             f"{c.min_clearance * 100:.1f} cm")
        label = self.legs[self.leg_i].label if self.leg_i >= 0 else "start"
        phase = self.gen.obj.phase.copy() if c.mode == "spatial" else self.gen.phase.copy()
        scale = self.gen.obj.speed_scale.copy() if c.mode == "spatial" else self.gen.speed_scale.copy()
        return qds, Status(self.leg_i, label, self.finished, phase, scale,
                           self._ep.copy(), self._er.copy(), clear)

    # ------------------------------------------------------------------ preflight
    def preflight(self, qs, legs, dt: float, max_duration: float = 600.0) -> dict:
        """Run the whole motion on the models (perfect velocity tracking).

        Raises SafetyStop if any limit is hit, or if the model tracking error exceeds half of
        max_pos_error / max_rot_error. Returns {duration, max_pos_err, max_rot_err,
        min_joint_margin, min_clearance, arrival} where arrival[leg] = per-arm time [s] at which the
        arm's phase reached 1 (temporal mode: equal).
        """
        sim = self.clone()
        qs = [np.asarray(q, dtype=float).copy() for q in qs]
        sim.start(qs, legs)
        t, max_ep, max_er = 0.0, 0.0, 0.0
        min_margin, min_clear = np.inf, np.inf
        arrival: dict[int, list] = {}
        leg_t0 = {}
        while not sim.finished:
            if t > max_duration:
                raise SafetyStop(f"preflight: motion longer than {max_duration:.0f} s")
            try:
                qds, st = sim.step(qs, dt)
            except SafetyStop as e:
                raise SafetyStop(f"preflight at t = {t:.2f} s (leg '{sim.legs[max(sim.leg_i, 0)].label}'): "
                                 f"{e}") from None
            max_ep = max(max_ep, float(st.pos_err.max()))
            max_er = max(max_er, float(st.rot_err.max()))
            min_clear = min(min_clear, st.clearance)
            if st.leg >= 0 and self.cfg.mode != "spatial":
                leg_t0.setdefault(st.leg, t)
                arr = arrival.setdefault(st.leg, [None, None])
                for i in range(2):
                    if arr[i] is None and sim.enabled[i] and st.phase[i] >= 1.0:
                        arr[i] = t - leg_t0[st.leg]
            qs = [q + qd * dt for q, qd in zip(qs, qds)]
            for arm, q, en in zip(self.arms, qs, self.enabled):
                if en:
                    min_margin = min(min_margin, joint_limit_distance(q, arm.q_lo, arm.q_hi))
            t += dt
        c = self.cfg
        if max_ep > 0.5 * c.max_pos_error or max_er > 0.5 * c.max_rot_error:
            raise SafetyStop(f"preflight: model tracking error {max_ep * 1000:.1f} mm / "
                             f"{math.degrees(max_er):.1f} deg (joint velocity limit or a near-"
                             "singular pose); slow down or change the start poses")
        return {"duration": t, "max_pos_err": max_ep, "max_rot_err": max_er,
                "min_joint_margin": min_margin, "min_clearance": min_clear, "arrival": arrival}
