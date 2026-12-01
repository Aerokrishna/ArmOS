"""Tray demo: a fixed two-arm state machine (one-off demo, not a framework).

Scene: left side tray + lemon, right side apple + pear. World = left arm base (config/bimanual.yaml).

  S0  home         both arms to their taught home poses
  S1  drag+apple   left: grasp the tray's LEFT handle (the co-lift grasp point), drag the tray along
                   world y so its center lands midway between the arm bases, release, up
                   right (in parallel): pick the apple
  S2  apple+lemon  right: place the apple in the tray        left: pick the lemon
  S3  lemon+pear   left: place the lemon in the tray, then up to `hover_height` (20 cm) above
                   the drop point                          right: pick the pear
  S4  pear         right: place the pear in the tray (left hovers above)
  S5  to handles   TEMPORAL: both above their handles, then both down onto them (arrive together)
  S6  grasp        both grippers grasp the handles
  S7  carry        SPATIAL (rigid pair), no pauses: up `lift_height` (20 cm), over by `carry_shift`
                   (10 cm forward +x, 10 cm right -y), down onto the table
  S8  release      both grippers open
  S9  clear        TEMPORAL: both up off the handles (at their new place)
  S10 home         both arms home

Every move is a minimum-jerk line tracked by the per-arm DLS law (armos_core PoseTracker); long
moves rise to the approach height first. One process drives both arms every tick (one command
source per arm). The whole sequence is simulated first (perfect tracking, instant grippers): joint
limits, tracking, arm-to-arm clearance. While running, any tracking / joint-limit / clearance /
stale-state / robot-error / controller fault, or a failed handle grasp, stops BOTH arms where they
are (grippers untouched, nothing is dropped). A failed fruit pick only logs a warning.

Points: config/tray_demo_points.json, recorded with tray_demo_teach (pass 1: tray at its start;
pass 2: tray where `drag_only` left it).

  ros2 launch armos_control bimanual_dls.launch.py
  ros2 run armos_control tray_demo                              # runs straight through (one Enter to start)
  ros2 run armos_control tray_demo --ros-args -p step:=true     # Enter before each stage
  ros2 run armos_control tray_demo --ros-args -p speed_scale:=1.5  # all speeds x1.5
  ros2 run armos_control tray_demo --ros-args -p drag_only:=true   # home + drag (teach pass 2)

A failed FRUIT pick (empty grasp, wrong width) is logged and the demo carries on; a failed HANDLE
grasp still stops both arms (the tray would be dragged or lifted from one side only).
"""

from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from armos_control import bimanual_config
from armos_control.arm_io import ArmGripper, ArmIO
from armos_core.control.bimanual import BimanualCfg, BimanualSync
from armos_core.control.bimanual_dls import SafetyStop
from armos_core.control.pose_tracking import (PoseTracker, joint_limit_distance,
                                              joint_limit_violation)
from armos_core.control.rigid_pair import RigidPair
from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.geometry import sphere_clearance
from armos_core.math.so3 import quat_to_rot, rot_to_rotvec
from armos_core.trajectory.profiles import PoseSegment

ARMS = ("left", "right")
# name -> (pass, description); used by tray_demo_teach too
POINTS = {
    "left.home":           (1, "left home / park pose (clear of the tray and the right arm)"),
    "right.home":          (1, "right home / park pose"),
    "left.tray_grasp":     (1, "tray at START: left handle, the grasp pose used for the co-lift"),
    "left.tray_right_ref": (1, "tray at START: LEFT arm fingertips at the right handle's grasp point "
                               "(only the position is used: tray length / center)"),
    "left.lemon_grasp":    (1, "lemon grasp pose (top-down)"),
    "right.apple_grasp":   (1, "apple grasp pose (top-down)"),
    "right.pear_grasp":    (1, "pear grasp pose (top-down)"),
    "right.tray_grasp":    (2, "tray CENTERED (after drag_only): right handle grasp pose for the co-lift"),
    "left.lemon_place":    (2, "tray CENTERED: where the left hand releases the lemon"),
    "right.apple_place":   (2, "tray CENTERED: where the right hand releases the apple"),
    "right.pear_place":    (2, "tray CENTERED: where the right hand releases the pear"),
}
DEFAULT_PARAMS = {
    "approach_height": 0.10,   # [m] pre-grasp / retreat height above a point
    "move_speed": 0.06,        # [m/s] free-space moves (peak)
    "approach_speed": 0.03,    # [m/s] the last / first approach_height to and from a point
    "drag_speed": 0.03,        # [m/s] dragging the tray
    "ang_speed": 0.4,          # [rad/s] peak rotation speed
    "min_move_time": 0.8,      # [s]
    "sync_speed": 0.04,        # [m/s] temporal moves to / off the handles
    "lift_height": 0.20,       # [m]
    "lift_speed": 0.02,        # [m/s] rigid lift
    "lift_hold": 0.0,          # [s] pause at the top (0: none)
    "hover_height": 0.20,      # [m] left hand above the lemon drop point while the right places the pear
    "carry_shift": [0.10, -0.10],  # [m] tray move at lift height: +x forward, -y = towards the right arm
    "relative_gain": 1.0,      # [1/s] rigid-pair relative-pose correction
    "open_width": 0.08,        # [m]
    "gripper_speed": 0.05,     # [m/s]
    "fruit_force": 15.0,       # [N]
    "handle_force": 40.0,      # [N]
    "grasp_tolerance": 0.01,   # [m] +- around the taught width (else: anything 0 - 8 cm)
    "min_clearance": 0.02,     # [m] arm-to-arm sphere clearance (8 cm spheres; S4 hover reaches ~5 cm)
    "max_drag": 0.6,           # [m] refuse a computed drag longer than this
    # per-arm DLS caps for this demo (override config/bimanual.yaml tracking: the demo runs faster)
    "track_max_lin_vel": 0.30,   # [m/s]
    "track_max_ang_vel": 1.2,    # [rad/s]
    "track_max_joint_vel": 1.2,  # [rad/s]
}


SPEED_KEYS = ("move_speed", "approach_speed", "drag_speed", "ang_speed", "sync_speed", "lift_speed",
              "gripper_speed")


def default_points_path() -> str:
    """Next to the real config/bimanual.yaml: with --symlink-install that is the source tree, so
    taught points land in the repo, not in install/."""
    return os.path.join(os.path.dirname(os.path.realpath(bimanual_config.default_config_path())),
                        "tray_demo_points.json")


def load_points(path):
    with open(path) as f:
        data = json.load(f)
    params = {**DEFAULT_PARAMS, **data.get("params", {})}
    pts = {}
    for name, e in data.get("points", {}).items():
        pts[name] = {"p": np.asarray(e["p"], dtype=float), "R": quat_to_rot(np.asarray(e["q_wxyz"], dtype=float)),
                     "grasp_width": e.get("grasp_width")}
    return data, pts, params


# ====================================================================== executor (no ROS)
@dataclass
class Move:
    goal: tuple            # (p, R) world
    speed: float
    label: str


@dataclass
class Rise:
    z: float               # rise straight up to at least this z (world), keep x / y / R
    speed: float
    label: str


@dataclass
class Grip:
    kind: str              # "open" | "grasp"
    label: str
    width: float = 0.0
    eps: tuple = (0.04, 0.04)
    force: float = 20.0
    required: bool = True  # False: a failure is logged, the sequence carries on


@dataclass
class Stage:
    name: str
    desc: str
    kind: str                                   # "parallel" | "temporal" | "spatial"
    actions: list = field(default_factory=lambda: [[], []])   # parallel: per-arm action lists
    legs: list = field(default_factory=list)    # temporal: [[pose_L, pose_R], ...]; spatial: [(dp, hold)]


class SimJob:
    def __init__(self, label):
        self.label = label

    def poll(self):
        return True, f"{self.label}: simulated"


class _ArmRunner:
    """Runs one arm's action list; holds the last target when idle."""

    def __init__(self, i, actions, target, prm, grip_fn):
        self.i, self.q = i, deque(actions)
        self.target = target                    # (p, R) commanded, world
        self.prm, self.grip_fn = prm, grip_fn
        self.seg, self.t, self.job, self.label = None, 0.0, None, "hold"
        self.job_act = None
        self.warnings = []

    @property
    def done(self):
        return not self.q and self.seg is None and self.job is None

    def _duration(self, p_a, R_a, p_b, R_b, speed):
        d = float(np.linalg.norm(p_b - p_a))
        a = float(np.linalg.norm(rot_to_rotvec(R_b @ R_a.T)))
        return max(self.prm["min_move_time"], 1.875 * d / speed, 1.875 * a / self.prm["ang_speed"])

    def step(self, dt):
        """-> (p, R, v, w) world reference for this tick."""
        while self.seg is None and self.job is None and self.q:
            act = self.q.popleft()
            self.label = act.label
            p0, R0 = self.target
            if isinstance(act, Grip):
                self.job, self.job_act = self.grip_fn(self.i, act), act
            else:
                if isinstance(act, Rise):
                    goal = (np.array([p0[0], p0[1], max(p0[2], act.z)]), R0)
                else:
                    goal = act.goal
                if np.linalg.norm(goal[0] - p0) < 1e-4 and np.linalg.norm(rot_to_rotvec(goal[1] @ R0.T)) < 1e-3:
                    continue                                # already there
                self.seg = PoseSegment(act.label, p0, R0, goal[0], goal[1],
                                       self._duration(p0, R0, goal[0], goal[1], act.speed))
                self.t = 0.0
        if self.job is not None:
            res = self.job.poll()
            if res is not None:
                ok, msg = res
                self.job = None
                if not ok:
                    if self.job_act.required:
                        raise SafetyStop(f"{ARMS[self.i]}: {msg}")
                    self.warnings.append(f"{ARMS[self.i]}: {msg} -> continuing")
        if self.seg is not None:
            self.t += dt
            p, R, v, w = self.seg.reference(min(self.t, self.seg.T))
            if self.t >= self.seg.T:
                self.target = (self.seg.p_a + self.seg.dp, R)
                self.seg = None
                return self.target[0], self.target[1], np.zeros(3), np.zeros(3)
            return p, R, v, w
        if self.done:
            self.label = "hold"
        return self.target[0], self.target[1], np.zeros(3), np.zeros(3)


class TrayDemoExecutor:
    """Steps the stages for both arms; `step(qs, dt)` -> ([q_dot_L, q_dot_R], status)."""

    def __init__(self, stages, arms, T_wb, dls_cfg, prm, grip_fn, gate=None):
        self.stages, self.arms, self.T_wb = stages, arms, T_wb
        self.cfg, self.prm, self.grip_fn = dls_cfg, prm, grip_fn
        self.gate = gate or (lambda stage: True)
        self.trackers = [PoseTracker(dls_cfg.tracking, a.q_lo, a.q_hi) for a in arms]
        self.i = -1
        self.finished = False
        self.waiting = False
        self.warnings = []
        self._ep, self._er = np.zeros(2), np.zeros(2)

    def clone(self, grip_fn, gate=None):
        return TrayDemoExecutor(self.stages, self.arms, self.T_wb, self.cfg, self.prm, grip_fn, gate)

    # kinematics
    def measured(self, qs):
        base = [a.fk_jacobian(np.asarray(q, dtype=float)) for a, q in zip(self.arms, qs)]
        world = [(T[:3, :3] @ p + T[:3, 3], T[:3, :3] @ R) for T, (p, R, _) in zip(self.T_wb, base)]
        return base, world

    def clearance(self, qs):
        pts = [np.asarray(a.points(np.asarray(q, dtype=float))) @ T[:3, :3].T + T[:3, 3]
               for a, T, q in zip(self.arms, self.T_wb, qs)]
        r = self.cfg.sphere_radius
        return sphere_clearance(pts[0], r, pts[1], r)

    def start(self, qs):
        _, world = self.measured(qs)
        self.targets = [(p.copy(), R.copy()) for p, R in world]
        self.i, self.finished, self.waiting = -1, False, False
        self._kind = None

    @property
    def stage(self):
        return self.stages[self.i] if 0 <= self.i < len(self.stages) else None

    def _stage_done(self):
        if self._kind is None:
            return True
        if self._kind == "parallel":
            return all(r.done for r in self.runners)
        if self._kind == "temporal":
            return self.sync.done and self._leg + 1 >= len(self.stage.legs)
        return self._leg >= len(self.stage.legs)     # spatial

    def _begin(self, st):
        self._kind = st.kind
        if st.kind == "parallel":
            self.runners = [_ArmRunner(i, list(st.actions[i]), self.targets[i], self.prm, self.grip_fn)
                            for i in range(2)]
        elif st.kind == "temporal":
            c = self.cfg.sync
            self.sync = BimanualSync(BimanualCfg(**{**c.__dict__, "mode": "temporal",
                                                    "max_lin_vel": self.prm["sync_speed"],
                                                    "max_lin_acc": 2.0 * self.prm["sync_speed"]}), 2)
            self.sync.reset(self.targets)
            self._leg = 0
            self.sync.set_targets(st.legs[0])
        else:
            c = self.cfg.sync
            self.pair = RigidPair(BimanualCfg(**{**c.__dict__, "mode": "independent",
                                                 "max_lin_vel": self.prm["lift_speed"],
                                                 "max_lin_acc": 2.0 * self.prm["lift_speed"]}))
            self.obj0 = self.pair.engage(self.targets)
            self._leg, self._hold = 0, 0.0
            dp, _ = st.legs[0]
            self.pair.set_object_goal(self.obj0[0] + np.asarray(dp), self.obj0[1])

    def _refs(self, dt, world):
        st = self.stage
        if self._kind == "parallel":
            refs = [r.step(dt) for r in self.runners]
            for r in self.runners:
                self.warnings += r.warnings
                r.warnings = []
            self.targets = [r.target if r.seg is None else (refs[i][0], refs[i][1])
                            for i, r in enumerate(self.runners)]
            return refs, [r.label for r in self.runners]
        if self._kind == "temporal":
            if self.cfg.error_feedback:
                self.sync.set_tracking_errors(self._ep, self._er)
            if self.sync.done and self._leg + 1 < len(st.legs):
                self._leg += 1
                self.sync.set_targets(st.legs[self._leg])
            poses, tw = self.sync.step(dt), self.sync.twists()
            self.targets = poses
            lab = f"temporal leg {self._leg + 1}/{len(st.legs)}"
            return [(p, R, v, w) for (p, R), (v, w) in zip(poses, tw)], [lab, lab]
        # spatial
        if self.cfg.error_feedback:
            self.pair.set_tracking_errors(self._ep, self._er)
        if self.pair.done and self._leg < len(st.legs):
            self._hold += dt
            if self._hold >= st.legs[self._leg][1]:
                self._leg, self._hold = self._leg + 1, 0.0
                if self._leg < len(st.legs):
                    dp, _ = st.legs[self._leg]
                    self.pair.set_object_goal(self.obj0[0] + np.asarray(dp), self.obj0[1])
        poses, tw = self.pair.step(dt), self.pair.twists()
        if self.prm["relative_gain"] > 0.0:
            corr = self.pair.relative_correction(world, self.prm["relative_gain"])
            tw = [(v + cv, w + cw) for (v, w), (cv, cw) in zip(tw, corr)]
        self.targets = poses
        lab = f"rigid leg {min(self._leg + 1, len(st.legs))}/{len(st.legs)}"
        return [(p, R, v, w) for (p, R), (v, w) in zip(poses, tw)], [lab, lab]

    def step(self, qs, dt):
        c = self.cfg
        qs = [np.asarray(q, dtype=float) for q in qs]
        base, world = self.measured(qs)
        # stage transitions (step mode: the gate holds the next stage until released)
        if not self.finished and self._stage_done():
            if self.i + 1 >= len(self.stages):
                self.finished, self._kind = True, None
            elif self.gate(self.stages[self.i + 1]):
                self.waiting = False
                self.i += 1
                self._begin(self.stage)
            else:
                self.waiting, self._kind = True, None
        if self._kind is None:
            refs = [(p, R, np.zeros(3), np.zeros(3)) for p, R in self.targets]
            labels = ["waiting" if self.waiting else "done"] * 2
        else:
            refs, labels = self._refs(dt, world)
        qds = []
        for i in range(2):
            p, R, J = base[i]
            Tw = self.T_wb[i]
            Rt = Tw[:3, :3].T
            p_w, R_w, v_w, w_w = refs[i]
            qd, ep, er = self.trackers[i].command(qs[i], p, R, J, Rt @ (p_w - Tw[:3, 3]), Rt @ R_w,
                                                  Rt @ v_w, Rt @ w_w)
            self._ep[i], self._er[i] = ep, er
            if ep > c.max_pos_error or er > c.max_rot_error:
                raise SafetyStop(f"{ARMS[i]}: tracking error {ep * 1000:.1f} mm / {math.degrees(er):.1f} deg")
            j = joint_limit_violation(qs[i], qd, self.arms[i].q_lo, self.arms[i].q_hi, c.joint_limit_margin)
            if j is not None:
                raise SafetyStop(f"{ARMS[i]}: joint {j + 1} within joint_limit_margin of its limit")
            qds.append(qd)
        clear = self.clearance(qs)
        if clear < self.prm["min_clearance"]:
            raise SafetyStop(f"arm clearance {clear * 100:.1f} cm < min_clearance {self.prm['min_clearance'] * 100:.0f} cm")
        name = self.stage.name if self.stage else "-"
        return qds, {"stage": name, "labels": labels, "pos_err": self._ep.copy(), "rot_err": self._er.copy(),
                     "clearance": clear, "finished": self.finished, "waiting": self.waiting}

    def preflight(self, qs, dt, max_duration=900.0):
        sim = self.clone(lambda i, act: SimJob(act.label))
        qs = [np.asarray(q, dtype=float).copy() for q in qs]
        sim.start(qs)
        t, max_ep, max_er, min_clear, min_margin = 0.0, 0.0, 0.0, np.inf, np.inf
        stage_t = {}
        while not sim.finished:
            if t > max_duration:
                raise SafetyStop("preflight: sequence longer than max_duration")
            try:
                qds, s = sim.step(qs, dt)
            except SafetyStop as e:
                where = sim.stage.name if sim.stage else "-"
                if sim._kind == "parallel":
                    where += f" (L: {sim.runners[0].label}, R: {sim.runners[1].label})"
                raise SafetyStop(f"preflight at t = {t:.1f} s, {where}: {e}") from None
            stage_t.setdefault(s["stage"], [t, t])[1] = t
            max_ep, max_er = max(max_ep, s["pos_err"].max()), max(max_er, s["rot_err"].max())
            min_clear = min(min_clear, s["clearance"])
            qs = [q + qd * dt for q, qd in zip(qs, qds)]
            for a, q in zip(self.arms, qs):
                min_margin = min(min_margin, joint_limit_distance(q, a.q_lo, a.q_hi))
            t += dt
        c = self.cfg
        if max_ep > 0.5 * c.max_pos_error or max_er > 0.5 * c.max_rot_error:
            raise SafetyStop(f"preflight: model tracking error {max_ep * 1000:.1f} mm / {math.degrees(max_er):.1f} deg; "
                             "slow down or re-teach the points")
        return {"duration": t, "stages": stage_t, "max_pos_err": max_ep, "max_rot_err": max_er,
                "min_clearance": min_clear, "min_joint_margin": min_margin}


# ====================================================================== the sequence
def build_stages(pts, prm, T_wb, drag_only=False):
    """The fixed demo sequence from the taught points (world frame)."""
    need = [n for n, (ps, _) in POINTS.items() if ps == 1 or not drag_only]
    if drag_only:
        need = ["left.home", "right.home", "left.tray_grasp", "left.tray_right_ref"]
    missing = [n for n in need if n not in pts]
    if missing:
        raise ValueError(f"points not taught yet: {missing} (tray_demo_teach)")
    P = lambda n: (pts[n]["p"].copy(), pts[n]["R"].copy())
    h, va, vm = prm["approach_height"], prm["approach_speed"], prm["move_speed"]

    def above(pose, dz=h):
        return (pose[0] + np.array([0.0, 0.0, dz]), pose[1])

    def grasp(name, force, required=True):
        w = pts[name].get("grasp_width")
        if w is None:
            return Grip("grasp", f"grasp ({name})", 0.04, (0.04, 0.04), force, required)
        tol = prm["grasp_tolerance"]
        return Grip("grasp", f"grasp {w * 1000:.0f} mm ({name})", w, (tol, tol), force, required)

    opn = lambda what: Grip("open", f"open ({what})", prm["open_width"])

    def go_down_to(pose, label):
        a = above(pose)
        return [Rise(a[0][2], vm, f"rise ({label})"), Move(a, vm, f"above {label}"), Move(pose, va, f"down to {label}")]

    def pick(name):
        pose = P(name)
        return [opn(name)] + go_down_to(pose, name) + [grasp(name, prm["fruit_force"], required=False),
                                                       Move(above(pose), va, f"up from {name}")]

    def place(name):
        pose = P(name)
        return go_down_to(pose, name) + [opn(name), Move(above(pose), va, f"up from {name}")]

    def home(arm):
        pose = P(f"{arm}.home")
        return [Rise(pose[0][2], vm, f"rise ({arm} home)"), Move(pose, vm, f"{arm} home")]

    # drag: tray center (midpoint of the two handle points, at the start) -> midway between the bases
    hl, hr = P("left.tray_grasp"), P("left.tray_right_ref")
    y_mid = 0.5 * (T_wb[0][1, 3] + T_wb[1][1, 3])
    dy = y_mid - 0.5 * (hl[0][1] + hr[0][1])
    if abs(dy) > prm["max_drag"]:
        raise ValueError(f"computed drag {dy * 100:.0f} cm exceeds max_drag; check left.tray_grasp / tray_right_ref")
    l_handle = (hl[0] + np.array([0.0, dy, 0.0]), hl[1])     # left handle after the drag = co-lift grasp
    drag = ([opn("tray")] + go_down_to(hl, "left handle") + [grasp("left.tray_grasp", prm["handle_force"]),
            Move(l_handle, prm["drag_speed"], f"drag tray {dy * 100:+.1f} cm along y"),
            opn("tray"), Move(above(l_handle), va, "up from handle")])
    info = {"drag_dy": dy, "tray_length": float(np.linalg.norm(hr[0][:2] - hl[0][:2])), "y_mid": y_mid,
            "left_handle_after": l_handle[0]}

    if drag_only:
        return [Stage("S0", "both arms home", "parallel", [home("left"), home("right")]),
                Stage("S1", f"left drags the tray {dy * 100:+.1f} cm to the center", "parallel", [drag, []]),
                Stage("S2", "left home", "parallel", [home("left"), []])], info

    r_handle = P("right.tray_grasp")
    lift = prm["lift_height"]
    hover = prm["hover_height"]
    lemon_hover = above(P("left.lemon_place"), hover)
    shift = [float(v) for v in prm["carry_shift"]]

    def moved(pose):                                    # a handle after the carry
        return (pose[0] + np.array([shift[0], shift[1], 0.0]), pose[1])
    stages = [
        Stage("S0", "both arms home", "parallel", [home("left"), home("right")]),
        Stage("S1", f"left drags the tray {dy * 100:+.1f} cm to the center | right picks the apple", "parallel",
              [drag, pick("right.apple_grasp")]),
        Stage("S2", "right places the apple | left picks the lemon", "parallel",
              [pick("left.lemon_grasp"), place("right.apple_place")]),
        Stage("S3", f"left places the lemon, then up to {hover * 100:.0f} cm above it | right picks the pear",
              "parallel", [place("left.lemon_place") + [Move(lemon_hover, va, "left up (hover)")],
                           pick("right.pear_grasp")]),
        Stage("S4", "right places the pear (left hovers)", "parallel", [[], place("right.pear_place")]),
        Stage("S5", "TEMPORAL: both above their handles, then down onto them", "temporal",
              legs=[[above(l_handle), above(r_handle)], [l_handle, r_handle]]),
        Stage("S6", "both grasp the handles", "parallel",
              [[grasp("left.tray_grasp", prm["handle_force"])], [grasp("right.tray_grasp", prm["handle_force"])]]),
        Stage("S7", f"SPATIAL: lift {lift * 100:.0f} cm, carry {shift[0] * 100:+.0f} cm x / {shift[1] * 100:+.0f} cm y, "
                    "lower", "spatial",
              legs=[((0.0, 0.0, lift), prm["lift_hold"]), ((shift[0], shift[1], lift), 0.0),
                    ((shift[0], shift[1], 0.0), 0.0)]),
        Stage("S8", "both release the handles", "parallel", [[opn("left handle")], [opn("right handle")]]),
        Stage("S9", "TEMPORAL: both up off the handles", "temporal",
              legs=[[above(moved(l_handle)), above(moved(r_handle))]]),
        Stage("S10", "both arms home", "parallel", [home("left"), home("right")]),
    ]
    return stages, info


# ====================================================================== ROS node
class TrayDemo(Node):

    def __init__(self):
        super().__init__("tray_demo")
        p = self.declare_parameter
        self.cfg = bimanual_config.load(p("config_file", "").value or None)
        self.points_file = p("points_file", "").value or default_points_path()
        self.step_mode = bool(p("step", False).value)      # true: Enter before each stage
        self.drag_only = bool(p("drag_only", False).value)
        self.sim_grippers = bool(p("simulate_grippers", False).value)
        self.speed_scale = float(p("speed_scale", 1.0).value)     # x all motion / gripper speeds
        if not 0.1 <= self.speed_scale <= 3.0:
            raise ValueError("speed_scale must be in [0.1, 3]")
        s = self.cfg.get("safety", {})
        self.rate = float(self.cfg.get("rate", 200.0))
        self.max_age = float(s.get("max_state_age", 0.05))
        self.max_skew = float(s.get("max_state_skew", 0.02))
        self.ctrl_period = float(s.get("controller_check_period", 0.5))
        controller = self.cfg.get("controller", "joint_velocity_controller")
        self.arm_cfgs = [self.cfg["arms"][n] for n in ARMS]
        self.io = [ArmIO(self, a.name, a.ns, a.joint_names, controller) for a in self.arm_cfgs]
        self.grippers = None if self.sim_grippers else [ArmGripper(self, a.ns) for a in self.arm_cfgs]
        self.lines: queue.Queue = queue.Queue()
        self.done, self.result = False, "not started"
        self._sim_jobs = []

    # stdin in a thread: the control loop never blocks on input()
    def _stdin(self):
        for line in sys.stdin:
            self.lines.put(line.strip().lower())
        self.lines.put("q")

    def _read_line(self):
        try:
            return self.lines.get_nowait()
        except queue.Empty:
            return None

    def _spin_until(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while rclpy.ok() and not cond():
            if time.monotonic() > end:
                raise RuntimeError(f"timed out waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.02)

    def _grip(self, i, act: Grip):
        if self.grippers is None:
            return _DelayJob(act.label, 0.5)
        g = self.grippers[i]
        if act.kind == "open":
            return g.move(act.width, self.prm["gripper_speed"])
        return g.grasp(act.width, act.eps[0], act.eps[1], act.force, self.prm["gripper_speed"])

    def _gate(self, stage):
        if not self.step_mode:
            return True
        if not getattr(self, "_announced", None) == stage.name:
            self._announced = stage.name
            self.get_logger().info(f"NEXT {stage.name}: {stage.desc}  -> Enter to run, q to stop")
        line = self._read_line()
        if line is None:
            return False
        if line == "q":
            raise SafetyStop("stopped by the user")
        return True

    def setup(self):
        log = self.get_logger()
        data, pts, self.prm = load_points(self.points_file)
        for k in SPEED_KEYS:
            self.prm[k] *= self.speed_scale
        self.prm["min_move_time"] /= self.speed_scale
        log.info(f"points: {self.points_file} ({len(pts)} taught); speed_scale {self.speed_scale:g} "
                 f"(free moves {self.prm['move_speed']:.3f} m/s)")
        cal = data.get("right_base_in_world")
        T_wb = [a.T_world_base for a in self.arm_cfgs]
        if cal and np.linalg.norm(np.asarray(cal["base_xyz"]) - T_wb[1][:3, 3]) > 0.002:
            raise RuntimeError("the points were taught with a different calibration than config/bimanual.yaml; re-teach")
        stages, info = build_stages(pts, self.prm, T_wb, self.drag_only)
        log.info(f"tray: length {info['tray_length'] * 100:.1f} cm, drag {info['drag_dy'] * 100:+.1f} cm along y "
                 f"to center y = {info['y_mid']:.3f} m")
        for io in self.io:
            self._spin_until(lambda io=io: io.urdf is not None and io.q is not None, 15.0, f"{io.ns} state")
        arms = []
        for a, io in zip(self.arm_cfgs, self.io):
            ee = f"{a.robot_type}_hand_tcp" if f'"{a.robot_type}_hand_tcp"' in io.urdf else f"{a.robot_type}_link8"
            arms.append(PinocchioArm.from_urdf_xml(io.urdf, a.joint_names, ee,
                                                   bimanual_config.clearance_frames(self.cfg, a)))
            io.wait_until(self, lambda st, c=io.controller: st.get(c) == "active", 60.0, f"{io.controller} active")
            if io.controller_state != "active":
                raise RuntimeError(f"{io.ns}/{io.controller} is '{io.controller_state}': launch bimanual_dls.launch.py")
        if self.grippers is not None:
            for g in self.grippers:
                if not g.ready(5.0):
                    raise RuntimeError(f"{g.ns}/franka_gripper actions not available (simulate_grippers:=true on fake hw)")
        dcfg = bimanual_config.dls_cfg(self.cfg, "temporal")
        dcfg.tracking.max_lin_vel = float(self.prm["track_max_lin_vel"])
        dcfg.tracking.max_ang_vel = float(self.prm["track_max_ang_vel"])
        dcfg.tracking.max_joint_vel = float(self.prm["track_max_joint_vel"])
        self.ex = TrayDemoExecutor(stages, arms, T_wb, dcfg, self.prm, self._grip, self._gate)
        self.pick_failures = []
        q0 = [io.q.copy() for io in self.io]
        rep = self.ex.preflight(q0, 1.0 / self.rate)
        for st in stages:
            t0, t1 = rep["stages"].get(st.name, (0, 0))
            log.info(f"  {st.name:4s} {t1 - t0:5.1f} s  {st.desc}")
        log.info(f"preflight OK: {rep['duration']:.0f} s, model tracking error <= {rep['max_pos_err'] * 1000:.1f} mm, "
                 f"closest joint limit {math.degrees(rep['min_joint_margin']):.1f} deg, min arm clearance "
                 f"{rep['min_clearance'] * 100:.1f} cm")
        threading.Thread(target=self._stdin, daemon=True).start()
        print("\n  Clear the workspace, e-stops in hand. Enter to start (q to quit)... ", flush=True)
        while rclpy.ok():
            line = self._read_line()
            if line == "q":
                raise RuntimeError("not started")
            if line is not None:
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        self._spin_until(lambda: all(time.monotonic() - io.rx_time < 0.05 for io in self.io), 2.0, "fresh joint states")
        q1 = [io.q.copy() for io in self.io]
        for a, b, n in zip(q0, q1, ARMS):
            if np.max(np.abs(a - b)) > 0.01:
                raise RuntimeError(f"{n} moved since the preflight; run again")
        self.ex.start(q1)
        self.t_last = self.t_ctrl = self.t_log = time.monotonic()
        self.stage_seen = None
        self.max_err = [0.0, 0.0]
        self.timer = self.create_timer(1.0 / self.rate, self._step)

    def _check_inputs(self, now):
        for io in self.io:
            io.poll_controller_state()
            if now - io.rx_time > self.max_age:
                raise SafetyStop(f"{io.name}: joint states stale ({(now - io.rx_time) * 1000:.0f} ms)")
            if io.robot_error:
                raise SafetyStop(f"{io.name}: {io.robot_error}")
            if io.controller_state != "active":
                raise SafetyStop(f"{io.name}: {io.controller} is '{io.controller_state}'")
        if abs(self.io[0].stamp - self.io[1].stamp) > self.max_skew:
            raise SafetyStop("joint-state stamps differ too much between the arms")

    def _step(self):
        if self.done:
            return
        now = time.monotonic()
        dt = min(max(now - self.t_last, 0.0), 3.0 / self.rate)
        self.t_last = now
        if now - self.t_ctrl > self.ctrl_period:
            self.t_ctrl = now
            for io in self.io:
                io.request_controller_state()
        if not self.step_mode and self._read_line() == "q":
            return self._abort("stopped by the user")
        try:
            self._check_inputs(now)
            qds, s = self.ex.step([io.q.copy() for io in self.io], dt)
        except SafetyStop as e:
            return self._abort(str(e))
        for io, qd in zip(self.io, qds):                  # same tick, back to back
            io.send(qd)
        while self.ex.warnings:
            w = self.ex.warnings.pop(0)
            self.pick_failures.append(w)
            self.get_logger().warn(f"pick failed: {w}")
        self.max_err = [max(m, float(e)) for m, e in zip(self.max_err, s["pos_err"])]
        log = self.get_logger()
        if s["stage"] != self.stage_seen and not s["waiting"]:
            self.stage_seen = s["stage"]
            log.info(f"=== {s['stage']}: {self.ex.stage.desc if self.ex.stage else ''}")
        if now - self.t_log > 1.0 and not s["waiting"]:
            self.t_log = now
            log.info(f"    L: {s['labels'][0]:34s} R: {s['labels'][1]:34s} err {s['pos_err'][0] * 1000:.1f} / "
                     f"{s['pos_err'][1] * 1000:.1f} mm  clearance {s['clearance'] * 100:.0f} cm")
        if s["finished"]:
            self._finish()

    def _finish(self):
        self.stop_robots()
        self.done, self.result = True, "completed"
        self.get_logger().info(f"Demo complete. Max tracking error: left {self.max_err[0] * 1000:.1f} mm, "
                               f"right {self.max_err[1] * 1000:.1f} mm; failed picks: "
                               f"{self.pick_failures or 'none'}")

    def _abort(self, why):
        self.stop_robots()
        self.done, self.result = True, f"aborted: {why}"
        self.get_logger().error(f"ABORT in {self.stage_seen}: {why}. Both arms stopped (grippers untouched).")

    def stop_robots(self):
        if not rclpy.ok():
            return
        for _ in range(5):
            for io in self.io:
                io.stop()
            time.sleep(0.01)

    def run(self):
        self.setup()
        while rclpy.ok() and not self.done:
            rclpy.spin_once(self, timeout_sec=0.05)


class _DelayJob:
    """Simulated gripper action (fake hardware): succeeds after `delay` s."""

    def __init__(self, label, delay):
        self.label, self.t_end = label, time.monotonic() + delay

    def poll(self):
        return (True, f"{self.label}: simulated") if time.monotonic() >= self.t_end else None


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = TrayDemo()
    except ValueError as e:
        print(f"[tray_demo] {e}")
        rclpy.try_shutdown()
        raise SystemExit(1)
    code = 1
    try:
        node.run()
        code = 0 if node.result == "completed" else 1
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl-C: stopping both arms")
        code = 130
    except (RuntimeError, ValueError, OSError) as e:
        node.get_logger().error(str(e))
    finally:
        node.stop_robots()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
