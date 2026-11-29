#!/usr/bin/env python3
"""Pick-and-insert demo with a compliant spiral search: pick each peg, go above its hole estimate, spiral in.

The spiral search of armos_ros2/franka/franka_custom_control/insertion/spiral_search.py. spiral_rl_demo.py adds
the learned yaw correction on top of this script. How to run: README.md next to this file.

Calibration (once, or whenever a socket or pick spot moves): the poses of forge_calibrate.py, one entry per peg:
    python ~/armos_ws/demos/spiral_demo/forge_calibrate.py --out ~/.ros/demo_japan_poses.yaml \
        --pegs cuboid kshape hex
  (gravity compensation in the franka UI; per peg: pick pose, tip on the hole opening, fully inserted)

Before running:
    - franka bringup + crisp with cartesian_controller ACTIVE, gripper loaded (load_gripper:=true)
    - the franka UI not publishing commands (the admittance node must be the only target_pose publisher)
    - ros2 run franka_custom_control admittance_controller.py      (do not touch the arm: wrench tare; NOT
      armos_control's admittance node)
    - every peg at its pick spot, every socket empty

Run (ROS terminal, python with rclpy, e.g. conda env dqn):
    conda activate dqn
    source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash && source ~/armos_ws/install/setup.bash
    python ~/armos_ws/demos/spiral_demo/spiral_demo.py                          # every peg in the calibration file, once
    python ~/armos_ws/demos/spiral_demo/spiral_demo.py --pegs cuboid kshape hex
    python ~/armos_ws/demos/spiral_demo/spiral_demo.py --stop-at-hover          # dry run: pick, hover, tare, stop (peg held)

Each peg:
    above pick -> descend -> settle on the pick pose (integral correction of the target until the TCP is within
    --pick-tol, --pick-ang-tol; the jaw does not close otherwise) -> grasp -> lift
    -> above the hole estimate (calibrated hole + xy error of --xy-error [MIN, MAX] in a random direction, and
       --yaw-error about the tool axis, random sign) -> pre-place pose --hover (3 cm) above the opening
       -> admittance re-zero + wrench baseline there
    -> APPROACH  push --f-approach along the tool axis until the normal force is above --f-contact (2 N) with the
                 descent stalled (below --v-stall) for --t-settle (touchdown)
    -> (RETARE   only with --touch-retare: lift to --tare-lift above the touchdown, new wrench baseline out of
                 contact; RETOUCH: push --f-approach again until the stall)
    -> SEARCH    Archimedean spiral of the xy target around the estimate (--pitch, --v, out to --r-max and back)
                 until the TCP drops --drop-th below the touchdown. Force cue (catch rule): |F_xy| above
                 --catch-force for --catch-steps steps (the peg caught on the hole edge) ->
    -> PUSH      spiral paused, push --f-try for --push-steps; a drop -> INSERT, otherwise back to SEARCH (the catch
                 rule waits --trigger-cool steps; --no-catch turns it off)
    -> INSERT    hold xy, push --f-insert until the TCP is within --success-tol of the calibrated place height
    -> whatever the result: open the gripper where the peg is, lift straight up, next peg
All motion goes through the admittance node (admittance/target_pose, target_wrench, control_mode; TCP axes). The
tool z axis is the force axis during the insertion, so the tool must point down (checked, --max-tilt).
"""

import argparse
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import yaml
from franka_msgs.action import Grasp, Move
from geometry_msgs.msg import PoseStamped, WrenchStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import UInt8MultiArray
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'armos_ros2' / 'franka' / 'franka_custom_control'
                        / 'insertion'))
from spiral_search import POSE_MODE, Z_FORCE_MODE, Spiral  # noqa: E402

DEFAULT_CALIB = os.path.expanduser('~/.ros/demo_japan_poses.yaml')
DT = 0.04                           # insertion loop period [s] (the sim policy step: 2 ms x 20)


# ---------------------------------------------------------------- quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def qaxis(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[axis * math.sin(angle / 2.0), math.cos(angle / 2.0)]


def qangle(a, b):
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qrotvec(q):
    """Unit quaternion -> rotation vector (shortest way round)."""
    q = np.asarray(q, float) / np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    s = float(np.linalg.norm(q[:3]))
    return 2.0 * math.atan2(s, q[3]) * q[:3] / s if s > 1e-9 else 2.0 * q[:3]


def qmat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, s):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + s * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * a + math.sin(s * th) * b) / math.sin(th)


# ---------------------------------------------------------------- robot
class Robot(Node):
    """Admittance-node I/O (TCP pose, tared TCP wrench, target pose / wrench / axis mask) and the gripper."""

    def __init__(self, a):
        super().__init__('demo_japan')
        self.a = a
        self.lock = threading.Lock()
        self.pos = self.quat = None
        self.t_pose = self.t_wrench = -math.inf
        self.hist = deque(maxlen=500)             # (t, tcp pos) for the velocity
        self.wrench = np.zeros(6)
        self.w_acc = []
        self.bias = np.zeros(6)                   # wrench baseline at the hover pose
        self.width = None
        self.create_subscription(PoseStamped, a.pose_topic, self.on_pose, qos_profile_sensor_data)
        self.create_subscription(WrenchStamped, a.wrench_topic, self.on_wrench, 10)
        self.create_subscription(JointState, f'{a.gripper}/joint_states', self.on_gripper, 10)
        self.pose_pub = self.create_publisher(PoseStamped, a.target_topic, 10)
        self.wrench_pub = self.create_publisher(WrenchStamped, a.target_wrench_topic, 10)
        self.mode_pub = self.create_publisher(UInt8MultiArray, a.mode_topic, 10)
        self.move_ac = ActionClient(self, Move, f'{a.gripper}/move')
        self.grasp_ac = ActionClient(self, Grasp, f'{a.gripper}/grasp')
        self.tare_cli = self.create_client(Trigger, a.tare_service)

    # callbacks
    def on_pose(self, m):
        p, o = m.pose.position, m.pose.orientation
        pos, quat = np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w])
        now = time.monotonic()
        with self.lock:
            self.pos, self.quat, self.t_pose = pos, quat, now
            self.hist.append((now, pos))

    def on_wrench(self, m):
        f, t = m.wrench.force, m.wrench.torque
        w = np.array([f.x, f.y, f.z, t.x, t.y, t.z])   # TCP frame, robot on env: pressing down > 0
        with self.lock:
            self.wrench, self.t_wrench = w, time.monotonic()
            self.w_acc.append(w)

    def on_gripper(self, m):
        if len(m.position) >= 2:
            self.width = float(m.position[0] + m.position[1])

    # state
    def tcp(self):
        with self.lock:
            if self.pos is None:
                raise RuntimeError(f'no {self.a.pose_topic} received yet')
            return self.pos.copy(), self.quat.copy()

    def fresh(self, timeout=0.2):
        now = time.monotonic()
        return now - self.t_pose < timeout and now - self.t_wrench < timeout

    def velocity(self, window):
        """TCP linear velocity in base by finite differences over ~window s."""
        with self.lock:
            h = list(self.hist)
        t1, p1 = h[-1]
        old = [s for s in h if t1 - s[0] >= window]
        t0, p0 = old[-1] if old else h[0]
        return (p1 - p0) / (t1 - t0) if t1 - t0 > 1e-4 else np.zeros(3)

    def take_wrench_mean(self):
        """Mean wrench since the last call (the step average the sim observes)."""
        with self.lock:
            acc, self.w_acc = self.w_acc, []
            return np.mean(acc, axis=0) if acc else self.wrench.copy()

    # commands
    def send(self, mode, p, q, f_down=0.0):
        """One admittance command: axis mask, target pose (base), target wrench (TCP frame; f_down > 0 pushes
        along the tool axis). Torque targets are zero, so a rotation force axis is compliant."""
        stamp = self.get_clock().now().to_msg()
        self.mode_pub.publish(UInt8MultiArray(data=list(mode)))
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = stamp, self.a.base_frame
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
        o = m.pose.orientation
        o.x, o.y, o.z, o.w = map(float, q)
        self.pose_pub.publish(m)
        w = WrenchStamped()
        w.header.stamp, w.header.frame_id = stamp, ''      # empty = the admittance node's TCP frame
        w.wrench.force.z = float(f_down)
        self.wrench_pub.publish(w)

    def hold(self, p, q, seconds, rate=50.0):
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            self.send(POSE_MODE, p, q)
            time.sleep(1.0 / rate)
            self.tcp()

    def request_tare(self):
        """Ask the admittance node to re-zero its wrench (every axis must be in pose mode). It publishes no wrench
        until done, so the tare is over once admittance/wrench comes back. Returns (future, request time)."""
        if not self.tare_cli.wait_for_service(timeout_sec=1.0):
            raise RuntimeError(f'{self.a.tare_service} not available: is admittance_controller.py running?')
        return self.tare_cli.call_async(Trigger.Request()), time.monotonic()

    def tare_done(self, req):
        """True once the node's tare is over; raises if it was refused or takes longer than --tare-timeout."""
        fut, t_req = req
        if fut.done() and not fut.result().success:
            raise RuntimeError(f'admittance tare refused: {fut.result().message}')
        if fut.done() and self.t_wrench > t_req + 0.3:
            return True
        if time.monotonic() - t_req > self.a.tare_timeout:
            raise RuntimeError('admittance tare did not finish (arm moving or touched?)')
        return False

    def tare(self, p, q, seconds=0.6):
        """Re-zero the admittance node's wrench here (its force control uses that zero, and Franka's estimate
        shifts by a few N between poses), then the residual baseline while holding still."""
        self.hold(p, q, 0.3)
        req = self.request_tare()
        while not self.tare_done(req):
            time.sleep(0.02)
        self.hold(p, q, 0.5 * seconds)
        self.take_wrench_mean()
        self.hold(p, q, 0.5 * seconds)
        self.bias = self.take_wrench_mean()

    def move_to(self, p, q, speed, what, settle=True, ang_speed=0.3, tol=0.001, ang_tol=1.0, strict=False):
        """Smooth move in pose mode; with settle, then an integral correction on the target position and
        orientation until the measured TCP is within tol [m] and ang_tol [deg] (joint friction otherwise leaves
        crisp's impedance short of the target). Returns (position, orientation) of the command that holds the TCP
        there and whether it got within the tolerance; with strict, not getting there raises."""
        log = self.get_logger()
        p0, q0 = self.tcp()
        p, q = np.asarray(p, float), np.asarray(q, float)
        dist, ang = float(np.linalg.norm(p - p0)), qangle(q0, q)
        T = max(dist / speed, ang / ang_speed, 0.3)
        log.info(f'{what}: {dist * 1e3:.0f} mm, {math.degrees(ang):.0f} deg in {T:.1f} s')
        t0 = time.monotonic()
        while True:
            s = min(1.0, (time.monotonic() - t0) / T)
            sm = s * s * (3.0 - 2.0 * s)
            self.send(POSE_MODE, p0 + sm * (p - p0), slerp(q0, q, sm))
            time.sleep(0.02)
            if not self.fresh():
                raise RuntimeError(f'pose / wrench stale during {what}')
            if s >= 1.0:
                break
        if not settle:
            return p, q, True
        a = self.a
        corr, corr_rot = np.zeros(3), np.zeros(3)
        f0 = self.wrench[:3].copy()
        t_end = time.monotonic() + a.settle_time
        while True:
            cmd_q = qmul(qaxis(corr_rot, np.linalg.norm(corr_rot)), q) if np.any(corr_rot) else q
            self.send(POSE_MODE, p + corr, cmd_q)
            time.sleep(0.02)
            pc, qc = self.tcp()
            err, err_ang = float(np.linalg.norm(pc - p)), math.degrees(qangle(qc, q))
            if err < tol and err_ang < ang_tol:
                log.info(f'{what}: reached ({err * 1e3:.2f} mm, {err_ang:.2f} deg)')
                return p + corr, cmd_q, True
            if np.linalg.norm(self.wrench[:3] - f0) > a.settle_force:
                msg = f'{what}: contact while correcting, {err * 1e3:.1f} mm, {err_ang:.1f} deg short'
                break
            if time.monotonic() > t_end:
                msg = f'{what}: settled {err * 1e3:.1f} mm, {err_ang:.1f} deg from the target'
                break
            corr = np.clip(corr + a.settle_gain * (p - pc) * 0.02, -a.max_corr, a.max_corr)
            corr_rot = np.clip(corr_rot + a.settle_gain * qrotvec(qmul(q, qconj(qc))) * 0.02,
                               -math.radians(a.max_corr_rot), math.radians(a.max_corr_rot))
        if strict:
            raise RuntimeError(f'{msg} (tolerance {tol * 1e3:.1f} mm, {ang_tol:.1f} deg)')
        log.warning(f'{msg}; continuing')
        return p + corr, cmd_q, False

    def _goal(self, ac, goal, what, timeout=15.0):
        if not ac.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f'gripper action server for {what} not available')
        f = ac.send_goal_async(goal)
        t_end = time.monotonic() + timeout
        while not f.done():
            if time.monotonic() > t_end:
                raise RuntimeError(f'gripper {what}: goal not accepted')
            time.sleep(0.02)
        h = f.result()
        if not h.accepted:
            raise RuntimeError(f'gripper {what}: goal rejected')
        r = h.get_result_async()
        while not r.done():
            if time.monotonic() > t_end:
                raise RuntimeError(f'gripper {what}: timed out')
            time.sleep(0.02)
        return r.result().result.success

    def open_gripper(self):
        self._goal(self.move_ac, Move.Goal(width=self.a.open_width, speed=0.1), 'open')

    def grasp(self):
        g = Grasp.Goal(width=0.0, speed=0.05, force=self.a.grasp_force)
        g.epsilon.inner = 0.005
        g.epsilon.outer = 0.08
        self._goal(self.grasp_ac, g, 'grasp')
        time.sleep(0.3)
        return self.width


# ---------------------------------------------------------------- insertion
class SpiralInsertion:
    """One insertion from the hover pose: APPROACH -> SEARCH -> INSERT (spiral_search.py's phases).

    Lateral motion is in the command frame R_f = the TCP frame at the hover pose (its z is the tool axis), as in
    the sim. `step` runs once per DT and returns a result ('inserted', 'not_found', 'jammed', 'no_contact') or
    None; spiral_rl_demo.py adds the hole classifier and the local phase after a push.
    """

    def __init__(self, r, a, center, q_ref, c):
        self.r, self.a = r, a
        self.center = np.asarray(center, float)         # hover pose = the hole estimate
        self.q_ref = np.asarray(q_ref, float)
        self.R = qmat(q_ref)
        self.place_z = c['place'][0][2]
        self.hole_xy = c['place'][0][:2]                # for the log only
        self.spiral = Spiral(a.v, a.pitch, a.r_max)
        self.phase, self.t, self.t_phase = 'APPROACH', 0.0, 0.0
        self.p_touch, self.t_touch, self.t_stalled = None, 0.0, 0.0
        self.depth = 0.0
        self.offset = np.zeros(2)                       # spiral offset in R_f xy
        self.hold_p = None
        self.cmd_p = self.center.copy()                 # last commanded position
        self.yaw_cmd = 0.0                              # yaw target about the tool axis [rad]
        self.since, self.catch = 10**6, 0               # steps since the last push, catch-rule run
        self.taring = False                             # admittance node re-zeroing (no wrench published)
        self.push_left, self.pushes = 0, 0
        self.pos, self.quat, self.w = self.center.copy(), self.q_ref.copy(), np.zeros(6)
        self.trim_p, self.trim_q = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])   # pre-place settle correction

    def lateral(self, d):
        return self.R[:, :2] @ d

    def command(self, mode, p, f_down):
        """cmd_p is the nominal target; the robot gets it plus the pre-place settle correction (trim)."""
        self.cmd_p = np.asarray(p, float)
        q = qmul(self.trim_q, qmul(self.q_ref, qaxis([0.0, 0.0, 1.0], self.yaw_cmd)))
        self.r.send(mode, self.cmd_p + self.trim_p, q, f_down)

    def set_phase(self, phase):
        self.phase, self.t_phase = phase, 0.0

    def run(self):
        r, a = self.r, self.a
        log = r.get_logger()
        r.take_wrench_mean()
        t_next, t_log = time.monotonic(), -math.inf
        while True:
            t_next += DT
            time.sleep(max(0.0, t_next - time.monotonic()))
            if not r.fresh() and not self.taring:
                log.error('pose / wrench stale')
                return 'aborted'
            self.t += DT
            self.t_phase += DT
            self.pos, self.quat = r.tcp()
            self.w = r.take_wrench_mean() - r.bias       # robot on env, TCP frame
            if self.p_touch is not None:
                self.depth = float(self.R[:, 2] @ (self.pos - self.p_touch))
            fn = float(np.linalg.norm(self.w[:3]))
            if fn > a.max_force:
                log.error(f'|F| {fn:.1f} N above --max-force {a.max_force}')
                return 'force'
            if self.p_touch is not None and self.pos[2] - self.place_z < a.success_tol:
                log.info(f'inserted at t {self.t:.1f} s ({self.phase}, depth {self.depth * 1e3:.1f} mm)')
                return 'inserted'
            result = self.step()
            if result is not None:
                return result
            if self.t - t_log >= 0.5:
                t_log = self.t
                xy = np.linalg.norm(self.pos[:2] - self.hole_xy) * 1e3
                lag = np.linalg.norm(self.R[:, :2].T @ (self.pos - self.cmd_p)) * 1e3
                log.info(f'{self.phase:8s} t {self.t:5.1f} s  r {self.spiral.r * 1e3:4.1f} mm  F {self.w[2]:5.1f} N '
                         f'|F_xy| {math.hypot(self.w[0], self.w[1]):4.1f} N  depth {self.depth * 1e3:5.1f} mm  '
                         f'xy_err {xy:4.1f} mm  lag {lag:4.2f} mm  yaw {math.degrees(self.yaw_cmd):+5.1f} deg')

    def step(self):
        self.since += 1
        return {'APPROACH': self.approach, 'RETARE': self.retare, 'RETOUCH': self.retouch, 'SEARCH': self.search,
                'PUSH': self.push, 'INSERT': self.insert}[self.phase]()

    def approach(self):
        """Descend from the pre-place pose until the normal force is above --f-contact with the arm stopped
        (Franka reads joint friction as ~2 N of push while the arm moves in free air)."""
        a = self.a
        self.command(Z_FORCE_MODE, self.center, a.f_approach)
        v_axial = abs(float(self.R[:, 2] @ self.r.velocity(0.1)))
        self.t_stalled = self.t_stalled + DT if self.w[2] > a.f_contact and v_axial < a.v_stall else 0.0
        if self.t_stalled >= a.t_settle:
            self.p_touch, self.t_touch = self.pos.copy(), self.t
            self.r.get_logger().info(f'touchdown {(self.pos[2] - self.place_z) * 1e3:.1f} mm above the place '
                                     f'height (F {self.w[2]:.1f} N)')
            if a.touch_retare and a.tare_lift > 0.0:
                self.start_retare(self.center, lambda: self.set_phase('SEARCH'))
            else:
                self.set_phase('SEARCH')
        elif self.R[:, 2] @ (self.pos - self.center) > a.hover + a.max_approach or self.t_phase > a.t_approach:
            return 'no_contact'
        return None

    def start_retare(self, at, then):
        """Lift to --tare-lift above the touchdown at the lateral position of `at`, re-take the wrench baseline,
        touch down there again, then call `then`."""
        z = self.R[:, 2]
        self.lift_from = self.pos.copy()
        self.retouch_at, self.after_retare = np.asarray(at, float).copy(), then
        self.p_up = self.retouch_at + z * (z @ (self.p_touch - self.retouch_at) - self.a.tare_lift)
        self.t_move = max(0.2, float(np.linalg.norm(self.p_up - self.lift_from)) / self.a.slow_speed)
        self.tare_acc, self.tare_req, self.t_tared = [], None, None
        self.set_phase('RETARE')

    def retare(self):
        """Lift off, settle 0.3 s, re-zero the admittance node (as Robot.tare at the hover pose), settle 0.3 s,
        average the residual baseline 0.3 s."""
        r, a, log = self.r, self.a, self.r.get_logger()
        s = min(1.0, self.t_phase / self.t_move)
        self.command(POSE_MODE, self.lift_from + s * s * (3.0 - 2.0 * s) * (self.p_up - self.lift_from), 0.0)
        if self.t_phase < self.t_move + 0.3:
            return None
        if self.tare_req is None:
            lift = -float(self.R[:, 2] @ (self.pos - self.p_touch))
            if lift < 0.5 * a.tare_lift:
                log.warning(f'RETARE: only {lift * 1e3:.1f} mm above the touchdown, not taring')
                self.t_stalled = 0.0
                self.set_phase('RETOUCH')
                return None
            self.tare_req, self.taring = r.request_tare(), True
            return None
        if self.taring:
            if r.tare_done(self.tare_req):
                self.taring, self.t_tared = False, self.t_phase
            return None
        if self.t_phase >= self.t_tared + 0.3:
            self.tare_acc.append(self.w + r.bias)
        if self.t_phase < self.t_tared + 0.6:
            return None
        bias = np.mean(self.tare_acc, axis=0)
        lift = -float(self.R[:, 2] @ (self.pos - self.p_touch))
        log.info(f'RETARE {lift * 1e3:.1f} mm above the touchdown: admittance node re-zeroed, residual F '
                 f'{np.round(bias[:3], 2).tolist()} N -> RETOUCH')
        r.bias = bias
        self.t_stalled = 0.0
        self.set_phase('RETOUCH')
        return None

    def retouch(self):
        a = self.a
        if self.depth > a.drop_th:
            return self.start_insert()
        self.command(Z_FORCE_MODE, self.retouch_at, a.f_approach)
        self.t_stalled = self.t_stalled + DT if self.w[2] > a.f_contact else 0.0
        if self.t_stalled >= a.t_settle:
            self.r.get_logger().info(f'retouch (F {self.w[2]:.1f} N)')
            self.after_retare()
        elif self.t_phase > a.t_approach:
            return 'no_contact'
        return None

    def search(self):
        a = self.a
        if self.depth > a.drop_th:
            return self.start_insert()
        if self.t - self.t_touch > a.t_search:
            return 'not_found'
        if self.since > a.trigger_cool and self.triggered():
            return self.start_push()
        self.offset[:] = self.spiral.step(DT)
        self.command(Z_FORCE_MODE, self.center + self.lateral(self.offset), a.f_search)
        return None

    def triggered(self):
        """Catch rule: lateral contact force above --catch-force for --catch-steps steps."""
        if not self.a.catch:
            return False
        self.catch = self.catch + 1 if math.hypot(self.w[0], self.w[1]) > self.a.catch_force else 0
        return self.catch >= self.a.catch_steps

    def start_push(self):
        self.r.get_logger().info(f'catch (|F_xy| {math.hypot(self.w[0], self.w[1]):.1f} N) at r '
                                 f'{self.spiral.r * 1e3:.1f} mm -> PUSH ({self.a.f_try} N)')
        self.set_phase('PUSH')
        self.push_left, self.catch, self.since = self.a.push_steps, 0, 0
        self.pushes += 1
        return self.push()

    def push(self):
        if self.depth > self.a.drop_th:
            return self.start_insert()
        self.push_left -= 1
        self.command(Z_FORCE_MODE, self.center + self.lateral(self.offset), self.a.f_try)
        if self.push_left <= 0:
            self.end_push()
        return None

    def end_push(self):
        self.r.get_logger().info(f'PUSH #{self.pushes}: no drop -> SEARCH')
        self.set_phase('SEARCH')
        self.since = 0

    def start_insert(self):
        self.hold_p = self.pos.copy()
        self.r.get_logger().info(f'drop {self.depth * 1e3:.1f} mm in {self.phase} -> INSERT ({self.a.f_insert} N)')
        self.set_phase('INSERT')
        return None

    def insert_mode(self):
        return Z_FORCE_MODE

    def insert(self):
        self.command(self.insert_mode(), self.hold_p, self.a.f_insert)
        return 'jammed' if self.t_phase > self.a.t_insert else None


# ---------------------------------------------------------------- demo
def load_peg(calib, peg):
    if peg not in calib:
        raise RuntimeError(f'peg {peg} not in the calibration file: run forge_calibrate.py --pegs {peg}')
    c = calib[peg]
    out = {k: (np.array(c[k]['position'], float), np.array(c[k]['orientation_xyzw'], float))
           for k in ('pick', 'opening', 'place')}
    out['grasp_width'] = c.get('grasp_width')
    return out


def pick(r, a, c, z_safe):
    log = r.get_logger()
    pick_p, pick_q = c['pick']
    pick_p = pick_p + [0.0, 0.0, a.pick_offset]
    pos, quat = r.tcp()
    if pos[2] < z_safe - 0.01:
        r.move_to(np.r_[pos[:2], z_safe], quat, a.speed, 'lift', settle=False)
    r.move_to(np.r_[pick_p[:2], z_safe], pick_q, a.speed, 'above pick', tol=a.pick_tol, ang_tol=a.pick_ang_tol)
    if r.width is None or r.width < a.open_width - 0.005:
        r.open_gripper()
    # the jaw closes only with the TCP within --pick-tol / --pick-ang-tol of the pick pose (raises otherwise)
    r.move_to(pick_p, pick_q, a.slow_speed, 'descend to pick', tol=a.pick_tol, ang_tol=a.pick_ang_tol, strict=True)
    w = r.grasp()
    cw = c['grasp_width']
    log.info(f'grasped at {w * 1e3:.1f} mm (calibration {cw * 1e3:.1f} mm)' if w and cw else 'grasped')
    r.move_to(np.r_[pick_p[:2], z_safe], pick_q, a.speed, 'lift peg', settle=False)


def insert(r, a, c, rng, make_insertion):
    """Above the hole estimate -> hover -> wrench baseline -> spiral insertion. Returns its result (or 'dry')."""
    log = r.get_logger()
    open_p, _ = c['opening']
    place_p, place_q = c['place']
    ang, rad = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(*a.xy_error)
    yaw = math.radians(a.yaw_error) * rng.choice([-1.0, 1.0])
    est = place_p[:2] + rad * np.array([math.cos(ang), math.sin(ang)])
    q0 = qmul(place_q, qaxis([0.0, 0.0, 1.0], yaw))
    tilt = math.degrees(math.acos(float(np.clip(-qmat(q0)[2, 2], -1.0, 1.0))))
    if tilt > a.max_tilt:
        raise RuntimeError(f'calibrated tool axis is {tilt:.0f} deg from straight down (max {a.max_tilt})')
    hover = np.r_[est, open_p[2] + a.hover]
    log.info(f'hole estimate error {rad * 1e3:.1f} mm towards {math.degrees(ang):.0f} deg, yaw error '
             f'{math.degrees(yaw):+.1f} deg; insertion depth {(open_p[2] - place_p[2]) * 1e3:.1f} mm')
    r.move_to(hover + [0.0, 0.0, 0.02], q0, a.speed, 'above hole', settle=False)
    cmd_p, cmd_q, _ = r.move_to(hover, q0, a.slow_speed, 'pre-place')
    r.tare(cmd_p, cmd_q)
    pos, _ = r.tcp()
    log.info(f'baseline F {np.round(r.bias[:3], 2).tolist()} N. Start: tip {(pos[2] - open_p[2]) * 1e3:.1f} mm '
             f'above the opening, {np.linalg.norm(pos[:2] - place_p[:2]) * 1e3:.1f} mm off the hole axis')
    if a.stop_at_hover:
        return 'dry'
    ins = make_insertion(r, a, hover, q0, c)
    ins.trim_p, ins.trim_q = cmd_p - hover, qmul(cmd_q, qconj(q0))
    result = ins.run()
    pos, quat = r.tcp()
    r.hold(pos, quat, 0.3)                        # every axis back to pose mode, holding the measured pose
    return result


def release(r, a, z_safe):
    """Open the gripper where the peg is (in the socket, or on it after a timeout) and lift straight up."""
    pos, quat = r.tcp()
    r.open_gripper()
    r.move_to(np.r_[pos[:2], z_safe], quat, a.slow_speed, 'leave the peg', settle=False)


def build_parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group('demo')
    g.add_argument('--calib', default=DEFAULT_CALIB, help='forge_calibrate.py poses (yaml)')
    g.add_argument('--pegs', nargs='+', help='calibration entries, in this order (default: all of them)')
    g.add_argument('--xy-error', type=float, nargs=2, default=[0.004, 0.005], metavar=('MIN', 'MAX'),
                   help='hole-estimate error, random direction, magnitude in [MIN, MAX] [m]')
    g.add_argument('--yaw-error', type=float, default=0.0, help='peg yaw error against the hole, random sign [deg]')
    g.add_argument('--pick-offset', type=float, default=0.0,
                   help='grasp height relative to the calibrated pick [m] (negative = lower)')
    g.add_argument('--seed', type=int)
    g.add_argument('--stop-at-hover', action='store_true', help='dry run: pick, hover, tare, stop (peg held)')
    g = ap.add_argument_group('spiral (spiral_search.py defaults; sim: f_search 1.5, r_max 4.6 mm)')
    g.add_argument('--v', type=float, default=0.01, help='spiral arc speed [m/s]')
    g.add_argument('--pitch', type=float, default=0.0008, help='ring spacing [m]; keep below ~2x the clearance')
    g.add_argument('--r-max', type=float, default=0.006, help='search radius [m]; above the max xy error')
    g.add_argument('--hover', type=float, default=0.03,
                   help='pre-place pose: peg tip height above the opening, where the wrench is tared [m]')
    g.add_argument('--f-approach', type=float, default=3.0, help='push while approaching [N]')
    g.add_argument('--f-search', type=float, default=3.0, help='push while spiralling [N]')
    g.add_argument('--f-insert', type=float, default=10.0, help='push once dropped [N]')
    g.add_argument('--f-contact', type=float, default=2.0, help='touchdown: normal force above this [N] ...')
    g.add_argument('--v-stall', type=float, default=0.003, help='... with the descent slower than this [m/s] ...')
    g.add_argument('--t-settle', type=float, default=0.2, help='... for this long [s]')
    g.add_argument('--tare-lift', type=float, default=0.005,
                   help='before each RL local phase (and after the touchdown with --touch-retare): lift this far '
                   'above the touchdown and re-take the wrench baseline [m] (0 = off)')
    g.add_argument('--touch-retare', action='store_true',
                   help='also re-tare --tare-lift above the touchdown before the spiral (default: the pre-place '
                   'tare only)')
    g.add_argument('--no-catch', dest='catch', action='store_false', help='drop trigger only (no catch rule)')
    g.add_argument('--catch-force', type=float, default=3.5, help='catch rule: |F_xy| above this [N] ...')
    g.add_argument('--catch-steps', type=int, default=3, help='... for this many steps')
    g.add_argument('--push-steps', type=int, default=15, help='catch push length [steps of DT] (0.6 s)')
    g.add_argument('--f-try', type=float, default=5.0, help='catch push [N]')
    g.add_argument('--trigger-cool', type=int, default=25, help='search steps after a push / local phase before '
                   'the catch rule (and the classifier) watch again')
    g.add_argument('--drop-th', type=float, default=0.002, help='TCP below the touchdown -> in the hole [m]')
    g.add_argument('--success-tol', type=float, default=0.003,
                   help='inserted when the TCP is within this of the calibrated place height [m]')
    g.add_argument('--max-approach', type=float, default=0.02,
                   help='no touchdown this far below the opening [m]; above the insertion depth')
    g.add_argument('--t-approach', type=float, default=20.0, help='[s]')
    g.add_argument('--t-search', type=float, default=60.0, help='search budget from touchdown [s]')
    g.add_argument('--t-insert', type=float, default=10.0, help='[s]')
    g.add_argument('--max-force', type=float, default=30.0, help='abort above this contact force [N]')
    g.add_argument('--max-tilt', type=float, default=15.0, help='calibrated tool axis from straight down [deg]')
    g = ap.add_argument_group('motion')
    g.add_argument('--safe-height', type=float, default=0.08, help='transit above the highest calibrated pose [m]')
    g.add_argument('--speed', type=float, default=0.04,
                   help='transit speed [m/s] (the admittance node caps it at limits.max_vel, 0.05)')
    g.add_argument('--slow-speed', type=float, default=0.015, help='final approach speed (pick, pre-place) [m/s]')
    g.add_argument('--pull-speed', type=float, default=0.01, help='pulling the peg out of the socket [m/s]')
    g.add_argument('--settle-time', type=float, default=4.0, help='max time to correct the end of a move [s]')
    g.add_argument('--settle-gain', type=float, default=3.0, help='integral gain of that correction [1/s]')
    g.add_argument('--max-corr', type=float, default=0.02, help='max target correction [m]')
    g.add_argument('--max-corr-rot', type=float, default=5.0, help='max target orientation correction [deg]')
    g.add_argument('--pick-tol', type=float, default=0.002,
                   help='close the jaw only with the TCP this close to the pick pose [m] ...')
    g.add_argument('--pick-ang-tol', type=float, default=1.0, help='... and this close in orientation [deg]')
    g.add_argument('--settle-force', type=float, default=5.0,
                   help='stop the end-of-move correction when the contact force rises by this much [N]')
    g.add_argument('--open-width', type=float, default=0.08)
    g.add_argument('--grasp-force', type=float, default=20.0)
    g = ap.add_argument_group('topics')
    g.add_argument('--pose-topic', default='current_pose')
    g.add_argument('--wrench-topic', default='admittance/wrench')
    g.add_argument('--target-topic', default='admittance/target_pose')
    g.add_argument('--target-wrench-topic', default='admittance/target_wrench')
    g.add_argument('--mode-topic', default='admittance/control_mode')
    g.add_argument('--tare-service', default='admittance_controller/tare', help="the admittance node's re-zero")
    g.add_argument('--tare-timeout', type=float, default=8.0, help='max time for its tare [s]')
    g.add_argument('--command-topic', default='target_pose', help="crisp's target (only the admittance node)")
    g.add_argument('--gripper', default='franka_gripper')
    g.add_argument('--base-frame', default='base')
    return ap


def run_demo(a, make_insertion):
    """Pick and insert every peg once. make_insertion(r, a, hover, q_ref, c) -> SpiralInsertion."""
    with open(a.calib) as f:
        calib = yaml.safe_load(f)
    names = a.pegs or list(calib)
    pegs = {n: load_peg(calib, n) for n in names}
    if not 0.0 <= a.xy_error[0] <= a.xy_error[1]:
        sys.exit(f'--xy-error MIN MAX: need 0 <= MIN <= MAX [m], got {a.xy_error[0]} {a.xy_error[1]} '
                 '(e.g. --xy-error 0.004 0.005, or 0 0 for no error)')
    if a.xy_error[1] > a.r_max - 0.0005:
        print(f'warning: --xy-error max {a.xy_error[1] * 1e3:.1f} mm is not well inside --r-max '
              f'{a.r_max * 1e3:.1f} mm')
    rng = np.random.default_rng(a.seed)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C -> KeyboardInterrupt, can still publish
    r = Robot(a)
    spin = threading.Thread(target=rclpy.spin, args=(r,), daemon=True)
    spin.start()
    log = r.get_logger()
    results = []
    try:
        t_end = time.monotonic() + 5.0
        while not r.fresh():
            if time.monotonic() > t_end:
                raise RuntimeError(f'no {a.pose_topic} / {a.wrench_topic}: is admittance_controller.py running '
                                   'and tared?')
            time.sleep(0.05)
        time.sleep(0.5)
        if r.count_subscribers(a.target_topic) == 0:
            raise RuntimeError(f'nobody subscribes to {a.target_topic}: is admittance_controller.py running?')
        n = r.count_publishers(a.command_topic)
        if n > 1:
            raise RuntimeError(f'{n} publishers on {a.command_topic}: disable the franka UI command publishing')
        pos, quat = r.tcp()
        r.hold(pos, quat, 0.5)                    # pin the admittance target to here
        z_safe = max(max(c['pick'][0][2], c['opening'][0][2]) for c in pegs.values()) + a.safe_height
        for name in names:
            c = pegs[name]
            ok = sum(res == 'inserted' for _, res in results)
            log.info(f'========== {name} ({ok}/{len(results)} inserted so far) ==========')
            pick(r, a, c, z_safe)
            result = insert(r, a, c, rng, make_insertion)
            if result == 'dry':
                log.info('--stop-at-hover: done (peg still held)')
                return
            results.append((name, result))
            log.info(f'{name}: {result}')
            release(r, a, z_safe)
        log.info('demo done: ' + ', '.join(f'{n} {res}' for n, res in results))
    except KeyboardInterrupt:
        log.warning('interrupted: holding the measured pose')
    except RuntimeError as e:
        log.error(str(e))
    finally:
        try:
            pos, quat = r.tcp()
            r.hold(pos, quat, 0.3)
        except Exception as e:
            log.error(f'could not send the final hold ({e}); the admittance node falls back to pose mode after its '
                      'force_target_timeout')
        rclpy.try_shutdown()
        spin.join(timeout=2.0)
        r.destroy_node()


def main():
    a = build_parser(__doc__).parse_args()
    run_demo(a, SpiralInsertion)


if __name__ == '__main__':
    main()
