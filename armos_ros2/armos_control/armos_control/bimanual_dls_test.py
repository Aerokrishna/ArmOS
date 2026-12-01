"""Bimanual DLS test: both FR3 arms from one node, one tick, one world frame.

Brings both arms through a short go / return pattern and reports how well they stayed in sync.
The math is armos_core's `BimanualDls` (see armos_core/control/bimanual_dls.py); this node only does
ROS I/O, timing checks and reporting. Arms, namespaces and base poses: config/bimanual.yaml.

Modes (parameter `mode`):
  independent  each arm moves its own offset at its own limits (arrives when it arrives)
  temporal     shared phase: both arms start and arrive together, even for unequal distances;
               a lagging arm slows both (error-aware phase rate)
  spatial      both TCPs rigid to one object frame (midway between them): the object moves, the
               EE-to-EE transform is held (relative-pose feedback). No object needed for the test.

Pattern: `cycles` x (go to the offset, hold, return to the start, hold). Offsets are in the WORLD
frame (= left arm base):
  independent / temporal: `distance_left`, `distance_right` [m] along `axis` (x | y | z)
  spatial: `object_distance` [m] along `axis`, plus `object_rotation_deg` about world z

Before moving: both arms' joint_velocity_controller must be active; the whole pattern is simulated
on both models (joint limits, tracking, arm-to-arm clearance) and printed; then Enter starts it.
Stops BOTH arms on: tracking error, joint-limit margin, clearance, stale or skewed joint states,
a robot error / reflex, a controller leaving 'active', or Ctrl-C.

Run (arms up: ros2 launch armos_control bimanual_dls.launch.py [use_fake_hardware:=true]):
  ros2 run armos_control bimanual_dls_test --ros-args -p mode:=temporal
  ros2 run armos_control bimanual_dls_test --ros-args -p mode:=temporal -p distance_right:=0.10
  ros2 run armos_control bimanual_dls_test --ros-args -p mode:=spatial -p object_distance:=0.05
  ros2 run armos_control bimanual_dls_test --ros-args -p arms:="['left']"     # right arm masked
"""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from armos_control import bimanual_config
from armos_control.arm_io import ArmIO
from armos_core.control.bimanual_dls import BimanualDls, Leg, SafetyStop
from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.se3 import inv_T, make_T
from armos_core.math.so3 import rot_to_rotvec

AXIS = {"x": 0, "y": 1, "z": 2}


class BimanualDlsTest(Node):

    def __init__(self):
        super().__init__("bimanual_dls_test")
        p = self.declare_parameter
        self.cfg = bimanual_config.load(p("config_file", "").value or None)
        self.mode = p("mode", "temporal").value
        # dynamic typing: a bare `axis:=y` arrives as YAML boolean true
        self.axis = p("axis", "z", ParameterDescriptor(dynamic_typing=True)).value
        self.axis = "y" if self.axis is True else str(self.axis)
        self.d_left = float(p("distance_left", 0.05).value)
        self.d_right = float(p("distance_right", 0.05).value)
        self.d_obj = float(p("object_distance", 0.05).value)
        self.rot_obj = math.radians(float(p("object_rotation_deg", 0.0).value))
        self.cycles = int(p("cycles", 1).value)
        self.enabled_names = list(p("arms", ["left", "right"]).value)
        self.confirm = bool(p("confirm", True).value)
        if self.axis not in AXIS:
            raise ValueError("axis must be x, y or z")
        if not self.enabled_names or any(a not in bimanual_config.ARM_NAMES for a in self.enabled_names):
            raise ValueError(f"arms must be a subset of {list(bimanual_config.ARM_NAMES)}")

        s = self.cfg.get("safety", {})
        self.rate = float(self.cfg.get("rate", 200.0))
        self.max_age = float(s.get("max_state_age", 0.05))
        self.max_skew = float(s.get("max_state_skew", 0.02))
        self.ctrl_period = float(s.get("controller_check_period", 0.5))
        controller = self.cfg.get("controller", "joint_velocity_controller")
        self.arm_cfgs = [self.cfg["arms"][n] for n in bimanual_config.ARM_NAMES]
        self.enabled = [a.name in self.enabled_names for a in self.arm_cfgs]
        self.io = [ArmIO(self, a.name, a.ns, a.joint_names, controller) for a in self.arm_cfgs]
        self.dls_cfg = bimanual_config.dls_cfg(self.cfg, self.mode)
        self.core = None
        self.done = False
        self.result = "not started"

    # ------------------------------------------------------------------ setup
    def _spin_until(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while rclpy.ok() and not cond():
            if time.monotonic() > end:
                raise RuntimeError(f"timed out after {timeout:.0f} s waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.05)

    def _legs(self):
        k = AXIS[self.axis]
        zero = (np.zeros(3), np.zeros(3))
        if self.mode == "spatial":
            go = [(np.eye(3)[k] * self.d_obj, np.array([0.0, 0.0, self.rot_obj]))]
            back = [zero]
            tag = f"object {self.axis} {self.d_obj * 100:+.1f} cm"
            if self.rot_obj:
                tag += f", rz {math.degrees(self.rot_obj):+.1f} deg"
        else:
            go = [(np.eye(3)[k] * self.d_left, np.zeros(3)), (np.eye(3)[k] * self.d_right, np.zeros(3))]
            back = [zero, zero]
            tag = f"left {self.axis} {self.d_left * 100:+.1f} cm, right {self.axis} {self.d_right * 100:+.1f} cm"
        legs = []
        for c in range(self.cycles):
            legs += [Leg(f"[{c + 1}/{self.cycles}] go: {tag}", go), Leg(f"[{c + 1}/{self.cycles}] return", back)]
        return legs

    def setup(self):
        log = self.get_logger()
        for io in self.io:                         # both arms, also a masked one (clearance)
            self._spin_until(lambda io=io: io.urdf is not None, 15.0, f"{io.ns}/robot_description")
            self._spin_until(lambda io=io: io.q is not None, 15.0, f"{io.ns}/franka/joint_states")
        arms = []
        for a, io in zip(self.arm_cfgs, self.io):
            ee = f"{a.robot_type}_hand_tcp" if f'"{a.robot_type}_hand_tcp"' in io.urdf else f"{a.robot_type}_link8"
            arms.append(PinocchioArm.from_urdf_xml(io.urdf, a.joint_names, ee,
                                                   bimanual_config.clearance_frames(self.cfg, a)))
            log.info(f"{a.name}: /{a.namespace}, TCP {ee}, base in world "
                     f"{np.round(a.T_world_base[:3, 3], 3).tolist()}")
        for io, en in zip(self.io, self.enabled):
            if not en:
                continue
            io.wait_until(self, lambda st, c=io.controller: st.get(c) == "active", 60.0, f"{io.controller} active")
            if io.controller_state != "active":
                raise RuntimeError(f"{io.ns}/{io.controller} is '{io.controller_state}'; "
                                   "launch with bimanual_dls.launch.py (it activates it)")
        self.core = BimanualDls(self.dls_cfg, arms, [a.T_world_base for a in self.arm_cfgs],
                                self.enabled, [a.name for a in self.arm_cfgs])

        legs = self._legs()
        q0 = [io.q.copy() for io in self.io]
        rep = self.core.preflight(q0, legs, 1.0 / self.rate)
        _, world = self.core.measured(q0)
        for a, (pw, _) in zip(self.arm_cfgs, world):
            log.info(f"{a.name} TCP in world [{pw[0]:.3f} {pw[1]:.3f} {pw[2]:.3f}] m")
        masked = [a.name for a, en in zip(self.arm_cfgs, self.enabled) if not en]
        log.info(f"mode {self.mode}; {len(legs)} legs; arms moving {self.enabled_names}"
                 + (f", masked (no commands) {masked}" if masked else ""))
        for leg, arr in sorted(rep["arrival"].items()):
            if leg % 2 == 0:
                txt = ", ".join(f"{n} {t:.2f} s" for n, t in zip(bimanual_config.ARM_NAMES, arr) if t is not None)
                log.info(f"  preflight arrival, '{legs[leg].label}': {txt}")
        log.info(f"preflight OK: {rep['duration']:.1f} s, model tracking error <= "
                 f"{rep['max_pos_err'] * 1000:.1f} mm / {math.degrees(rep['max_rot_err']):.2f} deg, "
                 f"closest joint limit {math.degrees(rep['min_joint_margin']):.1f} deg, "
                 f"min arm clearance {rep['min_clearance'] * 100:.1f} cm")

        if self.confirm:
            input("\n  Clear the workspace of BOTH arms, keep the e-stop(s) in hand. Press Enter to "
                  "start (Ctrl-C to abort)... ")
        self._spin_until(lambda: all(time.monotonic() - io.rx_time < 0.05 for io in self.io), 2.0,
                         "fresh joint states")
        q1 = [io.q.copy() for io in self.io]
        _, w1 = self.core.measured(q1)
        for (p0, R0), (p1, R1), a in zip(world, w1, self.arm_cfgs):
            if np.linalg.norm(p1 - p0) > 0.002 or np.linalg.norm(rot_to_rotvec(R1 @ R0.T)) > 0.01:
                raise RuntimeError(f"{a.name} moved since the preflight; run the test again")
        self.core.start(q1, legs)
        self.legs = legs
        self.t_last = self.t_ctrl = time.monotonic()
        self.stats = {"ticks": 0, "max_dt": 0.0, "max_skew": 0.0, "max_ep": [0.0, 0.0], "max_er": [0.0, 0.0],
                      "min_clear": np.inf, "max_desync": 0.0, "max_rel_p": 0.0, "max_rel_r": 0.0}
        self.leg_seen, self.leg_t0, self.arrive = -1, 0.0, {}
        self.T_rel0 = self._rel(w1)
        self.t_log = 0.0
        log.info(f"[1/{len(legs)}] {legs[0].label}")
        self.timer = self.create_timer(1.0 / self.rate, self._step)

    @staticmethod
    def _rel(world):
        return inv_T(make_T(*world[0])) @ make_T(*world[1])

    # ------------------------------------------------------------------ control loop
    def _check_inputs(self, now):
        for io, en in zip(self.io, self.enabled):
            io.poll_controller_state()
            if now - io.rx_time > self.max_age:
                raise SafetyStop(f"{io.name}: joint states stale ({(now - io.rx_time) * 1000:.0f} ms)")
            if io.robot_error:
                raise SafetyStop(f"{io.name}: {io.robot_error}")
            if en and io.controller_state != "active":
                raise SafetyStop(f"{io.name}: {io.controller} is '{io.controller_state}'")
        skew = abs(self.io[0].stamp - self.io[1].stamp)
        self.stats["max_skew"] = max(self.stats["max_skew"], skew)
        if skew > self.max_skew:
            raise SafetyStop(f"joint-state stamps differ by {skew * 1000:.1f} ms between the arms")

    def _step(self):
        if self.done:
            return
        now = time.monotonic()
        dt = min(max(now - self.t_last, 0.0), 3.0 / self.rate)
        self.t_last = now
        st = self.stats
        st["ticks"] += 1
        st["max_dt"] = max(st["max_dt"], dt)
        if now - self.t_ctrl > self.ctrl_period:
            self.t_ctrl = now
            for io, en in zip(self.io, self.enabled):
                if en:
                    io.request_controller_state()
        try:
            self._check_inputs(now)
            qs = [io.q.copy() for io in self.io]
            qds, s = self.core.step(qs, dt)
        except SafetyStop as e:
            return self._abort(str(e))
        for io, qd, en in zip(self.io, qds, self.enabled):     # same tick, back to back
            if en:
                io.send(qd)
        self._record(qs, s, now)
        if s.finished:
            self._finish()

    def _record(self, qs, s, now):
        st, log = self.stats, self.get_logger()
        for i in range(2):
            st["max_ep"][i] = max(st["max_ep"][i], float(s.pos_err[i]))
            st["max_er"][i] = max(st["max_er"][i], float(s.rot_err[i]))
        st["min_clear"] = min(st["min_clear"], s.clearance)
        _, world = self.core.measured(qs)
        if s.leg != self.leg_seen and s.leg >= 0:
            if self.leg_seen >= 0:
                log.info(f"    done ({self._arrival_text(self.leg_seen)})")
                log.info(f"[{s.leg + 1}/{len(self.legs)}] {s.label}")
            self.leg_seen, self.leg_t0 = s.leg, now
        if s.leg >= 0 and self.mode != "spatial":
            # measured progress along each arm's path: how far apart the arms are in time
            prog = []
            for i in range(2):
                if not self.enabled[i]:
                    continue
                p_s = self.core.start_poses[i][0]
                goal = self.legs[s.leg].offsets[i][0]
                prev = self.legs[s.leg - 1].offsets[i][0] if s.leg > 0 else np.zeros(3)
                d = goal - prev
                if np.linalg.norm(d) > 1e-6:
                    prog.append(float(np.dot(world[i][0] - p_s - prev, d) / np.dot(d, d)))
            if len(prog) == 2:
                st["max_desync"] = max(st["max_desync"], abs(prog[0] - prog[1]))
            arr = self.arrive.setdefault(s.leg, [None, None])
            for i in range(2):
                if arr[i] is None and self.enabled[i] and s.phase[i] >= 1.0:
                    arr[i] = now - self.leg_t0
        if self.mode == "spatial":
            dT = inv_T(self.T_rel0) @ self._rel(world)
            st["max_rel_p"] = max(st["max_rel_p"], float(np.linalg.norm(dT[:3, 3])))
            st["max_rel_r"] = max(st["max_rel_r"], float(np.linalg.norm(rot_to_rotvec(dT[:3, :3]))))
        if now - self.t_log > 1.0:
            self.t_log = now
            log.info(f"    phase {np.round(s.phase, 2).tolist()}  speed x{np.round(s.speed_scale, 2).tolist()}  "
                     f"err L {s.pos_err[0] * 1000:.1f} mm  R {s.pos_err[1] * 1000:.1f} mm  "
                     f"clearance {s.clearance * 100:.0f} cm")

    def _arrival_text(self, leg):
        if self.mode == "spatial":
            return "object at goal"
        arr = self.arrive.get(leg, [None, None])
        parts = [f"{n} arrived {t:.2f} s" for n, t in zip(bimanual_config.ARM_NAMES, arr) if t is not None]
        if all(t is not None for t in arr):
            parts.append(f"difference {abs(arr[0] - arr[1]) * 1000:.0f} ms")
        return ", ".join(parts) or "no motion"

    # ------------------------------------------------------------------ end
    def _summary(self):
        st = self.stats
        lines = [f"max tracking error: left {st['max_ep'][0] * 1000:.1f} mm / {math.degrees(st['max_er'][0]):.2f} deg, "
                 f"right {st['max_ep'][1] * 1000:.1f} mm / {math.degrees(st['max_er'][1]):.2f} deg",
                 f"min arm clearance {st['min_clear'] * 100:.1f} cm; max tick {st['max_dt'] * 1000:.1f} ms; "
                 f"max inter-arm joint-state skew {st['max_skew'] * 1000:.1f} ms"]
        if self.mode == "spatial":
            lines.append(f"spatial: EE-to-EE relative pose held within {st['max_rel_p'] * 1000:.1f} mm / "
                         f"{math.degrees(st['max_rel_r']):.2f} deg")
        elif all(self.enabled):
            lines.append(f"sync: max measured progress difference {st['max_desync'] * 100:.1f} % of the path")
        return lines

    def _finish(self):
        self.stop_robots()
        self.done = True
        self.result = "completed"
        log = self.get_logger()
        log.info(f"    done ({self._arrival_text(self.leg_seen)})")
        log.info("Test complete.")
        for line in self._summary():
            log.info("  " + line)

    def _abort(self, why):
        self.stop_robots()
        self.done = True
        self.result = f"aborted: {why}"
        self.get_logger().error(f"ABORT: {why}. Stop sent to both arms.")
        for line in self._summary():
            self.get_logger().info("  " + line)

    def stop_robots(self):
        if not rclpy.ok():
            return
        for _ in range(5):
            for io, en in zip(self.io, self.enabled):
                if en:
                    io.stop()
            time.sleep(0.01)

    def run(self):
        self.setup()
        while rclpy.ok() and not self.done:
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    # Own SIGINT handling, so Ctrl-C still reaches stop_robots() with the context alive.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = BimanualDlsTest()
    except ValueError as e:
        print(f"[bimanual_dls_test] {e}")
        rclpy.try_shutdown()
        raise SystemExit(1)
    code = 0
    try:
        node.run()
        code = 0 if node.result == "completed" else 1
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl-C: stopping both arms")
        code = 130
    except (RuntimeError, ValueError) as e:
        node.get_logger().error(str(e))
        code = 1
    finally:
        node.stop_robots()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
