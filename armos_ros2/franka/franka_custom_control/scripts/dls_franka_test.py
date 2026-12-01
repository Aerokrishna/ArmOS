#!/usr/bin/python3
"""DLS joint-velocity test for the FR3: +-10 cm along x, y, z and +-10 deg about x, y, z.

Drives the TCP through a fixed test pattern with damped-least-squares differential IK and
streams the joint velocities to franka_custom_control's joint_velocity_controller.

For every axis in `axes` (default x, y, z, rx, ry, rz) the TCP goes
    start -> +offset -> start -> -offset -> start
with a quintic (minimum-jerk) profile of `move_time` s per leg and `hold_time` s at each end.
Offsets are `translation` [m] for x/y/z and `rotation_deg` [deg] for rx/ry/rz, about the TCP
point. `frame` picks the axes: `base` (robot base axes) or `tool` (TCP axes at the start pose).

Control law (every 1 / `rate` s):
    v     = v_ff + kp_pos * (p_d - p)                    [m/s]   base frame
    w     = w_ff + kp_rot * log(R_d R^T)                 [rad/s] base frame
    q_dot = J^T (J J^T + damping^2 I)^-1 [v; w]          J: LOCAL_WORLD_ALIGNED at the TCP
then q_dot is scaled down uniformly so no joint exceeds `max_joint_vel`.
p, R and J come from Pinocchio on the measured joint positions, with the model built from the
`robot_description` that robot_state_publisher publishes (same URDF as the robot).
The math (pattern, quintic segments, DLS law, limit checks, Pinocchio model) is armos_core's
(`trajectory.profiles`, `control.pose_tracking`, `kinematics.pinocchio_arm`); this file is the ROS node.

Safety:
  - refuses to start unless joint_velocity_controller is active (check_controller: true).
  - preflight: the whole pattern is simulated on the model first (perfect velocity tracking);
    it refuses to start if any joint would come within `joint_limit_margin` of its limit.
  - asks for Enter before moving (confirm: true; pass confirm:=false when not run from a terminal).
  - stops on: tracking error > max_pos_error / max_rot_error_deg, a joint moving into its limit
    margin, joint states older than 0.1 s, or Ctrl-C. Stop = empty command, which the controller
    treats as an explicit zero (it then ramps down with its own accel / jerk limits).

Topics / services (relative, so they follow the robot namespace):
  sub  robot_description                         std_msgs/String (transient local)
  sub  franka/joint_states                       sensor_msgs/JointState (joint_states_topic)
  pub  joint_velocity_controller/commands        std_msgs/Float64MultiArray, 7 x rad/s
  srv  controller_manager/list_controllers

Run (robot up with joint_velocity_controller active, see cartesian_control.launch.py):
  ros2 run franka_custom_control dls_franka_test.py
  ros2 run franka_custom_control dls_franka_test.py --ros-args -p axes:="['z','rz']" \
      -p translation:=0.05 -p frame:=tool
  ros2 run franka_custom_control dls_franka_test.py --ros-args -r __ns:=/left    # namespaced arm
"""

import math
import time

import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from armos_core.control.pose_tracking import (PoseTracker, PoseTrackingCfg, joint_limit_distance,
                                              joint_limit_violation)
from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.so3 import rot_to_rotvec
from armos_core.trajectory.profiles import AXES, axis_pattern


class DlsFrankaTest(Node):

    def __init__(self):
        super().__init__('dls_franka_test')
        p = self.declare_parameter
        self.arm_id = p('arm_id', 'fr3').value
        self.ee_frame = p('ee_frame', 'auto').value            # auto: <arm>_hand_tcp, else _link8
        self.axes = list(p('axes', ['x', 'y', 'z', 'rx', 'ry', 'rz']).value)
        self.frame = p('frame', 'base').value                  # base | tool
        self.translation = p('translation', 0.10).value        # [m]
        self.rotation = math.radians(p('rotation_deg', 10.0).value)
        self.move_time = p('move_time', 4.0).value             # [s] per leg
        self.hold_time = p('hold_time', 1.0).value             # [s] at each end
        self.rate = p('rate', 200.0).value                     # [Hz]
        self.kp_pos = p('kp_pos', 2.0).value                   # [1/s]
        self.kp_rot = p('kp_rot', 2.0).value                   # [1/s]
        self.damping = p('damping', 0.05).value                # DLS lambda
        self.max_lin_vel = p('max_lin_vel', 0.15).value        # [m/s]
        self.max_ang_vel = p('max_ang_vel', 0.6).value         # [rad/s]
        self.max_joint_vel = p('max_joint_vel', 0.6).value     # [rad/s]
        self.max_pos_error = p('max_pos_error', 0.03).value    # [m]
        self.max_rot_error = math.radians(p('max_rot_error_deg', 8.0).value)
        self.joint_limit_margin = p('joint_limit_margin', 0.05).value   # [rad]
        self.confirm = p('confirm', True).value
        self.check_controller = p('check_controller', True).value
        self.controller = p('controller', 'joint_velocity_controller').value
        js_topic = p('joint_states_topic', 'franka/joint_states').value

        bad = [a for a in self.axes if a not in AXES]
        if bad:
            raise ValueError(f'unknown axes {bad}; use any of {list(AXES)}')
        if self.frame not in ('base', 'tool'):
            raise ValueError("frame must be 'base' or 'tool'")

        self.joint_names = [f'{self.arm_id}_joint{i}' for i in range(1, 8)]
        self.urdf = None
        self.q = None
        self.q_stamp = 0.0
        self.arm = None
        self.tracker = PoseTracker(PoseTrackingCfg(
            kp_pos=self.kp_pos, kp_rot=self.kp_rot, max_lin_vel=self.max_lin_vel,
            max_ang_vel=self.max_ang_vel, damping=self.damping, max_joint_vel=self.max_joint_vel))
        self.segments = []
        self.done = False
        self.result = 'not started'

        self.cmd_pub = self.create_publisher(
            Float64MultiArray, f'{self.controller}/commands', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, 'robot_description', self._on_description, latched)
        self.create_subscription(JointState, js_topic, self._on_joints, qos_profile_sensor_data)
        self.idx = None

    # ------------------------------------------------------------------ callbacks
    def _on_description(self, msg):
        self.urdf = msg.data

    def _on_joints(self, msg):
        if self.idx is None:
            try:
                self.idx = [list(msg.name).index(n) for n in self.joint_names]
            except ValueError:
                return                        # e.g. a gripper-only message
        if len(msg.position) < len(msg.name):
            return
        self.q = np.array([msg.position[i] for i in self.idx])
        self.q_stamp = time.monotonic()

    # ------------------------------------------------------------------ setup
    def _spin_until(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while rclpy.ok() and not cond():
            if time.monotonic() > end:
                raise RuntimeError(f'timed out after {timeout:.0f} s waiting for {what}')
            rclpy.spin_once(self, timeout_sec=0.05)

    def _check_controller_active(self):
        cli = self.create_client(ListControllers, 'controller_manager/list_controllers')
        if not cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('controller_manager/list_controllers not available')
        fut = cli.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        if fut.result() is None:
            raise RuntimeError('list_controllers call failed')
        states = {c.name: c.state for c in fut.result().controller}
        state = states.get(self.controller, 'not loaded')
        if state != 'active':
            raise RuntimeError(
                f'{self.controller} is {state}. Activate it, e.g.\n'
                f'  ros2 control switch_controllers --activate {self.controller}\n'
                f'(and deactivate any other command controller). Active now: '
                f'{[n for n, s in states.items() if s == "active"]}')
        self.get_logger().info(f'{self.controller} is active')

    def _build_plan(self, p0, R0):
        """start -> +d -> start -> -d -> start per axis, with holds at each end."""
        return axis_pattern(p0, R0, self.axes, self.frame, self.translation, self.rotation,
                            self.move_time, self.hold_time)

    def _qdot(self, q, p_d, R_d, v_ff, w_ff):
        """DLS joint velocity, plus position / rotation error [m], [rad]."""
        p, R, J = self.arm.fk_jacobian(q)
        return self.tracker.command(q, p, R, J, p_d, R_d, v_ff, w_ff)

    def _limit_violation(self, q, qd):
        """Name of a joint inside its limit margin and still moving towards the limit, or None."""
        j = joint_limit_violation(q, qd, self.arm.q_lo, self.arm.q_hi, self.joint_limit_margin)
        return None if j is None else self.joint_names[j]

    def _preflight(self, q0):
        """Run the pattern on the model with perfect velocity tracking; raise if it is unsafe."""
        dt = 1.0 / self.rate
        q = q0.copy()
        max_ep = max_er = 0.0
        min_margin = np.inf
        for seg in self.segments:
            for t in np.arange(0.0, seg.T, dt):
                qd, ep, er = self._qdot(q, *seg.reference(t))
                max_ep, max_er = max(max_ep, ep), max(max_er, er)
                joint = self._limit_violation(q, qd)
                if joint is not None:
                    raise RuntimeError(f'preflight: {joint} reaches its limit margin during '
                                       f'"{seg.label}". Move the arm to a more central pose '
                                       f'or reduce translation / rotation_deg.')
                q = q + qd * dt
                min_margin = min(min_margin, joint_limit_distance(q, self.arm.q_lo, self.arm.q_hi))
        if max_ep > 0.5 * self.max_pos_error or max_er > 0.5 * self.max_rot_error:
            raise RuntimeError(f'preflight: tracking error {max_ep * 1000:.1f} mm / '
                               f'{math.degrees(max_er):.1f} deg even on the model (joint '
                               'velocity limit or a near-singular pose). Slow down (move_time) '
                               'or change the start pose.')
        self.get_logger().info(
            f'preflight OK: model tracking error <= {max_ep * 1000:.1f} mm / '
            f'{math.degrees(max_er):.2f} deg, closest joint-limit distance '
            f'{math.degrees(min_margin):.1f} deg')

    def setup(self):
        self._spin_until(lambda: self.urdf is not None, 10.0, 'robot_description')
        self._spin_until(lambda: self.q is not None, 10.0, 'joint states')
        ee = self.ee_frame
        if ee in ('', 'auto'):
            ee = f'{self.arm_id}_hand_tcp' if f'"{self.arm_id}_hand_tcp"' in self.urdf \
                else f'{self.arm_id}_link8'
        self.arm = PinocchioArm.from_urdf_xml(self.urdf, self.joint_names, ee)
        if self.check_controller:
            self._check_controller_active()

        q0 = self.q.copy()
        p0, R0, _ = self.arm.fk_jacobian(q0)
        self.segments = self._build_plan(p0, R0)
        total = sum(s.T for s in self.segments)
        self.get_logger().info(
            f'TCP frame {ee}, start position [{p0[0]:.3f} {p0[1]:.3f} {p0[2]:.3f}] m (base). '
            f'Pattern: axes {self.axes} in the {self.frame} frame, +-{self.translation * 100:.0f} cm'
            f' / +-{math.degrees(self.rotation):.0f} deg, {len(self.segments)} segments, '
            f'{total:.0f} s.')
        self._preflight(q0)

        if self.confirm:
            input('\n  Clear the workspace, keep the e-stop in hand. Press Enter to start '
                  '(Ctrl-C to abort)... ')
        # The arm may have drifted while we waited: re-anchor if it moved noticeably.
        self._spin_until(lambda: time.monotonic() - self.q_stamp < 0.05, 2.0, 'fresh joint states')
        p1, R1, _ = self.arm.fk_jacobian(self.q)
        if np.linalg.norm(p1 - p0) > 0.002 or np.linalg.norm(rot_to_rotvec(R1 @ R0.T)) > 0.01:
            raise RuntimeError('the arm moved since the plan was made; run the test again')

        self.seg_i = 0
        self.seg_t0 = time.monotonic()
        self.seg_max = [0.0, 0.0]
        self.total_max = [0.0, 0.0]
        self.get_logger().info(f'[1/{len(self.segments)}] {self.segments[0].label}')
        self.timer = self.create_timer(1.0 / self.rate, self._step)

    # ------------------------------------------------------------------ control loop
    def _step(self):
        if self.done:
            return
        now = time.monotonic()
        if now - self.q_stamp > 0.1:
            return self._abort('joint states are stale (> 0.1 s)')

        t = now - self.seg_t0
        while t >= self.segments[self.seg_i].T:
            seg = self.segments[self.seg_i]
            self.get_logger().info(
                f'    done, max error {self.seg_max[0] * 1000:.1f} mm / '
                f'{math.degrees(self.seg_max[1]):.2f} deg')
            t -= seg.T
            self.seg_t0 += seg.T
            self.seg_i += 1
            self.seg_max = [0.0, 0.0]
            if self.seg_i == len(self.segments):
                return self._finish()
            self.get_logger().info(
                f'[{self.seg_i + 1}/{len(self.segments)}] {self.segments[self.seg_i].label}')

        q = self.q.copy()
        qd, ep, er = self._qdot(q, *self.segments[self.seg_i].reference(t))
        self.seg_max = [max(self.seg_max[0], ep), max(self.seg_max[1], er)]
        self.total_max = [max(self.total_max[0], ep), max(self.total_max[1], er)]
        if ep > self.max_pos_error or er > self.max_rot_error:
            return self._abort(f'tracking error {ep * 1000:.1f} mm / {math.degrees(er):.1f} deg '
                               f'exceeds max_pos_error / max_rot_error_deg')
        joint = self._limit_violation(q, qd)
        if joint is not None:
            return self._abort(f'{joint} is within joint_limit_margin of its limit')
        self.cmd_pub.publish(Float64MultiArray(data=qd.tolist()))

    def _finish(self):
        self.stop_robot()
        self.done = True
        self.result = 'completed'
        self.get_logger().info(
            f'Test complete. Max tracking error over the run: {self.total_max[0] * 1000:.1f} mm'
            f' / {math.degrees(self.total_max[1]):.2f} deg')

    def _abort(self, why):
        self.stop_robot()
        self.done = True
        self.result = f'aborted: {why}'
        self.get_logger().error(f'ABORT: {why}. Stop command sent.')

    def stop_robot(self):
        """Empty command = explicit zero in joint_velocity_controller (ramped by its limits)."""
        if not rclpy.ok():
            return
        for _ in range(5):
            self.cmd_pub.publish(Float64MultiArray())
            time.sleep(0.01)

    def run(self):
        self.setup()
        while rclpy.ok() and not self.done:
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    # Own SIGINT handling, so Ctrl-C still reaches stop_robot() with the context alive.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = DlsFrankaTest()
    except ValueError as e:
        print(f'[dls_franka_test] {e}')
        rclpy.try_shutdown()
        raise SystemExit(1)
    code = 0
    try:
        node.run()
        code = 0 if node.result == 'completed' else 1
    except KeyboardInterrupt:
        node.get_logger().warn('Ctrl-C: stopping the arm')
        code = 130
    except (RuntimeError, ValueError) as e:
        node.get_logger().error(str(e))
        code = 1
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
