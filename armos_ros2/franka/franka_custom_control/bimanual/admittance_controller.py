#!/usr/bin/python3
"""Hybrid Cartesian admittance for the real FR3, on top of crisp's cartesian_controller.

Same control law as armos_control/control/bimanual/cartesian_admittance.py; only the robot
I/O differs (Franka / crisp topics instead of ArmosTelemetry / ArmosCartControl).

Topics (relative, so they follow the robot namespace):
  Subscriptions:
    current_pose                    PoseStamped     crisp pose_broadcaster: the TCP
                                                    (crisp's end_effector_frame) in `base`
    franka_robot_state_broadcaster/external_wrench_in_base_frame
                                    WrenchStamped   Franka's O_F_ext_hat_K
    franka_robot_state_broadcaster/current_pose
                                    PoseStamped     Franka's O_T_EE: the point that torque is
                                                    measured about
    admittance/target_pose          PoseStamped     frame `base`
    admittance/target_wrench        WrenchStamped   TCP frame (frame_id = tcp_frame or empty);
                                                    NOT crisp's `target_wrench`, which is a
                                                    torque feed-forward
    admittance/control_mode         UInt8MultiArray TCP axes
  Publishers:
    target_pose                     PoseStamped     to crisp cartesian_controller (base frame)
    admittance/wrench               WrenchStamped   tared + filtered wrench used by the law,
                                                    TCP frame
  Service:
    ~/tare                          std_srvs/Trigger  re-zero the wrench (all axes in pose mode,
                                                      robot untouched)

control_mode.data is six values in [x, y, z, roll, pitch, yaw] order, about the TCP axes:
  1 = pose-regulated axis (virtual spring enabled)
  0 = force-regulated axis (virtual spring disabled; force error drives motion)

Per axis, with x_v / v the virtual (admittance) pose and velocity:
  pose axis:   M dv/dt = -K (x_v - x_d) - D v
  force axis:  M dv/dt = (F_des - F) - D_force v        -> at rest F = F_des
Damping is integrated implicitly so the heavy force-axis damping stays stable. x_v is published
as crisp's target_pose; crisp's impedance (k_pos ~500 N/m) closes the loop on the real arm.

Frames: the TCP frame is crisp's end_effector_frame (fr3_hand_tcp with the gripper loaded,
fr3_link8 without), taken from the measured current_pose. The wrench, target_wrench, the
control_mode axes and the virtual spring / damper all act along the TCP axes, so e.g. mode
[1, 1, 0, 1, 1, 1] is compliant along the tool's z wherever it points. The target pose is
still an absolute pose in `base`; its error is expressed in TCP axes before the spring acts.
tcp_frame (default auto: read end_effector_frame from pose_broadcaster) only names the frame
for message headers.

Wrench:
  - Franka estimates the external wrench from the joint torques and already removes the
    configured end-effector load (set the gripper/payload load in Desk / franka_bringup), so
    there is no payload gravity model here.
  - Zero calibration (tare): at start-up the bias is averaged over tare_samples readings with
    the robot holding still and nobody touching it. The controller publishes nothing until the
    tare is done. If the wrench std during the tare exceeds wrench.tare_max_std (someone
    touched the arm, or it moved), the tare restarts.
  - The tare and filter run on Franka's base-frame wrench (gravity errors are constant there).
    The torque is then moved from Franka's EE point (O_T_EE, the Desk end effector) to the TCP
    and the wrench is rotated into TCP axes. The moment shift makes the torque correct even if
    the Desk end effector and crisp's end_effector_frame differ (e.g. hand configured in Desk
    but launched without load_gripper); it assumes Franka's stiffness frame K is at EE (the
    default).
  - Convention, as in armos: the wrench the robot exerts ON THE ENVIRONMENT. target_wrench
    uses the same convention: pushing along the tool's approach axis (+z for the Franka hand)
    with 5 N is force.z = +5. O_F_ext_hat_K is taken to follow it (wrench.sign = +1); check by
    pushing the fingertips back towards the flange: admittance/wrench force.z must go
    POSITIVE (the robot pushes back on your hand). If it goes negative, set wrench.sign to -1.

Real-robot additions over the armos node (armos runs in sim):
  - force-error deadband (wrench.force_deadband): Franka's estimate drifts by ~1 N; without
    it a force axis with a 0 N target creeps at offset / D_force.
  - force-target timeout (force_target_timeout): with any force axis active and no
    target_wrench for this long, every axis goes back to pose mode holding the measured pose,
    so a crashed client cannot leave the arm pushing. 0 disables it (armos behaviour).
  - the virtual pose may lead the measured pose by at most limits.max_deviation (anti-windup).
"""

import math
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, WrenchStamped
from rcl_interfaces.srv import GetParameters
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import UInt8MultiArray
from std_srvs.srv import Trigger


# ---------------------------------------------------------------- SO(3) helpers
# returns a rotation matrix given a quat
def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])

# returns quat given rotation matrix
def rot_to_quat(R):
    """Rotation matrix -> unit quaternion (x, y, z, w)."""
    t = np.trace(R)
    if t > 0.0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)

# returns the vector from the rotation matrix 
def rot_to_rotvec(R):
    """Stable SO(3) logarithm map; returns axis-angle rotation vector."""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = math.acos(float(cos_theta))

    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

    if abs(math.pi - theta) < 1e-5:
        # Near pi, use the symmetric part to estimate the rotation axis.
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(A), 0.0))
        idx = int(np.argmax(axis))
        if axis[idx] < 1e-8:
            return np.zeros(3)
        if idx == 0:
            axis[1] = math.copysign(axis[1], R[0, 1] + R[1, 0])
            axis[2] = math.copysign(axis[2], R[0, 2] + R[2, 0])
        elif idx == 1:
            axis[0] = math.copysign(axis[0], R[0, 1] + R[1, 0])
            axis[2] = math.copysign(axis[2], R[1, 2] + R[2, 1])
        else:
            axis[0] = math.copysign(axis[0], R[0, 2] + R[2, 0])
            axis[1] = math.copysign(axis[1], R[1, 2] + R[2, 1])
        norm = np.linalg.norm(axis)
        return theta * axis / norm if norm > 1e-8 else np.zeros(3)

    skew_vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return theta / (2.0 * math.sin(theta)) * skew_vec


def rotvec_to_rot(rotvec):
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        x, y, z = rotvec
        return np.array([[1.0, -z, y], [z, 1.0, -x], [-y, x, 1.0]])
    x, y, z = rotvec / angle
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def limit_vector_norm(v, max_norm):
    norm = float(np.linalg.norm(v))
    if norm > max_norm > 0.0:
        return v * (max_norm / norm)
    return v


def deadband(v, band):
    """Per component: zero inside +-band, shifted by band outside."""
    return np.sign(v) * np.maximum(np.abs(v) - band, 0.0)


class AdmittanceControllerNode(Node):

    def __init__(self):
        super().__init__('admittance_controller')
        p = self.declare_parameter

        self.topic_current = p('topics.current_pose', 'current_pose').value
        self.topic_wrench = p('topics.external_wrench',
                              'franka_robot_state_broadcaster/external_wrench_in_base_frame').value
        self.topic_target_pose = p('topics.target_pose', 'admittance/target_pose').value
        self.topic_target_wrench = p('topics.target_wrench', 'admittance/target_wrench').value
        self.topic_mode = p('topics.control_mode', 'admittance/control_mode').value
        self.topic_command = p('topics.command', 'target_pose').value
        self.topic_wrench_out = p('topics.wrench_out', 'admittance/wrench').value
        # Franka's O_T_EE: the point O_F_ext_hat_K's torque is about. Empty: no moment shift.
        self.topic_wrench_point = p('topics.wrench_point_pose',
                                    'franka_robot_state_broadcaster/current_pose').value
        self.base_frame = p('base_frame', 'base').value
        self.tcp_frame = p('tcp_frame', 'auto').value
        pose_broadcaster = p('pose_broadcaster', 'pose_broadcaster').value
        rate_hz = float(p('control_rate_hz', 250.0).value)
        if rate_hz <= 0.0:
            raise ValueError('control_rate_hz must be positive')
        self.nominal_dt = 1.0 / rate_hz

        # Wrench: sign, tare, filter.
        self.wrench_sign = float(p('wrench.sign', 1.0).value)
        self.tare_samples = int(p('wrench.tare_samples', 500).value)          # 2 s at 250 Hz
        self.tare_max_std = np.array(p('wrench.tare_max_std', [1.0, 0.15]).value)
        self.wrench_filter_hz = float(p('wrench.filter_hz', 15.0).value)
        self.force_deadband = np.array(p('wrench.force_deadband', [0.5, 0.05]).value)
        self.wrench_timeout = float(p('wrench.timeout', 0.1).value)

        # Virtual dynamics [x, y, z, rx, ry, rz] (armos defaults); tune for the real robot.
        self.mass_diag = np.array(p('mass', [2.5, 2.5, 2.5, 0.25, 0.25, 0.25]).value)
        # Pose axes only filter the target (no force input): K 4000 / D 200 with M 2.5 is
        # critically damped at ~6.4 Hz, so a 1 mm spiral ring (v 0.01 m/s, 1.6 Hz) keeps ~94 %
        # of its radius (K 1000, ~3 Hz, shrank it to ~80 % with a 50 deg lag). Rotation K 40 / D 6
        # with M 0.25: ~2 Hz (was K 10: ~1 Hz).
        self.K_diag = np.array(p('stiffness', [4000.0, 4000.0, 4000.0, 40.0, 40.0, 40.0]).value)
        self.D_diag = np.array(p('damping', [200.0, 200.0, 200.0, 6.0, 6.0, 6.0]).value)
        # Damping on force-regulated axes. Free-space approach speed is F_target / D_force
        # (5 N -> ~8 mm/s). On the FR3 the contact is in series with crisp's impedance
        # (~500 N/m), so the force loop is much softer than the armos sim's ~1e4 N/m contact.
        self.D_force_diag = np.array(
            p('damping_force', [100.0, 100.0, 100.0, 5.0, 5.0, 5.0]).value)

        # Conservative command limits; tune to robot/task.
        self.max_lin_vel, self.max_ang_vel = p('limits.max_vel', [0.05, 0.25]).value
        self.max_lin_acc, self.max_ang_acc = p('limits.max_acc', [1.0, 1.0]).value
        # Force-axis speed cap: bounds the touch-down force spike for any target force.
        self.max_force_lin_vel, self.max_force_ang_vel = p('limits.max_force_vel',
                                                           [0.05, 0.3]).value
        self.max_force, self.max_torque = p('limits.max_wrench', [20.0, 3.0]).value
        self.max_dev_pos, self.max_dev_rot = p('limits.max_deviation', [0.05, 0.3]).value
        self.pose_timeout = float(p('pose_timeout', 0.1).value)
        self.force_target_timeout = float(p('force_target_timeout', 1.0).value)

        mode0 = list(p('initial_control_mode', [1, 1, 1, 1, 1, 1]).value)
        if len(mode0) != 6 or any(int(v) not in (0, 1) for v in mode0):
            raise ValueError('initial_control_mode must be six 0/1 values')
        self.pose_mode = np.asarray(mode0, dtype=float)

        # measured state
        self.curr_pos = None
        self.curr_R = None
        self.pose_time = -math.inf
        self.wrench_point = None         # Franka's EE position (torque reference), base frame
        self.wrench_point_time = -math.inf
        self._wrench_point_logged = False
        self._wrench_base = None         # tared, filtered, base frame, about the Franka EE
        self.curr_wrench = None          # same, about the TCP, in TCP axes (used by the law)
        self.wrench_time = -math.inf
        self._last_wrench_stamp = None
        self._tare_buffer = []
        self.sensor_bias = None          # base frame, from tare
        # targets
        self.des_pos = None
        self.des_R = None
        self.target_pose_received = False
        self.des_wrench = np.zeros(6)
        self.des_wrench_time = -math.inf
        # virtual admittance state
        self.virtual_pos = None
        self.virtual_R = None
        self.virtual_vel = np.zeros(6)
        self.last_update_time = None
        self._stale_logged = False

        self.cmd_pub = self.create_publisher(PoseStamped, self.topic_command, 10)
        self.wrench_pub = self.create_publisher(WrenchStamped, self.topic_wrench_out, 10)
        self.create_subscription(PoseStamped, self.topic_current, self._on_pose,
                                 qos_profile_sensor_data)
        self.create_subscription(WrenchStamped, self.topic_wrench, self._on_wrench,
                                 qos_profile_sensor_data)
        if self.topic_wrench_point:
            self.create_subscription(PoseStamped, self.topic_wrench_point,
                                     self._on_wrench_point, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, self.topic_target_pose, self._on_target_pose, 10)
        self.create_subscription(WrenchStamped, self.topic_target_wrench,
                                 self._on_target_wrench, 10)
        self.create_subscription(UInt8MultiArray, self.topic_mode, self._on_control_mode, 10)
        self.create_service(Trigger, '~/tare', self._on_tare)
        self.timer = self.create_timer(self.nominal_dt, self.admittance_control)

        if self.tcp_frame == 'auto':
            # Name the TCP after crisp's end_effector_frame; until known, headers stay empty.
            self.tcp_frame = ''
            self._ee_client = self.create_client(GetParameters,
                                                 f'{pose_broadcaster}/get_parameters')
            self._ee_pending = False
            self._ee_timer = self.create_timer(1.0, self._query_tcp_frame)

        self.get_logger().info(
            f'waiting for {self.topic_current} and {self.topic_wrench}. '
            'DO NOT TOUCH THE ROBOT: zeroing the wrench.')

    # ------------------------------------------------------------------ callbacks
    def _on_pose(self, msg: PoseStamped):
        q, o = msg.pose.position, msg.pose.orientation
        pos = np.array([q.x, q.y, q.z])
        quat = np.array([o.x, o.y, o.z, o.w])
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))) or \
                np.linalg.norm(quat) < 1e-8:
            self.get_logger().warning('Ignoring non-finite current pose.',
                                      throttle_duration_sec=1.0)
            return
        self.curr_pos = pos
        self.curr_R = quat_to_rot(*quat)
        self.pose_time = time.monotonic()

    def _query_tcp_frame(self):
        if self._ee_pending:
            return
        if not self._ee_client.service_is_ready():
            self.get_logger().warning(
                f'{self._ee_client.srv_name} not available: cannot name the TCP frame '
                '(set the tcp_frame parameter)', throttle_duration_sec=10.0)
            return
        self._ee_pending = True

        def done(future):
            self._ee_pending = False
            try:
                values = future.result().values
            except Exception as exc:  # noqa: BLE001 - retried by the timer
                self.get_logger().warning(f'reading end_effector_frame failed: {exc}')
                return
            if values and values[0].string_value:
                self.tcp_frame = values[0].string_value
                self._ee_timer.cancel()
                self.get_logger().info(f"TCP frame: '{self.tcp_frame}' (crisp end_effector_frame)")
        self._ee_client.call_async(
            GetParameters.Request(names=['end_effector_frame'])).add_done_callback(done)

    def _on_wrench_point(self, msg: PoseStamped):
        q = msg.pose.position
        pos = np.array([q.x, q.y, q.z])
        if np.all(np.isfinite(pos)):
            self.wrench_point = pos
            self.wrench_point_time = time.monotonic()

    def _to_tcp(self, wrench_base):
        """Base-frame wrench about Franka's EE point -> TCP axes, torque about the TCP."""
        f, t = wrench_base[:3], wrench_base[3:]
        if time.monotonic() - self.wrench_point_time < self.pose_timeout:
            # Moment transport: t_tcp = t_EE + (p_EE - p_tcp) x f.
            r = self.wrench_point - self.curr_pos
            t = t + np.cross(r, f)
            if not self._wrench_point_logged:
                self._wrench_point_logged = True
                self.get_logger().info(
                    f'Franka EE point is {np.linalg.norm(r) * 1000:.0f} mm from the TCP '
                    f'(base {np.round(r, 4).tolist()}): torque moved to the TCP')
        elif self.topic_wrench_point:
            self.get_logger().warning(
                f'no {self.topic_wrench_point}: torque NOT moved to the TCP',
                throttle_duration_sec=5.0)
        R_T = self.curr_R.T
        return np.concatenate((R_T @ f, R_T @ t))

    def _on_wrench(self, msg: WrenchStamped):
        f, t = msg.wrench.force, msg.wrench.torque
        raw = self.wrench_sign * np.array([f.x, f.y, f.z, t.x, t.y, t.z])
        if not np.all(np.isfinite(raw)):
            self.get_logger().warning('Ignoring non-finite wrench.', throttle_duration_sec=1.0)
            return
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

        # Tare: average the bias while the robot holds still, untouched.
        if self.sensor_bias is None:
            self._tare_buffer.append(raw)
            if len(self._tare_buffer) < max(1, self.tare_samples):
                return
            buf = np.asarray(self._tare_buffer)
            self._tare_buffer = []
            std = buf.std(axis=0)
            if std[:3].max() > self.tare_max_std[0] or std[3:].max() > self.tare_max_std[1]:
                self.get_logger().warning(
                    f'wrench varied during the tare (std F {std[:3].max():.2f} N, '
                    f'T {std[3:].max():.3f} Nm): robot touched or moving? retrying')
                return
            self.sensor_bias = buf.mean(axis=0)
            self._wrench_base = None
            self.curr_wrench = None
            self._last_wrench_stamp = None
            self.get_logger().info(
                f'Wrench tare done: bias F={np.round(self.sensor_bias[:3], 3)} N, '
                f'T={np.round(self.sensor_bias[3:], 4)} Nm (base frame)')
            return

        compensated = raw - self.sensor_bias

        # First-order low-pass on the tared wrench.
        dt = self.nominal_dt
        if self._last_wrench_stamp is not None and stamp > self._last_wrench_stamp:
            dt = min(stamp - self._last_wrench_stamp, 0.1)
        self._last_wrench_stamp = stamp
        if self._wrench_base is None or self.wrench_filter_hz <= 0.0:
            filtered = compensated
        else:
            alpha = 1.0 - math.exp(-2.0 * math.pi * self.wrench_filter_hz * dt)
            filtered = self._wrench_base + alpha * (compensated - self._wrench_base)
        self._wrench_base = filtered
        if self.curr_pos is None:
            return   # no TCP pose yet to express the wrench in
        self.curr_wrench = self._to_tcp(filtered)
        self.wrench_time = time.monotonic()

        out = WrenchStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.tcp_frame
        w = out.wrench
        w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z = map(
            float, self.curr_wrench)
        self.wrench_pub.publish(out)

    def _frame_ok(self, msg, what, frame):
        if msg.header.frame_id and msg.header.frame_id != frame:
            self.get_logger().warning(
                f"{what} frame '{msg.header.frame_id}' != '{frame or 'TCP (name unknown yet)'}'"
                ', ignored', throttle_duration_sec=2.0)
            return False
        return True

    def _on_target_pose(self, msg: PoseStamped):
        if not self._frame_ok(msg, 'target pose', self.base_frame):
            return
        q, o = msg.pose.position, msg.pose.orientation
        pos = np.array([q.x, q.y, q.z])
        quat = np.array([o.x, o.y, o.z, o.w])
        if np.linalg.norm(quat) < 1e-8 or not (np.all(np.isfinite(quat)) and
                                                 np.all(np.isfinite(pos))):
            self.get_logger().warning('Ignoring invalid target pose.')
            return
        self.des_pos = pos
        self.des_R = quat_to_rot(*quat)
        self.target_pose_received = True
        # Do not teleport the virtual state when a new target arrives: the controller drives
        # the virtual pose toward it on pose-regulated axes.
    
    def _on_target_wrench(self, msg: WrenchStamped):
        if not self._frame_ok(msg, 'target wrench', self.tcp_frame):
            return
        f, t = msg.wrench.force, msg.wrench.torque
        wrench = np.array([f.x, f.y, f.z, t.x, t.y, t.z], dtype=float)
        if not np.all(np.isfinite(wrench)):
            self.get_logger().warning('Ignoring non-finite target wrench.')
            return
        # Limit requested wrench to conservative bounds.
        wrench[:3] = limit_vector_norm(wrench[:3], self.max_force)
        wrench[3:] = limit_vector_norm(wrench[3:], self.max_torque)
        self.des_wrench = wrench
        self.des_wrench_time = time.monotonic()

    def _on_control_mode(self, msg: UInt8MultiArray):
        if len(msg.data) != 6 or any(int(v) not in (0, 1) for v in msg.data):
            self.get_logger().warning(
                'Control mode must contain exactly six 0/1 values '
                'in [x,y,z,roll,pitch,yaw] order; 1=pose, 0=force.')
            return
        mode = np.asarray(msg.data, dtype=float)
        if np.array_equal(mode, self.pose_mode):
            return   # clients may republish the mask every cycle
        if np.any(mode == 0) and not np.any(self.pose_mode == 0):
            # Entering force mode starts the force-target timeout from now.
            self.des_wrench_time = time.monotonic()
        self.pose_mode = mode
        # Preserve the virtual state; resetting it can create a discontinuity.
        self.get_logger().info(f'Updated pose/force axis mask: {list(msg.data)}')

    # zero ft sensor
    def _on_tare(self, request, response):
        if np.any(self.pose_mode == 0):
            response.success = False
            response.message = 'switch every axis to pose mode (1) before taring'
            return response
        self.sensor_bias = None
        self._tare_buffer = []
        self._wrench_base = None
        self.curr_wrench = None
        self.virtual_vel[:] = 0.0
        response.success = True
        response.message = 'taring: do not touch the robot'
        self.get_logger().info('Re-taring the wrench. DO NOT TOUCH THE ROBOT.')
        return response

    # ------------------------------------------------------------------ control loop
    def _hold(self):
        """Stop the virtual motion and keep commanding the virtual pose."""
        self.virtual_vel[:] = 0.0
        self.last_update_time = time.monotonic()
        if self.virtual_pos is not None:
            self._publish_pose(self.virtual_pos, self.virtual_R)

    def admittance_control(self):
        if self.curr_pos is None or self.sensor_bias is None or self.curr_wrench is None:
            return   # waiting for data or taring: publish nothing, crisp holds its target
        now = time.monotonic()

        # Safe default: initialize the virtual and target pose at the measured pose.
        if self.virtual_pos is None:
            self.virtual_pos, self.virtual_R = self.curr_pos.copy(), self.curr_R.copy()
            self.virtual_vel[:] = 0.0
            if not self.target_pose_received:
                self.des_pos, self.des_R = self.curr_pos.copy(), self.curr_R.copy()
                self.get_logger().info('Initialized target pose from the measured pose.')
            else:
                self.get_logger().info('Initialized virtual pose; keeping received target pose.')
            self.get_logger().info(
                f'Hybrid admittance running. Pose: {self.topic_target_pose}; wrench: '
                f'{self.topic_target_wrench}; mode: {self.topic_mode} '
                f'(now {self.pose_mode.astype(int).tolist()}).')
            self._publish_pose(self.virtual_pos, self.virtual_R)
            self.last_update_time = now
            return

        if now - self.pose_time > self.pose_timeout or now - self.wrench_time > self.wrench_timeout:
            if not self._stale_logged:
                self.get_logger().warning('Pose / wrench stale; holding last commanded pose.')
                self._stale_logged = True
            self._hold()
            return
        if self._stale_logged:
            self.get_logger().info('Pose / wrench back.')
            self._stale_logged = False

        force_mode = 1.0 - self.pose_mode
        if (self.force_target_timeout > 0.0 and np.any(force_mode > 0.5) and
                now - self.des_wrench_time > self.force_target_timeout):
            self.get_logger().warning(
                f'no {self.topic_target_wrench} for {self.force_target_timeout:.1f} s with a '
                'force axis active: all axes back to pose mode, holding the measured pose')
            self.pose_mode = np.ones(6)
            self.des_wrench = np.zeros(6)
            self.des_pos, self.des_R = self.curr_pos.copy(), self.curr_R.copy()
            force_mode = np.zeros(6)

        dt = now - self.last_update_time if self.last_update_time is not None else self.nominal_dt
        self.last_update_time = now
        # Guard against timer jitter / long pauses.
        dt = float(np.clip(dt, 0.001, 0.02))

        # Everything below acts along the TCP axes: R_T maps base vectors into them.
        # virtual_vel is stored in base coordinates (integration, limits) and rotated here.
        R_T = self.curr_R.T
        pose_error = np.concatenate((R_T @ (self.virtual_pos - self.des_pos),
                                     R_T @ rot_to_rotvec(self.virtual_R @ self.des_R.T)))
        vel = np.concatenate((R_T @ self.virtual_vel[:3], R_T @ self.virtual_vel[3:]))

        # Mode mask: 1=pose axis, 0=force axis. Pose axes get a virtual spring; force axes get
        # force-error input, so force error never competes with a pose objective.
        K_active = self.pose_mode * self.K_diag
        D_active = self.pose_mode * self.D_diag + force_mode * self.D_force_diag

        wrench_error = self.des_wrench - self.curr_wrench
        wrench_error = np.concatenate((deadband(wrench_error[:3], self.force_deadband[0]),
                                       deadband(wrench_error[3:], self.force_deadband[1])))
        generalized_input = force_mode * wrench_error - K_active * pose_error

        # M dv/dt = input - D v, damping integrated implicitly.
        new_vel = ((self.mass_diag * vel + dt * generalized_input)
                   / (self.mass_diag + dt * D_active))
        dv = new_vel - vel

        # Acceleration limits on pose axes only (translation / rotation separately); force
        # axes must be able to brake on contact.
        for sl, max_acc in ((slice(0, 3), self.max_lin_acc), (slice(3, 6), self.max_ang_acc)):
            pose_part = self.pose_mode[sl] * dv[sl]
            dv[sl] = force_mode[sl] * dv[sl] + limit_vector_norm(pose_part, max_acc * dt)

        vel += dv
        vel[:3] = limit_vector_norm(vel[:3], self.max_lin_vel)
        vel[3:] = limit_vector_norm(vel[3:], self.max_ang_vel)
        force_cap = np.array([self.max_force_lin_vel] * 3 + [self.max_force_ang_vel] * 3)
        vel = np.where(force_mode > 0.5, np.clip(vel, -force_cap, force_cap), vel)
        self.virtual_vel = np.concatenate((self.curr_R @ vel[:3], self.curr_R @ vel[3:]))

        # Integrate in base coordinates: velocity -> virtual pose.
        new_pos = self.virtual_pos + self.virtual_vel[:3] * dt
        R_next = rotvec_to_rot(self.virtual_vel[3:] * dt) @ self.virtual_R
        R_next = quat_to_rot(*rot_to_quat(R_next))       # re-orthonormalize

        if not (np.all(np.isfinite(new_pos)) and np.all(np.isfinite(R_next))):
            self.get_logger().error('Non-finite command detected; holding last good pose.')
            self._hold()
            return
        self.virtual_pos, self.virtual_R = new_pos, R_next
        self._limit_deviation()
        self._publish_pose(self.virtual_pos, self.virtual_R)

    def _limit_deviation(self):
        """Keep the virtual pose within max_deviation of the measured pose (anti-windup)."""
        d = self.virtual_pos - self.curr_pos
        n = float(np.linalg.norm(d))
        if n > self.max_dev_pos:
            u = d / n
            self.virtual_pos = self.curr_pos + u * self.max_dev_pos
            if self.virtual_vel[:3] @ u > 0.0:   # drop the velocity pushing further away
                self.virtual_vel[:3] -= (self.virtual_vel[:3] @ u) * u
        r = rot_to_rotvec(self.virtual_R @ self.curr_R.T)
        a = float(np.linalg.norm(r))
        if a > self.max_dev_rot:
            u = r / a
            self.virtual_R = rotvec_to_rot(u * self.max_dev_rot) @ self.curr_R
            if self.virtual_vel[3:] @ u > 0.0:
                self.virtual_vel[3:] -= (self.virtual_vel[3:] @ u) * u

    def _publish_pose(self, pos, R):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, pos)
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = map(float, rot_to_quat(R))
        self.cmd_pub.publish(msg)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    # Own signal handling: rclpy's handler would shut the context down first, and the final
    # hold-pose command below could then not be published.
    signal.signal(signal.SIGTERM, _raise_interrupt)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = AdmittanceControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Hold the measured pose on shutdown so no push is left behind (crisp keeps its last
        # target).
        try:
            if node.curr_pos is not None and node.virtual_pos is not None:
                node._publish_pose(node.curr_pos, node.curr_R)
                node.get_logger().info('shutdown: commanded the measured pose')
        except Exception as e:
            node.get_logger().error(f'shutdown: could not command the measured pose ({e})')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
