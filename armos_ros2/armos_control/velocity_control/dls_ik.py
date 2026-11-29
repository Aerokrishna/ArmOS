#!/usr/bin/env python3
"""Damped least squares (DLS) Cartesian control on franka_custom_control's joint_velocity_controller.

The IK is `armos_core.kinematics.dls.DampedLeastSquares`; this node moves data between ROS and it.
Kinematics (FK + Jacobian) come from Pinocchio, built from the `robot_description` URDF that
robot_state_publisher publishes, so the pose error and the Jacobian use the same model and frames.

Two target inputs, one active at a time: whichever arrived last wins and cancels the other.
  pose mode      target pose -> twist = [kp_lin * e_pos, kp_rot * e_rot] (clamped), held until a new
                 target arrives; inside the tolerances the arm is stopped.
  velocity mode  target twist used as is (clamped); no new twist for twist_timeout -> stop.
Either way q_dot = J#_damped twist + N z with N = I - pinv(J) J (`DampedLeastSquares.solve`), scaled
down as a whole vector to max_joint_vel, and joints near a position limit may not move further
towards it.

Nullspace: N removes the part of z that would move the EE, so z only changes the arm's posture
(e.g. swings the elbow). Where z comes from is the parameter null_objective (settable at runtime with
`ros2 param set /dls_ik null_objective <name>`):
  topic           z streamed on dls_ik/null_vel (zero after null_timeout). null_vel with no live
                  target (idle, or a stale twist) holds the current pose as the pose target, so
                  streaming null_vel alone gives pure self-motion.
  joint_limits    z = null_gain * NullSpaceObjectives.joint_limit_null(q)
  manipulability  z = null_gain * NullSpaceObjectives.manipulability_null(q)
  singularity     z = null_gain * NullSpaceObjectives.singularity_distance_null(q)
  posture         z = null_gain * NullSpaceObjectives.posture_null(q, q_ref) = -null_gain (q - q_ref):
                  holds the joints near q_ref (parameter, default the FR3 home) while the EE moves
  force_max       z = -null_gain * grad log ||a / b||_force_p, a = J^T u, b = tau_max - sign(a) g(q):
                  posture that can push hardest along the direction u before a joint torque saturates
  force_distribution
                  the same with p = 2: spreads the torque of a push along u over the joints
                  (NullSpaceObjectives.force_null; the log makes null_gain unit-free)
  none            z = 0
Force direction u (force_* objectives): force_direction, 3 values (force) or 6 (wrench [f; m]), in
force_frame `base` (fixed in the base frame) or `tool` (EE frame axes, e.g. [0, 0, 1] = push along the
tool z axis wherever the hand points). Torque budget: tau_max (default: the URDF effort limits) minus
gravity g(q) from the URDF model when force_gravity is true. All four are settable at runtime.
The gradient objectives act only while there is a live task (a pose target, or a fresh twist): send
the current pose as the target to optimise the posture in place. |z| is clamped to max_null_vel.
While z is active the pose loop keeps running inside the tolerances, correcting the slow EE drift of
the self-motion.

Topics (relative, so they follow the robot namespace):
  Subscriptions:
    robot_description               String          URDF (robot_state_publisher, transient local)
    franka_robot_state_broadcaster/measured_joint_states
                                    JointState      measured q
    dls_ik/target_pose              PoseStamped     frame `base` (or empty)
    dls_ik/target_twist             TwistStamped    frame `base` (or empty): (v, w) of the EE point
    dls_ik/null_vel                 Float64MultiArray  7 joint velocities z [rad/s], projected into
                                                    the nullspace
  Publishers:
    joint_velocity_controller/commands
                                    Float64MultiArray  7 joint velocities [rad/s]

Errors are in the base frame: e_pos = p_des - p, e_rot = rotation vector of q_des * q^-1.
The ROS-free math (twist law, z, scaling, limit guard) is in velocity_control.clik, shared with
nullspace_experiment.py. print_z: true prints z every control step.
Stale joint states (state_timeout) or no target: zero velocity is published.
"""

import signal

import numpy as np
import pinocchio as pin
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from armos_core.kinematics.dls import DampedLeastSquares, NullSpaceObjectives
from armos_core.math.so3 import quat_normalize
from velocity_control.clik import (FORCE_FRAMES, NULL_OBJECTIVES, clamp_norm, force_direction_world, limit_guard,
                                  null_z, pose_twist, quat_error, scale_joint_vel)

IDLE, POSE, VELOCITY = 'idle', 'pose', 'velocity'


class DlsIk(Node):

    def __init__(self, **kwargs):
        super().__init__('dls_ik', **kwargs)
        p = self.declare_parameter

        self.arm_id = p('arm_id', 'fr3').value
        self.joint_names = [f'{self.arm_id}_joint{i}' for i in range(1, 8)]
        self.base_frame = p('base_frame', 'base').value
        # auto: <arm_id>_hand_tcp if the URDF has a hand, else <arm_id>_link8.
        self.ee_frame = p('ee_frame', 'auto').value
        rate_hz = float(p('control_rate_hz', 250.0).value)

        self.dls = DampedLeastSquares(6, 7, float(p('damping', 0.05).value))
        self.kp_lin = float(p('kp_lin', 2.0).value)                  # [1/s]
        self.kp_rot = float(p('kp_rot', 2.0).value)                  # [1/s]
        self.max_lin_vel = float(p('max_lin_vel', 0.1).value)        # [m/s]
        self.max_ang_vel = float(p('max_ang_vel', 0.5).value)        # [rad/s]
        self.max_joint_vel = float(p('max_joint_vel', 0.5).value)    # [rad/s], whole-vector scale
        self.pos_tol = float(p('pos_tol', 0.001).value)              # [m]
        self.rot_tol = float(p('rot_tol', 0.01).value)               # [rad]
        self.limit_margin = float(p('joint_limit_margin', 0.1).value)  # [rad]
        self.twist_timeout = float(p('twist_timeout', 0.2).value)    # [s]
        self.state_timeout = float(p('state_timeout', 0.1).value)    # [s]
        self.null_timeout = float(p('null_timeout', 0.2).value)      # [s]
        self.max_null_vel = float(p('max_null_vel', 0.3).value)      # [rad/s], |z| clamp
        self.null_objective = p('null_objective', 'topic').value     # see NULL_OBJECTIVES
        self.null_gain = float(p('null_gain', 10.0).value)
        self.q_ref = np.array(p('q_ref', [0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398]).value)
        self.print_z = bool(p('print_z', False).value)
        self.force_direction = self._check_force_direction(p('force_direction', [0.0, 0.0, -1.0]).value)
        self.force_frame = p('force_frame', 'base').value               # base | tool
        self.force_p = float(p('force_p', 8.0).value)                   # p of force_max
        self.force_gravity = bool(p('force_gravity', True).value)       # subtract g(q) from tau_max
        self.tau_max_param = list(p('tau_max', [0.0]).value)            # [N m]; [0.0]: URDF limits
        if self.force_frame not in FORCE_FRAMES:
            raise ValueError(f'force_frame must be one of {FORCE_FRAMES}')
        if self.null_objective not in NULL_OBJECTIVES:
            raise ValueError(f'null_objective must be one of {list(NULL_OBJECTIVES)}')
        self.objectives = None        # NullSpaceObjectives, built with the model
        self._gravity_fn = None
        self.R_w_base = self.R_w_ee = np.eye(3)   # world rotations of base / EE, set by _kinematics
        self.add_on_set_parameters_callback(self._on_set_parameters)

        topic_state = p('topics.joint_states', 'franka_robot_state_broadcaster/measured_joint_states').value
        topic_pose = p('topics.target_pose', 'dls_ik/target_pose').value
        topic_twist = p('topics.target_twist', 'dls_ik/target_twist').value
        topic_null = p('topics.null_vel', 'dls_ik/null_vel').value
        topic_cmd = p('topics.command', 'joint_velocity_controller/commands').value

        self.model = None             # Pinocchio model/data, built from robot_description
        self.q = None
        self.t_state = None
        self.mode = IDLE
        self.p_des = self.q_des = None
        self.twist_des = np.zeros(6)
        self.t_twist = None
        self.z_des = np.zeros(7)
        self.t_null = None
        self._hold_pose = False       # null_vel without a live target: latch the current pose
        self._zero = Float64MultiArray(data=[0.0] * 7)

        self.cmd_pub = self.create_publisher(Float64MultiArray, topic_cmd, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'robot_description', self._on_description, latched)
        self.create_subscription(JointState, topic_state, self._on_joint_state, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, topic_pose, self._on_target_pose, 10)
        self.create_subscription(TwistStamped, topic_twist, self._on_target_twist, 10)
        self.create_subscription(Float64MultiArray, topic_null, self._on_null_vel, 10)
        self.create_timer(1.0 / rate_hz, self._control)

        self.get_logger().info(
            f'dls_ik: {topic_pose} / {topic_twist} (+ {topic_null}) -> {topic_cmd} at {rate_hz:.0f} Hz '
            f'(waiting for robot_description)')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ inputs
    def _on_description(self, msg: String):
        full = pin.buildModelFromXML(msg.data)
        missing = [j for j in self.joint_names if not full.existJointName(j)]
        if missing:
            self.get_logger().error(f'robot_description has no joints {missing}; check arm_id')
            return
        # Lock everything that is not an arm joint (gripper fingers) at its neutral value.
        lock = [full.getJointId(full.names[i]) for i in range(1, full.njoints)
                if full.names[i] not in self.joint_names]
        model = pin.buildReducedModel(full, lock, pin.neutral(full)) if lock else full
        if self.ee_frame == 'auto':
            hand_tcp = f'{self.arm_id}_hand_tcp'
            self.ee_frame = hand_tcp if model.existFrame(hand_tcp) else f'{self.arm_id}_link8'
        for f in (self.ee_frame, self.base_frame):
            if not model.existFrame(f):
                self.get_logger().error(f'frame {f!r} not in robot_description')
                return
        self.idx_q = [model.joints[model.getJointId(j)].idx_q for j in self.joint_names]
        self.idx_v = [model.joints[model.getJointId(j)].idx_v for j in self.joint_names]
        self.q_lo = model.lowerPositionLimit[self.idx_q]
        self.q_hi = model.upperPositionLimit[self.idx_q]
        self.ee_id = model.getFrameId(self.ee_frame)
        self.base_id = model.getFrameId(self.base_frame)
        self.q_pin = pin.neutral(model)
        self.data = model.createData()
        # Own Data for the objectives: their finite differences evaluate J at q +- eps, which must
        # not overwrite the placements/Jacobians of the measured q held in self.data.
        data_obj = model.createData()
        q_obj = pin.neutral(model)
        idx_q, idx_v, ee_id = self.idx_q, self.idx_v, self.ee_id

        def jac_fn(q):
            q_obj[idx_q] = q
            return pin.computeFrameJacobian(
                model, data_obj, q_obj, ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, idx_v]

        tau_max = (model.effortLimit[self.idx_v] if len(self.tau_max_param) != 7
                   else np.array(self.tau_max_param, dtype=float))
        if np.any(tau_max <= 0.0):
            self.get_logger().error(f'tau_max must be positive, got {tau_max}; set the tau_max parameter')
            return
        data_g = model.createData()
        q_g = pin.neutral(model)

        def gravity_fn(q):
            q_g[idx_q] = q
            return pin.computeGeneralizedGravity(model, data_g, q_g)[idx_v]

        self._gravity_fn = gravity_fn
        self.objectives = NullSpaceObjectives(self.q_lo, self.q_hi, jac_fn, tau_max=tau_max,
                                              gravity_fn=gravity_fn if self.force_gravity else None)
        self.get_logger().info(f'force objectives: tau_max {np.round(tau_max, 1).tolist()} N m, '
                               f'gravity {"on" if self.force_gravity else "off"}')
        self.model = model
        self.get_logger().info(f'model ready: ee_frame={self.ee_frame}, base_frame={self.base_frame}')

    def _on_joint_state(self, msg: JointState):
        try:
            idx = [msg.name.index(j) for j in self.joint_names]
        except ValueError:
            return
        self.q = np.array([msg.position[i] for i in idx])
        self.t_state = self._now()

    def _frame_ok(self, frame_id: str, what: str) -> bool:
        if frame_id and frame_id != self.base_frame:
            self.get_logger().warn(f'{what} frame_id {frame_id!r} != {self.base_frame!r}; ignored',
                                   throttle_duration_sec=2.0)
            return False
        return True

    def _on_target_pose(self, msg: PoseStamped):
        if not self._frame_ok(msg.header.frame_id, 'target_pose'):
            return
        p, o = msg.pose.position, msg.pose.orientation
        self.p_des = np.array([p.x, p.y, p.z])
        self.q_des = quat_normalize(np.array([o.w, o.x, o.y, o.z]))
        self._set_mode(POSE)

    def _on_target_twist(self, msg: TwistStamped):
        if not self._frame_ok(msg.header.frame_id, 'target_twist'):
            return
        v, w = msg.twist.linear, msg.twist.angular
        self.twist_des = np.array([v.x, v.y, v.z, w.x, w.y, w.z])
        self.t_twist = self._now()
        self._set_mode(VELOCITY)

    def _on_null_vel(self, msg: Float64MultiArray):
        if len(msg.data) != 7:
            self.get_logger().warn(f'null_vel needs 7 values, got {len(msg.data)}; ignored',
                                   throttle_duration_sec=2.0)
            return
        self.z_des = clamp_norm(np.array(msg.data, dtype=float), self.max_null_vel)
        self.t_null = self._now()
        if self.null_objective != 'topic':
            self.get_logger().warn(f'null_vel ignored: null_objective is {self.null_objective!r}',
                                   throttle_duration_sec=2.0)
            return
        if self.mode == IDLE or (self.mode == VELOCITY and not self._twist_live()):
            self._hold_pose = True

    def _on_set_parameters(self, params):
        for prm in params:
            if prm.name == 'null_objective':
                if prm.value not in NULL_OBJECTIVES:
                    return SetParametersResult(
                        successful=False, reason=f'null_objective must be one of {list(NULL_OBJECTIVES)}')
                self.get_logger().info(f'null_objective: {self.null_objective} -> {prm.value}')
                self.null_objective = prm.value
            elif prm.name == 'null_gain':
                self.null_gain = float(prm.value)
            elif prm.name == 'max_null_vel':
                self.max_null_vel = float(prm.value)
            elif prm.name == 'q_ref':
                if len(prm.value) != 7:
                    return SetParametersResult(successful=False, reason='q_ref needs 7 values')
                self.q_ref = np.array(prm.value, dtype=float)
            elif prm.name == 'print_z':
                self.print_z = bool(prm.value)
            elif prm.name == 'force_direction':
                try:
                    self.force_direction = self._check_force_direction(prm.value)
                except ValueError as e:
                    return SetParametersResult(successful=False, reason=str(e))
            elif prm.name == 'force_frame':
                if prm.value not in FORCE_FRAMES:
                    return SetParametersResult(successful=False,
                                               reason=f'force_frame must be one of {FORCE_FRAMES}')
                self.force_frame = prm.value
            elif prm.name == 'force_p':
                if float(prm.value) < 1.0:
                    return SetParametersResult(successful=False, reason='force_p must be >= 1')
                self.force_p = float(prm.value)
            elif prm.name == 'force_gravity':
                self.force_gravity = bool(prm.value)
                if self.objectives is not None:
                    self.objectives.gravity_fn = self._gravity_fn if self.force_gravity else None
        return SetParametersResult(successful=True)

    def _null_z(self) -> np.ndarray:
        """z for this step from null_objective (zeros when it is off or has no live task)."""
        task_live = self.mode == POSE or self._twist_live()
        if not task_live or self.null_objective == 'none':
            return np.zeros(7)
        if self.null_objective == 'topic':
            return self.z_des if self._null_live() else np.zeros(7)
        force_dir = None
        if self.null_objective.startswith('force_'):
            force_dir = force_direction_world(self.force_direction, self.force_frame, self.R_w_base, self.R_w_ee)
        return null_z(self.objectives, self.null_objective, self.q, self.null_gain, self.max_null_vel,
                      self.q_ref, force_dir, self.force_p)

    @staticmethod
    def _check_force_direction(values) -> np.ndarray:
        d = np.array(values, dtype=float)
        if d.size not in (3, 6) or np.linalg.norm(d) < 1e-9:
            raise ValueError(f'force_direction needs 3 or 6 values, not all zero; got {list(values)}')
        return d

    def _twist_live(self) -> bool:
        return self.t_twist is not None and self._now() - self.t_twist <= self.twist_timeout

    def _null_live(self) -> bool:
        return self.t_null is not None and self._now() - self.t_null <= self.null_timeout

    def _set_mode(self, mode: str):
        if mode != self.mode:
            self.get_logger().info(f'mode: {self.mode} -> {mode}')
            self.mode = mode

    # ------------------------------------------------------------------ control
    def _kinematics(self):
        """EE position, quaternion (w, x, y, z) and Jacobian (6, 7), all in the base frame."""
        m, d = self.model, self.data
        self.q_pin[self.idx_q] = self.q
        pin.computeJointJacobians(m, d, self.q_pin)          # also runs forward kinematics
        pin.updateFramePlacements(m, d)
        T = d.oMf[self.base_id].actInv(d.oMf[self.ee_id])
        self.R_w_base = d.oMf[self.base_id].rotation.copy()    # force_frame base / tool -> world
        self.R_w_ee = d.oMf[self.ee_id].rotation.copy()
        R_b = d.oMf[self.base_id].rotation.T
        J = pin.getFrameJacobian(m, d, self.ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, self.idx_v]
        J = np.vstack((R_b @ J[:3], R_b @ J[3:]))
        quat = pin.Quaternion(T.rotation)
        return T.translation.copy(), np.array([quat.w, quat.x, quat.y, quat.z]), J

    def _twist(self, p, quat, null_active: bool) -> np.ndarray:
        if self.mode == POSE:
            e_pos = self.p_des - p
            e_rot = quat_error(self.q_des, quat)
            # With self-motion running, keep correcting inside the tolerances (no stop band).
            if (not null_active and np.linalg.norm(e_pos) < self.pos_tol
                    and np.linalg.norm(e_rot) < self.rot_tol):
                self._why_zero = (f'pose target reached (|e_pos| {np.linalg.norm(e_pos) * 1e3:.2f} mm, '
                                  f'|e_rot| {np.linalg.norm(e_rot):.4f} rad)')
                return np.zeros(6)
            return pose_twist(e_pos, e_rot, self.kp_lin, self.kp_rot, self.max_lin_vel, self.max_ang_vel)
        elif self.mode == VELOCITY:
            age = self._now() - self.t_twist
            if age > self.twist_timeout:
                self._why_zero = f'last target_twist is {age:.3f} s old (twist_timeout {self.twist_timeout})'
                return np.zeros(6)
            v, w = self.twist_des[:3], self.twist_des[3:]
            if not np.any(self.twist_des):
                self._why_zero = 'target_twist is all zeros'
        return np.concatenate((clamp_norm(v, self.max_lin_vel), clamp_norm(w, self.max_ang_vel)))

    def _publish_zero(self, why: str):
        self.cmd_pub.publish(self._zero)
        if self.mode != IDLE:
            self.get_logger().warn(f'publishing zero velocity: {why}', throttle_duration_sec=1.0)

    def _control(self):
        if self.model is None:
            return self._publish_zero('no robot_description received yet')
        if self.q is None:
            return self._publish_zero('no joint states with joints '
                                      f'{self.joint_names[0]}..{self.joint_names[-1]} received yet')
        state_age = self._now() - self.t_state
        if state_age > self.state_timeout:
            return self._publish_zero(f'joint states are {state_age:.3f} s old '
                                      f'(state_timeout {self.state_timeout})')
        p, quat, J = self._kinematics()
        if self._hold_pose:
            self._hold_pose = False
            self.p_des, self.q_des = p.copy(), quat.copy()
            self.get_logger().info('null_vel without a target: holding the current pose')
            self._set_mode(POSE)
        if self.mode == IDLE:
            return self._publish_zero('no target yet')
        # z only with a live task: pose mode (closed loop) or a fresh twist (may be zero).
        z = self._null_z()
        null_active = bool(np.any(z))
        self._why_zero = ''
        twist = self._twist(p, quat, null_active)
        if not np.any(twist) and not np.any(z):
            return self._publish_zero(self._why_zero)
        if self.print_z:
            print('z : ', z)
        qd = self.dls.solve(J, twist, z)
        # Scale the whole vector (keeps the Cartesian direction), then stop joints at their limits.
        qd = scale_joint_vel(qd, self.max_joint_vel)
        qd, at_limit = limit_guard(self.q, qd, self.q_lo, self.q_hi, self.limit_margin)
        if np.any(at_limit):
            self.get_logger().warn(
                f'joints {[i + 1 for i in np.flatnonzero(at_limit)]} held at their position limit '
                f'(q {np.round(self.q, 3).tolist()})', throttle_duration_sec=1.0)
        self.cmd_pub.publish(Float64MultiArray(data=qd.tolist()))

    def stop(self):
        self.cmd_pub.publish(self._zero)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _raise_interrupt)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    node = DlsIk()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
