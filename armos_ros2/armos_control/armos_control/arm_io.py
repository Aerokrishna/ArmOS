"""ROS I/O of one namespaced FR3 arm for velocity-level nodes (joint states in, joint velocities out).

Topics / services, under the arm's namespace /<ns>:
  sub  robot_description                              std_msgs/String (transient local)
  sub  franka/joint_states                            sensor_msgs/JointState
  sub  franka_robot_state_broadcaster/robot_state     franka_msgs/FrankaRobotState (real robot only)
  pub  <controller>/commands                          std_msgs/Float64MultiArray, 7 x rad/s
  srv  controller_manager/list_controllers
"""

from __future__ import annotations

import time

import numpy as np
from controller_manager_msgs.srv import ListControllers
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

try:                                    # franka_msgs is only needed on the real robot
    from franka_msgs.msg import FrankaRobotState
except ImportError:                     # pragma: no cover
    FrankaRobotState = None

REFLEX_MODES = {4: "reflex", 5: "user stopped"}   # FrankaRobotState.robot_mode


class ArmIO:
    """One arm's subscriptions, command publisher and controller check."""

    def __init__(self, node, name: str, ns: str, joint_names, controller: str):
        self.node, self.name, self.ns = node, name, ns
        self.joint_names = list(joint_names)
        self.controller = controller
        self.urdf = None
        self.q = None
        self.rx_time = 0.0               # monotonic receive time of the newest joint state [s]
        self.stamp = 0.0                 # its header stamp [s]
        self.robot_error = None          # text when the robot reports an error / reflex
        self._idx = None
        self.controller_state = "unknown"
        self.controller_states = {}      # every controller's state from the last answer
        self._pending = None

        self.cmd_pub = node.create_publisher(Float64MultiArray, f"{ns}/{controller}/commands", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(String, f"{ns}/robot_description", self._on_description, latched)
        node.create_subscription(JointState, f"{ns}/franka/joint_states", self._on_joints,
                                 qos_profile_sensor_data)
        if FrankaRobotState is not None:
            node.create_subscription(FrankaRobotState, f"{ns}/franka_robot_state_broadcaster/robot_state",
                                     self._on_robot_state, 10)
        self.list_cli = node.create_client(ListControllers, f"{ns}/controller_manager/list_controllers")

    # ------------------------------------------------------------------ callbacks
    def _on_description(self, msg):
        self.urdf = msg.data

    def _on_joints(self, msg):
        if self._idx is None:
            try:
                self._idx = [list(msg.name).index(n) for n in self.joint_names]
            except ValueError:
                return                    # e.g. a gripper-only message
        if len(msg.position) < len(msg.name):
            return
        self.q = np.array([msg.position[i] for i in self._idx])
        self.rx_time = time.monotonic()
        self.stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def _on_robot_state(self, msg):
        errs = [k for k in msg.current_errors.get_fields_and_field_types()
                if getattr(msg.current_errors, k) is True]
        mode = REFLEX_MODES.get(int(msg.robot_mode))
        if errs or mode:
            self.robot_error = f"robot {mode or 'error'} {errs}".strip()

    # ------------------------------------------------------------------ commands
    def send(self, qd) -> None:
        self.cmd_pub.publish(Float64MultiArray(data=[float(v) for v in qd]))

    def stop(self) -> None:
        """Empty command = explicit zero in joint_velocity_controller (ramped by its limits)."""
        self.cmd_pub.publish(Float64MultiArray())

    # ------------------------------------------------------------------ controller state
    def request_controller_state(self) -> None:
        """Async list_controllers; call `poll_controller_state` to pick up the answer."""
        if self._pending is not None and not self._pending.done():
            return
        if not self.list_cli.service_is_ready():
            self.controller_state = "no controller_manager"
            return
        self._pending = self.list_cli.call_async(ListControllers.Request())

    def poll_controller_state(self) -> bool:
        """Read a finished list_controllers answer into `controller_state`; True if one was read.
        (rclpy marks the future done before its done-callbacks run, so read the result directly.)"""
        fut = self._pending
        if fut is None or not fut.done():
            return False
        self._pending = None
        res = fut.result()
        if res is None:
            self.controller_state = "list_controllers failed"
        else:
            states = {c.name: c.state for c in res.controller}
            self.controller_states = states
            self.controller_state = states.get(self.controller, "not loaded")
        return True

    def wait_until(self, node, cond, timeout: float, what: str) -> None:
        """Poll list_controllers until cond(controller_states) holds (arms still starting up)."""
        import rclpy
        if not self.list_cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"{self.ns}/controller_manager not available")
        end, told = time.monotonic() + timeout, False
        while rclpy.ok():
            self.request_controller_state()
            t_req = time.monotonic()
            while not self.poll_controller_state():
                if time.monotonic() - t_req > 5.0:
                    raise RuntimeError(f"{self.ns}: list_controllers did not answer")
                rclpy.spin_once(node, timeout_sec=0.02)
            if cond(self.controller_states):
                return
            if time.monotonic() > end:
                raise RuntimeError(f"{self.ns}: {what} not reached within {timeout:.0f} s "
                                   f"(controllers: {self.controller_states})")
            if not told:
                node.get_logger().info(f"{self.ns}: waiting for the arm to finish starting ({what})...")
                told = True
            t_wait = time.monotonic() + 0.5
            while time.monotonic() < t_wait:
                rclpy.spin_once(node, timeout_sec=0.05)


# ---------------------------------------------------------------------- gripper + controller switch
try:                                    # franka_msgs actions: real gripper only
    from franka_msgs.action import Grasp, Move
    from rclpy.action import ActionClient
except ImportError:                     # pragma: no cover
    Grasp = Move = ActionClient = None
from controller_manager_msgs.srv import SwitchController


class GripperJob:
    """One gripper action in flight; `poll()` -> None while running, then (ok, message).
    Polls the futures (rclpy marks a future done before its done-callbacks run)."""

    def __init__(self, client, goal, label, timeout=15.0):
        self.label = label
        self._deadline = time.monotonic() + timeout   # a lost goal / result reply must not hang
        self._goal_fut = client.send_goal_async(goal)
        self._res_fut = None
        self.result = None

    def poll(self):
        if self.result is not None:
            return self.result
        if time.monotonic() > self._deadline:
            self.result = (False, f"{self.label}: no answer (timeout)")
            return self.result
        if self._res_fut is None:
            if not self._goal_fut.done():
                return None
            handle = self._goal_fut.result()
            if handle is None or not handle.accepted:
                self.result = (False, f"{self.label}: goal rejected")
                return self.result
            self._res_fut = handle.get_result_async()
        if not self._res_fut.done():
            return None
        r = self._res_fut.result().result
        self.result = (bool(r.success), f"{self.label}: {'ok' if r.success else r.error}")
        return self.result


class ArmGripper:
    """<ns>/franka_gripper: move / grasp actions and the measured width."""

    def __init__(self, node, ns: str):
        self.ns = ns
        self.width = None
        if Move is None:
            raise RuntimeError("franka_msgs not available: no gripper actions")
        self.move_cli = ActionClient(node, Move, f"{ns}/franka_gripper/move")
        self.grasp_cli = ActionClient(node, Grasp, f"{ns}/franka_gripper/grasp")
        node.create_subscription(JointState, f"{ns}/franka_gripper/joint_states", self._on_js,
                                 qos_profile_sensor_data)

    def _on_js(self, msg):
        if len(msg.position) >= 2:
            self.width = float(msg.position[0] + msg.position[1])

    def ready(self, timeout=5.0) -> bool:
        return self.move_cli.wait_for_server(timeout_sec=timeout) and \
            self.grasp_cli.wait_for_server(timeout_sec=timeout)

    def move(self, width, speed=0.1) -> GripperJob:
        return GripperJob(self.move_cli, Move.Goal(width=float(width), speed=float(speed)),
                          f"{self.ns} gripper move {width * 1000:.0f} mm")

    def grasp(self, width, eps_inner, eps_outer, force, speed=0.05) -> GripperJob:
        goal = Grasp.Goal(width=float(width), speed=float(speed), force=float(force))
        goal.epsilon.inner, goal.epsilon.outer = float(eps_inner), float(eps_outer)
        return GripperJob(self.grasp_cli, goal, f"{self.ns} gripper grasp {width * 1000:.0f} mm {force:.0f} N")


def switch_controllers(node, ns: str, activate, deactivate, timeout=10.0) -> None:
    """Blocking STRICT switch on <ns>/controller_manager (raises RuntimeError on failure)."""
    cli = node.create_client(SwitchController, f"{ns}/controller_manager/switch_controller")
    try:
        if not cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{ns}/controller_manager/switch_controller not available")
        req = SwitchController.Request()
        req.activate_controllers = list(activate)
        req.deactivate_controllers = list(deactivate)
        req.strictness = SwitchController.Request.STRICT
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        import rclpy
        while not fut.done():
            if time.monotonic() > end:
                raise RuntimeError(f"{ns}: switch_controller timed out")
            rclpy.spin_once(node, timeout_sec=0.02)
        if fut.result() is None or not fut.result().ok:
            raise RuntimeError(f"{ns}: could not switch {list(deactivate)} -> {list(activate)}")
    finally:
        node.destroy_client(cli)
