"""Free drive on crisp's cartesian_controller: soft axes by hand, the others held, no spring-back.

Used by bimanual_calibrate and tray_demo_teach. The node must be the only publisher of each arm's
<ns>/target_pose and <ns>/target_stiffness (no control UI).
  soften():  publish the original stiffness with `free_axes` set to `free_stiffness`;
  restore(): target -> the measured TCP pose (crisp's target filter settles on it), then ramp the
             original stiffness back over ~1 s, so the arm does not spring back to an old target.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.srv import GetParameters
from rclpy.qos import QoSProfile
from std_msgs.msg import Float64MultiArray

from armos_core.math.so3 import rot_to_quat

AXES = ("x", "y", "z", "rx", "ry", "rz")
STIFFNESS_PARAMS = ["task.k_pos_x", "task.k_pos_y", "task.k_pos_z",
                    "task.k_rot_x", "task.k_rot_y", "task.k_rot_z"]


def spin_until(node, cond, timeout, what):
    end = time.monotonic() + timeout
    while rclpy.ok() and not cond():
        if time.monotonic() > end:
            raise RuntimeError(f"timed out waiting for {what}")
        rclpy.spin_once(node, timeout_sec=0.02)


def spin_for(node, seconds):
    end = time.monotonic() + seconds
    while rclpy.ok() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)


class FreeDrive:
    """crisp cartesian_controller of one arm: stiffness and target pose (sole publisher)."""

    def __init__(self, node, io, model, controller: str = "cartesian_controller"):
        self.node, self.io, self.model = node, io, model
        self.controller = controller
        qos = QoSProfile(depth=1)
        self.pose_topic, self.stiff_topic = f"{io.ns}/target_pose", f"{io.ns}/target_stiffness"
        self.others = {t: node.count_publishers(t) for t in (self.pose_topic, self.stiff_topic)}
        self.pose_pub = node.create_publisher(PoseStamped, self.pose_topic, qos)
        self.stiff_pub = node.create_publisher(Float64MultiArray, self.stiff_topic, qos)
        self.param_cli = node.create_client(GetParameters, f"{io.ns}/{controller}/get_parameters")
        self.k_orig = None
        self.k_free = None
        self.softened = False

    def check_sole_publisher(self):
        busy = {t: n for t, n in self.others.items() if n > 0}
        if busy:
            raise RuntimeError(f"other publishers on {busy}: close the control UI (one command source per arm)")

    def read_stiffness(self):
        if not self.param_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{self.io.ns}/{self.controller}/get_parameters not available")
        fut = self.param_cli.call_async(GetParameters.Request(names=STIFFNESS_PARAMS))
        spin_until(self.node, fut.done, 5.0, f"{self.io.name} stiffness parameters")
        vals = [v.double_value for v in fut.result().values]
        if len(vals) != 6:
            raise RuntimeError(f"{self.io.name}: could not read {STIFFNESS_PARAMS}")
        self.k_orig = np.array(vals)
        return self.k_orig

    def publish_stiffness(self, k):
        self.stiff_pub.publish(Float64MultiArray(data=[float(v) for v in k]))

    def publish_target_here(self):
        """Target = the measured TCP pose (base frame, crisp's end-effector frame)."""
        p, R, _ = self.model.fk_jacobian(self.io.q)
        x, y, z, w = rot_to_quat(R)[[1, 2, 3, 0]]          # armos quaternions are (w, x, y, z)
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
        msg.pose.orientation.x, msg.pose.orientation.y = float(x), float(y)
        msg.pose.orientation.z, msg.pose.orientation.w = float(z), float(w)
        self.pose_pub.publish(msg)

    def soften(self, free_axes, free_stiffness):
        if self.k_orig is None:
            self.read_stiffness()
        k = self.k_orig.copy()
        k[[AXES.index(a) for a in free_axes]] = free_stiffness
        self.k_free = k
        for _ in range(3):
            self.publish_target_here()
            self.publish_stiffness(k)
            spin_for(self.node, 0.02)
        self.softened = True
        return k


def restore(node, drives, log=None):
    """Target -> measured pose on every softened drive, then ramp the original stiffness back."""
    drives = [d for d in drives if d.softened]
    if not drives or not rclpy.ok():
        return
    log = log or node.get_logger()
    log.info("restoring stiffness: target = current pose, then ramp")
    t0 = time.monotonic()
    try:
        spin_until(node, lambda: all(d.io.rx_time > t0 for d in drives), 2.0, "fresh joint states")
    except RuntimeError:
        log.error("no fresh joint states: stiffness NOT restored (arms stay soft); deactivate "
                  "cartesian_controller before touching anything else")
        return
    end = time.monotonic() + 1.0
    while rclpy.ok() and time.monotonic() < end:     # let crisp's target filter settle on it
        for d in drives:
            d.publish_target_here()
        spin_for(node, 0.02)
    for s in np.linspace(0.1, 1.0, 10):              # ~1 s ramp
        for d in drives:
            d.publish_target_here()
            d.publish_stiffness(d.k_free + s * (d.k_orig - d.k_free))
        spin_for(node, 0.1)
    for d in drives:
        d.publish_stiffness(d.k_orig)
        d.softened = False
        log.info(f"{d.io.name}: stiffness restored {np.round(d.k_orig, 1).tolist()}")
    spin_for(node, 0.1)
