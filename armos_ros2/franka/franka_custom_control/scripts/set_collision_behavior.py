#!/usr/bin/python3
"""One-shot: send the collision (reflex) thresholds to the robot, then exit.

Calls franka_hardware's service_server/set_full_collision_behavior (relative, so it follows the
robot namespace) with the thresholds from config/collision_behavior.yaml. libfranka only
accepts this while no command controller is running, so cartesian_control.launch.py runs it
before activating start_controller. The thresholds stay set until ros2_control_node
reconnects to the robot.

Run by hand (no command controller active):
  ros2 run franka_custom_control set_collision_behavior.py --ros-args -r __ns:=/<robot_ns> \
      --params-file $(ros2 pkg prefix franka_custom_control)/share/franka_custom_control/config/collision_behavior.yaml
"""

import sys

import rclpy
from franka_msgs.srv import SetFullCollisionBehavior
from rclpy.node import Node

TORQUE_FIELDS = ['lower_torque_thresholds_acceleration', 'upper_torque_thresholds_acceleration',
                 'lower_torque_thresholds_nominal', 'upper_torque_thresholds_nominal']
FORCE_FIELDS = ['lower_force_thresholds_acceleration', 'upper_force_thresholds_acceleration',
                'lower_force_thresholds_nominal', 'upper_force_thresholds_nominal']


def main():
    rclpy.init()
    node = Node('set_collision_behavior')
    service = node.declare_parameter('service', 'service_server/set_full_collision_behavior').value
    timeout = node.declare_parameter('service_timeout', 60.0).value

    req = SetFullCollisionBehavior.Request()
    for fields, n in ((TORQUE_FIELDS, 7), (FORCE_FIELDS, 6)):
        for name in fields:
            value = [float(v) for v in node.declare_parameter(name, [0.0] * n).value]
            if len(value) != n or not all(v > 0.0 for v in value):
                node.get_logger().error(f'{name} must be {n} positive values, got {value}')
                return 1
            setattr(req, name, value)
    for kind in ('torque', 'force'):
        for phase in ('acceleration', 'nominal'):
            lower = getattr(req, f'lower_{kind}_thresholds_{phase}')
            upper = getattr(req, f'upper_{kind}_thresholds_{phase}')
            if any(lo > up for lo, up in zip(lower, upper)):
                node.get_logger().error(f'lower_{kind}_thresholds_{phase} exceeds upper')
                return 1

    client = node.create_client(SetFullCollisionBehavior, service)
    if not client.wait_for_service(timeout_sec=timeout):
        node.get_logger().error(f'{client.srv_name} not available after {timeout:.0f} s')
        return 1
    # Retry: right after discovery the server's reply can be lost ("failed to send response ...
    # client will not receive response"), a DDS matching race. Setting the thresholds is idempotent.
    res = None
    for attempt in range(1, 4):
        end = node.get_clock().now().nanoseconds + 500_000_000      # let the reply path match
        while node.get_clock().now().nanoseconds < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        future = client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        res = future.result()
        if res is not None:
            break
        node.get_logger().warn(f'no response from {client.srv_name} (attempt {attempt}/3), retrying')
    if res is None or not res.success:
        node.get_logger().error(
            f'setting collision behavior failed: {res.error if res else "no response"}')
        return 1
    node.get_logger().info(
        f'collision behavior set: upper force {list(req.upper_force_thresholds_nominal)}, '
        f'upper torque {list(req.upper_torque_thresholds_nominal)}')
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
