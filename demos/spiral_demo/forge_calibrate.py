#!/usr/bin/env python3
"""FORGE demo calibration: record the pick, hole-opening and inserted poses of both pegs by free-driving.

Temporary demo script (not a ROS package). Before running:
    - franka bringup + crisp running, gripper loaded (load_gripper:=true)
    - switch to gravity compensation in the franka UI so the arm can be hand-guided
    - both pegs at their pick spots, both sockets empty

Run (ROS terminal, any python with rclpy + franka_msgs):
    python3 forge_demo/forge_calibrate.py [--out ~/.ros/forge_demo_poses.yaml] [--pegs square [cylinder]]

For each peg it asks for (Enter after each, then hold still ~0.5 s while it averages):
    1. pick     fingers open around the peg, at the grasp height    -> gripper grasps
    2. opening  peg tip resting on the hole opening, centred, upright
    3. place    peg pushed fully into the socket                      -> gripper opens
The peg stays in the socket: put it back at its pick spot before running forge_demo_exec.py.
Poses are crisp's current_pose (its end_effector_frame, fr3_hand_tcp with the gripper, in base), saved raw.
"""

import argparse
import os
import sys
import threading
import time

import numpy as np
import rclpy
import yaml
from franka_msgs.action import Grasp, Move
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

DEFAULT_OUT = os.path.expanduser('~/.ros/forge_demo_poses.yaml')


class Calib(Node):
    def __init__(self, a):
        super().__init__('forge_demo_calibrate')
        self.a = a
        self.lock = threading.Lock()
        self.pos = self.quat = None
        self.t_pose = 0.0
        self.width = None
        self.create_subscription(PoseStamped, a.pose_topic, self.on_pose, qos_profile_sensor_data)
        self.create_subscription(JointState, f'{a.gripper}/joint_states', self.on_gripper, 10)
        self.move_ac = ActionClient(self, Move, f'{a.gripper}/move')
        self.grasp_ac = ActionClient(self, Grasp, f'{a.gripper}/grasp')

    def on_pose(self, m):
        p, o = m.pose.position, m.pose.orientation
        with self.lock:
            self.pos = np.array([p.x, p.y, p.z])
            self.quat = np.array([o.x, o.y, o.z, o.w])
            self.t_pose = time.monotonic()

    def on_gripper(self, m):
        if len(m.position) >= 2:
            self.width = float(m.position[0] + m.position[1])

    def pose(self):
        with self.lock:
            if self.pos is None or time.monotonic() - self.t_pose > 0.2:
                raise RuntimeError(f'{self.a.pose_topic} is stale: is crisp pose_broadcaster running?')
            return self.pos.copy(), self.quat.copy()

    def averaged_pose(self, seconds=0.5):
        ps, qs = [], []
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            p, q = self.pose()
            ps.append(p)
            qs.append(q if np.dot(q, qs[0] if qs else q) >= 0 else -q)
            time.sleep(0.01)
        q = np.mean(qs, axis=0)
        return np.mean(ps, axis=0), q / np.linalg.norm(q)

    def _goal(self, ac, goal, what, timeout=15.0):
        if not ac.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f'gripper action server for {what} not available ({self.a.gripper})')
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
        if not r.result().result.success:
            self.get_logger().warning(f'gripper {what}: reported failure ({r.result().result.error})')

    def open(self):
        self._goal(self.move_ac, Move.Goal(width=self.a.open_width, speed=0.1), 'open')

    def grasp(self):
        g = Grasp.Goal(width=0.0, speed=0.05, force=self.a.grasp_force)
        g.epsilon.inner = 0.005
        g.epsilon.outer = 0.08          # succeed at whatever width the fingers stop
        self._goal(self.grasp_ac, g, 'grasp')
        time.sleep(0.3)
        return self.width


def ask(msg):
    print(f'\n>>> {msg}\n    [Enter] to record, [q + Enter] to quit')
    if sys.stdin.readline().strip().lower() == 'q':
        raise KeyboardInterrupt


def as_dict(p, q):
    return {'position': [float(v) for v in p], 'orientation_xyzw': [float(v) for v in q]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--pegs', nargs='+', default=['square'])
    ap.add_argument('--pose-topic', default='current_pose')
    ap.add_argument('--gripper', default='franka_gripper')
    ap.add_argument('--open-width', type=float, default=0.08)
    ap.add_argument('--grasp-force', type=float, default=20.0)
    a = ap.parse_args()

    rclpy.init()
    node = Calib(a)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    log = node.get_logger()

    data = {}
    if os.path.exists(a.out):                     # keep pegs that are not recalibrated now
        with open(a.out) as f:
            data = yaml.safe_load(f) or {}
    try:
        t_end = time.monotonic() + 5.0
        while node.pos is None:
            if time.monotonic() > t_end:
                raise RuntimeError(f'no {a.pose_topic} received')
            time.sleep(0.05)
        print('Gravity compensation must be ON (franka UI) so you can free-drive the arm.')
        for peg in a.pegs:
            print(f'\n========== {peg.upper()} PEG ==========')
            log.info('opening gripper')
            node.open()
            ask(f'{peg}: put the open fingers around the {peg} peg at the grasp height '
                '(peg upright, the way it should be held), let go')
            pick = node.averaged_pose()
            log.info(f'pick {np.round(pick[0], 4).tolist()} -> grasping')
            w = node.grasp()
            log.info(f'grasped, finger width {w * 1e3:.1f} mm' if w is not None else 'grasped')
            ask(f'{peg}: lift the peg and rest its TIP on the hole opening, centred and upright '
                '(peg aligned with the hole), let go')
            opening = node.averaged_pose()
            ask(f'{peg}: push the peg FULLY into the socket, let go')
            place = node.averaged_pose()
            depth = opening[0][2] - place[0][2]
            xy = np.linalg.norm(opening[0][:2] - place[0][:2])
            log.info(f'place {np.round(place[0], 4).tolist()}  insertion depth {depth * 1e3:.1f} mm, '
                     f'opening-vs-place xy {xy * 1e3:.1f} mm')
            if depth < 0.003:
                log.warning('insertion depth below 3 mm: opening/place look wrong, redo this peg')
            log.info('opening gripper (peg stays in the socket)')
            node.open()
            data[peg] = {'pick': as_dict(*pick), 'opening': as_dict(*opening), 'place': as_dict(*place),
                         'grasp_width': w, 'frame': 'base / crisp end_effector_frame (current_pose)',
                         'stamp': time.strftime('%Y-%m-%d %H:%M:%S')}
            os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
            with open(a.out, 'w') as f:
                yaml.safe_dump(data, f, sort_keys=False)
            log.info(f'saved {peg} to {a.out}. Move the arm up and away from the socket.')
        print(f'\nDone. Put the pegs back at their pick spots, switch the UI back to cartesian_controller, '
              f'disable the UI command publishing, then run forge_demo_exec.py.')
    except KeyboardInterrupt:
        print('\nquit (pegs saved so far are in the file)')
    except RuntimeError as e:
        log.error(str(e))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
