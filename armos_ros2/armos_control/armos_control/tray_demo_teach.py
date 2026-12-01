"""Teach the tray-demo points by free drive and save them to tray_demo_points.json.

Both arms run on the normal launch (bimanual_dls.launch.py, joint_velocity_controller); this node
switches them to crisp's cartesian_controller, softens `free_axes` (default x, y, z, rz: the hand
translates and turns about the vertical, stays pointing down) and switches back on exit (after
moving the target to the current pose and ramping the stiffness back: no spring-back).

  ros2 run armos_control tray_demo_teach                       # pass 1: tray at its START position
  ros2 run armos_control tray_demo --ros-args -p drag_only:=true   # robot drags the tray to center
  ros2 run armos_control tray_demo_teach --ros-args -p pass:=2  # pass 2: tray where the drag left it

At the prompt:
  <number>   record that point now (the arm in its name, TCP pose in world + joints); saved at once
  c l | c r  close (grasp) the left / right gripper; after a *_grasp point it also stores the
             measured width (the demo then checks it grasped something that size)
  o l | o r  open the gripper
  l          list the points;   q  quit (restores stiffness, switches back)
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from armos_control import bimanual_config
from armos_control.arm_io import ArmGripper, ArmIO, switch_controllers
from armos_control.free_drive import AXES, FreeDrive, restore, spin_for, spin_until
from armos_control.tray_demo import ARMS, DEFAULT_PARAMS, POINTS, default_points_path
from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.so3 import rot_to_quat


class TrayDemoTeach(Node):

    def __init__(self):
        super().__init__("tray_demo_teach")
        p = self.declare_parameter
        self.cfg = bimanual_config.load(p("config_file", "").value or None)
        self.points_file = p("points_file", "").value or default_points_path()
        self.pass_ = int(p("pass", 1).value)               # 1, 2 or 0 (all)
        self.free_axes = list(p("free_axes", ["x", "y", "z", "rz"]).value)
        self.free_stiffness = float(p("free_stiffness", 0.0).value)
        self.switch = bool(p("switch_controllers", True).value)
        self.cart = p("controller", "cartesian_controller").value
        self.use_grippers = bool(p("use_grippers", True).value)     # false: fake hardware
        self.vel = self.cfg.get("controller", "joint_velocity_controller")
        if any(a not in AXES for a in self.free_axes):
            raise ValueError(f"free_axes must be from {AXES}")
        self.arm_cfgs = [self.cfg["arms"][n] for n in ARMS]
        self.io = [ArmIO(self, a.name, a.ns, a.joint_names, self.cart) for a in self.arm_cfgs]
        self.grippers = [ArmGripper(self, a.ns) for a in self.arm_cfgs] if self.use_grippers else None
        self.drives, self.switched = [], []
        self.last_point = {}                                # arm -> last recorded point name

    # ------------------------------------------------------------------ file
    def _load(self):
        if os.path.exists(self.points_file):
            with open(self.points_file) as f:
                return json.load(f)
        return {"points": {}, "params": dict(DEFAULT_PARAMS)}

    def _save(self, data):
        T = self.arm_cfgs[1].T_world_base
        data["frame"] = "world = left arm base (config/bimanual.yaml)"
        data["right_base_in_world"] = {"base_xyz": [round(float(v), 5) for v in T[:3, 3]]}
        data.setdefault("params", dict(DEFAULT_PARAMS))
        tmp = self.points_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.points_file)

    # ------------------------------------------------------------------ setup / teardown
    def setup(self):
        log = self.get_logger()
        self.models = []
        for a, io in zip(self.arm_cfgs, self.io):
            spin_until(self, lambda io=io: io.urdf is not None and io.q is not None, 15.0, f"{io.ns} state")
            ee = f"{a.robot_type}_hand_tcp" if f'"{a.robot_type}_hand_tcp"' in io.urdf else f"{a.robot_type}_link8"
            self.models.append(PinocchioArm.from_urdf_xml(io.urdf, a.joint_names, ee))
        for g in self.grippers or []:
            if not g.ready(5.0):
                raise RuntimeError(f"{g.ns}/franka_gripper actions not available")
        for a, io in zip(self.arm_cfgs, self.io):     # both arms up before touching either one
            io.wait_until(self, lambda st: "active" in (st.get(self.cart), st.get(self.vel)), 60.0,
                          f"{self.vel} or {self.cart} active")
        for a, io in zip(self.arm_cfgs, self.io):
            if io.controller_states.get(self.cart) != "active":
                if not self.switch:
                    raise RuntimeError(f"{io.ns}/{self.cart} is '{io.controller_state}'")
                switch_controllers(self, io.ns, [self.cart], [self.vel])
                self.switched.append(io.ns)
                log.info(f"{a.name}: switched {self.vel} -> {self.cart}")
        self.drives = [FreeDrive(self, io, m, self.cart) for io, m in zip(self.io, self.models)]
        for d in self.drives:
            d.check_sole_publisher()
            d.read_stiffness()
        input(f"\n  FREE DRIVE on both arms: axes {self.free_axes} soft ({self.free_stiffness:g}), the others "
              "held. Stand by the arms, e-stop in hand, press Enter... ")
        for d in self.drives:
            k = d.soften(self.free_axes, self.free_stiffness)
            log.info(f"{d.io.name}: free drive, stiffness {np.round(k, 1).tolist()}")

    def teardown(self):
        restore(self, self.drives)
        for ns in self.switched:
            try:
                switch_controllers(self, ns, [self.vel], [self.cart])
                self.get_logger().info(f"{ns}: switched back to {self.vel}")
            except RuntimeError as e:
                self.get_logger().error(str(e))

    # ------------------------------------------------------------------ teaching
    def _names(self):
        return [n for n, (ps, _) in POINTS.items() if self.pass_ == 0 or ps == self.pass_]

    def _list(self, data):
        print(f"\n  pass {self.pass_ or 'all'} points ({self.points_file}):")
        for k, n in enumerate(self._names(), 1):
            e = data["points"].get(n)
            mark = "x" if e else " "
            w = f"  width {e['grasp_width'] * 1000:.0f} mm" if e and e.get("grasp_width") else ""
            print(f"   {k:2d} [{mark}] {n:20s} {POINTS[n][1]}{w}")
        print("   c l|r: close gripper (stores width after a *_grasp point)   o l|r: open   l: list   q: quit")

    def _fresh(self, i):
        t0 = time.monotonic()
        spin_until(self, lambda: self.io[i].rx_time > t0, 2.0, "fresh joint states")

    def _record(self, data, name):
        arm = name.split(".")[0]
        i = ARMS.index(arm)
        self._fresh(i)
        q = self.io[i].q.copy()
        p, R, _ = self.models[i].fk_jacobian(q)
        T = self.arm_cfgs[i].T_world_base
        pw, Rw = T[:3, :3] @ p + T[:3, 3], T[:3, :3] @ R
        old = data["points"].get(name, {})
        data["points"][name] = {"p": [round(float(v), 5) for v in pw],
                                "q_wxyz": [round(float(v), 6) for v in rot_to_quat(Rw)],
                                "joints": [round(float(v), 5) for v in q],
                                "p_base": [round(float(v), 5) for v in p],
                                "grasp_width": old.get("grasp_width"),
                                "taught": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._save(data)
        self.last_point[arm] = name
        print(f"    {name}: world [{pw[0]:.4f} {pw[1]:.4f} {pw[2]:.4f}] m  saved")

    def _gripper(self, data, cmd, side):
        i = {"l": 0, "r": 1}.get(side)
        if self.grippers is None:
            print("    grippers disabled (use_grippers:=false)")
            return
        if i is None:
            print("    use: c l | c r | o l | o r")
            return
        g = self.grippers[i]
        job = (g.grasp(0.04, 0.04, 0.04, DEFAULT_PARAMS["fruit_force"]) if cmd == "c"
               else g.move(DEFAULT_PARAMS["open_width"], 0.1))
        spin_until(self, lambda: job.poll() is not None, 15.0, job.label)
        ok, msg = job.poll()
        spin_for(self, 0.3)
        width = g.width
        print(f"    {msg}; width {width * 1000:.1f} mm" if width is not None else f"    {msg}")
        last = self.last_point.get(ARMS[i])
        if cmd == "c" and ok and last and last.endswith("_grasp") and width is not None:
            data["points"][last]["grasp_width"] = round(float(width), 4)
            self._save(data)
            print(f"    stored grasp_width {width * 1000:.1f} mm for {last}")

    def run(self):
        self.setup()
        data = self._load()
        self._list(data)
        names = self._names()
        while rclpy.ok():
            cmd = input("\n  teach> ").strip().lower().split()
            spin_for(self, 0.05)
            if not cmd:
                continue
            if cmd[0] == "q":
                break
            if cmd[0] == "l":
                self._list(data)
            elif cmd[0] in ("c", "o"):
                self._gripper(data, cmd[0], cmd[1] if len(cmd) > 1 else "")
            elif cmd[0].isdigit() and 1 <= int(cmd[0]) <= len(names):
                self._record(data, names[int(cmd[0]) - 1])
            else:
                print("    ?  (number | c l|r | o l|r | l | q)")
        missing = [n for n in names if n not in data["points"]]
        self.get_logger().info(f"saved {self.points_file}" + (f"; still missing: {missing}" if missing else
                                                                  "; all points of this pass taught"))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = TrayDemoTeach()
    except (ValueError, RuntimeError) as e:
        print(f"[tray_demo_teach] {e}")
        rclpy.try_shutdown()
        raise SystemExit(1)
    code = 1
    try:
        node.run()
        code = 0
    except (KeyboardInterrupt, EOFError):
        node.get_logger().warn("interrupted")
    except (RuntimeError, ValueError, OSError) as e:
        node.get_logger().error(str(e))
    finally:
        try:
            node.teardown()
        except KeyboardInterrupt:
            node.get_logger().error("interrupted while restoring: check both arms")
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
