"""Base-to-base calibration by touch: pose of the right arm's base in the world (= left arm base).

Setup (both arms in crisp's cartesian_controller, no control UI running):
  ros2 launch armos_control bimanual_dls.launch.py start_controller:=cartesian_controller
  ros2 run armos_control bimanual_calibrate

What the node does:
  1. checks that cartesian_controller is active on both arms and that nothing else publishes their
     target_pose / target_stiffness (e.g. a control UI);
  2. closes both grippers (`close_grippers`), so the closed fingertips are the touch point;
  3. FREE DRIVE: publishes a low stiffness on the `free_axes` (default x, y, z: translation free)
     and keeps the configured stiffness on the others (rotation held), on both arms. The arms then
     translate by hand with their orientation held;
  4. per point: you touch a fixed mark (e.g. on the desk) with the LEFT fingertips -> Enter, then
     the SAME mark with the RIGHT fingertips -> Enter. Each Enter records that arm's TCP position
     (Pinocchio FK of the measured joints, in its own base). The mark does not move, so the arms
     touch it one after the other;
  5. on exit (also on Ctrl-C / errors): moves each arm's target to where the arm is now, then ramps
     the original stiffness back, so the arms do NOT spring back to their start poses.

Touch with the same part of the fingertips on both hands. The orientation is held as at the start,
so if both hands start pointing the same way (e.g. straight down) any TCP-offset error is the same
on both arms and cancels in the offset.

Fits (`fit`, default auto), armos_core.math.geometry:
  translation  1+ points. Rotation between the bases from config/bimanual.yaml (base_rpy, e.g. both
               bases parallel); only the offset is measured. One point cannot detect a yaw error
               (1 deg ~ 1.7 cm at 1 m reach): touch 2 - 3 more, well-spread points to check it.
  yaw          2+ points with different x/y: yaw + offset (bases level on one table).
  full         4+ well-spread, non-coplanar points: full rotation + offset (Kabsch).
  auto         1 point -> translation, 2+ -> yaw (the translation-only result is printed too).
Accept when the RMS residual over the points is below `max_rms` (3 mm).

It writes `output` (base_xyz / base_rpy of the right arm, the points, the RMS); copy the two lines
into config/bimanual.yaml.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
import yaml
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from armos_control import bimanual_config
from armos_control.arm_io import ArmIO
from armos_control.free_drive import AXES, FreeDrive, restore as restore_drives
from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.geometry import fit_rigid_transform, fit_translation, fit_yaw_translation
from armos_core.math.se3 import inv_T, make_T
from armos_core.math.so3 import rot_to_quat, rot_to_rpy

try:
    from franka_msgs.action import Move
except ImportError:                     # pragma: no cover
    Move = None


class BimanualCalibrate(Node):

    def __init__(self):
        super().__init__("bimanual_calibrate")
        p = self.declare_parameter
        self.cfg = bimanual_config.load(p("config_file", "").value or None)
        self.output = p("output", "bimanual_calibration.yaml").value
        self.max_rms = float(p("max_rms", 0.003).value)
        self.fit = p("fit", "auto").value
        self.controller = p("controller", "cartesian_controller").value
        self.free_drive = bool(p("free_drive", True).value)
        self.free_axes = list(p("free_axes", ["x", "y", "z"]).value)
        self.free_stiffness = float(p("free_stiffness", 0.0).value)   # [N/m] or [Nm/rad] on free axes
        self.close_grippers = bool(p("close_grippers", True).value)
        self.gripper_speed = float(p("gripper_speed", 0.05).value)    # [m/s]
        if self.fit not in ("auto", "translation", "yaw", "full"):
            raise ValueError("fit must be auto, translation, yaw or full")
        bad = [a for a in self.free_axes if a not in AXES]
        if bad:
            raise ValueError(f"free_axes must be from {AXES}, got {bad}")
        if self.free_stiffness < 0.0:
            raise ValueError("free_stiffness must be >= 0")
        self.arms = [self.cfg["arms"][n] for n in bimanual_config.ARM_NAMES]
        self.io = [ArmIO(self, a.name, a.ns, a.joint_names, self.controller) for a in self.arms]
        self.drives: list[FreeDrive] = []

    def _spin_until(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while rclpy.ok() and not cond():
            if time.monotonic() > end:
                raise RuntimeError(f"timed out waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.02)

    def _spin_for(self, seconds):
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def _fresh(self, ios):
        t0 = time.monotonic()
        self._spin_until(lambda: all(io.rx_time > t0 for io in ios), 2.0, "fresh joint states")

    # ------------------------------------------------------------------ setup
    def _setup(self):
        log = self.get_logger()
        models = []
        for a, io in zip(self.arms, self.io):
            self._spin_until(lambda io=io: io.urdf is not None and io.q is not None, 15.0, f"{io.ns} state")
            ee = f"{a.robot_type}_hand_tcp" if f'"{a.robot_type}_hand_tcp"' in io.urdf else f"{a.robot_type}_link8"
            models.append(PinocchioArm.from_urdf_xml(io.urdf, a.joint_names, ee))
            log.info(f"{a.name}: /{a.namespace}, TCP frame {ee}")
        self.models = models
        if not (self.free_drive or self.close_grippers):
            return
        for io in self.io:
            if not io.list_cli.wait_for_service(timeout_sec=10.0):
                raise RuntimeError(f"{io.ns}/controller_manager/list_controllers not available")
            io.request_controller_state()
            self._spin_until(io.poll_controller_state, 10.0, f"{io.ns} list_controllers")
            if self.free_drive and io.controller_state != "active":
                raise RuntimeError(f"{io.ns}/{self.controller} is '{io.controller_state}'. Launch with "
                                   "bimanual_dls.launch.py start_controller:=cartesian_controller")
        self.drives = [FreeDrive(self, io, m, self.controller) for io, m in zip(self.io, models)]
        self.grippers = [ActionClient(self, Move, f"{io.ns}/franka_gripper/move") if Move else None
                         for io in self.io]
        for d in self.drives:
            if self.free_drive:
                d.check_sole_publisher()
                d.read_stiffness()
                log.info(f"{d.io.name}: {self.controller} stiffness {np.round(d.k_orig, 1).tolist()}")

    def _close_grippers(self):
        if Move is None:
            raise RuntimeError("franka_msgs not available: cannot close the grippers")
        input("\n  Both grippers will CLOSE now (fingers fully together). Keep fingers and objects out; "
              "press Enter... ")
        handles = []
        for d, g in zip(self.drives, self.grippers):
            if not g.wait_for_server(timeout_sec=5.0):
                raise RuntimeError(f"{d.io.ns}/franka_gripper/move not available (load_gripper: true?)")
            fut = g.send_goal_async(Move.Goal(width=0.0, speed=self.gripper_speed))
            self._spin_until(fut.done, 5.0, f"{d.io.name} gripper goal")
            if not fut.result().accepted:
                raise RuntimeError(f"{d.io.name}: gripper move rejected")
            handles.append((d, fut.result().get_result_async()))
        for d, res in handles:
            self._spin_until(res.done, 15.0, f"{d.io.name} gripper close")
            r = res.result().result
            if not r.success:
                raise RuntimeError(f"{d.io.name}: gripper close failed: {r.error}. If it was never homed "
                                   f"since power-on: ros2 action send_goal {d.io.ns}/franka_gripper/homing "
                                   "franka_msgs/action/Homing {}")
            self.get_logger().info(f"{d.io.name}: gripper closed")

    def _soften(self):
        input(f"\n  FREE DRIVE: axes {self.free_axes} go to {self.free_stiffness:g} on BOTH arms (the others "
              "keep their stiffness). Stand by the arms, e-stop in hand, press Enter... ")
        for d in self.drives:
            k = d.soften(self.free_axes, self.free_stiffness)
            self.get_logger().info(f"{d.io.name}: free drive on, stiffness {np.round(k, 1).tolist()}")

    def restore(self):
        """Target -> measured pose, then ramp the original stiffness back (no spring-back)."""
        restore_drives(self, self.drives)

    # ------------------------------------------------------------------ main
    def _record(self, i):
        self._fresh([self.io[i]])
        return self.models[i].fk_jacobian(self.io[i].q)[0].tolist()

    def run(self):
        self._setup()
        if self.close_grippers:
            self._close_grippers()
        if self.free_drive:
            self._soften()
        pts = [[], []]
        print(f"\nPer point: touch a fixed mark with the LEFT fingertips -> Enter, then the SAME mark with "
              f"the RIGHT fingertips -> Enter.\n'q' + Enter at the left prompt finishes (fit '{self.fit}': "
              "1 point = offset only; 2 - 3 spread points also fit and check the yaw).")
        while rclpy.ok():
            k = len(pts[0]) + 1
            if input(f"  point {k}: LEFT fingertips on the mark, Enter (q = finish): ").strip().lower() == "q":
                break
            p_l = self._record(0)
            print(f"    left  {np.round(p_l, 4).tolist()} (left base)")
            if input(f"  point {k}: now the RIGHT fingertips on the SAME mark, Enter (r = redo left): "
                     ).strip().lower() == "r":
                continue
            p_r = self._record(1)
            print(f"    right {np.round(p_r, 4).tolist()} (right base)")
            pts[0].append(p_l)
            pts[1].append(p_r)
        return self._solve(pts)

    def _solve(self, pts):
        n = len(pts[0])
        if n == 0:
            raise RuntimeError("no points recorded")
        fit = self.fit if self.fit != "auto" else ("translation" if n == 1 else "yaw")
        need = {"translation": 1, "yaw": 2, "full": 4}[fit]
        if n < need:
            raise RuntimeError(f"fit '{fit}' needs at least {need} points, got {n}")
        T_wl, T_wr_cfg = self.arms[0].T_world_base, self.arms[1].T_world_base
        R_lr_cfg = (inv_T(T_wl) @ T_wr_cfg)[:3, :3]          # rotation right -> left from the config
        P_r, P_l = np.asarray(pts[1]), np.asarray(pts[0])
        t_tr, rms_tr = fit_translation(P_r, P_l, R_lr_cfg)
        if fit == "translation":
            R, t, rms = R_lr_cfg, t_tr, rms_tr
        elif fit == "yaw":
            R, t, rms = fit_yaw_translation(P_r, P_l)
        else:
            R, t, rms = fit_rigid_transform(P_r, P_l)
        self.get_logger().info(f"translation-only (config rotation): offset {np.round(t_tr, 4).tolist()} m, "
                               f"RMS {rms_tr * 1000:.2f} mm" + (" (1 point: no check)" if n == 1 else ""))
        T_wr = T_wl @ make_T(t, R)                           # right base in world
        res = np.linalg.norm(P_r @ R.T + t - P_l, axis=1)
        rpy = rot_to_rpy(T_wr[:3, :3])
        out = {"fit": fit, "right_base_in_world": {
                   "base_xyz": [round(float(v), 5) for v in T_wr[:3, 3]],
                   "base_rpy": [round(float(v), 5) for v in rpy],
                   "quaternion_wxyz": [round(float(v), 6) for v in rot_to_quat(T_wr[:3, :3])]},
               "rms_m": round(rms, 5), "per_point_residual_m": [round(float(r), 5) for r in res],
               "points_left_base": pts[0], "points_right_base": pts[1]}
        with open(self.output, "w") as f:
            yaml.safe_dump(out, f, sort_keys=False)
        ok = rms <= self.max_rms
        self.get_logger().info(f"RMS {rms * 1000:.2f} mm ({'OK' if ok else 'TOO LARGE: redo with better-spread points'}); "
                               f"worst point {res.max() * 1000:.2f} mm. Written to {self.output}")
        print(f"\n  arms.right in config/bimanual.yaml ({fit} fit, {n} points):\n"
              f"    base_xyz: {out['right_base_in_world']['base_xyz']}\n"
              f"    base_rpy: {out['right_base_in_world']['base_rpy']}   "
              f"(yaw {np.degrees(rpy[2]):.2f} deg)\n")
        return ok


def main():
    # Own SIGINT handling: Ctrl-C must still restore the stiffness with the context alive.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = BimanualCalibrate()
    except ValueError as e:
        print(f"[bimanual_calibrate] {e}")
        rclpy.try_shutdown()
        raise SystemExit(1)
    code = 1
    try:
        code = 0 if node.run() else 1
    except (KeyboardInterrupt, EOFError):
        node.get_logger().warn("interrupted (Ctrl-C / input closed)")
    except (RuntimeError, ValueError) as e:
        node.get_logger().error(str(e))
    finally:
        try:
            node.restore()
        except KeyboardInterrupt:
            node.get_logger().error("interrupted while restoring stiffness: check both arms")
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
