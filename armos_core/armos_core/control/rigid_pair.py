"""Kinematic spatial sync: two end effectors moved as one rigid body (no forces, no compliance).

Pure numpy. An object frame T_obj follows a minimum-time path (the same trapezoidal phase profile as
`BimanualSync`, with one "arm": the object). Each end effector keeps the transform to the object it
had when the mode started:

    T_ee_i = T_obj T_obj->ee_i                      (T_obj->ee_i captured by `engage`)
    w_i = w_obj,  v_i = v_obj + w_obj x (p_i - p_obj)     (rigid-body twist, world frame)

Relative-pose feedback (`relative_correction`): the measured EE-to-EE transform is held at the
captured one by a correction twist split half/half between the arms, so tracking differences do
not squeeze or stretch a held object.

Keep motions slow when an object is held: a rigid kinematic closed chain has no compliance, so any
calibration or tracking error turns into internal force.
"""

from __future__ import annotations

import numpy as np

from armos_core.control.bimanual import BimanualCfg, BimanualSync
from armos_core.math.se3 import inv_T, make_T
from armos_core.math.so3 import rot_to_rotvec


def _T(pose) -> np.ndarray:
    p, R = pose
    return make_T(np.asarray(p, dtype=float).reshape(3), np.asarray(R, dtype=float).reshape(3, 3))


class RigidPair:
    """Two end effectors rigidly attached to a moving object frame.

    Usage:
        pair.engage([(p_L, R_L), (p_R, R_R)])      # once: captures the grasp transforms
        pair.set_object_goal(p_goal, R_goal)        # new object goal (world)
        poses = pair.step(dt)                       # each arm's target pose (world)
        twists = pair.twists()                      # each arm's feedforward twist (world)
    """

    def __init__(self, cfg: BimanualCfg | None = None):
        base = cfg or BimanualCfg()
        # the object is one "arm" of an independent BimanualSync: same limits and phase profile
        self.cfg = BimanualCfg(mode="independent", coupling=0.0,
                               max_lin_vel=base.max_lin_vel, max_ang_vel=base.max_ang_vel,
                               max_lin_acc=base.max_lin_acc, max_ang_acc=base.max_ang_acc,
                               slow_pos_error=base.slow_pos_error, stop_pos_error=base.stop_pos_error,
                               slow_rot_error=base.slow_rot_error, stop_rot_error=base.stop_rot_error)
        self.obj = BimanualSync(self.cfg, n_arms=1)
        self.T_obj_ee: list[np.ndarray] | None = None
        self.T_rel = None                            # captured inv(T_L) T_R

    @property
    def engaged(self) -> bool:
        return self.T_obj_ee is not None

    @property
    def done(self) -> bool:
        return self.obj.done

    def engage(self, ee_poses, obj_pose=None) -> tuple[np.ndarray, np.ndarray]:
        """Capture T_obj->ee_i from the (measured) end-effector poses; the object holds still.

        obj_pose: (p, R) object frame in world. Default: midway between the TCPs, axes of the first
        end effector. Returns the object pose.
        """
        poses = list(ee_poses)
        if len(poses) != 2:
            raise ValueError("RigidPair needs exactly two end-effector poses")
        T_l, T_r = _T(poses[0]), _T(poses[1])
        if obj_pose is None:
            p_obj, R_obj = 0.5 * (T_l[:3, 3] + T_r[:3, 3]), T_l[:3, :3]
        else:
            p_obj, R_obj = (np.asarray(obj_pose[0], dtype=float), np.asarray(obj_pose[1], dtype=float))
        T_inv = inv_T(make_T(p_obj, R_obj))
        self.T_obj_ee = [T_inv @ T_l, T_inv @ T_r]
        self.T_rel = inv_T(T_l) @ T_r
        self.obj.reset([(p_obj, R_obj)])
        return p_obj.copy(), R_obj.copy()

    def object_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.obj.poses()[0]

    def set_object_goal(self, p, R) -> None:
        """Move the object frame to (p, R) (world) at the limits."""
        self._require()
        self.obj.set_targets([(p, R)])

    def set_tracking_errors(self, pos_errors, rot_errors=None) -> float:
        """Error-aware rate: the worst arm sets the object's speed scale. Returns it."""
        ep = float(np.max(pos_errors))
        er = None if rot_errors is None else [float(np.max(rot_errors))]
        return float(self.obj.set_tracking_errors([ep], er)[0])

    def step(self, dt: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Advance the object by dt; returns both arms' target poses (world)."""
        self._require()
        self.obj.step(dt)
        return self.poses()

    def poses(self) -> list[tuple[np.ndarray, np.ndarray]]:
        self._require()
        T_obj = _T(self.object_pose())
        out = []
        for T in self.T_obj_ee:
            Ti = T_obj @ T
            out.append((Ti[:3, 3].copy(), Ti[:3, :3].copy()))
        return out

    def twists(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Both arms' target twists (world) from the object's twist (rigid-body transport)."""
        v_o, w_o = self.obj.twists()[0]
        p_o = self.object_pose()[0]
        return [(v_o + np.cross(w_o, p - p_o), w_o.copy()) for p, _ in self.poses()]

    def relative_correction(self, ee_poses, gain: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Correction twists (world) that pull the measured EE-to-EE transform to the captured one.

        Each arm gets half of `gain` times the error between its measured pose and where the other
        arm's measured pose says it should be. Returns [(v_L, w_L), (v_R, w_R)].
        """
        self._require()
        T_l, T_r = _T(ee_poses[0]), _T(ee_poses[1])
        want_r = T_l @ self.T_rel                    # where R should be, seen from L
        want_l = T_r @ inv_T(self.T_rel)             # where L should be, seen from R
        out = []
        for want, T in ((want_l, T_l), (want_r, T_r)):
            e_p = want[:3, 3] - T[:3, 3]
            e_r = rot_to_rotvec(want[:3, :3] @ T[:3, :3].T)
            out.append((0.5 * gain * e_p, 0.5 * gain * e_r))
        return out

    def _require(self) -> None:
        if not self.engaged:
            raise RuntimeError("RigidPair: call engage() with the measured poses first")
