"""PinocchioArm: Pinocchio kinematic model of one arm (FK, Jacobian, manipulability).

Source: `armos_sim/pinocchio_sync.py::_PinocchioSync` (per-arm kinematics). Takes any `pin.Model`
whose universe frame is the arm base, so poses and Jacobians are in the arm base frame. Build one
from a URDF with `pin.buildModelFromUrdf` / `pin.buildModelFromXML`, or from the MuJoCo chain with
`armos_sim.kinematics.pinocchio_mjcf.pinocchio_arm_from_mjcf`.

Import this module only when Pinocchio is installed (`import pinocchio` happens at import time).
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin


class PinocchioArm:
    """One arm: Pinocchio model/data, an end-effector frame and kinematics queries.

    Attributes:
        model: `pin.Model` (revolute joints of the chain, then the EE operational frame).
        data: `pin.Data`.
        ndof: Number of arm joints.
        frame_name: Name of the EE frame.
        frame_id: Id of the EE frame.
    """

    def __init__(self, model, frame_name: str, ndof: int, point_frames=()) -> None:
        if not model.existFrame(frame_name):
            raise ValueError(f"model has no frame {frame_name!r}")
        self.model = model
        self.data = model.createData()
        self.ndof = ndof
        self.frame_name = frame_name
        self.frame_id = model.getFrameId(frame_name)
        self._q_pin = pin.neutral(model)
        self.q_lo = model.lowerPositionLimit[:ndof].copy()
        self.q_hi = model.upperPositionLimit[:ndof].copy()
        missing = [f for f in point_frames if not model.existFrame(f)]
        if missing:
            raise ValueError(f"model has no frames {missing}")
        self.point_frames = list(point_frames)
        self._point_ids = [model.getFrameId(f) for f in self.point_frames]

    @classmethod
    def from_urdf_xml(cls, urdf_xml: str, joint_names, frame_name: str, point_frames=()) -> "PinocchioArm":
        """Arm model from a URDF string, reduced to `joint_names` (in this order); every other joint
        (e.g. gripper fingers) is locked at its neutral position."""
        full = pin.buildModelFromXML(urdf_xml)
        joint_names = list(joint_names)
        missing = [n for n in joint_names if not full.existJointName(n)]
        if missing:
            raise ValueError(f"URDF has no joints {missing}")
        lock = [full.getJointId(n) for n in full.names[1:] if n not in joint_names]
        model = pin.buildReducedModel(full, lock, pin.neutral(full)) if lock else full
        if list(model.names[1:]) != joint_names:
            raise ValueError(f"unexpected joint order {list(model.names[1:])}")
        return cls(model, frame_name, len(joint_names), point_frames)

    # ------------------------------------------------------------------ queries
    def update(self, q: np.ndarray) -> None:
        """Forward kinematics, joint Jacobians and frame placements for joint positions q."""
        m, d = self.model, self.data
        self._q_pin[: self.ndof] = q
        pin.forwardKinematics(m, d, self._q_pin)
        pin.computeJointJacobians(m, d, self._q_pin)
        pin.updateFramePlacements(m, d)

    def fk(self) -> np.ndarray:
        """EE pose in the arm base frame, 4x4 (after `update`)."""
        return self.data.oMf[self.frame_id].homogeneous.copy()

    def jacobian(self) -> np.ndarray:
        """EE Jacobian (6, ndof), LOCAL_WORLD_ALIGNED in the arm base frame (after `update`)."""
        J = pin.getFrameJacobian(
            self.model, self.data, self.frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return J[:, : self.ndof]

    def fk_jacobian(self, q: np.ndarray):
        """(p (3,), R (3, 3), J (6, ndof) LOCAL_WORLD_ALIGNED) of the EE frame in the arm base."""
        self.update(q)
        T = self.data.oMf[self.frame_id]
        return T.translation.copy(), T.rotation.copy(), self.jacobian().copy()

    def points(self, q: np.ndarray) -> np.ndarray:
        """Origins of `point_frames` in the arm base, (N, 3) (e.g. clearance-sphere centers)."""
        self._q_pin[: self.ndof] = q
        pin.forwardKinematics(self.model, self.data, self._q_pin)
        pin.updateFramePlacements(self.model, self.data)
        return np.array([self.data.oMf[i].translation for i in self._point_ids]).reshape(-1, 3)

    def manipulability(self) -> float:
        """Yoshikawa manipulability of the translational Jacobian."""
        J = self.jacobian()[:3, :]
        return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))

    def singularity_distance(self) -> float:
        """Inverse condition number of the Jacobian (0 = singular)."""
        sv = np.linalg.svd(self.jacobian(), compute_uv=False)
        return 0.0 if sv[0] < 1e-12 else float(sv[-1] / sv[0])

