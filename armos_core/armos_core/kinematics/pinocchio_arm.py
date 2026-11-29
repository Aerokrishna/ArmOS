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

    def __init__(self, model, frame_name: str, ndof: int) -> None:
        self.model = model
        self.data = model.createData()
        self.ndof = ndof
        self.frame_name = frame_name
        self.frame_id = model.getFrameId(frame_name)
        self._q_pin = pin.neutral(model)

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

    def manipulability(self) -> float:
        """Yoshikawa manipulability of the translational Jacobian."""
        J = self.jacobian()[:3, :]
        return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))

    def singularity_distance(self) -> float:
        """Inverse condition number of the Jacobian (0 = singular)."""
        sv = np.linalg.svd(self.jacobian(), compute_uv=False)
        return 0.0 if sv[0] < 1e-12 else float(sv[-1] / sv[0])

