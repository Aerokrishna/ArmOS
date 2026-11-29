"""Build an `armos_core.kinematics.pinocchio_arm.PinocchioArm` from a compiled MuJoCo model.

Source: `PinocchioArm.from_mjcf` (moved out of armos_core so that armos_core does not depend on
MuJoCo). The Pinocchio universe frame is the arm's start body, so poses and Jacobians are in the
arm base frame.

Import this module only when Pinocchio is installed (`import pinocchio` happens at import time).
"""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np
import pinocchio as pin

from armos_core.kinematics.pinocchio_arm import PinocchioArm
from armos_core.math.so3 import quat_to_rot


def pinocchio_arm_from_mjcf(
    mj_model: mujoco.MjModel,
    start_body: str,
    joint_names: Sequence[str],
    ee_site: str,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    frame_name: str = "ee",
    model_name: str = "arm",
) -> PinocchioArm:
    """Build the chain start_body -> ... -> ee_site from a compiled MuJoCo model.

    Args:
        mj_model: Compiled model.
        start_body: Body whose frame becomes the Pinocchio universe.
        joint_names: Arm joints in kinematic order (hinge joints).
        ee_site: Site that becomes the EE operational frame.
        q_lo, q_hi: Joint limits [rad].
        frame_name: Name of the EE frame in the Pinocchio model.
        model_name: Pinocchio model name.
    """
    model = pin.Model()
    model.name = model_name
    parent_pin_id = 0

    start_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, start_body)

    for jname in joint_names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        body_id = int(mj_model.jnt_bodyid[jid])

        if parent_pin_id == 0:
            # First joint: place it relative to the Pinocchio universe (= start_body frame).
            # Walk the fixed body chain from start_body to this joint's body, then
            # apply the joint anchor offset. This handles start_body being an ancestor
            # of the first joint's body (e.g. *_robot_base_link → *_robot_link1).
            jnt_pos = mj_model.jnt_pos[jid].copy()
            T_start_to_body = _se3_from_start_to_body(mj_model, start_id, body_id)
            placement = T_start_to_body * pin.SE3(np.eye(3), jnt_pos)
        else:
            R_body = quat_to_rot(mj_model.body_quat[body_id].copy())
            pos_body = mj_model.body_pos[body_id].copy()
            placement = pin.SE3(R_body, pos_body)
        joint_model = _revolute_model(mj_model.jnt_axis[jid].copy())
        pin_jid = model.addJoint(parent_pin_id, joint_model, placement, jname)

        mass = float(mj_model.body_mass[body_id])
        com = mj_model.body_ipos[body_id].copy()
        inertia = np.diag(mj_model.body_inertia[body_id].copy())
        model.appendBodyToJoint(pin_jid, pin.Inertia(mass, com, inertia), pin.SE3.Identity())
        parent_pin_id = pin_jid

    ee_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
    ee_body_id = int(mj_model.site_bodyid[ee_site_id])

    # Walk any fixed (jointless) bodies between the last joint's body and
    # the ee_site's parent body (e.g. Flexiv's *_robot_flange body).
    last_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_names[-1])
    last_body_id = int(mj_model.jnt_bodyid[last_jid])
    T_fixed_chain = _se3_from_start_to_body(mj_model, last_body_id, ee_body_id)

    R_ee = quat_to_rot(mj_model.site_quat[ee_site_id].copy())
    ee_pos = mj_model.site_pos[ee_site_id].copy()
    model.addFrame(pin.Frame(
        frame_name,
        parent_pin_id,
        0,
        T_fixed_chain * pin.SE3(R_ee, ee_pos),
        pin.FrameType.OP_FRAME,
    ))

    model.lowerPositionLimit = np.asarray(q_lo, dtype=float)
    model.upperPositionLimit = np.asarray(q_hi, dtype=float)
    return PinocchioArm(model, frame_name, len(joint_names))


def _se3_from_start_to_body(mj_model, start_id: int, body_id: int):
    """Accumulate SE3 from start_body frame to body_id frame by walking the parent chain."""
    transforms = []
    cur = body_id
    while cur != start_id:
        R = quat_to_rot(mj_model.body_quat[cur].copy())
        pos = mj_model.body_pos[cur].copy()
        transforms.append(pin.SE3(R, pos))
        cur = int(mj_model.body_parentid[cur])
    result = pin.SE3.Identity()
    for t in reversed(transforms):
        result = result * t
    return result


def _revolute_model(axis: np.ndarray):
    a = axis / (np.linalg.norm(axis) + 1e-12)
    if np.allclose(np.abs(a), [0, 0, 1], atol=0.1):
        return pin.JointModelRZ()
    if np.allclose(np.abs(a), [0, 1, 0], atol=0.1):
        return pin.JointModelRY()
    if np.allclose(np.abs(a), [1, 0, 0], atol=0.1):
        return pin.JointModelRX()
    return pin.JointModelRevoluteUnaligned(float(a[0]), float(a[1]), float(a[2]))
