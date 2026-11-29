"""MuJoCo-bound arm kinematics (moved from armos_core).

- `mujoco_arm.MujocoArm`: allocation-free state/kinematics on MjModel/MjData (world frame).
- `pinocchio_mjcf.pinocchio_arm_from_mjcf`: builds an `armos_core` `PinocchioArm` from the MuJoCo
  chain. Not imported here, so armos_sim works without Pinocchio.
"""

from .mujoco_arm import MujocoArm

__all__ = ["MujocoArm"]
