"""Arm kinematics.

- `dls`: damped least-squares IK (`dls_joint_velocity`, `DampedLeastSquares`) and null-space
  objectives (numpy).
- `pinocchio_arm.PinocchioArm`: FK / Jacobian / manipulability on a Pinocchio model (arm base frame).
  Not imported here, so armos_core works without Pinocchio.

The MuJoCo kinematics (`MujocoArm`) and the MJCF -> Pinocchio builder live in `armos_sim.kinematics`.
"""
