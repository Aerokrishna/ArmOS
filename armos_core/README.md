# armos_core

Math, kinematics, control laws and types shared by `armos_sim`, the ROS 2 nodes in `armos_ros2` and
`mujoco_rl_bed`. Pure numpy: no ROS and no MuJoCo imports. Pinocchio is optional (`kinematics.pinocchio_arm`).

| Module | Contents | Source |
|---|---|---|
| `math.so3`, `math.se3` | rotations (quaternions w,x,y,z), Euler conventions, transforms, adjoint | `robot_kinematics/kinematics/spatial_math.py`, `armos_control/utils/kinematics.py` |
| `math.filters`, `math.limits` | `LowPass1`, `limit_norm` | `armos_control/cartesian_admittance.py` |
| `kinematics.dls` | `DampedLeastSquares`, `NullSpaceObjectives` (velocity IK) | |
| `kinematics.pinocchio_arm` | `PinocchioArm`: FK / Jacobian / manipulability on any `pin.Model` (base frame) | `armos_sim/pinocchio_sync.py` |
| `control` | `HybridAdmittance`, `WrenchCompensator`, `ExternalWrench`, `bimanual` | `armos_control/cartesian_admittance.py` |
| `types` | `RobotState` | |
| `trajectory`, `control/spiral` | placeholders | |

Install: `pip install -e armos_core -c ../constraints.txt`.

MuJoCo-bound code lives in `armos_sim` (moved from here):

| Was | Now |
|---|---|
| `armos_core.kinematics.mujoco_kin.MujocoArm` | `armos_sim.kinematics.mujoco_arm.MujocoArm` |
| `PinocchioArm.from_mjcf(...)` | `armos_sim.kinematics.pinocchio_mjcf.pinocchio_arm_from_mjcf(...)` |
| `armos_core.math.mj_math` | `armos_sim.control.mj_math` |
| `armos_core.control.{base, cartesian_impedance, joint_impedance, axis_compliance}` | `armos_sim.control.*` (same module names) |
| `armos_core.types.{ArmHandles, PlantView}` | `armos_sim.types` |
