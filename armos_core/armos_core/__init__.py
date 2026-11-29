"""armos_core: math, kinematics, control laws and types shared by armos_sim, the ROS nodes and mujoco_rl_bed.

Pure numpy: no ROS and no MuJoCo imports (MuJoCo-bound code lives in armos_sim). Pinocchio is optional
(only `armos_core.kinematics.pinocchio_arm` needs it).
"""

__version__ = "0.1.0"
