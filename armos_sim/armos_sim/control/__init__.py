"""Torque-level control laws on a MuJoCo plant (moved from armos_core; logic unchanged).

They read a `armos_sim.types.PlantView` (MjModel/MjData) every physics tick:
`CartesianImpedance`, `JointImpedance`, `AxisCompliance` (from mujoco_rl_bed/control).
`mj_math` holds their allocation-free helpers (DLS, quaternion error, gravity torque).
The numpy outer loops (`HybridAdmittance`, `WrenchCompensator`, ...) stay in `armos_core.control`.
"""

from .axis_compliance import AxisCompliance, AxisComplianceCfg
from .base import Controller, ControllerCfg
from .cartesian_impedance import CartesianImpedance, CartesianImpedanceCfg
from .joint_impedance import JointImpedance, JointImpedanceCfg

__all__ = [
    "Controller", "ControllerCfg",
    "CartesianImpedance", "CartesianImpedanceCfg",
    "JointImpedance", "JointImpedanceCfg",
    "AxisCompliance", "AxisComplianceCfg",
]
