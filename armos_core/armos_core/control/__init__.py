"""Control laws (no ROS, numpy only).

Outer loops: `HybridAdmittance` (one admittance law for sim and real, base or TCP axes),
`BimanualSync` (in `control.bimanual`). Wrench processing: `WrenchCompensator` (wrist F/T sensor
with a payload model, sim) and `ExternalWrench` (Franka-style external wrench estimate, real robot
and the sim bridge).

The torque laws that run on a MuJoCo plant (`CartesianImpedance`, `JointImpedance`,
`AxisCompliance`) live in `armos_sim.control`.
"""

from armos_core.control.external_wrench import ExternalWrench, ExternalWrenchCfg
from armos_core.control.hybrid_admittance import HybridAdmittance, HybridAdmittanceCfg
from armos_core.control.wrench_compensator import WrenchCompensator, WrenchCompensatorCfg

__all__ = [
    "HybridAdmittance", "HybridAdmittanceCfg",
    "WrenchCompensator", "WrenchCompensatorCfg",
    "ExternalWrench", "ExternalWrenchCfg",
]
