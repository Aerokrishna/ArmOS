# armos_core tests

- `test_admittance.py`: `HybridAdmittance` (base / TCP axes, deadband, max deviation) and `ExternalWrench`
  (tare, sign, moment transport). Pure numpy, no simulator.

The torque laws (`CartesianImpedance`, `JointImpedance`, `AxisCompliance`) live in `armos_sim.control` and are
tested in `armos_sim/tests/test_controller.py` (moved from `mujoco_rl_bed/tests/test_controller.py`).
