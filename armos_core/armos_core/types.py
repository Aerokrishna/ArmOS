"""Shared types: robot state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RobotState:
    """Snapshot of one arm, as the outer-loop controllers and ROS nodes exchange it.

    Attributes:
        t: Time [s].
        q, dq, tau: Joint positions [rad], velocities [rad/s], torques [Nm].
        tcp_pos: TCP position in the arm base frame [m].
        tcp_quat: TCP orientation in the arm base frame (w, x, y, z).
        tcp_twist: TCP twist (v, w) in the base frame [m/s, rad/s].
        ext_wrench: External wrench (f, tau) in the base frame, robot-on-environment [N, Nm].
    """

    t: float = 0.0
    q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dq: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tcp_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tcp_quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    tcp_twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    ext_wrench: np.ndarray = field(default_factory=lambda: np.zeros(6))
