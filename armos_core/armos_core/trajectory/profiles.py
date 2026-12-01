"""Time-scaled Cartesian pose segments (minimum-jerk), and the single-arm axis test pattern.

Pure numpy. A `PoseSegment` moves a pose from (p_a, R_a) to (p_b, R_b) in `duration` s:

    p(t) = p_a + s(t) dp                      straight line
    R(t) = exp(s(t) dtheta) R_a               geodesic, dtheta = log(R_b R_a^T) (base / world axes)

with the quintic blend s = 10 tau^3 - 15 tau^4 + 6 tau^5, tau = t / T, which has zero velocity and
acceleration at both ends. `reference(t)` also returns the feedforward twist (s_dot dp, s_dot dtheta).
"""

from __future__ import annotations

import math

import numpy as np

from armos_core.math.so3 import rot_to_rotvec, rotvec_to_rot

# axis name -> (index, is_rotation)
AXES = {"x": (0, False), "y": (1, False), "z": (2, False),
        "rx": (0, True), "ry": (1, True), "rz": (2, True)}


def quintic(tau: float) -> tuple[float, float]:
    """Minimum-jerk blend s(tau) and ds/dtau on tau in [0, 1] (clamped); zero vel / acc at both ends."""
    tau = min(max(tau, 0.0), 1.0)
    s = tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)
    ds = 30.0 * tau * tau * (1.0 - tau) ** 2
    return s, ds


class PoseSegment:
    """Straight-line (position) / geodesic (orientation) move from pose a to pose b in `duration` s."""

    def __init__(self, label: str, p_a, R_a, p_b, R_b, duration: float):
        if duration <= 0.0:
            raise ValueError("duration must be positive")
        self.label = label
        self.p_a = np.asarray(p_a, dtype=float).reshape(3).copy()
        self.R_a = np.asarray(R_a, dtype=float).reshape(3, 3).copy()
        self.T = float(duration)
        self.dp = np.asarray(p_b, dtype=float).reshape(3) - self.p_a
        self.dw = rot_to_rotvec(np.asarray(R_b, dtype=float) @ self.R_a.T)

    def reference(self, t: float):
        """Desired (p, R, v_ff, w_ff) at time t [s] into the segment (frame of the input poses)."""
        s, ds = quintic(t / self.T)
        sdot = ds / self.T
        return (self.p_a + s * self.dp, rotvec_to_rot(s * self.dw) @ self.R_a,
                sdot * self.dp, sdot * self.dw)


def axis_pattern(p0, R0, axes, frame: str = "base", translation: float = 0.10,
                 rotation: float = math.radians(10.0), move_time: float = 4.0,
                 hold_time: float = 1.0) -> list[PoseSegment]:
    """start -> +offset -> start -> -offset -> start for every axis, with holds at each end.

    Args:
        p0, R0: Start pose.
        axes: Names from `AXES` ("x", "y", "z", "rx", "ry", "rz").
        frame: "base" (axes of the input frame) or "tool" (axes of R0).
        translation: Offset for x / y / z [m].
        rotation: Offset for rx / ry / rz [rad], about the start point.
        move_time, hold_time: Duration of each move / each hold [s].
    """
    bad = [a for a in axes if a not in AXES]
    if bad:
        raise ValueError(f"unknown axes {bad}; use any of {list(AXES)}")
    if frame not in ("base", "tool"):
        raise ValueError("frame must be 'base' or 'tool'")
    p0 = np.asarray(p0, dtype=float).reshape(3)
    R0 = np.asarray(R0, dtype=float).reshape(3, 3)
    segs = []
    for name in axes:
        k, is_rot = AXES[name]
        axis = np.eye(3)[k] if frame == "base" else R0[:, k]
        for sign in (+1.0, -1.0):
            if is_rot:
                p_b, R_b = p0, rotvec_to_rot(sign * rotation * axis) @ R0
                tag = f"{name} {sign * math.degrees(rotation):+.0f} deg"
            else:
                p_b, R_b = p0 + sign * translation * axis, R0
                tag = f"{name} {sign * translation * 100:+.0f} cm"
            segs += [PoseSegment(f"{tag}: go", p0, R0, p_b, R_b, move_time),
                     PoseSegment(f"{tag}: hold", p_b, R_b, p_b, R_b, hold_time),
                     PoseSegment(f"{tag}: return", p_b, R_b, p0, R0, move_time),
                     PoseSegment(f"{tag}: hold start", p0, R0, p0, R0, hold_time)]
    return segs
