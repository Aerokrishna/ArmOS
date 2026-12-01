"""Single-arm Cartesian pose tracking with damped least squares (velocity resolved, kinematic).

Pure numpy. Per control tick, for a desired pose (p_d, R_d) with feedforward twist (v_ff, w_ff):

    v     = limit(v_ff + kp_pos * (p_d - p),        max_lin_vel)
    w     = limit(w_ff + kp_rot * log(R_d R^T),     max_ang_vel)
    q_dot = J^T (J J^T + damping^2 I)^-1 [v; w]  (+ null-space term), scaled to max_joint_vel

p, R, J (LOCAL_WORLD_ALIGNED at the TCP) and the targets must be in the same frame (e.g. the arm
base). Used by the single-arm DLS test and, per arm, by the bimanual DLS controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from armos_core.kinematics.dls import dls_joint_velocity
from armos_core.math.limits import limit_norm
from armos_core.math.so3 import rot_to_rotvec


@dataclass
class PoseTrackingCfg:
    """Gains and limits of the pose-tracking DLS law.

    Attributes:
        kp_pos, kp_rot: Feedback gains on the position / rotation error [1/s].
        max_lin_vel, max_ang_vel: Twist norm limits [m/s, rad/s] (feedforward + feedback).
        damping: DLS damping lambda.
        max_joint_vel: Uniform joint-speed scaling limit [rad/s].
        joint_limit_gain: Null-space pull towards the joint mid-range [rad/s per unit] (0 = off).
    """

    kp_pos: float = 2.0
    kp_rot: float = 2.0
    max_lin_vel: float = 0.15
    max_ang_vel: float = 0.6
    damping: float = 0.05
    max_joint_vel: float = 0.6
    joint_limit_gain: float = 0.0


def pose_error(p_d, R_d, p, R) -> tuple[np.ndarray, np.ndarray]:
    """(p_d - p, log(R_d R^T)): position error and rotation-vector error, in the frame of the inputs."""
    return (np.asarray(p_d, dtype=float) - np.asarray(p, dtype=float),
            rot_to_rotvec(np.asarray(R_d, dtype=float) @ np.asarray(R, dtype=float).T))


def joint_limit_violation(q, qd, q_lo, q_hi, margin: float):
    """Index of the first joint inside `margin` of a limit and still moving towards it, else None."""
    q, qd = np.asarray(q), np.asarray(qd)
    lo = (q < np.asarray(q_lo) + margin) & (qd < 0.0)
    hi = (q > np.asarray(q_hi) - margin) & (qd > 0.0)
    bad = np.flatnonzero(lo | hi)
    return None if bad.size == 0 else int(bad[0])


def joint_limit_distance(q, q_lo, q_hi) -> float:
    """Smallest distance of any joint to its limit [rad] (negative: outside)."""
    q = np.asarray(q)
    return float(np.min(np.minimum(q - np.asarray(q_lo), np.asarray(q_hi) - q)))


class PoseTracker:
    """DLS pose-tracking law for one arm (stateless apart from its configuration)."""

    def __init__(self, cfg: PoseTrackingCfg | None = None, q_lo=None, q_hi=None):
        """
        Args:
            cfg: Gains and limits.
            q_lo, q_hi: Joint limits (n,); needed only if cfg.joint_limit_gain > 0.
        """
        self.cfg = cfg or PoseTrackingCfg()
        self.q_lo = None if q_lo is None else np.asarray(q_lo, dtype=float)
        self.q_hi = None if q_hi is None else np.asarray(q_hi, dtype=float)
        if self.cfg.joint_limit_gain > 0.0 and (self.q_lo is None or self.q_hi is None):
            raise ValueError("joint_limit_gain > 0 needs q_lo and q_hi")

    def command(self, q, p, R, J, p_d, R_d, v_ff=None, w_ff=None):
        """Joint velocity towards (p_d, R_d).

        Args:
            q: Measured joint positions (n,) (only used by the null-space term).
            p, R, J: Measured TCP position, rotation and Jacobian (6, n), same frame as the targets.
            p_d, R_d: Desired TCP pose.
            v_ff, w_ff: Feedforward twist (default zero).

        Returns:
            (q_dot (n,), |position error| [m], |rotation error| [rad]).
        """
        c = self.cfg
        e_p, e_r = pose_error(p_d, R_d, p, R)
        v = limit_norm((np.zeros(3) if v_ff is None else v_ff) + c.kp_pos * e_p, c.max_lin_vel)
        w = limit_norm((np.zeros(3) if w_ff is None else w_ff) + c.kp_rot * e_r, c.max_ang_vel)
        z = None
        if c.joint_limit_gain > 0.0:
            mid, rng = 0.5 * (self.q_lo + self.q_hi), self.q_hi - self.q_lo
            z = -c.joint_limit_gain * 2.0 * (np.asarray(q) - mid) / rng ** 2
        qd = dls_joint_velocity(J, np.concatenate((v, w)), c.damping, c.max_joint_vel, z)
        return qd, float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
