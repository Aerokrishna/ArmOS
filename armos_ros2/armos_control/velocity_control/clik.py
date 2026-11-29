"""ROS-free pieces of the dls_ik control step, shared by the node and the MuJoCo nullspace experiment.

    twist   = clamp([kp_lin * e_pos, kp_rot * e_rot] (+ feed-forward))
    z       = null_z(objective)                      (NullSpaceObjectives, |z| <= max_null_vel)
                                                     force_* objectives: push direction in the J frame
    q_dot   = DampedLeastSquares.solve(J, twist, z)  (J# twist + N z)
    q_dot   = scale_joint_vel(q_dot)                 (whole vector to max_joint_vel)
    q_dot   = limit_guard(q, q_dot)                  (no motion further into a limit)

Quaternions are (w, x, y, z); errors and twists are in the base frame.
"""

import math

import numpy as np

from armos_core.kinematics.dls import NullSpaceObjectives
from armos_core.math.so3 import quat_conj, quat_mul

# null_objective -> NullSpaceObjectives method (None: not a gradient objective)
NULL_OBJECTIVES = {
    'none': None,
    'topic': None,
    'joint_limits': 'joint_limit_null',
    'manipulability': 'manipulability_null',
    'singularity': 'singularity_distance_null',
    'posture': 'posture_null',
    'force_max': 'force_null',           # p = force_p (large): maximise the force along the direction
    'force_distribution': 'force_null',  # p = 2: spread the push's torque over the joints
}
FORCE_FRAMES = ('base', 'tool')


def quat_error(q_des: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] of q_des * q^-1 (w, x, y, z): the base-frame rotation taking q to q_des."""
    q_err = quat_mul(q_des, quat_conj(q))
    if q_err[0] < 0.0:                       # same rotation, shortest way round
        q_err = -q_err
    v = q_err[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    return (2.0 * math.atan2(s, q_err[0]) / s) * v


def clamp_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v * (max_norm / n) if n > max_norm else v


def pose_twist(e_pos: np.ndarray, e_rot: np.ndarray, kp_lin: float, kp_rot: float,
               max_lin_vel: float, max_ang_vel: float, v_ff=None) -> np.ndarray:
    """[kp_lin e_pos, kp_rot e_rot] (+ feed-forward twist v_ff), each half clamped in norm."""
    v, w = kp_lin * e_pos, kp_rot * e_rot
    if v_ff is not None:
        v, w = v + v_ff[:3], w + v_ff[3:]
    return np.concatenate((clamp_norm(v, max_lin_vel), clamp_norm(w, max_ang_vel)))


def null_z(objectives: NullSpaceObjectives, objective: str, q: np.ndarray, gain: float,
           max_null_vel: float, q_ref=None, force_dir=None, force_p: float = 8.0) -> np.ndarray:
    """z of a gradient objective (see NULL_OBJECTIVES), |z| clamped to max_null_vel; zeros for 'none'.

    q_ref: posture target ('posture'). force_dir: push direction in the frame of objectives.jac_fn,
    (3,) force or (6,) wrench ('force_*', see force_direction_world). force_p: p of 'force_max'.
    """
    method = NULL_OBJECTIVES[objective]
    if method is None:
        return np.zeros(objectives.n)
    if objective == 'posture':
        z = objectives.posture_null(q, q_ref, gain)
    elif method == 'force_null':
        if force_dir is None:
            raise ValueError(f'{objective} needs force_dir')
        z = objectives.force_null(q, force_dir, gain, p=2.0 if objective == 'force_distribution' else force_p)
    else:
        z = getattr(objectives, method)(q, gain)
    return clamp_norm(z, max_null_vel)


def force_direction_world(direction, frame: str, R_w_base: np.ndarray, R_w_ee: np.ndarray) -> np.ndarray:
    """Push direction given in `frame` ('base' or 'tool' = EE frame axes) -> world (the J frame).

    direction: (3,) force or (6,) wrench [f; m]; both halves are rotated. 'tool' follows the EE, e.g.
    [0, 0, 1] pushes along the tool z axis (approach direction) wherever the hand points.
    """
    if frame not in FORCE_FRAMES:
        raise ValueError(f'force frame must be one of {FORCE_FRAMES}, got {frame!r}')
    d = np.asarray(direction, dtype=float).ravel()
    if d.size not in (3, 6):
        raise ValueError(f'force direction needs 3 or 6 values, got {d.size}')
    R = R_w_base if frame == 'base' else R_w_ee
    return R @ d if d.size == 3 else np.concatenate((R @ d[:3], R @ d[3:]))


def scale_joint_vel(qd: np.ndarray, max_joint_vel: float) -> np.ndarray:
    """Scale the whole vector so max |qd_i| <= max_joint_vel (keeps the Cartesian direction)."""
    peak = np.max(np.abs(qd))
    return qd * (max_joint_vel / peak) if peak > max_joint_vel else qd


def limit_guard(q: np.ndarray, qd: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, margin: float):
    """Zero the joints within `margin` of a limit that move towards it. Returns (qd, held mask)."""
    held = ((q <= q_lo + margin) & (qd < 0.0)) | ((q >= q_hi - margin) & (qd > 0.0))
    if np.any(held):
        qd = qd.copy()
        qd[held] = 0.0
    return qd, held
