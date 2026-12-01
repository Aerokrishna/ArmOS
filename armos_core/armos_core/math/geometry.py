"""Point-set geometry: sphere-cloud distance (arm-to-arm clearance) and rigid point-set fitting
(base-to-base calibration). Pure numpy."""

from __future__ import annotations

import numpy as np


def sphere_clearance(centers_a, radii_a, centers_b, radii_b) -> float:
    """Smallest surface-to-surface distance between two sets of spheres [m] (negative: overlap).

    Args:
        centers_a: (N, 3) sphere centers; radii_a: scalar or (N,).
        centers_b: (M, 3) sphere centers; radii_b: scalar or (M,).
    """
    a = np.asarray(centers_a, dtype=float).reshape(-1, 3)
    b = np.asarray(centers_b, dtype=float).reshape(-1, 3)
    ra = np.broadcast_to(np.asarray(radii_a, dtype=float), (a.shape[0],))
    rb = np.broadcast_to(np.asarray(radii_b, dtype=float), (b.shape[0],))
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1) - ra[:, None] - rb[None, :]
    return float(d.min())


def fit_rigid_transform(points_src, points_dst) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares rigid transform (Kabsch / SVD): points_dst ~ R points_src + t.

    Args:
        points_src: (N, 3) points in the source frame.
        points_dst: (N, 3) the same points in the destination frame. N >= 3, not collinear (use
            N >= 4 well spread, non-coplanar points for a good fit).

    Returns:
        (R (3, 3), t (3,), rms residual [m]). (R, t) is the pose of the source frame in the
        destination frame.
    """
    P = np.asarray(points_src, dtype=float).reshape(-1, 3)
    Q = np.asarray(points_dst, dtype=float).reshape(-1, 3)
    if P.shape != Q.shape or P.shape[0] < 3:
        raise ValueError("need two (N, 3) point sets with N >= 3")
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    U, S, Vt = np.linalg.svd(H)
    if S[1] < 1e-9 * max(S[0], 1e-12):
        raise ValueError("points are (nearly) collinear")
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cq - R @ cp
    rms = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return R, t, rms


def fit_translation(points_src, points_dst, R) -> tuple[np.ndarray, float]:
    """Translation only, rotation known: points_dst ~ R points_src + t. One point is enough.

    Returns (t (3,), rms residual [m]; 0 for a single point, so it checks nothing then).
    """
    P = np.asarray(points_src, dtype=float).reshape(-1, 3)
    Q = np.asarray(points_dst, dtype=float).reshape(-1, 3)
    if P.shape != Q.shape or P.shape[0] < 1:
        raise ValueError("need two (N, 3) point sets with N >= 1")
    R = np.asarray(R, dtype=float).reshape(3, 3)
    t = (Q - P @ R.T).mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return t, rms


def fit_yaw_translation(points_src, points_dst, R_level=None) -> tuple[np.ndarray, np.ndarray, float]:
    """Yaw about z + translation (both frames level, e.g. bases on one table): points_dst ~
    Rz(yaw) R_level points_src + t. Needs >= 2 points with different x/y.

    Returns (R (3, 3), t (3,), rms residual [m]).
    """
    P = np.asarray(points_src, dtype=float).reshape(-1, 3)
    Q = np.asarray(points_dst, dtype=float).reshape(-1, 3)
    if P.shape != Q.shape or P.shape[0] < 2:
        raise ValueError("need two (N, 3) point sets with N >= 2")
    if R_level is not None:
        P = P @ np.asarray(R_level, dtype=float).reshape(3, 3).T
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    a, b = P[:, :2] - cp[:2], Q[:, :2] - cq[:2]
    if np.max(np.linalg.norm(a, axis=1)) < 1e-6:
        raise ValueError("points need different x / y to fix the yaw")
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    c, s_ = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    t = cq - Rz @ cp
    R = Rz if R_level is None else Rz @ np.asarray(R_level, dtype=float).reshape(3, 3)
    rms = float(np.sqrt(np.mean(np.sum((P @ Rz.T + t - Q) ** 2, axis=1))))
    return R, t, rms
