"""Damped least squares (DLS) differential IK: Cartesian velocity -> joint velocity."""

from __future__ import annotations

import numpy as np


def damped_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    """Damped pseudo-inverse J# = J^T (J J^T + lam^2 I)^-1 (allocating reference version).

    Args:
        J: Jacobian, shape (m, n).
        lam: Damping factor lambda (>= 0).

    Returns:
        J#, shape (n, m).
    """
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (lam * lam) * np.eye(m))


def dls_joint_velocity(J: np.ndarray, twist: np.ndarray, lam: float, max_joint_vel: float = 0.0,
                       null_space=None) -> np.ndarray:
    """Joint velocity for a twist: q_dot = J^T (J J^T + lam^2 I)^-1 twist (+ N z), then scaled down
    uniformly so that no joint exceeds `max_joint_vel` (keeps the direction; 0 = no limit).

    Args:
        J: Jacobian (m, n), same frame as `twist`.
        twist: (m,) desired twist [v; w].
        lam: Damping factor lambda.
        max_joint_vel: Per-joint speed limit [rad/s] (<= 0: none).
        null_space: Optional secondary joint velocity z (n,); only N z = (I - J^+ J) z is added.
    """
    J = np.asarray(J, dtype=np.float64)
    m = J.shape[0]
    qd = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(m), np.asarray(twist, dtype=np.float64))
    if null_space is not None:
        z = np.asarray(null_space, dtype=np.float64)
        qd = qd + (z - np.linalg.pinv(J) @ (J @ z))
    peak = float(np.max(np.abs(qd))) if qd.size else 0.0
    if max_joint_vel > 0.0 and peak > max_joint_vel:
        qd = qd * (max_joint_vel / peak)
    return qd


class DampedLeastSquares:
    """Damped least squares on a fixed-size Jacobian: q_dot = J# v."""

    def __init__(self, m: int, n: int, lam: float, verbose: bool = False) -> None:
        """
        Args:
            m: Task-space dimension (6).
            n: Joint-space dimension (7).
            lam: Damping factor lambda.
            verbose: Print z on every `solve`.
        """
        self.m, self.n = m, n
        self.lam = float(lam)
        self.lam2 = self.lam ** 2
        self.verbose = verbose

    def solve(self, J: np.ndarray, cartesian_vel: np.ndarray, null_space=None) -> np.ndarray:
        """Joint velocity for a Cartesian velocity.

        Args:
            J: Jacobian, shape (m, n), in the same frame as `cartesian_vel`.
            cartesian_vel: Twist (v, w) [m/s, rad/s], shape (m,).
            null_space: Secondary joint velocity z [rad/s], shape (n,); only N z is applied.
                None: no nullspace term (pure DLS).

        Returns:
            q_dot [rad/s], shape (n,).
        """
        J = np.asarray(J, dtype=np.float64)
        v = np.asarray(cartesian_vel, dtype=np.float64)
        if J.shape != (self.m, self.n):
            raise ValueError(f"J has shape {J.shape}, expected {(self.m, self.n)}")
        if v.shape != (self.m,):
            raise ValueError(f"cartesian_vel has shape {v.shape}, expected {(self.m,)}")

        q_cart = damped_pinv(J, self.lam) @ v
        if null_space is None:
            return q_cart

        z = np.asarray(null_space, dtype=np.float64)
        if z.shape != (self.n,):
            raise ValueError(f"null_space has shape {z.shape}, expected {(self.n,)}")
        if self.verbose:
            print("z : ", z)

        N = np.eye(self.n) - np.linalg.pinv(J) @ J
        q_null = N @ z

        q_total = q_cart + q_null
        return q_total

    @staticmethod
    def manipulability(J: np.ndarray) -> float:
        """Yoshikawa manipulability sqrt(det(J J^T)) = product of the singular values of J.

        0 at a singularity. Mixes m and rad when J has both blocks; pass J[:3] or J[3:] for the
        translational or rotational part alone.
        """
        return float(np.prod(np.linalg.svd(J, compute_uv=False)))

    @staticmethod
    def singularity_distance(J: np.ndarray) -> float:
        """Inverse condition number sigma_min / sigma_max of J: 0 at a singularity, 1 when isotropic."""
        sv = np.linalg.svd(J, compute_uv=False)
        return 0.0 if sv[0] < 1e-12 else float(sv[-1] / sv[0])


class NullSpaceObjectives:
    """Secondary objectives for the nullspace term: each `*_null(q)` returns z [rad/s], shape (n,).

    z = +gain * grad(objective) for objectives to maximise, -gain * grad for ones to minimise. Pass
    it to `DampedLeastSquares.solve(J, v, z)`, which keeps only N z, the part that does not move the
    end effector.

    `posture_null` needs a reference posture q_ref instead.

    The manipulability, singularity-distance and force gradients are central differences over q, so
    they need the Jacobian at arbitrary q: `jac_fn(q) -> J (m, n)`. Any frame works for the first two
    (rotating J's rows leaves its singular values unchanged); the force objectives need J's rows in
    the frame of the force direction u. jac_fn must not disturb the caller's own kinematics state.

    Force objectives (`force_null`): the arm pushes on the environment with a wrench F u along a
    fixed unit direction u (base frame, J's rows [v; w]). Statics: tau = g(q) + J^T u F. With
    a = J^T u (torque per newton) and b_i = tau_max_i - sign(a_i) g_i (torque left on joint i in the
    direction the push loads it), the largest push before a joint saturates is
        F_max = min_i b_i / |a_i|                          (`max_force`)
    and the smooth cost is
        c_p = || a / b ||_p                                (`force_cost`)
    p = 2 spreads the load over the joints relative to their limits; large p tends to 1 / F_max
    (1 / F_max <= c_p <= n^(1/p) / F_max), i.e. maximises the force along u. Gravity is optional
    (`gravity_fn`); without it b = tau_max and the sign of u does not matter.
    """

    def __init__(self, q_min: np.ndarray, q_max: np.ndarray, jac_fn=None, eps: float = 1e-4,
                 tau_max=None, gravity_fn=None) -> None:
        """
        Args:
            q_min, q_max: Joint position limits [rad], shape (n,).
            jac_fn: q -> Jacobian (m, n); needed by `manipulability_null`,
                `singularity_distance_null` and `force_null`.
            eps: Central-difference step [rad].
            tau_max: Joint torque limits [N m], shape (n,); needed by `force_null`.
            gravity_fn: q -> gravity torque g(q) [N m], shape (n,), the torque that holds the arm
                still; optional, used by `force_null` (None: torque budget is tau_max alone).
        """
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)
        self.q_mid = 0.5 * (self.q_min + self.q_max)
        self.q_range = self.q_max - self.q_min
        self.n = self.q_min.size
        self.jac_fn = jac_fn
        self.eps = float(eps)
        self.tau_max = None if tau_max is None else np.asarray(tau_max, dtype=np.float64)
        self.gravity_fn = gravity_fn

    # ------------------------------------------------------------------ objectives
    def joint_limit_cost(self, q: np.ndarray) -> float:
        """f(q) = sum_i ((q_i - q_mid_i) / (q_max_i - q_min_i))^2; 0 with every joint mid-range."""
        return float(np.sum(((q - self.q_mid) / self.q_range) ** 2))

    def joint_limit_null(self, q: np.ndarray, gain: float = 1.0) -> np.ndarray:
        """z = -gain * grad f: pushes every joint towards the middle of its range.

        grad f is analytic: df/dq_i = 2 (q_i - q_mid_i) / (q_max_i - q_min_i)^2.
        """
        q = np.asarray(q, dtype=np.float64)
        return -gain * 2.0 * (q - self.q_mid) / self.q_range ** 2

    def manipulability_null(self, q: np.ndarray, gain: float = 1.0) -> np.ndarray:
        """z = +gain * grad w, w = sqrt(det(J J^T)): moves away from singularities."""
        return gain * self._gradient(DampedLeastSquares.manipulability, q)

    def singularity_distance_null(self, q: np.ndarray, gain: float = 1.0) -> np.ndarray:
        """z = +gain * grad(sigma_min / sigma_max): makes J better conditioned (rounder ellipsoid)."""
        return gain * self._gradient(DampedLeastSquares.singularity_distance, q)

    @staticmethod
    def posture_cost(q: np.ndarray, q_ref: np.ndarray, weights=None) -> float:
        """g(q) = 1/2 sum_i w_i (q_i - q_ref_i)^2; 0 at the reference posture."""
        e = np.asarray(q, dtype=np.float64) - np.asarray(q_ref, dtype=np.float64)
        w = 1.0 if weights is None else np.asarray(weights, dtype=np.float64)
        return float(0.5 * np.sum(w * e * e))

    @staticmethod
    def posture_null(q: np.ndarray, q_ref: np.ndarray, gain: float = 1.0, weights=None) -> np.ndarray:
        """z = -gain * grad g = -gain * W (q - q_ref): pulls the joints towards q_ref while the EE moves.

        weights: per-joint w_i (default 1); 0 frees a joint, so a single joint can be held.
        """
        e = np.asarray(q, dtype=np.float64) - np.asarray(q_ref, dtype=np.float64)
        w = 1.0 if weights is None else np.asarray(weights, dtype=np.float64)
        return -gain * w * e

    # ------------------------------------------------------------------ force along a direction
    @staticmethod
    def _force_terms(J: np.ndarray, u: np.ndarray, tau_max: np.ndarray, tau_g=None):
        """a = J^T u_hat (torque per newton) and b (torque budget in the direction a loads each joint)."""
        J = np.asarray(J, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64).ravel()
        if u.size == 3 and J.shape[0] == 6:
            u = np.concatenate((u, np.zeros(3)))          # pure force at the EE point, no moment
        if u.size != J.shape[0]:
            raise ValueError(f"direction has {u.size} values, J has {J.shape[0]} rows")
        norm = np.linalg.norm(u)
        if norm < 1e-12:
            raise ValueError("force direction is zero")
        a = J.T @ (u / norm)
        tau_max = np.asarray(tau_max, dtype=np.float64)
        b = tau_max if tau_g is None else tau_max - np.sign(a) * np.asarray(tau_g, dtype=np.float64)
        return a, np.maximum(b, 1e-9 * tau_max)          # gravity alone at the limit: budget ~0

    @staticmethod
    def max_force(J: np.ndarray, u: np.ndarray, tau_max: np.ndarray, tau_g=None) -> float:
        """Largest force [N] (or wrench magnitude) along u before a joint torque limit is reached.

        F_max = min_i b_i / |a_i|, a = J^T u_hat, b_i = tau_max_i - sign(a_i) tau_g_i. inf when no
        joint is loaded (u in the left nullspace of J^T: a singular direction the structure holds).
        """
        a, b = NullSpaceObjectives._force_terms(J, u, tau_max, tau_g)
        loaded = np.abs(a) > 1e-12
        return float(np.min(b[loaded] / np.abs(a[loaded]))) if np.any(loaded) else float("inf")

    @staticmethod
    def force_cost(J: np.ndarray, u: np.ndarray, tau_max: np.ndarray, p: float = 2.0, tau_g=None) -> float:
        """c_p = || a / b ||_p: normalised joint torque per newton along u (lower is better).

        p = 2: torque spread over the joints relative to their budgets. p -> inf: 1 / F_max.
        """
        a, b = NullSpaceObjectives._force_terms(J, u, tau_max, tau_g)
        x = np.abs(a / b)
        peak = np.max(x)
        if peak == 0.0:
            return 0.0
        return float(peak * np.sum((x / peak) ** p) ** (1.0 / p))   # overflow/underflow-safe p-norm

    def force_null(self, q: np.ndarray, u: np.ndarray, gain: float = 1.0, p: float = 2.0) -> np.ndarray:
        """z = -gain * grad log c_p(q): self-motion that lowers the joint load of a push along u.

        u: unit (or any length) direction in J's frame, shape (3,) force or (6,) wrench [f; m]; it is
        held fixed in that frame while q varies (the nullspace keeps the EE pose). The log makes the
        gradient scale-free (grad c / c): gain is in rad/s per unit relative change, whatever the
        force units, tau_max or direction. p = 2 spreads the load; large p (8+) raises F_max.
        """
        if self.tau_max is None:
            raise ValueError("force_null needs tau_max")
        u = np.asarray(u, dtype=np.float64)

        def log_cost(qq):
            tau_g = None if self.gravity_fn is None else self.gravity_fn(qq)
            return np.log(max(self.force_cost(self.jac_fn(qq), u, self.tau_max, p, tau_g), 1e-300))

        return -gain * self._gradient_q(log_cost, q)

    # ------------------------------------------------------------------ helpers
    def _gradient(self, metric, q: np.ndarray) -> np.ndarray:
        """Central difference of metric(J(q)) over q."""
        return self._gradient_q(lambda qq: metric(self.jac_fn(qq)), q)

    def _gradient_q(self, fun, q: np.ndarray) -> np.ndarray:
        """Central difference d fun(q) / dq_i = (fun(q + eps e_i) - fun(q - eps e_i)) / (2 eps)."""
        if self.jac_fn is None:
            raise ValueError("this objective needs jac_fn (q -> J)")
        q = np.asarray(q, dtype=np.float64)
        grad = np.zeros(self.n)
        dq = np.zeros(self.n)
        for i in range(self.n):
            dq[i] = self.eps
            grad[i] = (fun(q + dq) - fun(q - dq)) / (2.0 * self.eps)
            dq[i] = 0.0
        return grad 