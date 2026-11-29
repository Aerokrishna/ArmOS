"""NullSpaceObjectives force objectives: max_force, force_cost, force_null. Pure numpy, no simulator.

The self-motion tests use a planar 3R arm in a vertical plane with a 2-D position task: one redundant
joint, so a 1-D nullspace like the FR3's with a 6-D task.
"""

from __future__ import annotations

import numpy as np
import pytest

from armos_core.kinematics.dls import DampedLeastSquares, NullSpaceObjectives

# ------------------------------------------------------------------ planar 3R arm (x-y plane, gravity -y)
L = np.array([0.40, 0.35, 0.25])          # link lengths [m]
M = np.array([3.0, 2.0, 1.0])             # point masses at the link tips [kg]
G = 9.81
TAU_MAX = np.array([60.0, 40.0, 8.0])     # weak wrist, like the FR3's 87 / 12 N m
Q_LO, Q_HI = np.full(3, -2.9), np.full(3, 2.9)


def fk(q):
    th = np.cumsum(q)
    return np.array([np.sum(L * np.cos(th)), np.sum(L * np.sin(th))])


def jac(q):
    th = np.cumsum(q)
    J = np.zeros((2, 3))
    for i in range(3):
        J[0, i] = -np.sum(L[i:] * np.sin(th[i:]))
        J[1, i] = np.sum(L[i:] * np.cos(th[i:]))
    return J


def gravity(q):
    """Holding torque dV/dq, V = g sum_k M_k y_k (y_k: height of tip k)."""
    th = np.cumsum(q)
    tau = np.zeros(3)
    for i in range(3):
        for k in range(i, 3):
            tau[i] += M[k] * G * np.sum(L[i:k + 1] * np.cos(th[i:k + 1]))
    return tau


def planar(gravity_on=True):
    return NullSpaceObjectives(Q_LO, Q_HI, jac, tau_max=TAU_MAX, gravity_fn=gravity if gravity_on else None)


# Two postures with the same EE point (0.759, 0.444): Q_FLAT has the last link horizontal
# (q1 + q2 + q3 = 0), Q0 tilts it up by 0.6 rad. Along that self-motion, F_max pushing down rises from
# 42 N (Q_FLAT, the worst posture) to 122 N, and pushing sideways peaks near Q_FLAT (142 N).
Q_FLAT = np.array([0.3, 0.9, -1.2])
Q0 = np.array([-0.0291, 1.1481, -0.519])
DOWN = np.array([0.0, -1.0])
SIDE = np.array([1.0, 0.0])


def self_motion(obj, q, u, p, gain=0.5, steps=1500, dt=0.004, kp=5.0):
    """Hold the EE at fk(q) and run z = force_null; returns the final q and the costs on the way."""
    dls = DampedLeastSquares(2, 3, 0.01)
    p0 = fk(q)
    costs = []
    for _ in range(steps):
        J = jac(q)
        costs.append(obj.force_cost(J, u, TAU_MAX, p, gravity(q) if obj.gravity_fn else None))
        q = q + dt * dls.solve(J, kp * (p0 - fk(q)), obj.force_null(q, u, gain, p))
    return q, np.array(costs)


# ------------------------------------------------------------------ statics
@pytest.mark.parametrize("with_gravity", [False, True])
def test_max_force_saturates_exactly_the_weakest_joint(with_gravity):
    rng = np.random.default_rng(0)
    tau_max = np.array([87.0] * 4 + [12.0] * 3)
    for _ in range(200):
        J = rng.normal(size=(6, 7)) * 0.4
        u = rng.normal(size=6)
        tau_g = rng.uniform(-0.6, 0.6, 7) * tau_max if with_gravity else None
        F = NullSpaceObjectives.max_force(J, u, tau_max, tau_g)
        tau = (0.0 if tau_g is None else tau_g) + J.T @ (u / np.linalg.norm(u)) * F
        assert np.all(np.abs(tau) <= tau_max * (1 + 1e-9))                 # no joint over its limit
        assert np.max(np.abs(tau) / tau_max) == pytest.approx(1.0)          # and one exactly at it


def test_max_force_without_load_is_infinite():
    J = np.zeros((6, 7))
    J[0, 0] = 1.0                                                           # only x is actuated
    assert NullSpaceObjectives.max_force(J, [0, 1, 0], np.ones(7)) == float("inf")


def test_large_p_cost_tends_to_inverse_max_force():
    rng = np.random.default_rng(1)
    tau_max = np.array([87.0] * 4 + [12.0] * 3)
    for _ in range(50):
        J, u = rng.normal(size=(6, 7)), rng.normal(size=3)
        inv_f = 1.0 / NullSpaceObjectives.max_force(J, u, tau_max)
        costs = [NullSpaceObjectives.force_cost(J, u, tau_max, p) for p in (2.0, 4.0, 8.0, 64.0, 400.0)]
        assert np.all(np.diff(costs) <= 1e-12)                              # ||.||_p decreases in p
        for p, c in zip((2.0, 4.0, 8.0, 64.0, 400.0), costs):
            assert inv_f * (1 - 1e-9) <= c <= 7 ** (1 / p) * inv_f * (1 + 1e-9)
        assert costs[-1] == pytest.approx(inv_f, rel=0.01)


def test_force_cost_ignores_direction_length_and_sign_without_gravity():
    rng = np.random.default_rng(2)
    J, u = rng.normal(size=(6, 7)), rng.normal(size=3)
    c = NullSpaceObjectives.force_cost(J, u, np.ones(7), 8.0)
    assert NullSpaceObjectives.force_cost(J, 3.0 * u, np.ones(7), 8.0) == pytest.approx(c)
    assert NullSpaceObjectives.force_cost(J, -u, np.ones(7), 8.0) == pytest.approx(c)


def test_gravity_makes_pushing_down_and_up_differ():
    J, tau_g = jac(Q0), gravity(Q0)
    down = NullSpaceObjectives.max_force(J, DOWN, TAU_MAX, tau_g)
    up = NullSpaceObjectives.max_force(J, -DOWN, TAU_MAX, tau_g)
    # Holding the arm up already loads the joints the way pushing up does: pushing down is stronger.
    assert down > up
    assert down > NullSpaceObjectives.max_force(J, DOWN, TAU_MAX)          # gravity helps pushing down


def test_three_vector_is_a_pure_force_and_bad_directions_raise():
    rng = np.random.default_rng(3)
    J, f = rng.normal(size=(6, 7)), rng.normal(size=3)
    assert NullSpaceObjectives.force_cost(J, f, np.ones(7)) == pytest.approx(
        NullSpaceObjectives.force_cost(J, np.r_[f, 0, 0, 0], np.ones(7)))
    with pytest.raises(ValueError):
        NullSpaceObjectives.force_cost(J, np.zeros(3), np.ones(7))
    with pytest.raises(ValueError):
        NullSpaceObjectives.force_cost(J, np.ones(4), np.ones(7))


# ------------------------------------------------------------------ gradient and z
def test_force_null_is_minus_gain_times_grad_log_cost():
    obj = planar()
    for p in (2.0, 8.0):
        def log_cost(q):
            return np.log(obj.force_cost(jac(q), DOWN, TAU_MAX, p, gravity(q)))
        h = 1e-6
        grad = np.array([(log_cost(Q0 + h * e) - log_cost(Q0 - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(obj.force_null(Q0, DOWN, gain=2.5, p=p), -2.5 * grad, rtol=1e-5, atol=1e-8)


def test_force_null_needs_tau_max():
    with pytest.raises(ValueError):
        NullSpaceObjectives(Q_LO, Q_HI, jac).force_null(Q0, DOWN)


def test_force_null_is_scale_free():
    """The log gradient does not change when every torque limit is scaled (no gravity)."""
    a = NullSpaceObjectives(Q_LO, Q_HI, jac, tau_max=TAU_MAX)
    b = NullSpaceObjectives(Q_LO, Q_HI, jac, tau_max=100.0 * TAU_MAX)
    np.testing.assert_allclose(a.force_null(Q0, SIDE, p=8.0), b.force_null(Q0, SIDE, p=8.0), rtol=1e-6)


# ------------------------------------------------------------------ self-motion with the EE held
@pytest.mark.parametrize("u", [DOWN, SIDE], ids=["down", "side"])
@pytest.mark.parametrize("with_gravity", [False, True], ids=["no_g", "g"])
def test_force_max_self_motion_raises_max_force_with_ee_fixed(u, with_gravity):
    obj = planar(with_gravity)
    q, costs = self_motion(obj, Q0.copy(), u, p=8.0)
    g0, g1 = (gravity(Q0), gravity(q)) if with_gravity else (None, None)
    f0 = NullSpaceObjectives.max_force(jac(Q0), u, TAU_MAX, g0)
    f1 = NullSpaceObjectives.max_force(jac(q), u, TAU_MAX, g1)
    assert np.linalg.norm(fk(q) - fk(Q0)) < 1e-3                            # EE held (< 1 mm)
    assert f1 > 1.1 * f0                                                    # >= 10 % more force
    assert np.all(np.diff(costs) <= 1e-9 * costs[0])                        # cost never goes up
    if u is SIDE:
        # Sideways has an interior optimum near Q_FLAT: it settles there (no nullspace gradient left).
        # Pushing down has none, F_max keeps rising along the whole self-motion, so it keeps moving.
        J = jac(q)
        N = np.eye(3) - np.linalg.pinv(J) @ J
        assert np.linalg.norm(N @ obj.force_null(q, u, 1.0, 8.0)) < 0.05 * np.linalg.norm(
            N @ obj.force_null(Q0, u, 1.0, 8.0))


def test_force_distribution_spreads_the_load():
    """p = 2 lowers || a / b ||_2 and the most loaded joint's share of it."""
    obj = planar()
    q, costs = self_motion(obj, Q0.copy(), DOWN, p=2.0)
    assert np.linalg.norm(fk(q) - fk(Q0)) < 1e-3
    assert costs[-1] < 0.9 * costs[0]
    assert np.all(np.diff(costs) <= 1e-9 * costs[0])

    def load(qq):
        a = jac(qq).T @ DOWN
        return np.abs(a) / (TAU_MAX - np.sign(a) * gravity(qq))
    assert load(q).max() < load(Q0).max()


def test_stationary_posture_gets_no_push():
    """At Q_FLAT pushing down is a minimum of F_max along the self-motion: the gradient has no
    nullspace component, so z cannot leave it (a local method; it needs a nudge or a better start)."""
    obj = planar()
    J = jac(Q_FLAT)
    N = np.eye(3) - np.linalg.pinv(J) @ J
    assert np.linalg.norm(N @ obj.force_null(Q_FLAT, DOWN, 1.0, 8.0)) < 1e-3 * np.linalg.norm(
        N @ obj.force_null(Q0, DOWN, 1.0, 8.0))


def test_force_objectives_leave_the_ee_alone_at_full_rank():
    """z enters only through N z: the instantaneous EE velocity of the nullspace term is zero."""
    obj = planar()
    J = jac(Q0)
    qd = DampedLeastSquares(2, 3, 0.01).solve(J, np.zeros(2), obj.force_null(Q0, DOWN, 3.0, 8.0))
    assert np.linalg.norm(qd) > 1e-3
    np.testing.assert_allclose(J @ qd, 0.0, atol=1e-10)
