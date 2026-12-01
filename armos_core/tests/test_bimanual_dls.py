"""Bimanual DLS building blocks: profiles, pose tracking, geometry, BimanualSync extensions,
RigidPair and the BimanualDls core (on a Cartesian 'point arm', no Pinocchio)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from armos_core.control.bimanual import BimanualCfg, BimanualSync
from armos_core.control.bimanual_dls import BimanualDls, BimanualDlsCfg, Leg, SafetyStop
from armos_core.control.pose_tracking import PoseTracker, PoseTrackingCfg, joint_limit_violation
from armos_core.control.rigid_pair import RigidPair
from armos_core.kinematics.dls import dls_joint_velocity
from armos_core.math.geometry import (fit_rigid_transform, fit_translation, fit_yaw_translation,
                                      sphere_clearance)
from armos_core.math.se3 import make_T
from armos_core.math.so3 import rot_to_rotvec, rotvec_to_rot, rotZ
from armos_core.trajectory.profiles import PoseSegment, axis_pattern, quintic

DT = 0.005


# ---------------------------------------------------------------------- profiles
def test_quintic_ends_and_segment_feedforward():
    assert quintic(0.0) == (0.0, 0.0) and quintic(1.0) == (1.0, 0.0)
    R_b = rotvec_to_rot([0.0, 0.0, 0.3])
    seg = PoseSegment("s", [0, 0, 0], np.eye(3), [0.1, 0, 0], R_b, 2.0)
    p, R, v, w = seg.reference(2.0)
    assert np.allclose(p, [0.1, 0, 0]) and np.allclose(R, R_b) and np.allclose(v, 0) and np.allclose(w, 0)
    # feedforward = numerical derivative of the reference
    t, h = 0.7, 1e-6
    p1, R1, v1, w1 = seg.reference(t)
    p2, R2, _, _ = seg.reference(t + h)
    assert np.allclose((p2 - p1) / h, v1, atol=1e-5)
    assert np.allclose(rot_to_rotvec(R2 @ R1.T) / h, w1, atol=1e-5)


def test_axis_pattern_layout():
    segs = axis_pattern(np.zeros(3), np.eye(3), ["x", "rz"], translation=0.05, rotation=0.1)
    assert len(segs) == 16 and segs[0].label == "x +5 cm: go" and segs[8].label == "rz +6 deg: go"
    assert segs[2].label == "x +5 cm: return" and segs[4].label == "x -5 cm: go"
    with pytest.raises(ValueError):
        axis_pattern(np.zeros(3), np.eye(3), ["q"])


# ---------------------------------------------------------------------- DLS + tracking
def test_dls_velocity_scaling_and_null_space():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(6, 7))
    tw = rng.normal(size=6)
    qd = dls_joint_velocity(J, tw, 1e-6)
    assert np.allclose(J @ qd, tw, atol=1e-6)
    qs = dls_joint_velocity(J, tw, 1e-6, max_joint_vel=0.1)
    assert np.max(np.abs(qs)) == pytest.approx(0.1) and np.allclose(qs / np.linalg.norm(qs), qd / np.linalg.norm(qd))
    z = rng.normal(size=7)
    qn = dls_joint_velocity(J, tw, 1e-6, null_space=z)
    assert np.allclose(J @ qn, tw, atol=1e-6) and not np.allclose(qn, qd)


def test_pose_tracker_converges_and_limit_check():
    trk = PoseTracker(PoseTrackingCfg(damping=1e-3))
    p, R = np.zeros(3), np.eye(3)
    p_d, R_d = np.array([0.02, -0.01, 0.0]), rotvec_to_rot([0, 0, 0.05])
    for _ in range(2000):   # 6-DOF point arm: J = I, exact for translation, small-angle for rotation
        qd, ep, er = trk.command(np.zeros(6), p, R, np.eye(6), p_d, R_d)
        p = p + qd[:3] * DT
        R = rotvec_to_rot(qd[3:] * DT) @ R
    assert ep < 1e-4 and er < 1e-4
    assert joint_limit_violation([0.0, 0.99], [0.0, 1.0], [-1, -1], [1, 1], 0.05) == 1
    assert joint_limit_violation([0.0, 0.99], [0.0, -1.0], [-1, -1], [1, 1], 0.05) is None


# ---------------------------------------------------------------------- geometry
def test_sphere_clearance():
    assert sphere_clearance([[0, 0, 0]], 0.1, [[1, 0, 0], [0.5, 0, 0]], 0.1) == pytest.approx(0.3)


def test_fit_rigid_transform_recovers_pose():
    rng = np.random.default_rng(1)
    R_true, t_true = rotvec_to_rot([0.1, -0.2, 2.5]), np.array([0.05, -0.8, 0.02])
    P = rng.uniform(-0.3, 0.3, size=(6, 3)) + [0.5, 0, 0.3]
    Q = P @ R_true.T + t_true
    R, t, rms = fit_rigid_transform(P, Q)
    assert np.allclose(R, R_true, atol=1e-9) and np.allclose(t, t_true, atol=1e-9) and rms < 1e-9
    R, t, rms = fit_rigid_transform(P, Q + rng.normal(scale=0.001, size=Q.shape))
    assert rms < 0.003 and np.allclose(t, t_true, atol=0.003)
    with pytest.raises(ValueError):
        fit_rigid_transform([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]])


def test_fit_translation_and_yaw():
    R_true, t_true = rotZ(math.radians(1.0)), np.array([0.02, -0.95, 0.01])
    P = np.array([[0.5, 0.4, 0.05], [0.6, 0.2, 0.05], [0.45, 0.3, 0.05]])
    Q = P @ R_true.T + t_true
    t1, rms1 = fit_translation(P[:1], Q[:1], np.eye(3))          # one touch, yaw assumed 0
    assert rms1 == 0.0 and np.linalg.norm(t1 - t_true) > 0.005  # off by ~ yaw * reach: undetectable
    _, rms3 = fit_translation(P, Q, np.eye(3))                   # extra touches expose the yaw error
    assert rms3 > 0.001
    R, t, rms = fit_yaw_translation(P, Q)
    assert np.allclose(R, R_true, atol=1e-9) and np.allclose(t, t_true, atol=1e-9) and rms < 1e-9


# ---------------------------------------------------------------------- BimanualSync extensions
def _sync(mode):
    s = BimanualSync(BimanualCfg(mode=mode, max_lin_vel=0.1, max_lin_acc=0.2))
    s.reset([(np.zeros(3), np.eye(3)), (np.array([0, -0.5, 0]), np.eye(3))])
    s.set_targets([(np.array([0.1, 0, 0]), np.eye(3)), (np.array([0.2, -0.5, 0]), np.eye(3))])
    return s


def test_twists_integrate_to_poses():
    s = _sync("temporal")
    p = [pp.copy() for pp, _ in s.poses()]
    while not s.done:
        s.step(DT)
        p = [pi + v * DT for pi, (v, _) in zip(p, s.twists())]
    for pi, (pg, _) in zip(p, s.poses()):
        assert np.allclose(pi, pg, atol=1e-9)
    s.step(DT)                          # holding: zero feedforward
    assert all(np.allclose(v, 0) for v, _ in s.twists())


def test_error_aware_rate_holds_and_resumes_together():
    s = _sync("temporal")
    for _ in range(100):
        s.step(DT)
    ph = s.phase.copy()
    # left arm lags past stop_pos_error: both slow down at the acceleration limit, then hold
    for _ in range(400):
        s.set_tracking_errors([0.05, 0.0])
        s.step(DT)
    assert np.all(s.phase_dot < 1e-9) and np.allclose(s.phase[0], s.phase[1], atol=1e-3)
    assert np.all(s.phase > ph)          # it decelerated, it did not stop instantly
    held = s.phase.copy()
    for _ in range(50):
        s.set_tracking_errors([0.05, 0.0])
        s.step(DT)
    assert np.allclose(s.phase, held)
    t = 0
    while not s.done and t < 5000:      # errors cleared: both resume and arrive
        s.set_tracking_errors([0.0, 0.0])
        s.step(DT)
        t += 1
    assert s.done


# ---------------------------------------------------------------------- RigidPair
def test_rigid_pair_keeps_relative_pose_and_twists_consistent():
    poses = [(np.array([0.5, 0.2, 0.3]), np.eye(3)), (np.array([0.5, -0.2, 0.3]), rotZ(math.pi))]
    pair = RigidPair(BimanualCfg(max_lin_vel=0.05, max_ang_vel=0.2, max_lin_acc=0.1, max_ang_acc=0.4))
    p_o, R_o = pair.engage(poses)
    assert np.allclose(p_o, [0.5, 0, 0.3])
    pair.set_object_goal(p_o + [0, 0, 0.05], rotvec_to_rot([0, 0, 0.2]) @ R_o)
    T_rel0 = np.linalg.inv(make_T(*poses[0])) @ make_T(*poses[1])
    prev = pair.poses()
    while not pair.done:
        cur = pair.step(DT)
        T_rel = np.linalg.inv(make_T(*cur[0])) @ make_T(*cur[1])
        assert np.allclose(T_rel, T_rel0, atol=1e-9)
        for (pp, _), (pc, _), (v, _) in zip(prev, cur, pair.twists()):
            assert np.allclose((pc - pp) / DT, v, atol=2e-4)
        prev = cur
    # relative correction: a measured pose offset on the right arm pulls the arms back together
    meas = [poses[0], (poses[1][0] + [0.01, 0, 0], poses[1][1])]
    pair2 = RigidPair()
    pair2.engage(poses)
    (vl, _), (vr, _) = pair2.relative_correction(meas, gain=2.0)
    assert np.allclose(vr, [-0.01, 0, 0]) and np.allclose(vl, [0.01, 0, 0])


# ---------------------------------------------------------------------- BimanualDls core
class PointArm:
    """6-DOF Cartesian 'arm': q = [x, y, z, rotvec]; J = I (exact for translation)."""

    def __init__(self, lo=-1.0, hi=1.0):
        self.q_lo, self.q_hi = np.full(6, lo), np.full(6, hi)

    def fk_jacobian(self, q):
        return q[:3].copy(), rotvec_to_rot(q[3:]), np.eye(6)

    def points(self, q):
        return q[:3].reshape(1, 3)


def _core(mode, base_right_y=-0.6, **kw):
    cfg = BimanualDlsCfg(mode=mode, sphere_radius=0.05, min_clearance=0.1,
                         tracking=PoseTrackingCfg(damping=1e-3, max_joint_vel=1.0), hold_time=0.2, **kw)
    T = [np.eye(4), make_T(np.array([0.0, base_right_y, 0.0]), rotZ(math.pi))]
    return BimanualDls(cfg, [PointArm(), PointArm()], T)


Q0 = [np.array([0.3, 0.0, 0.3, 0, 0, 0]), np.array([0.3, 0.0, 0.3, 0, 0, 0])]
UNEQUAL = [Leg("go", [((0.05, 0, 0), (0, 0, 0)), ((0.10, 0, 0), (0, 0, 0))]),
           Leg("back", [((0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, 0))])]


def test_temporal_arrives_together_independent_does_not():
    rep_t = _core("temporal").preflight(Q0, UNEQUAL, DT)
    a = rep_t["arrival"][0]
    assert a[0] == pytest.approx(a[1], abs=2 * DT)
    rep_i = _core("independent").preflight(Q0, UNEQUAL, DT)
    a = rep_i["arrival"][0]
    assert a[0] < a[1] - 0.2


def test_world_frame_goals_and_disabled_arm():
    core = _core("temporal")
    core.enabled = [True, False]
    core.start(Q0, UNEQUAL[:1])
    qs = [q.copy() for q in Q0]
    for _ in range(4000):
        qds, st = core.step(qs, DT)
        qs = [q + qd * DT for q, qd in zip(qs, qds)]
        if core.finished:
            break
    _, world = core.measured(qs)
    assert np.allclose(world[0][0], core.start_poses[0][0] + [0.05, 0, 0], atol=1e-3)
    assert np.allclose(qs[1], Q0[1])                      # disabled arm never commanded


def test_spatial_moves_both_in_world_and_keeps_offset():
    core = _core("spatial")
    legs = [Leg("up", [((0, 0, 0.05), (0, 0, 0))]), Leg("back", [((0, 0, 0), (0, 0, 0))])]
    rep = core.preflight(Q0, legs, DT)
    assert rep["max_pos_err"] < 0.005
    core.start(Q0, legs[:1])
    qs = [q.copy() for q in Q0]
    _, w0 = core.measured(qs)
    while not core.finished:
        qds, _ = core.step(qs, DT)
        qs = [q + qd * DT for q, qd in zip(qs, qds)]
    _, w1 = core.measured(qs)
    for (p0, _), (p1, _) in zip(w0, w1):
        assert np.allclose(p1 - p0, [0, 0, 0.05], atol=1e-3)


def test_safety_stops_in_preflight():
    # TCPs start 0.25 m apart in world (left y = -0.30, right y = -0.55; spheres 0.05) and approach
    core = _core("temporal", base_right_y=-0.75)
    q_l, q_r = np.array([0.3, -0.3, 0.3, 0, 0, 0]), np.array([-0.3, -0.2, 0.3, 0, 0, 0])
    _, w = core.measured([q_l, q_r])
    assert np.allclose(w[1][0], [0.3, -0.55, 0.3])
    closer = [Leg("meet", [((0, -0.1, 0), (0, 0, 0)), ((0, 0.1, 0), (0, 0, 0))])]
    with pytest.raises(SafetyStop, match="clearance"):
        core.preflight([q_l, q_r], closer, DT)
    # joint limit
    with pytest.raises(SafetyStop, match="joint"):
        _core("temporal").preflight([np.array([0.97, 0, 0.3, 0, 0, 0]), Q0[1]],
                                    [Leg("out", [((0.2, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, 0))])], DT)
