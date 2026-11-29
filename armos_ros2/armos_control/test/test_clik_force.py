"""velocity_control.clik force pieces (null_z routing for force_max / force_distribution, push direction
frames). Pure numpy, no ROS."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # velocity_control from the source tree

from armos_core.kinematics.dls import NullSpaceObjectives  # noqa: E402
from armos_core.math.so3 import rotX, rotZ  # noqa: E402
from velocity_control.clik import NULL_OBJECTIVES, force_direction_world, null_z  # noqa: E402

TAU_MAX = np.array([87.0] * 4 + [12.0] * 3)
Q = np.array([0.1, -0.5, 0.2, -2.0, 0.3, 1.7, 0.6])


def jac(q):
    """Smooth made-up 6x7 Jacobian (only needs to depend on q)."""
    c = np.cos(np.add.outer(np.arange(1, 7) * 0.37, q * np.arange(1, 8) * 0.5))
    return 0.3 * c + 0.05 * np.eye(6, 7)


@pytest.fixture
def obj():
    return NullSpaceObjectives(np.full(7, -2.9), np.full(7, 2.9), jac, tau_max=TAU_MAX)


def test_force_objectives_are_registered():
    assert NULL_OBJECTIVES['force_max'] == NULL_OBJECTIVES['force_distribution'] == 'force_null'


def test_null_z_routes_p(obj):
    u = np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(null_z(obj, 'force_distribution', Q, 2.0, np.inf, force_dir=u, force_p=8.0),
                               obj.force_null(Q, u, 2.0, p=2.0))
    np.testing.assert_allclose(null_z(obj, 'force_max', Q, 2.0, np.inf, force_dir=u, force_p=12.0),
                               obj.force_null(Q, u, 2.0, p=12.0))


def test_null_z_force_clamps_and_needs_a_direction(obj):
    z = null_z(obj, 'force_max', Q, 1e3, 0.3, force_dir=[1.0, 0.0, 0.0])
    assert np.linalg.norm(z) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        null_z(obj, 'force_max', Q, 1.0, 0.3)


def test_direction_frames():
    R_base, R_ee = rotZ(0.4), rotX(np.pi / 2) @ rotZ(0.3)
    d = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(force_direction_world(d, 'base', R_base, R_ee), R_base @ d)
    np.testing.assert_allclose(force_direction_world(d, 'tool', R_base, R_ee), R_ee[:, 2])   # tool z
    w = np.r_[d, 1.0, 0.0, 0.0]
    np.testing.assert_allclose(force_direction_world(w, 'tool', R_base, R_ee), np.r_[R_ee @ d, R_ee[:, 0]])
    with pytest.raises(ValueError):
        force_direction_world(d, 'world', R_base, R_ee)
    with pytest.raises(ValueError):
        force_direction_world([1.0, 0.0], 'base', R_base, R_ee)
