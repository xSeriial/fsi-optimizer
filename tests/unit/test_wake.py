"""Unit tests: cylinder wake diagnostics on synthetic velocity fields."""

import numpy as np
import pytest

from src.physics.benchmarks.wake import (
    closed_streamline_length,
    recirculation_length,
    separation_angle,
)

NX, NY, D = 64, 48, 8.0
CENTER = (24.0, 24.0)
REAR = CENTER[0] + D / 2


def _bubble(x_tip):
    """psi_rel = eps (eta^2 - delta(x) eta), bubble height delta -> 0 at the tip.

    The depth falls off like (x_tip - x)^(3/2), as for a real recirculation zone.
    """
    x = np.arange(NX)[:, None] * np.ones((1, NY))
    eta = np.abs(np.arange(NY) - CENTER[1])[None, :] * np.ones((NX, 1))
    delta = 3.0 * np.sign(x_tip - x) * np.abs(x_tip - x) ** 0.75  # < 0 past the tip
    u = np.zeros((2, NX, NY))
    u[0] = 1e-4 * (2 * eta - delta)  # u_x = d psi_rel / d eta
    return u


def _tangential(u_theta):
    """A purely tangential flow ``u_theta(phi) e_theta`` about the cylinder."""
    x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    phi = np.arctan2(y - CENTER[1], x - CENTER[0])
    ut = u_theta(phi)
    return np.stack([-np.sin(phi) * ut, np.cos(phi) * ut])


def test_recirculation_length_interpolates_the_zero_crossing():
    """A linear u_x profile crossing zero at a known sub-cell position."""
    u = np.zeros((2, NX, NY))
    u[0] = 0.01 * (np.arange(NX) - (REAR + 3.37))[:, None]
    assert recirculation_length(u, CENTER, D) == pytest.approx(3.37 / D, abs=1e-6)


def test_recirculation_length_is_nan_without_a_crossing():
    u = np.zeros((2, NX, NY))
    u[0] = -0.01
    assert np.isnan(recirculation_length(u, CENTER, D))


def test_closed_streamline_length_recovers_a_known_bubble_tip():
    length = closed_streamline_length(_bubble(REAR + 10.4), CENTER, D)
    assert length * D == pytest.approx(10.4, abs=0.5)


def test_closed_streamline_length_agrees_with_the_axis_stagnation_point():
    """For the same synthetic bubble the axis u_x also changes sign at the tip."""
    u = _bubble(REAR + 10.4)
    assert closed_streamline_length(u, CENTER, D) == pytest.approx(
        recirculation_length(u, CENTER, D), abs=0.5 / D
    )


def test_closed_streamline_length_is_nan_without_a_bubble():
    u = np.zeros((2, NX, NY))
    u[0] = 0.01
    assert np.isnan(closed_streamline_length(u, CENTER, D))


@pytest.mark.parametrize("theta0", [40.0, 53.8, 70.0])
def test_separation_angle_recovers_a_known_zero_of_the_tangential_velocity(theta0):
    """u_theta < 0 (attached) for phi > theta0 and > 0 (reversed) for phi < theta0."""
    u = _tangential(lambda phi: -0.01 * (phi - np.radians(theta0)))
    assert separation_angle(u, CENTER, D) == pytest.approx(theta0, abs=0.5)


def test_separation_angle_is_nan_for_fully_attached_flow():
    u = _tangential(lambda phi: np.full_like(phi, -0.01))
    assert np.isnan(separation_angle(u, CENTER, D))


def test_separation_angle_ignores_the_symmetry_zero_at_the_rear_point():
    """Attached flow has u_theta = 0 at theta = 0 by symmetry; that is no separation.

    Regression: this used to be reported as a separation angle of about 0 degrees.
    """
    u = _tangential(lambda phi: -0.01 * np.sin(phi))
    assert np.isnan(separation_angle(u, CENTER, D))


def test_separation_angle_is_nan_not_an_error_when_reversed_at_135_degrees():
    """Regression: a reversed flow at the reference angle raised an IndexError."""
    u = _tangential(lambda phi: np.full_like(phi, 0.01))
    assert np.isnan(separation_angle(u, CENTER, D))
