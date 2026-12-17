"""Unit tests: ImmersedBody, stencil and volume calibration."""

import numpy as np
import pytest

from src.geometry import NACA4, Cylinder, Rectangle
from src.physics import lbm_kernels
from src.physics.ibm import ImmersedBody, check_no_overlap
from src.physics.lbm_ibm import LBMIBMCylinder


def _body(geom, pos=(40.0, 32.0), angle=0.0, nx=96, ny=64, spacing=1.0, reg=0.01):
    return ImmersedBody(geom.placed(pos, angle), nx, ny, spacing, reg)


@pytest.mark.parametrize("spacing", [1.0, 0.75, 0.5])
def test_cylinder_matches_legacy_solver(spacing):
    sim = LBMIBMCylinder(
        nx=96, ny=64, diameter=10.0, center=(40.0, 32.0), marker_spacing=spacing
    )
    body = _body(Cylinder(10.0), spacing=spacing, reg=0.0)
    assert len(body.markers) == len(sim.markers)
    # same ring up to the polygon resampling error and a start-angle rotation
    assert np.allclose(np.sort(np.hypot(*(body.markers - [40, 32]).T)), 5.0, atol=1e-3)
    assert body.ds.mean() == pytest.approx(sim.ds, rel=1e-3)
    assert body.marker_volume.sum() == pytest.approx(sim.marker_volume.sum(), rel=1e-3)
    assert body.marker_volume.mean() == pytest.approx(
        sim.marker_volume.mean(), rel=1e-3
    )


@pytest.mark.parametrize(
    "geom,angle",
    [
        (Cylinder(10.0), 0.0),
        (Rectangle(16.0, 8.0), 0.3),
        (NACA4.from_code("2412", 30.0), -0.2),
    ],
    ids=["cylinder", "rectangle", "naca"],
)
def test_unit_operator_gain_and_positive_weights(geom, angle):
    body = _body(geom, angle=angle)
    ix, iy, w = body.stencil
    ones = np.ones((len(body.markers), 2))
    field = lbm_kernels.spread(ones, ix, iy, w, body.marker_volume, body.nx, body.ny)
    gain = lbm_kernels.interpolate(field, ix, iy, w)
    assert gain.min() > 0.85 and gain.max() < 1.12
    assert (body.marker_volume > 0).all()


def test_volumes_follow_non_uniform_arc_length():
    from src.physics.ibm import build_stencil, calibrate_volumes

    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False) ** 1.0
    pts = np.stack([30 + 6 * np.cos(theta), 30 + 6 * np.sin(theta)], axis=1)
    ds = np.where(np.arange(40) % 2 == 0, 1.2, 0.8)
    vol = calibrate_volumes(build_stencil(pts, 64, 64), ds, 64)
    assert vol[0] / vol[1] == pytest.approx(1.5)
    assert (vol > 0).all()


def test_edge_validation():
    with pytest.raises(ValueError, match="inside the lattice"):
        _body(Cylinder(10.0), pos=(5.0, 32.0))
    with pytest.raises(ValueError, match="inside the lattice"):
        _body(Cylinder(10.0), pos=(40.0, 60.0))
    _body(Cylinder(10.0), pos=(6.0, 32.0))  # stencil just fits


def test_too_small_body_is_rejected():
    with pytest.raises(ValueError):
        _body(Cylinder(0.5))


def test_solid_mask_area():
    body = _body(Cylinder(20.0), pos=(40.0, 32.0), nx=96, ny=64)
    assert body.solid_mask().sum() == pytest.approx(np.pi * 100, rel=0.05)


def test_overlap_check():
    a = _body(Cylinder(10.0), pos=(30.0, 32.0))
    far = _body(Cylinder(10.0), pos=(60.0, 32.0))
    near = _body(Cylinder(10.0), pos=(38.0, 32.0))  # 3-cell gap
    inside = _body(Cylinder(4.0), pos=(30.0, 32.0))
    assert a.clearance_to(far) == pytest.approx(20.0, abs=0.01)
    check_no_overlap([a, far])
    with pytest.raises(ValueError, match="closer"):
        check_no_overlap([a, near])
    with pytest.raises(ValueError, match="closer"):
        check_no_overlap([a, inside])


def test_force_and_torque_bookkeeping():
    body = _body(Rectangle(10.0, 10.0))
    body.marker_force[:] = [-0.01, 0.0]  # fluid pushed back -> body pushed forward
    fx, fy = body.force_on_body()
    assert fx == pytest.approx(0.01 * body.marker_volume.sum())
    assert fy == pytest.approx(0.0)
    assert body.torque_on_body() == pytest.approx(0.0, abs=1e-9)  # symmetric


def test_regularization_evens_out_trailing_edge_gain():
    def gain_range(reg):
        b = _body(NACA4.from_code("2412", 30.0), angle=-0.2, reg=reg)
        ix, iy, w = b.stencil
        ones = np.ones((len(b.markers), 2))
        f = lbm_kernels.spread(ones, ix, iy, w, b.marker_volume, b.nx, b.ny)
        g = lbm_kernels.interpolate(f, ix, iy, w)[:, 0]
        return g.max() - g.min()

    assert gain_range(0.01) < 0.5 * gain_range(0.0)


def test_overlap_error_uses_given_ids():
    a = _body(Cylinder(10.0), pos=(30.0, 32.0))
    near = _body(Cylinder(10.0), pos=(38.0, 32.0))
    with pytest.raises(ValueError, match="bodies 7 and 9 are closer"):
        check_no_overlap([a, near], ids=[7, 9])
    with pytest.raises(ValueError, match="bodies 0 and 1 are closer"):
        check_no_overlap([a, near])


def test_explicit_marker_set_replaces_resampling():
    g = Cylinder(10.0).placed((40.0, 32.0))
    ms = g.markers(0.5)
    body = ImmersedBody(g, 96, 64, spacing=1.0, marker_set=ms)
    assert len(body.markers) == len(ms)
    assert body.spacing == 1.0
