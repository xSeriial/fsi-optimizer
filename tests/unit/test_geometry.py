import numpy as np
import pytest

from src.geometry import NACA4, Cylinder, Ellipse, Geometry, Rectangle
from src.geometry.base import polygon_area

SHAPES = [
    Cylinder(20.0),
    Ellipse(12.0, 6.0),
    Rectangle(16.0, 8.0),
    NACA4.from_code("0012", 30.0),
    NACA4.from_code("2412", 30.0),
]


@pytest.mark.parametrize("g", SHAPES, ids=lambda g: type(g).__name__)
def test_outline_ccw_and_area(g):
    o = g.outline(2048)
    assert polygon_area(o) > 0
    assert g.area() == pytest.approx(polygon_area(g.outline(4096)))
    assert g.area() <= np.ptp(o[:, 0]) * np.ptp(o[:, 1]) + 1e-9


@pytest.mark.parametrize("g", SHAPES, ids=lambda g: type(g).__name__)
def test_sdf_sign_matches_outline(g):
    o = g.outline(512)
    c = o.mean(axis=0)
    assert g.sdf(np.array(c[0]), np.array(c[1])) < 0
    far = np.array(1e3)
    assert g.sdf(far, far) > 0
    assert np.abs(g.sdf(o[:, 0], o[:, 1])).max() < 0.05 * g.reference_length


@pytest.mark.parametrize("g", SHAPES, ids=lambda g: type(g).__name__)
def test_markers_arclength_and_normals(g):
    m = g.markers(1.0)
    closed = g.outline(4096)
    perim = np.linalg.norm(np.diff(np.vstack([closed, closed[:1]]), axis=0), axis=1)
    assert m.ds.sum() == pytest.approx(perim.sum())
    assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0)
    # moving a little along the normal leaves the body
    q = m.points + 0.5 * m.normals
    assert (g.sdf(q[:, 0], q[:, 1]) > 0).all()
    assert m.ds.mean() == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize("spacing", [1.0, 0.7])
def test_cylinder_markers_lie_exactly_on_the_circle(spacing):
    d = 20.0
    m = Cylinder(d).markers(spacing)
    n = int(round(np.pi * d / spacing))
    assert len(m.points) == n
    np.testing.assert_allclose(np.hypot(*m.points.T), d / 2, rtol=1e-14)
    np.testing.assert_allclose(m.normals, m.points / (d / 2), atol=1e-14)
    assert np.all(m.ds == np.pi * d / n)
    with pytest.raises(ValueError):
        Cylinder(0.5).markers(1.0)


def test_analytic_areas():
    assert Cylinder(20).area() == pytest.approx(np.pi * 100, rel=1e-4)
    assert Ellipse(12, 6).area() == pytest.approx(np.pi * 72, rel=1e-4)
    assert Rectangle(16, 8).area() == pytest.approx(128.0)


def test_naca0012_thickness_and_extent():
    g = NACA4.from_code("0012", 100.0)
    o = g.outline(2000)
    assert o[:, 0].min() == pytest.approx(-25.0, abs=0.01)
    assert o[:, 0].max() == pytest.approx(75.0, abs=0.01)
    assert np.ptp(o[:, 1]) == pytest.approx(12.0, rel=0.01)
    assert np.allclose(np.sort(o[:, 1])[:1], -np.sort(o[:, 1])[-1:], atol=1e-6)


def test_rectangle_sdf_exact():
    r = Rectangle(10, 4)
    assert r.sdf(np.array(0.0), np.array(0.0)) == pytest.approx(-2.0)
    assert r.sdf(np.array(8.0), np.array(0.0)) == pytest.approx(3.0)
    assert r.sdf(np.array(8.0), np.array(5.0)) == pytest.approx(np.hypot(3, 3))


def test_placement_preserves_area_and_moves_bbox():
    g = Rectangle(10, 4)
    p = g.placed((50.0, 30.0), np.pi / 2)
    assert polygon_area(p.outline(2048)) == pytest.approx(40.0, rel=1e-3)
    xmin, ymin, xmax, ymax = p.bbox()
    assert (xmin, xmax) == pytest.approx((48.0, 52.0), abs=0.01)
    assert (ymin, ymax) == pytest.approx((25.0, 35.0), abs=0.01)
    m = p.markers(1.0)
    assert np.allclose(m.centroid, [50, 30])
    q = m.points + 0.5 * m.normals
    assert (p.sdf(q[:, 0], q[:, 1]) > 0).all()


def test_sdf_grid_marks_interior():
    p = Cylinder(10).placed((20.0, 20.0))
    d = p.sdf_grid(40, 40)
    assert d.shape == (40, 40)
    assert d[20, 20] == pytest.approx(-5.0)
    assert (d <= 0).sum() == pytest.approx(np.pi * 25, rel=0.1)


def test_naca_placement_angle_sign():
    g = NACA4.from_code("0012", 100.0)
    nose_up = g.placed((0.0, 0.0), -np.deg2rad(10)).outline(2000)
    le = nose_up[np.argmin(nose_up[:, 0])]
    assert le[1] > 0  # leading edge raised: positive angle of attack
    nose_down = g.placed((0.0, 0.0), np.deg2rad(10)).outline(2000)
    assert nose_down[np.argmin(nose_down[:, 0])][1] < 0


def test_naca_area_matches_thickness_integral():
    g = NACA4.from_code("0012", 100.0)
    assert g.area() == pytest.approx(0.0822 * 100.0**2, rel=0.01)


def test_dict_round_trip():
    for g in SHAPES:
        assert Geometry.from_dict(g.to_dict()) == g


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Cylinder(0),
        lambda: Ellipse(1, -1),
        lambda: Rectangle(0, 1),
        lambda: NACA4(0.02, 0.0, 0.12, 10),
        lambda: NACA4.from_code("12", 10),
        lambda: Geometry.from_dict({"type": "Nope"}),
        lambda: Geometry.from_dict({"type": "Cylinder"}),
        lambda: Geometry.from_dict({"type": "Cylinder", "diameter": 1, "x": 2}),
        lambda: Geometry.from_dict({"type": ["Cylinder"]}),
        lambda: Cylinder(2).markers(0),
        lambda: Cylinder(0.5).markers(1.0),
    ],
)
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        bad()
