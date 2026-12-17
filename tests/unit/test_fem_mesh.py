import numpy as np
import pytest

from src.geometry import NACA4, Cylinder, Ellipse, Rectangle
from src.physics.fem import mesh_geometry
from src.physics.fem.elements import NODE_COORDS, jacobians

GEOMETRIES = [
    Cylinder(20.0),
    Ellipse(15.0, 6.0),
    Rectangle(40.0, 8.0),
    NACA4.from_code("0012", 60.0),
    NACA4.from_code("2412", 40.0),
]


@pytest.fixture(scope="module", params=GEOMETRIES, ids=lambda g: type(g).__name__)
def meshed(request):
    g = request.param
    return g, mesh_geometry(g, h=2.0, dx=1e-3)


def test_positive_jacobians(meshed):
    _, mesh = meshed
    det, _ = jacobians(mesh.element_coords(), NODE_COORDS[:, 0], NODE_COORDS[:, 1])
    assert (det > 0).all()


def test_area_and_quality(meshed):
    _, mesh = meshed
    q = mesh.quality()
    assert q["area_rel_error"] < 0.01
    assert q["min_angle_deg"] > 10.0  # the NACA trailing-edge wedge is ~15 deg


def test_boundary_on_outline_and_closed(meshed):
    g, mesh = meshed
    pts = mesh.nodes[mesh.boundary_nodes()] / mesh.dx
    assert np.abs(g.sdf(pts[:, 0], pts[:, 1])).max() < 0.05
    # mesh boundary edges (used by one element) equal the outline edges: no holes
    e = mesh.elements
    edges = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
    edges.sort(axis=1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    free = {tuple(x) for x in uniq[count == 1].tolist()}
    outline = {tuple(sorted(x)) for x in mesh.boundary_edges[:, :2].tolist()}
    assert free == outline


def test_boundary_edges_counter_clockwise(meshed):
    _, mesh = meshed
    a = mesh.nodes[mesh.boundary_edges[:, 0]]
    b = mesh.nodes[mesh.boundary_edges[:, 1]]
    assert np.all(mesh.boundary_edges[1:, 0] == mesh.boundary_edges[:-1, 1])
    assert 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]) > 0


def test_rectangle_keeps_corners():
    mesh = mesh_geometry(Rectangle(40.0, 8.0), h=3.0)
    for corner in [(20, 4), (-20, 4), (-20, -4), (20, -4)]:
        assert np.min(np.linalg.norm(mesh.nodes - corner, axis=1)) < 1e-9


def test_refinement_and_scale():
    coarse = mesh_geometry(Cylinder(20.0), h=4.0)
    fine = mesh_geometry(Cylinder(20.0), h=1.0)
    assert fine.n_nodes > 8 * coarse.n_nodes
    scaled = mesh_geometry(Cylinder(20.0), h=4.0, dx=0.01)
    np.testing.assert_allclose(scaled.nodes, coarse.nodes * 0.01)


@pytest.mark.parametrize("h, dx", [(0.0, 1.0), (1.0, -1.0), (50.0, 1.0)])
def test_invalid_mesh_parameters(h, dx):
    with pytest.raises(ValueError):
        mesh_geometry(Cylinder(20.0), h=h, dx=dx)
