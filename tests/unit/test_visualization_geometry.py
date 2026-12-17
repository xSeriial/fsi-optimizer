import numpy as np
import pytest

from src.geometry import NACA4
from src.physics.fem import mesh_geometry
from src.visualization.geometry import (
    boundary_polygon,
    deformation_scale,
    mesh_triangulation,
    outline_world,
    to_world,
)


class _Body:
    def __init__(self, geometry, position, angle):
        self.geometry, self.position, self.angle = geometry.to_dict(), position, angle


def test_t6_subtriangulation_preserves_area():
    mesh = mesh_geometry(NACA4.from_code("2412", 30.0), h=2.0)
    tri = mesh_triangulation(mesh.nodes, mesh.elements)
    assert len(tri.triangles) == 4 * len(mesh.elements)
    p = mesh.nodes[tri.triangles]
    area = (
        0.5
        * np.abs(
            (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
        ).sum()
    )
    # straight sub-triangles miss the curved T6 edges slightly
    assert area == pytest.approx(mesh.area(), rel=5e-3)
    poly = boundary_polygon(mesh.nodes, mesh.boundary_edges)
    assert (
        np.allclose(poly[0], poly[-1]) and len(poly) == 2 * len(mesh.boundary_edges) + 1
    )


def test_world_transforms_match_placement():
    g = NACA4.from_code("0012", 20.0)
    body = _Body(g, (50.0, 30.0), -0.3)
    placed = g.placed((50.0, 30.0), -0.3)
    np.testing.assert_allclose(outline_world(body, n=64)[:-1], placed.outline(64))
    pts = g.outline(16)
    np.testing.assert_allclose(
        to_world(body, pts * 0.01, 0.01), placed.to_world(pts) * 0.01
    )


def test_deformation_scale():
    nodes = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    u = np.array([[0.0, 0.0], [0.0, 1e-6], [0.0, 0.0]])
    assert deformation_scale(nodes, u) == pytest.approx(0.1 * 2.0 / 1e-6)
    assert deformation_scale(nodes, 0 * u) == 0.0
