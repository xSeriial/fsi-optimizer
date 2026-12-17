import json

import numpy as np
import pytest

from src.geometry import NACA4, Cylinder, Rectangle
from src.physics.fem import (
    ClampBox,
    ClampCircle,
    FEMSolver,
    StructuralModel,
    fixed_dofs,
    get_material,
    mesh_geometry,
    pressure_load,
    support_from_dict,
    surface_loads,
)


@pytest.fixture(scope="module")
def airfoil_mesh():
    return mesh_geometry(NACA4.from_code("2412", 40.0), h=1.5, dx=2e-3)


def test_surface_loads_conserve_force_and_moment(airfoil_mesh):
    mesh = airfoil_mesh
    g = NACA4.from_code("2412", 40.0)
    pts = g.markers(0.7).points * mesh.dx  # on the outline, not on the nodes
    f = np.random.default_rng(1).normal(size=pts.shape)
    load = surface_loads(mesh, pts, f).reshape(-1, 2)
    np.testing.assert_allclose(load.sum(0), f.sum(0), rtol=1e-12)
    moment = lambda p, q: np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])  # noqa: E731
    assert moment(mesh.nodes, load) == pytest.approx(moment(pts, f), rel=1e-3)
    with pytest.raises(ValueError):
        surface_loads(mesh, pts, f[:-1])


def test_point_load_on_node_goes_to_that_node(airfoil_mesh):
    mesh = airfoil_mesh
    node = mesh.boundary_edges[5, 0]
    load = surface_loads(mesh, mesh.nodes[node][None], np.array([[3.0, -2.0]]))
    expected = np.zeros(mesh.n_dofs)
    expected[2 * node : 2 * node + 2] = [3.0, -2.0]
    np.testing.assert_allclose(load, expected, atol=1e-12)


def test_uniform_pressure_has_no_resultant(airfoil_mesh):
    load = pressure_load(airfoil_mesh, 1e5).reshape(-1, 2)
    assert np.abs(load.sum(0)).max() < 1e-9 * np.abs(load).max()


def test_supports_select_nodes_and_round_trip():
    mesh = mesh_geometry(Rectangle(40.0, 8.0), h=2.0, dx=0.01)
    box = ClampBox(xmax=-20.0)
    nodes = box.nodes(mesh)
    assert len(nodes) > 3
    np.testing.assert_allclose(mesh.nodes[nodes, 0], -0.2)
    circle = ClampCircle(center=(5.0, 0.0), radius=3.0, fix_x=False)
    for sup in (box, circle):
        data = json.loads(json.dumps(sup.to_dict()))
        assert support_from_dict(data) == sup
    dofs = fixed_dofs(mesh, [box])
    assert len(dofs) == 2 * len(nodes)


def test_invalid_supports():
    mesh = mesh_geometry(Cylinder(20.0), h=2.0)
    with pytest.raises(ValueError, match="at least one"):
        fixed_dofs(mesh, [])
    with pytest.raises(ValueError, match="no mesh node"):
        fixed_dofs(mesh, [ClampCircle(center=(50.0, 0.0), radius=1.0)])
    with pytest.raises(ValueError, match="rigid-body"):  # rollers along one line
        fixed_dofs(mesh, [ClampBox(ymin=-0.5, ymax=0.5, fix_x=False)])
    with pytest.raises(ValueError):
        ClampCircle(radius=0.0)
    with pytest.raises(ValueError):
        ClampBox(xmin=1.0, xmax=0.0)
    with pytest.raises(ValueError):
        ClampBox(fix_x=False, fix_y=False)
    with pytest.raises(ValueError, match="unknown support"):
        support_from_dict({"type": "Glue"})


def test_solver_protocol_and_factor_cache():
    mesh = mesh_geometry(Rectangle(40.0, 8.0), h=2.0, dx=1e-3)
    solver = FEMSolver(mesh, get_material("pla"), [ClampBox(xmax=-20.0)])
    assert isinstance(solver, StructuralModel)
    tip = np.array([[20.0, 0.0]]) * mesh.dx
    assert np.all(solver.surface_displacement(tip) == 0.0)
    solver.apply_surface_forces(tip, np.array([[0.0, -10.0]]))
    first = solver.solve()
    assert solver.surface_displacement(tip)[0, 1] < 0
    solver.apply_surface_forces(tip, np.array([[0.0, -10.0]]))
    second = solver.solve()
    assert len(solver._factor_cache) == 1
    np.testing.assert_allclose(second.displacement, 2 * first.displacement)
    # reactions balance the applied load
    np.testing.assert_allclose(
        second.reaction.reshape(-1, 2).sum(0), [0.0, 20.0], atol=1e-9
    )
    solver.clear_loads()
    assert solver.solve().max_displacement == 0.0
    summary = second.to_dict()
    assert summary["material"] == "pla" and summary["safety_factor"] > 0
    with pytest.raises(NotImplementedError):
        solver.step_newmark(1e-3)
    with pytest.raises(ValueError):
        solver.solve_static(np.zeros(3))


def test_to_body_frame_inverts_placement():
    from src.physics.fem import to_body_frame

    placed = NACA4.from_code("2412", 40.0).placed((100.0, 60.0), -0.2)
    body = np.random.default_rng(2).normal(size=(10, 2))
    vec = np.random.default_rng(3).normal(size=(10, 2))
    world_vec = placed.to_world(vec) - placed.to_world(np.zeros((1, 2)))
    pts, back = to_body_frame(placed, placed.to_world(body), world_vec)
    np.testing.assert_allclose(pts, body, atol=1e-12)
    np.testing.assert_allclose(back, vec, atol=1e-12)
    assert to_body_frame(placed, placed.to_world(body))[1] is None


def test_far_load_points_and_bad_inputs_are_rejected(airfoil_mesh):
    from src.physics.fem import Material

    far = np.array([[1.0, 1.0]])  # 1 m away: lattice cells passed as metres
    with pytest.raises(ValueError, match="outline"):
        surface_loads(airfoil_mesh, far, np.ones((1, 2)))
    assert surface_loads(airfoil_mesh, far, np.ones((1, 2)), max_distance=2.0).any()
    with pytest.raises(ValueError):
        ClampCircle(center=(np.nan, 0.0))
    with pytest.raises(ValueError):
        ClampBox(xmin=np.nan)
    with pytest.raises(ValueError):
        Material.custom(1e9, 0.3, 1.0, yield_strength=np.inf)
    with pytest.raises(ValueError):
        get_material(42)


def test_collinear_and_single_point_supports_are_rejected():
    mesh = mesh_geometry(Rectangle(40.0, 8.0), h=2.0)
    with pytest.raises(ValueError, match="rigid-body"):  # one pinned corner
        fixed_dofs(mesh, [ClampCircle(center=(20.0, 4.0), radius=0.1)])
    with pytest.raises(ValueError, match="rigid-body"):  # rollers on one edge
        fixed_dofs(mesh, [ClampBox(ymin=-4.0, ymax=-4.0, fix_x=False)])
    fixed_dofs(mesh, [ClampBox(ymin=-4.0, ymax=-4.0)])  # clamped edge is fine


def test_to_body_frame_scales_points():
    from src.physics.fem import to_body_frame

    placed = Cylinder(10.0).placed((50.0, 40.0))
    pts, _ = to_body_frame(placed, np.array([[55.0, 40.0]]), dx=0.01)
    np.testing.assert_allclose(pts, [[0.05, 0.0]])
