"""Unit tests: bodies fixed to a channel wall (ClampWall, anchored IBM bodies)."""

import copy
import json

import numpy as np
import pytest

from src.geometry import Cylinder, Rectangle
from src.physics.case import CaseSpec, build_case, derive
from src.physics.fem import (
    ClampHalfPlane,
    ClampWall,
    fixed_dofs,
    mesh_geometry,
    support_from_dict,
)
from src.physics.lbm.ibm import ImmersedBody, build_stencil, wall_y
from src.physics.lbm.solver import LBMSolver
from src.ui import forms
from src.ui.preview import support_polygons

EXAMPLE = "src/physics/case/examples/flap_wall_water.json"


# --- supports ------------------------------------------------------------------
def test_half_plane_contains_the_clamped_side():
    s = ClampHalfPlane(point=(0.0, 1.0), normal=(0.0, -2.0))
    assert s.normal == (0.0, -1.0)
    pts = np.array([[0.0, 0.5], [3.0, 1.0], [0.0, 1.5]])
    assert s.contains(pts).tolist() == [True, True, False]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"normal": (0.0, 0.0)},
        {"point": (np.nan, 0.0)},
        {"fix_x": False, "fix_y": False},
    ],
)
def test_half_plane_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        ClampHalfPlane(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"wall": "left"}, {"depth": -1.0}, {"depth": np.inf}, {"depth": True}]
)
def test_clamp_wall_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        ClampWall(**kwargs)


def test_clamp_wall_round_trips_and_must_be_resolved():
    s = ClampWall(wall="top", depth=0.5, fix_x=False)
    assert support_from_dict(json.loads(json.dumps(s.to_dict()))) == s
    with pytest.raises(ValueError, match="resolve"):
        s.contains(np.zeros((1, 2)))


def test_clamp_wall_resolves_to_the_body_frame():
    # body at (10, 5) turned 90 deg counter-clockwise; bottom wall line y = -0.5
    plane = ClampWall("bottom", depth=1.0).resolve((10.0, 5.0), np.pi / 2, -0.5)
    assert plane.point == pytest.approx((-4.5, 0.0))
    assert plane.normal == pytest.approx((-1.0, 0.0))
    top = ClampWall("top").resolve((10.0, 5.0), 0.0, 9.5)
    assert top.point == pytest.approx((0.0, 4.5))
    assert top.normal == pytest.approx((0.0, 1.0))
    assert support_from_dict(plane.to_dict()) == plane


def test_resolved_wall_clamp_fixes_the_wall_edge():
    mesh = mesh_geometry(Rectangle(4.0, 20.0), h=1.0, dx=1e-3)
    plane = ClampWall("bottom").resolve((10.0, 9.5), 0.0, -0.5)
    nodes = plane.nodes(mesh)
    assert len(nodes) > 2
    assert np.allclose(mesh.nodes[nodes, 1] / mesh.dx, -10.0)
    assert len(fixed_dofs(mesh, [plane])) == 2 * len(nodes)


# --- immersed body --------------------------------------------------------------
def test_stencil_cut_by_the_lattice_edge_is_renormalised():
    markers = np.array([[10.3, 0.2], [10.3, 5.4]])
    ix, iy, w = build_stencil(markers, 32, 16)
    assert w.sum(axis=(1, 2)) == pytest.approx([1.0, 1.0])
    assert (w[0][iy[0] == 0] > 0).any()
    full = build_stencil(markers[1:], 32, 16)[2]
    assert np.array_equal(w[1], full[0])  # interior stencils stay bit-identical
    off = np.floor(markers[0, 1]).astype(int) + np.arange(-1, 3) < 0
    assert (w[0][:, off] == 0).all()


def test_anchored_body_drops_markers_outside_the_fluid():
    placed = Rectangle(4.0, 20.0).placed((20.0, 9.5))  # bottom edge on y = -0.5
    with pytest.raises(ValueError, match="2 cells"):
        ImmersedBody(placed, 48, 32)
    body = ImmersedBody(placed, 48, 32, anchors=("bottom",))
    assert body.anchors == ("bottom",)
    assert body.markers[:, 1].min() > wall_y("bottom", 32) + 0.25
    assert np.isfinite(body.marker_volume).all() and (body.marker_volume > 0).all()
    assert body.stencil[2].sum(axis=(1, 2)) == pytest.approx(1.0)


def test_top_anchored_body_reaching_into_the_wall():
    placed = Rectangle(4.0, 12.0).placed((20.0, 30.0))  # spans y 24..36, ny = 32
    body = ImmersedBody(placed, 48, 32, anchors=("top",))
    assert body.markers[:, 1].max() < wall_y("top", 32) - 0.25


def test_anchored_body_must_reach_its_wall():
    placed = Rectangle(4.0, 10.0).placed((20.0, 10.0))
    with pytest.raises(ValueError, match="touch or reach"):
        ImmersedBody(placed, 48, 32, anchors=("bottom",))


def test_solver_anchors_bodies_and_keeps_them_on_move():
    sim = LBMSolver(nx=64, ny=32, l_ref=10.0, top="no_slip", bottom="no_slip")
    flap = sim.add_body(Rectangle(4.0, 16.0), (20.0, 7.5), anchors=("bottom",))
    sim.move_body(flap, (24.0, 7.5))
    assert sim.bodies[flap].anchors == ("bottom",)
    sim.run(20)
    rho, u = sim.macroscopic()
    assert np.isfinite(u).all() and np.isfinite(sim.forces(flap)).all()


def test_solver_rejects_anchors_on_periodic_walls():
    sim = LBMSolver(nx=64, ny=32, top="periodic", bottom="periodic")
    with pytest.raises(ValueError, match="periodic"):
        sim.add_body(Rectangle(4.0, 16.0), (20.0, 7.5), anchors=("bottom",))
    with pytest.raises(ValueError, match="unknown"):
        sim.add_body(Cylinder(8.0), (20.0, 16.0), anchors=("left",))


# --- case -----------------------------------------------------------------------
@pytest.fixture
def flap_data():
    with open(EXAMPLE) as fh:
        return json.load(fh)


def test_example_flap_builds_with_a_wall_clamp(flap_data):
    build = build_case(CaseSpec.from_dict(flap_data))
    placement = build.setup.bodies[0]
    assert placement.anchors == ("bottom",)
    assert build.setup.to_dict()["bodies"][0]["anchors"] == ["bottom"]
    assert build.sim.bodies[0].anchors == ("bottom",)
    (support,) = build.coupler.specs[0].supports
    assert isinstance(support, ClampHalfPlane)
    assert support.normal == pytest.approx((0.0, -1.0))


def test_wall_body_without_clamp_is_rejected(flap_data):
    flap_data["bodies"][0]["structure"]["supports"] = [
        {"type": "ClampBox", "ymax": -0.009}
    ]
    with pytest.raises(ValueError, match="ClampWall"):
        derive(CaseSpec.from_dict(flap_data))


def test_wall_clamp_needs_contact_and_a_solid_wall(flap_data):
    lifted = copy.deepcopy(flap_data)
    lifted["bodies"][0]["position"] = [0.05, 0.015]
    with pytest.raises(ValueError, match="short of it"):
        derive(CaseSpec.from_dict(lifted))
    periodic = copy.deepcopy(flap_data)
    periodic["boundaries"] = {"top": "periodic", "bottom": "periodic"}
    periodic["inflow"]["profile"] = "uniform"
    with pytest.raises(ValueError, match="periodic"):
        derive(CaseSpec.from_dict(periodic))


def test_wall_clamp_far_side_keeps_the_clearance_check(flap_data):
    tall = copy.deepcopy(flap_data)
    tall["bodies"][0]["geometry"]["height"] = 0.08  # reaches the top wall too
    tall["bodies"][0]["position"] = [0.05, 0.04]
    with pytest.raises(ValueError, match="inside the domain"):
        derive(CaseSpec.from_dict(tall))
    tall["bodies"][0]["structure"]["supports"].append(
        {"type": "ClampWall", "wall": "top"}
    )
    assert derive(CaseSpec.from_dict(tall)).bodies[0].anchors == ("bottom", "top")


def test_case_schema_v1_still_loads(flap_data):
    data = json.loads(open("src/physics/case/examples/naca2412_air.json").read())
    data["schema_version"] = 1
    assert CaseSpec.from_dict(data).name == "naca2412_air"


# --- ui -------------------------------------------------------------------------
def test_ui_default_wall_support_is_valid_and_previewed(flap_data):
    data = forms.default_support("ClampWall")
    assert isinstance(support_from_dict(data), ClampWall)
    body = flap_data["bodies"][0]
    body["structure"]["supports"] = [data, {**data, "wall": "top"}]
    bottom, top = support_polygons(body, height=0.041)
    assert bottom[:, 1].min() == 0.0 and top[:, 1].max() == 0.041
    assert len(support_polygons(body)) == 1  # top band needs the domain height


def test_round_body_touching_the_wall_gets_a_clamped_band(flap_data):
    body = flap_data["bodies"][0]
    body["geometry"] = {"type": "Cylinder", "diameter": 0.01}
    body["position"] = [0.05, 0.005]  # touches the bottom wall in one point
    build = build_case(CaseSpec.from_dict(flap_data))
    (plane,) = build.coupler.specs[0].supports
    mesh = build.coupler.structures[0].mesh
    assert len(plane.nodes(mesh)) > 3
    assert plane.point[1] == pytest.approx(-10.0 + 0.25 + 1.0)  # margin + 1 element
