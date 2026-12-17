"""Validation of the T6 FEM solver against analytic elasticity solutions."""

import numpy as np
import pytest

from src.geometry import Cylinder, Rectangle
from src.physics.fem import (
    ClampBox,
    FEMSolver,
    Material,
    mesh_geometry,
    pressure_load,
)

MAT = Material.custom(200e9, 0.3, 7800.0, 250e6)
L, H, DX, P = 100.0, 10.0, 1e-3, 1000.0


def _cantilever_tip(h):
    mesh = mesh_geometry(Rectangle(L, H), h, dx=DX)
    solver = FEMSolver(mesh, MAT, [ClampBox(xmax=-L / 2)], mode="plane_stress")
    # parabolic shear traction on the free end, resultant P downwards
    y = np.linspace(-H / 2, H / 2, 801)
    q = 1.5 * P / (H * DX) * (1 - (2 * y / H) ** 2) * np.gradient(y) * DX
    pts = np.stack([np.full_like(y, L / 2), y], axis=1) * DX
    solver.apply_surface_forces(pts, np.stack([0 * y, -q], axis=1))
    result = solver.solve()
    return result.displacement_at(np.array([[L / 2 * DX, 0.0]]))[0, 1]


def test_cantilever_matches_timoshenko_beam():
    e, g = MAT.youngs_modulus, MAT.shear_modulus
    length, area = L * DX, H * DX
    inertia = area**3 / 12
    ref = -(P * length**3 / (3 * e * inertia) + P * length / (5 / 6 * g * area))
    assert _cantilever_tip(2.0) == pytest.approx(ref, rel=0.02)


def test_cantilever_converges_with_refinement():
    tips = [_cantilever_tip(h) for h in (5.0, 2.5, 1.25)]
    d1, d2 = abs(tips[1] - tips[0]), abs(tips[2] - tips[1])
    assert d2 < 0.5 * d1  # converging (towards the clamped-root 2D solution)


@pytest.mark.parametrize(
    "mode, factor",
    [("plane_stress", 1 - 0.3), ("plane_strain", (1 + 0.3) * (1 - 2 * 0.3))],
)
def test_disk_under_pressure_matches_lame(mode, factor):
    r, p, eps = 20.0, 1e6, 1e-6
    mesh = mesh_geometry(Cylinder(2 * r), 2 * np.pi * r / 64, dx=DX)
    # symmetry rollers on the axes: no constraint on the radial solution
    supports = [
        ClampBox(ymin=-eps, ymax=eps, fix_x=False),
        ClampBox(xmin=-eps, xmax=eps, fix_y=False),
    ]
    result = FEMSolver(mesh, MAT, supports, mode=mode).solve_static(
        pressure_load(mesh, p)
    )
    expected = -p * factor / MAT.youngs_modulus * mesh.nodes
    np.testing.assert_allclose(
        result.displacement, expected, atol=1e-9 * abs(expected).max()
    )
    np.testing.assert_allclose(result.stress[:, :2], -p, rtol=1e-8)
    np.testing.assert_allclose(result.stress[:, 2], 0.0, atol=1e-8 * p)
    vm_expected = p * (1 - 2 * 0.3) if mode == "plane_strain" else p
    assert result.max_von_mises == pytest.approx(vm_expected, rel=1e-8)
    assert result.safety_factor == pytest.approx(MAT.yield_strength / vm_expected)
