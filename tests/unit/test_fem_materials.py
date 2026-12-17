import json

import numpy as np
import pytest

from src.physics.fem import (
    STANDARD_MATERIALS,
    Material,
    UnitScale,
    get_material,
    list_materials,
)


def test_standard_materials_are_valid_and_listed():
    assert len(STANDARD_MATERIALS) >= 8
    names = [m["name"] for m in list_materials()]
    assert names == sorted(STANDARD_MATERIALS)
    steel = get_material("Structural_Steel_S235 ")
    assert steel.youngs_modulus == pytest.approx(210e9)
    assert steel.yield_strength == pytest.approx(235e6)


def test_unknown_material_lists_choices():
    with pytest.raises(ValueError, match="aluminium_6061_t6"):
        get_material("unobtainium")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"youngs_modulus": 0.0, "poisson_ratio": 0.3, "density": 1.0},
        {"youngs_modulus": 1e9, "poisson_ratio": 0.5, "density": 1.0},
        {"youngs_modulus": 1e9, "poisson_ratio": -1.0, "density": 1.0},
        {"youngs_modulus": 1e9, "poisson_ratio": 0.3, "density": -1.0},
        {
            "youngs_modulus": 1e9,
            "poisson_ratio": 0.3,
            "density": 1.0,
            "yield_strength": 0.0,
        },
    ],
)
def test_custom_material_validation(kwargs):
    with pytest.raises(ValueError):
        Material.custom(**kwargs)


def test_round_trip_by_name_and_custom():
    alu = Material.from_dict({"name": "aluminium_6061_t6"})
    assert alu is STANDARD_MATERIALS["aluminium_6061_t6"]
    custom = Material.custom(5e9, 0.25, 1500.0, 60e6, name="my_composite")
    data = json.loads(json.dumps(custom.to_dict()))
    assert Material.from_dict(data) == custom
    with pytest.raises(ValueError):
        Material.from_dict({"name": "x", "colour": "red"})


def test_elasticity_matrices():
    m = Material.custom(100.0, 0.25, 1.0)
    ps = m.elasticity_matrix("plane_stress")
    pe = m.elasticity_matrix("plane_strain")
    for d in (ps, pe):
        np.testing.assert_allclose(d, d.T)
        assert np.all(np.linalg.eigvalsh(d) > 0)
        assert d[2, 2] == pytest.approx(m.shear_modulus)
    assert ps[0, 0] == pytest.approx(100 / (1 - 0.25**2))
    assert pe[0, 0] == pytest.approx(100 * 0.75 / (1.25 * 0.5))
    with pytest.raises(ValueError):
        m.elasticity_matrix("axisymmetric")


def test_unit_scale_preserves_force_coefficients():
    scale = UnitScale(dx=1e-3, u_phys=10.0, u_lattice=0.05, rho_fluid=1000.0)
    assert scale.dt == pytest.approx(0.05 * 1e-3 / 10.0)
    assert scale.velocity(0.05) == pytest.approx(10.0)
    # a drag coefficient is the same in lattice and physical units
    cd, l_lat = 1.5, 20.0
    f_lat = cd * 0.5 * 1.0 * 0.05**2 * l_lat
    f_phys = scale.force_per_depth(f_lat)
    assert f_phys / (0.5 * 1000.0 * 10.0**2 * scale.length(l_lat)) == pytest.approx(cd)
    assert scale.pressure(0.5 * 0.05**2) == pytest.approx(0.5 * 1000.0 * 10.0**2)
    with pytest.raises(ValueError):
        UnitScale(dx=0.0, u_phys=1.0, u_lattice=0.05)
