import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.geometry import NACA4
from src.physics.case import (
    CASE_SCHEMA_VERSION,
    BodySpec,
    CaseSpec,
    FluidSpec,
    derive,
    max_reynolds,
    structure_specs,
)
from src.physics.fem import ClampBox, ClampCircle

EXAMPLES = Path("src/physics/case/examples")


def _base():
    return {
        "name": "t",
        "domain": {"length": 0.2, "height": 0.08},
        "fluid": "water",
        "inflow": {"velocity": 0.01},
        "bodies": [
            {
                "name": "c",
                "geometry": {"type": "Cylinder", "diameter": 0.01},
                "position": [0.05, 0.04],
                "structure": {
                    "material": {"name": "pla"},
                    "supports": [{"type": "ClampCircle", "radius": 0.002}],
                },
            }
        ],
        "numerics": {"cells_per_length": 10},
    }


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.json")), ids=str)
def test_examples_round_trip(path, tmp_path):
    case = CaseSpec.load(path)
    assert CaseSpec.from_dict(json.loads(case.to_json())) == case
    assert CaseSpec.load(case.save(tmp_path / "x" / "c.json")) == case
    assert case.to_dict()["schema_version"] == CASE_SCHEMA_VERSION
    derive(case)


def test_minimal_case_defaults():
    case = CaseSpec.from_dict(_base())
    assert case.fluid.name == "water"
    assert case.boundaries.top == "free_slip"
    assert case.boundaries.resolved_outlet == "zero_gradient"
    assert case.numerics.u_lattice == 0.05 and case.numerics.run.max_steps == 30000
    assert case.reference_length == pytest.approx(0.01)
    assert case.reynolds == pytest.approx(0.01 * 0.01 / 1.004e-6)


def test_fluid_presets_and_overrides():
    assert FluidSpec.from_dict("air").density == pytest.approx(1.204)
    f = FluidSpec.from_dict({"preset": "water", "density": 1025.0, "name": "sea"})
    assert (f.name, f.density, f.kinematic_viscosity) == ("sea", 1025.0, 1.004e-6)
    custom = FluidSpec.from_dict({"density": 900.0, "kinematic_viscosity": 1e-4})
    assert custom.name == "custom"
    with pytest.raises(ValueError, match="preset"):
        FluidSpec.from_dict("honey")
    with pytest.raises(ValueError):
        FluidSpec.from_dict({"density": 900.0})


def _mutate(path, value):
    data = copy.deepcopy(_base())
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("schema_version",), 99, "schema_version"),
        (("extra",), 1, "unknown case keys"),
        (("inflow",), KeyError, "missing case keys"),
        (("domain", "length"), -1.0, "domain"),
        (("domain", "width"), 1.0, "domain"),
        (("inflow", "profile"), "plug", "profile"),
        (("inflow", "velocity"), float("nan"), "velocity"),
        (("boundaries",), {"top": "periodic"}, "periodic"),
        (("boundaries",), {"top": "wall"}, "top"),
        (("boundaries",), {"outlet": "open"}, "outlet"),
        (("bodies",), [], "at least one body"),
        (("bodies", 0, "geometry"), {"type": "Blob"}, "geometry"),
        (("bodies", 0, "position"), [0.1], "position"),
        (("bodies", 0, "structure", "supports"), [], "support"),
        (("bodies", 0, "structure", "mode"), "3d", "mode"),
        (("numerics", "u_lattice"), 0.4, "u_lattice"),
        (("numerics", "run"), {"max_step": 1}, "run settings"),
        (("name",), "", "name"),
        (("name",), "../x", "name"),
        (("fluid",), [1], "fluid"),
        (("numerics", "ibm_iterations"), True, "ibm_iterations"),
        (("numerics", "cells_per_length"), True, "cells_per_length"),
        (("numerics", "run"), {"window": 10}, "window"),
    ],
)
def test_invalid_cases_raise(path, value, match):
    with pytest.raises(ValueError, match=match):
        CaseSpec.from_dict(_mutate(path, value))


def test_duplicate_names_and_parabolic_periodic_raise():
    data = _base()
    data["bodies"].append(copy.deepcopy(data["bodies"][0]))
    with pytest.raises(ValueError, match="unique"):
        CaseSpec.from_dict(data)
    data = _base()
    data["inflow"]["profile"] = "parabolic"
    data["boundaries"] = {"top": "periodic", "bottom": "periodic"}
    with pytest.raises(ValueError, match="parabolic"):
        CaseSpec.from_dict(data)
    with pytest.raises(ValueError, match="JSON"):
        CaseSpec.from_json("{not json")


def test_derive_physical_case():
    case = CaseSpec.from_dict(_base())
    s = derive(case)
    assert s.dx == pytest.approx(1e-3)
    assert (s.nx, s.ny, s.l_ref) == (200, 80, 10.0)
    assert s.re_simulated == pytest.approx(case.reynolds)
    assert s.re_ratio == pytest.approx(1.0)
    assert s.tau == pytest.approx(0.5 + 3 * 0.05 * 10 / case.reynolds)
    assert s.dt == pytest.approx(0.05 * 1e-3 / 0.01)
    assert s.nu_simulated_physical == pytest.approx(1.004e-6)
    assert s.warnings == ()
    assert s.bodies[0].position == pytest.approx((49.5, 39.5))
    assert s.bodies[0].reference_length == pytest.approx(10.0)
    d = json.loads(json.dumps(s.to_dict()))
    assert d["cells"] == 16000
    rows = dict(s.rows())
    assert rows["Lattice"] == "200 × 80 (16,000 cells)"
    assert rows["Reference length"] == "10 cells"
    # the CLI summary is the same rows, one aligned line each
    lines = s.summary().splitlines()
    assert len(lines) == len(rows)
    for line, (label, value) in zip(lines, s.rows(), strict=True):
        assert line.startswith(label) and line.endswith(value)


def test_derive_re_override_and_tau_limit():
    data = _base()
    data["fluid"] = "air"
    data["inflow"]["velocity"] = 20.0
    with pytest.raises(ValueError, match="re_override") as exc:
        derive(CaseSpec.from_dict(data))
    assert f"{max_reynolds(10.0, 0.05):.4g}" in str(exc.value)
    data["numerics"]["re_override"] = 40
    s = derive(CaseSpec.from_dict(data))
    assert s.re_simulated == 40 and s.re_ratio < 1e-2
    assert any("Re override" in w for w in s.warnings)
    # warnings follow the rows in the CLI summary
    lines = s.summary().splitlines()
    assert lines[len(s.rows()) :] == [f"warning: {w}" for w in s.warnings]


def test_derive_rejects_bodies_near_the_edge_and_tiny_lattices():
    with pytest.raises(ValueError, match="inside the domain"):
        derive(CaseSpec.from_dict(_mutate(("bodies", 0, "position"), [0.006, 0.04])))
    with pytest.raises(ValueError, match="too small"):
        derive(CaseSpec.from_dict(_mutate(("domain", "height"), 0.005)))


def test_derive_parabolic_mach_and_coarse_body_warning():
    data = _base()
    data["inflow"]["profile"] = "parabolic"
    data["numerics"]["u_lattice"] = 0.25
    with pytest.raises(ValueError, match="low-Mach"):
        derive(CaseSpec.from_dict(data))
    data["numerics"].update(u_lattice=0.05, cells_per_length=6, re_override=20)
    s = derive(CaseSpec.from_dict(data))
    assert s.mach == pytest.approx(0.075 * 3**0.5)
    assert any("only 6" in w for w in s.warnings)


def test_derive_warns_about_rounding_and_parabolic_free_slip():
    data = _base()
    data["domain"]["length"] = 0.2004
    data["inflow"]["profile"] = "parabolic"
    s = derive(CaseSpec.from_dict(data))
    assert any("multiple of dx" in w for w in s.warnings)
    assert any("free-slip" in w for w in s.warnings)


def test_angle_of_attack_is_clockwise():
    body = BodySpec("w", NACA4.from_code("0012", 0.1), (0.2, 0.1), 5.0)
    data = _base()
    data["bodies"] = [body.to_dict()]
    data["domain"] = {"length": 0.5, "height": 0.2}
    data["numerics"]["re_override"] = 50
    s = derive(CaseSpec.from_dict(data))
    assert s.bodies[0].angle == pytest.approx(-np.deg2rad(5.0))


def test_lattice_conversion_of_geometry_and_supports():
    data = _base()
    data["bodies"][0]["structure"]["supports"] = [
        {"type": "ClampCircle", "center": [0.001, 0.0], "radius": 0.002},
        {"type": "ClampBox", "xmax": -0.003, "fix_y": False},
    ]
    data["bodies"][0]["structure"]["mesh_size"] = 0.0005
    case = CaseSpec.from_dict(data)
    assert case.bodies[0].lattice_geometry(1e-3).diameter == pytest.approx(10.0)
    spec = structure_specs(case, derive(case))["c"]
    circle, box = spec.supports
    assert isinstance(circle, ClampCircle) and isinstance(box, ClampBox)
    assert circle.center == pytest.approx((1.0, 0.0)) and circle.radius == 2.0
    assert box.xmax == pytest.approx(-3.0) and box.xmin is None and not box.fix_y
    assert spec.mesh_h == pytest.approx(0.5)


def test_flow_only_body_has_no_structure():
    data = _base()
    data["bodies"][0]["structure"] = None
    case = CaseSpec.from_dict(data)
    assert structure_specs(case, derive(case)) == {}
    with pytest.raises(ValueError, match="no structure"):
        case.bodies[0].lattice_supports(1e-3)
