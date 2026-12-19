import copy
import json

import pytest

from src.physics.case import CaseSpec, build_case, run_case
from src.physics.case.__main__ import main
from src.physics.coupling import CouplingResult
from src.physics.lbm.boundaries import ConfigurableLBMSolver

RUN = {
    "max_steps": 200,
    "chunk": 50,
    "window": 100,
    "average_steps": 40,
    "sample_every": 10,
    "snapshot_every": 20,
}


def _data(**boundaries):
    return {
        "name": "tiny",
        "domain": {"length": 0.08, "height": 0.04},
        "fluid": "water",
        "inflow": {"velocity": 0.002, "profile": "parabolic"},
        "boundaries": {"top": "no_slip", "bottom": "no_slip", **boundaries},
        "bodies": [
            {
                "name": "pin",
                "geometry": {"type": "Cylinder", "diameter": 0.01},
                "position": [0.025, 0.02],
                "structure": {
                    "material": {"name": "pla"},
                    "supports": [{"type": "ClampCircle", "radius": 0.002}],
                },
            },
            {
                "name": "plate",
                "geometry": {"type": "Rectangle", "width": 0.004, "height": 0.01},
                "position": [0.055, 0.02],
                "angle_of_attack": 10.0,
                "structure": None,
            },
        ],
        "numerics": {"cells_per_length": 10, "run": RUN},
    }


def test_build_case_sets_up_solver_and_coupler():
    build = build_case(CaseSpec.from_dict(_data()))
    sim = build.sim
    assert isinstance(sim, ConfigurableLBMSolver)
    assert sim.boundaries() == {
        "top": "no_slip",
        "bottom": "no_slip",
        "inlet_profile": "parabolic",
        "outlet": "pressure",
    }
    assert (sim.nx, sim.ny, sim.l_ref) == (80, 40, 10.0)
    assert sim.re == pytest.approx(0.002 * 0.01 / 1.004e-6)
    assert build.body_ids == {"pin": 0, "plate": 1}
    assert sim.bodies[1].placed.position == pytest.approx((54.5, 19.5))
    assert list(build.coupler.structures) == [0]
    assert build.coupler.config.scale.dx == pytest.approx(1e-3)
    assert build.coupler.config.max_steps == 200


def test_build_case_reports_overlap_and_unsupported_structures():
    data = _data()
    data["bodies"][1]["position"] = [0.03, 0.02]
    with pytest.raises(ValueError, match="'plate'"):
        build_case(CaseSpec.from_dict(data))
    data = _data()
    data["bodies"][0]["structure"]["supports"][0]["center"] = [0.03, 0.0]
    with pytest.raises(ValueError, match="structure of body 'pin'"):
        build_case(CaseSpec.from_dict(data))


def test_run_case_needs_a_structure():
    data = _data()
    data["bodies"][0]["structure"] = None
    with pytest.raises(ValueError, match="structure"):
        run_case(CaseSpec.from_dict(data))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_run_case_saves_result_and_case_files(tmp_path):
    case = CaseSpec.from_dict(_data(outlet="zero_gradient"))
    result = run_case(case, out=tmp_path, max_steps=100)
    assert set(result.bodies) == {0}
    assert result.bodies[0].von_mises.max() > 0
    assert result.lbm["dx"] == pytest.approx(1e-3)
    assert CaseSpec.load(tmp_path / "case.json").numerics.run.max_steps == 100
    lattice = json.loads((tmp_path / "lattice.json").read_text())
    assert lattice["body_ids"] == {"pin": 0, "plate": 1} and lattice["nx"] == 80
    assert CouplingResult.load(tmp_path).bodies.keys() == {0}


def test_cli_check_and_errors(tmp_path, capsys):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_data()))
    assert main([str(path), "--check"]) == 0
    assert "Re physical" in capsys.readouterr().out
    bad = copy.deepcopy(_data())
    bad["numerics"]["cells_per_length"] = -1
    path.write_text(json.dumps(bad))
    assert main([str(path), "--check"]) == 2
    assert "invalid case" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.json"), "--check"]) == 2
    flow_only = _data()
    flow_only["bodies"][0]["structure"] = None
    path.write_text(json.dumps(flow_only))
    assert main([str(path), "--check"]) == 2


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_cli_run_with_report(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_data()))
    out = tmp_path / "out"
    assert main([str(path), "--out", str(out), "--max-steps", "100", "--report"]) == 0
    assert (out / "summary.json").exists() and (out / "overview.png").exists()


def test_default_case_matches_hand_built_base_solver():
    import numpy as np

    from src.geometry import Cylinder
    from src.physics.lbm.solver import LBMIBMSolver

    data = _data(top="free_slip", bottom="free_slip")
    data["inflow"]["profile"] = "uniform"
    data["bodies"] = data["bodies"][:1]
    build = build_case(CaseSpec.from_dict(data))
    assert build.sim.default_boundaries
    base = LBMIBMSolver(nx=80, ny=40, re=build.sim.re, u_inf=0.05, l_ref=10.0)
    base.add_body(Cylinder(10.0), (24.5, 19.5))
    build.sim.run(30)
    base.run(30)
    np.testing.assert_array_equal(build.sim.f, base.f)
