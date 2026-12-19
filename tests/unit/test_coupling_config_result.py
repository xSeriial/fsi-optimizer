import json

import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.coupling import (
    SCHEMA_VERSION,
    CouplingConfig,
    CouplingResult,
    OneWayCoupler,
    StructureSpec,
)
from src.physics.fem import ClampBox, ClampCircle, Material, UnitScale, get_material
from src.physics.lbm.solver import LBMIBMSolver

SCALE = UnitScale(dx=1e-3, u_phys=1.0, u_lattice=0.05, rho_fluid=1000.0)


def _spec(material=None):
    return StructureSpec(
        material=material or get_material("structural_steel_s235"),
        supports=(ClampCircle(radius=2.0), ClampBox(xmax=-4.0, fix_y=False)),
        mode="plane_stress",
        thickness=0.5,
        mesh_h=1.5,
    )


@pytest.mark.parametrize(
    "material", [None, Material.custom(5e9, 0.25, 1500.0, None, name="foam")]
)
def test_spec_round_trip(material):
    spec = _spec(material)
    data = json.loads(json.dumps(spec.to_dict()))
    assert StructureSpec.from_dict(data) == spec


def test_spec_by_material_name_and_validation():
    spec = StructureSpec.from_dict(
        {"material": {"name": "pla"}, "supports": [{"type": "ClampCircle"}]}
    )
    assert spec.material.name == "pla" and spec.mode == "plane_strain"
    with pytest.raises(ValueError):
        StructureSpec.from_dict({"supports": []})
    with pytest.raises(ValueError):
        StructureSpec(get_material("pla"), ())
    with pytest.raises(ValueError):
        StructureSpec(get_material("pla"), (ClampCircle(),), mode="3d")


def test_config_round_trip_and_validation():
    cfg = CouplingConfig(
        SCALE, max_steps=500, average_steps=100, sample_every=5, snapshot_every=20
    )
    assert CouplingConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError):
        CouplingConfig(SCALE, snapshot_every=15, sample_every=10)
    with pytest.raises(ValueError):
        CouplingConfig(SCALE, window=50, chunk=100)
    with pytest.raises(ValueError, match="average_steps"):
        CouplingConfig(SCALE, average_steps=105, sample_every=10)
    with pytest.raises(ValueError):
        CouplingConfig.from_dict({"max_steps": 3})


@pytest.fixture(scope="module")
def short_run():
    sim = LBMIBMSolver(nx=80, ny=41, re=20.0, u_inf=0.05, l_ref=10.0)
    body = sim.add_body(Cylinder(10.0), (25.0, 20.0))
    cfg = CouplingConfig(
        SCALE,
        max_steps=200,
        chunk=50,
        window=100,
        average_steps=60,
        sample_every=10,
        snapshot_every=20,
    )
    coupler = OneWayCoupler(sim, cfg)
    coupler.attach(body, _spec())
    with pytest.warns(RuntimeWarning, match="not steady"):
        result = coupler.run()
    return coupler, result


def test_run_result_shape(short_run):
    coupler, result = short_run
    assert result.steps == 260 and result.spin_up_steps == 200
    assert not result.converged
    body = result.bodies[0]
    assert len(body.snapshots) == 3
    assert result.u_mean.shape == (2, 80, 41)
    assert body.von_mises_envelope.shape == body.von_mises.shape
    summary = result.to_dict()
    json.dumps(summary, allow_nan=False)
    assert summary["bodies"][0]["spec"]["material"]["name"] == "structural_steel_s235"


def test_save_load_round_trip(short_run, tmp_path):
    _, result = short_run
    loaded = CouplingResult.load(result.save(tmp_path / "run"))
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.to_dict(history=True) == result.to_dict(history=True)
    for name in ("rho", "u", "u_mean", "solid_mask"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(result, name))
    a, b = loaded.bodies[0], result.bodies[0]
    for name in a.ARRAYS:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    summary["schema_version"] = 99
    (tmp_path / "run" / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="schema_version"):
        CouplingResult.load(tmp_path / "run")


def test_attach_and_run_errors():
    sim = LBMIBMSolver(nx=80, ny=41, re=20.0, u_inf=0.05, l_ref=10.0)
    body = sim.add_body(Cylinder(10.0), (25.0, 20.0))
    coupler = OneWayCoupler(sim, CouplingConfig(SCALE))
    with pytest.raises(ValueError, match="attach"):
        coupler.run()
    with pytest.raises(KeyError):
        coupler.attach(7, _spec())
    far = StructureSpec(get_material("pla"), (ClampCircle(center=(50.0, 0.0)),))
    with pytest.raises(ValueError, match="no mesh node"):
        coupler.attach(body, far)


def test_schema_v1_files_still_load(short_run, tmp_path):
    _, result = short_run
    run = result.save(tmp_path / "v1")
    summary = json.loads((run / "summary.json").read_text())
    summary["schema_version"] = 1
    for b in summary["bodies"]:  # strip the keys version 2 added
        b["peak"].pop("max_equivalent_strain")
        b["mean"].pop("max_equivalent_strain")
        for row in b["snapshots"]:
            row.pop("max_equivalent_strain")
    (run / "summary.json").write_text(json.dumps(summary))
    with np.load(run / "fields.npz") as npz:
        arrays = {
            k: npz[k]
            for k in npz.files
            if not k.endswith(("strain", "strain_envelope"))
        }
    np.savez_compressed(run / "fields.npz", **arrays)
    loaded = CouplingResult.load(run)
    assert loaded.schema_version == SCHEMA_VERSION == 2
    body, ref = loaded.bodies[0], result.bodies[0]
    np.testing.assert_allclose(
        body.strain, ref.strain, atol=1e-9 * np.abs(ref.strain).max()
    )
    assert np.all(body.strain_envelope <= ref.strain_envelope * (1 + 1e-9))
    assert body.peak["max_equivalent_strain"] > 0
    assert all(r["max_equivalent_strain"] is None for r in body.snapshots)
