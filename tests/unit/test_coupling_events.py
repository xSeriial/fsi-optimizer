import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.coupling import (
    CouplingConfig,
    OneWayCoupler,
    ProgressEvent,
    StructureSpec,
)
from src.physics.fem import ClampCircle, UnitScale, get_material
from src.physics.lbm.solver import LBMIBMSolver
from src.visualization import LiveMonitor

SCALE = UnitScale(dx=1e-3, u_phys=1.0, u_lattice=0.05, rho_fluid=1000.0)
CFG = CouplingConfig(
    SCALE,
    max_steps=150,
    chunk=50,
    window=100,
    average_steps=40,
    sample_every=10,
    snapshot_every=20,
)


def _coupler():
    sim = LBMIBMSolver(nx=60, ny=31, re=20.0, u_inf=0.05, l_ref=8.0)
    body = sim.add_body(Cylinder(8.0), (20.0, 15.0))
    coupler = OneWayCoupler(sim, CFG)
    coupler.attach(body, StructureSpec(get_material("abs"), (ClampCircle(radius=2.0),)))
    return coupler


def test_event_sequence_and_fields():
    events: list[ProgressEvent] = []
    with pytest.warns(RuntimeWarning):
        result = _coupler().run(on_progress=events.append, field_every=2)
    phases = [e.phase for e in events]
    assert phases == ["spin_up"] * 3 + ["averaging"] * 4 + ["structure", "done"]
    assert [e.index for e in events] == list(range(len(events)))
    assert all((e.u is not None) == (e.index % 2 == 0) for e in events)
    assert events[-1].result is result
    assert all(e.result is None for e in events[:-1])
    assert events[3].step == 160 and 0 in events[3].coefficients


def test_callback_does_not_change_results():
    with pytest.warns(RuntimeWarning):
        plain = _coupler().run()
    with pytest.warns(RuntimeWarning):
        watched = _coupler().run(on_progress=lambda e: None, field_every=1)
    a, b = plain.bodies[0], watched.bodies[0]
    np.testing.assert_array_equal(a.displacement, b.displacement)
    np.testing.assert_array_equal(plain.u_mean, watched.u_mean)
    with pytest.raises(ValueError):
        _coupler().run(field_every=-1)


def test_live_monitor_writes_png(tmp_path):
    out = tmp_path / "live.png"
    monitor = LiveMonitor(quantity="vorticity", every=2, save_to=out)
    with pytest.warns(RuntimeWarning):
        _coupler().run(on_progress=monitor, field_every=3)
    assert out.exists() and out.stat().st_size > 0
    assert monitor.events == 9 and not monitor.interactive
    assert len(monitor.figure.axes) >= 5  # overview after "done"
    with pytest.raises(ValueError):
        LiveMonitor(quantity="pressure")
    with pytest.raises(ValueError):
        LiveMonitor(every=0)


def test_done_event_field_follows_field_every():
    events: list[ProgressEvent] = []
    with pytest.warns(RuntimeWarning):
        _coupler().run(on_progress=events.append, field_every=4)
    done = events[-1]
    assert done.phase == "done" and done.result is not None
    assert (done.u is not None) == (done.index % 4 == 0)
