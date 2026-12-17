import numpy as np
import pytest

from src.physics.coupling import SteadyStateMonitor


def _feed(monitor, cd_series, cl_series):
    out = False
    for k, (cd, cl) in enumerate(zip(cd_series, cl_series, strict=True)):
        out = monitor.update(100 * (k + 1), {0: (cd, cl)})
    return out


def test_constant_series_converges_after_two_windows():
    m = SteadyStateMonitor(window=500, chunk=100)
    assert not _feed(m, [1.5] * 9, [0.2] * 9)
    assert m.update(1000, {0: (1.5, 0.2)})


def test_drifting_or_oscillating_series_does_not_converge():
    t = np.arange(40)
    assert not _feed(SteadyStateMonitor(500, 100), 1.5 + 0.01 * t, 0 * t)
    osc = 0.1 * np.sin(t)
    assert not _feed(SteadyStateMonitor(500, 100), 1.5 + 0 * t, osc)


def test_all_bodies_must_be_steady():
    m = SteadyStateMonitor(window=200, chunk=100)
    res = [
        m.update(100 * k, {0: (1.0, 0.0), 1: (1.0 + 0.1 * k, 0.0)})
        for k in range(1, 10)
    ]
    assert not any(res)
    data = m.to_dict()
    assert set(data["cd"]) == {"0", "1"} and len(data["steps"]) == 9


def test_validation_and_non_finite():
    with pytest.raises(ValueError):
        SteadyStateMonitor(window=50, chunk=100)
    with pytest.raises(ValueError):
        SteadyStateMonitor(chunk=0)
    with pytest.raises(FloatingPointError):
        SteadyStateMonitor().update(1, {0: (np.nan, 0.0)})
