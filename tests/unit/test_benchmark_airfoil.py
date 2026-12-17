"""Unit tests: NACA0012 benchmark runner behaviour."""

import pytest

from src.physics import benchmark_airfoil


def test_non_converged_case_raises_and_writes_nothing(monkeypatch, tmp_path):
    result = {"converged": False, "steps": 30000, "cd": 0.5, "cl": 0.1}
    monkeypatch.setattr(benchmark_airfoil, "run_case", lambda a: (None, 0, result))
    monkeypatch.setattr(benchmark_airfoil, "RESULT_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="did not converge"):
        benchmark_airfoil.main()
    assert list(tmp_path.iterdir()) == []


def test_short_run_reports_not_converged():
    _, _, result = benchmark_airfoil.run_case(0.0, max_steps=200)
    assert result["converged"] is False
    assert "runtime_s" not in result and "created_utc" not in result


def test_result_path_encodes_the_sign():
    assert benchmark_airfoil.result_path(-4.0).name == "naca0012_re100_am4.json"
    assert benchmark_airfoil.result_path(4.0, ".png").name == "naca0012_re100_a4.png"


def test_source_hash_is_a_stable_sha256():
    h = benchmark_airfoil.source_hash()
    assert h == benchmark_airfoil.source_hash()
    assert len(h) == 64 and int(h, 16) >= 0


@pytest.mark.parametrize(
    "kwargs",
    [{"max_steps": 0}, {"chunk": 0}, {"max_steps": 50}, {"window": 50}],
)
def test_run_case_rejects_inputs_that_sample_nothing(kwargs):
    with pytest.raises(ValueError, match="chunk"):
        benchmark_airfoil.run_case(0.0, **kwargs)
