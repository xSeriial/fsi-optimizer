"""Unit test: FSI_BENCHMARK_DIR overrides the benchmark folder."""

import importlib
from pathlib import Path

from src.physics import benchmark_cylinder


def test_benchmark_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("FSI_BENCHMARK_DIR", str(tmp_path))
    try:
        mod = importlib.reload(benchmark_cylinder)
        assert mod.RESULT_DIR == tmp_path
        assert mod.RESULT_PATH == tmp_path / "cylinder_re40.json"
        assert mod.result_path(re=20.0).parent == tmp_path
    finally:
        monkeypatch.delenv("FSI_BENCHMARK_DIR")
        mod = importlib.reload(benchmark_cylinder)
    assert (
        mod.RESULT_DIR
        == Path(mod.__file__).resolve().parents[2] / "data" / "benchmarks"
    )
