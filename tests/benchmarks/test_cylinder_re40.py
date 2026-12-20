"""Benchmark: Re=40 cylinder, checked against literature.

The 256x128 simulation takes minutes, so it is *not* run here. These tests
read ``data/benchmarks/cylinder_re40.json`` and are skipped when it is
missing. Generate or refresh it with::

    poetry run python -m src.physics.benchmarks.cylinder

Reference values (steady flow past a circular cylinder, Re=40):
    * Cd ~ 1.5-1.6 unconfined (Dennis & Chang 1970, Tritton 1959). Here the
      blockage is D/H = 0.156 with free-slip walls, which raises Cd, so the
      accepted band extends upwards.
    * Recirculation length Lw/D ~ 2.1-2.4 (Coutanceau & Bouard 1977,
      Dennis & Chang 1970).
"""

import json
import warnings

import pytest

from src.physics.benchmarks.cylinder import RESULT_PATH, source_hash

CD_RANGE = (1.4, 2.3)
LW_RANGE = (1.8, 2.8)


@pytest.fixture(scope="module")
def result() -> dict:
    if not RESULT_PATH.exists():
        pytest.skip(
            f"No stored benchmark at {RESULT_PATH}. "
            "Run: poetry run python -m src.physics.benchmarks.cylinder"
        )
    data = json.loads(RESULT_PATH.read_text())
    if data["source_sha256"] != source_hash():
        warnings.warn(
            "the solver sources changed since the benchmark was generated; "
            "rerun `python -m src.physics.benchmarks.cylinder`.",
            stacklevel=1,
        )
    return data


def test_benchmark_used_the_specified_case(result):
    p = result["params"]
    assert (p["nx"], p["ny"]) == (256, 128)
    assert p["re"] == 40.0
    assert p["center_y"] == (p["ny"] - 1) / 2  # channel centreline


def test_benchmark_reached_steady_state(result):
    assert result["converged"]
    assert result["cd_std"] / result["cd"] < 0.01


def test_drag_coefficient_matches_literature(result):
    assert CD_RANGE[0] < result["cd"] < CD_RANGE[1]


def test_lift_vanishes_for_symmetric_steady_wake(result):
    # on the centreline the wake is exactly symmetric (~1e-14 at generation)
    assert abs(result["cl_mean"]) < 1e-6 * result["cd"]


def test_recirculation_length_matches_literature(result):
    assert LW_RANGE[0] < result["recirculation_length_over_d"] < LW_RANGE[1]


def test_flow_stays_in_the_low_mach_regime(result):
    assert result["max_mach"] < 0.3
