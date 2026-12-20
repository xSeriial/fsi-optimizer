"""Benchmark: NACA0012 at Re=100, checked for symmetry and trends.

The simulations take seconds each but are *not* run here: these tests read
``data/benchmarks/naca0012_re100_a<alpha>.json`` and skip when a result is
missing. Generate or refresh them with::

    poetry run python -m src.physics.benchmarks.airfoil

There is no literature value to compare with, so these are consistency checks.
The bands are of two kinds (the linearity and mirror tolerances were chosen
after the first results, with the margins stated below):

Physical limits:
    * a symmetric foil at 0 deg has no lift;
    * lift grows with incidence, with a slope between 0 and the thin-airfoil
      limit 2 pi per radian (viscosity lowers it at this Reynolds number);
    * lift is close to linear up to 8 deg: Cl(8) / Cl(4) within 15% of 2;
    * drag grows with incidence.

Numerical tolerances:
    * The foil sits on the channel centreline ``(ny - 1) / 2``, where the lattice,
      the walls and the marker ring are exactly mirror symmetric. Cl(0 deg) and
      the mirror mismatch of +-alpha were then ~1e-14 at generation, so the
      bands are 1e-6 (room for another summation order only). A foil half a cell
      off the centreline (``ny / 2``) shows ~1% instead.
    * the linearity band (15%) was chosen after the first results.
"""

import json
import warnings

import numpy as np
import pytest

from src.physics.benchmarks.airfoil import ALPHAS, CASE, result_path, source_hash


@pytest.fixture(scope="module")
def results() -> dict[float, dict]:
    out = {}
    for alpha in ALPHAS:
        path = result_path(alpha)
        if not path.exists():
            pytest.skip(
                f"No stored benchmark at {path}. "
                "Run: poetry run python -m src.physics.benchmarks.airfoil"
            )
        out[alpha] = json.loads(path.read_text())
    if any(r["source_sha256"] != source_hash() for r in out.values()):
        warnings.warn(
            "The solver sources changed since the airfoil benchmarks were "
            "generated; rerun `python -m src.physics.benchmarks.airfoil`.",
            stacklevel=1,
        )
    return out


def test_cases_use_the_specified_set_up(results):
    for alpha, r in results.items():
        p = r["params"]
        assert r["alpha_deg"] == alpha
        assert (p["nx"], p["ny"], p["chord"], p["re"]) == (
            CASE["nx"],
            CASE["ny"],
            CASE["chord"],
            CASE["re"],
        )
        assert p["y_center"] == (p["ny"] - 1) / 2  # channel centreline


def test_all_cases_reached_steady_state(results):
    for r in results.values():
        assert r["converged"]
        assert r["cd_std"] < 0.01 * r["cd"]
        assert r["cl_std"] < 0.01 * r["cd"]


def test_symmetric_foil_at_zero_incidence_has_no_lift(results):
    r = results[0.0]
    assert abs(r["cl"]) < 1e-6 * r["cd"]


def test_plus_minus_alpha_are_mirror_images(results):
    up, down = results[4.0], results[-4.0]
    assert abs(up["cl"] + down["cl"]) < 1e-6 * up["cl"]
    assert up["cd"] == pytest.approx(down["cd"], rel=1e-6)


def test_lift_grows_with_incidence_below_the_thin_airfoil_slope(results):
    cl = [results[a]["cl"] for a in sorted(results)]
    assert all(np.diff(cl) > 0)
    slope = (results[4.0]["cl"] - results[-4.0]["cl"]) / np.deg2rad(8.0)
    assert 0.0 < slope < 2 * np.pi


def test_lift_is_close_to_linear_in_alpha(results):
    ratio = results[8.0]["cl"] / results[4.0]["cl"]
    assert ratio == pytest.approx(2.0, rel=0.15)


def test_drag_grows_with_incidence(results):
    assert results[0.0]["cd"] < results[4.0]["cd"] < results[8.0]["cd"]


def test_flow_stays_in_the_low_mach_regime(results):
    assert all(r["max_mach"] < 0.3 for r in results.values())
