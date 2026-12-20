"""Benchmark: steady cylinder at Re=20 and 40 on the set-up of Niu et al. (2006).

The 800x800 simulations take tens of minutes, so they are *not* run here. These
tests read ``data/benchmarks/cylinder_re{20,40}_nx800_ny800_x320.json`` and skip
when a result is missing. Generate or refresh them with::

    poetry run python -m src.physics.benchmarks.cylinder --preset niu2006 --re 40
    poetry run python -m src.physics.benchmarks.cylinder --preset niu2006 --re 20

The acceptance bands below were fixed *before* the first result existed and are
relative to the finite-difference reference of Dennis & Chang (1970) that the
paper quotes; they are deliberately wider than the paper's own errors
(about 4-5% in Cd) and must not be widened after seeing a result.
"""

import json
import warnings

import pytest

from src.physics.benchmarks import niu2006
from src.physics.benchmarks.cylinder import result_path, source_hash

CD_REL_TOL = 0.10  # |Cd - Cd_fdm| / Cd_fdm
LW_REL_TOL = 0.10  # |2L/D - Lw_fdm| / Lw_fdm
THETA_TOL_DEG = 3.0  # |theta_s - theta_fdm|

RES = [20, 40]


def _path(re: int):
    s = niu2006.SETUP
    return result_path(s["ny"], s["cx"], nx=s["nx"], diameter=s["diameter"], re=re)


@pytest.fixture(scope="module", params=RES, ids=[f"Re{r}" for r in RES])
def case(request) -> tuple[int, dict]:
    re = request.param
    path = _path(re)
    if not path.exists():
        pytest.skip(
            f"No stored benchmark at {path}. Run: poetry run python -m "
            f"src.physics.benchmarks.cylinder --preset niu2006 --re {re}"
        )
    data = json.loads(path.read_text())
    if data["source_sha256"] != source_hash():
        warnings.warn(
            "The solver sources changed since this benchmark was generated; "
            f"rerun the Niu et al. Re={re} case.",
            stacklevel=1,
        )
    return re, data


def test_case_uses_the_papers_setup(case):
    re, data = case
    p, s = data["params"], niu2006.SETUP
    assert p["re"] == re
    assert (p["nx"], p["ny"], p["diameter"]) == (s["nx"], s["ny"], s["diameter"])
    assert p["center_x"] == s["cx"]
    assert p["center_y"] == (p["ny"] - 1) / 2  # channel centreline
    assert p["blockage"] == pytest.approx(1 / 40)  # 40 D x 40 D domain


def test_reached_steady_state(case):
    _, data = case
    assert data["converged"]
    # The body sits on the centreline, so the case is mirror-symmetric (Cl ~ 1e-14).
    assert abs(data["cl_mean"]) < 1e-6 * data["cd"]
    assert data["max_mach"] < 0.3


def test_drag_coefficient_vs_fdm_reference(case):
    re, data = case
    fdm = niu2006.REFERENCE[re]["fdm"]["cd"]
    assert niu2006.computed_values(data)["cd"] == pytest.approx(fdm, rel=CD_REL_TOL)


# Deviations from the pre-registered bands seen on the first full run. The bands
# were NOT widened. These are strict expected failures so they stay visible in
# every report, and the test turns into a failure (XPASS) if the solver improves
# enough to meet the band, which is the cue to delete the entry.
KNOWN_DEVIATIONS = {
    ("lw", 20): "2L/D = 2.10 is +11.8% from FDM 1.88 (Niu et al.: +0.5%)",
    ("theta_s", 20): "theta_s = 39.6 deg vs FDM 43.7 (-9.5%); Niu et al.: -1.7%",
    ("theta_s", 40): "theta_s = 49.6 deg vs FDM 53.8 (-7.9%); Niu et al.: +0.1%",
}


def _mark_known_deviation(request, quantity: str, re: int) -> None:
    reason = KNOWN_DEVIATIONS.get((quantity, re))
    if reason:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))


def test_recirculation_length_vs_fdm_reference(case, request):
    re, data = case
    _mark_known_deviation(request, "lw", re)
    fdm = niu2006.REFERENCE[re]["fdm"]["lw"]
    assert niu2006.computed_values(data)["lw"] == pytest.approx(fdm, rel=LW_REL_TOL)


def test_wake_length_conventions_agree(case):
    """Centre-line stagnation point and closed-streamline tip give the same length.

    Both are measured from the rear surface of the cylinder. Agreement within
    0.03 D (about 0.6 cell) shows our wake length is the length of the closed
    recirculation bubble, so a disagreement with the FDM reference is not a
    matter of how the length is read off the solution.
    """
    _, data = case
    streamline = data.get("recirculation_length_streamline_over_d")
    if streamline is None:
        pytest.skip("stored result predates the closed-streamline diagnostic")
    assert streamline == pytest.approx(data["recirculation_length_over_d"], abs=0.03)


def test_separation_angle_vs_fdm_reference(case, request):
    re, data = case
    _mark_known_deviation(request, "theta_s", re)
    fdm = niu2006.REFERENCE[re]["fdm"]["theta_s"]
    assert niu2006.computed_values(data)["theta_s"] == pytest.approx(
        fdm, abs=THETA_TOL_DEG
    )


def test_print_comparison_with_the_paper(case, capsys):
    """Shown with ``pytest -s``: our numbers next to Niu et al. and the FDM."""
    re, data = case
    table = niu2006.format_table(re, data)
    with capsys.disabled():
        print("\n" + table)
    assert "this" in table
