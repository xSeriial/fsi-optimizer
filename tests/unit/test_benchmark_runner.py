"""Unit tests: benchmark file naming and the Niu et al. reference helpers."""

import pytest

from src.physics.benchmarks import niu2006
from src.physics.benchmarks.cylinder import RESULT_PATH, result_path, run_case
from src.physics.lbm.solver import LBMSolver


def test_default_case_maps_to_the_stored_result_path():
    assert result_path() == RESULT_PATH
    assert RESULT_PATH.name == "cylinder_re40.json"


def test_result_names_encode_the_case_and_never_collide():
    names = {
        result_path().name,
        result_path(re=20).name,
        result_path(800, 320, nx=800, re=40).name,
        result_path(800, 320, nx=800, re=20).name,
        result_path(256, 64, u_inf=0.025).name,
        result_path(256, 64, marker_spacing=0.5).name,
    }
    assert len(names) == 6


def test_decimals_in_tags_are_not_mistaken_for_a_file_suffix():
    assert result_path(256, 64, u_inf=0.025).name == "cylinder_re40_u0.025_ny256.json"
    assert result_path(re=20, suffix=".png").name == "cylinder_re20.png"


def test_a_diverged_run_aborts_instead_of_writing_nan(monkeypatch):
    nan_force = (float("nan"), 0.0, 0.0)
    monkeypatch.setattr(LBMSolver, "forces", lambda self, body_id: nan_force)
    with pytest.raises(FloatingPointError, match="diverged"):
        run_case(nx=64, ny=48, cx=24.0, diameter=8.0, max_steps=300)


def test_cylinder_sits_on_the_channel_centreline():
    sim, body, result = run_case(
        nx=64, ny=48, cx=24.0, diameter=8.0, max_steps=200, chunk=50, window=100
    )
    # walls on rows 0 and 47 -> (ny - 1) / 2
    assert tuple(sim.bodies[body].markers.mean(axis=0)) == pytest.approx((24.0, 23.5))
    assert result["params"]["center_y"] == 23.5


def test_niu_setup_matches_the_paper():
    s = niu2006.SETUP
    assert (s["nx"], s["ny"], s["diameter"]) == (800, 800, 20.0)
    assert s["cx"] == pytest.approx(2 * s["nx"] / 5)  # cylinder at 2L/5
    assert s["nx"] / s["diameter"] == 40  # domain is 40 D long


def test_computed_values_use_the_papers_recirculation_normalisation():
    result = {
        "cd": 1.6,
        "recirculation_length_over_d": 2.3,
        "separation_angle_deg": 52.0,
    }
    computed = niu2006.computed_values(result)
    assert computed == {"cd": 1.6, "lw": 4.6, "theta_s": 52.0}  # Lw = 2 L / D


def test_comparison_table_lists_all_three_rows_and_errors():
    result = {
        "cd": 1.6,
        "recirculation_length_over_d": 2.3,
        "separation_angle_deg": 52.0,
    }
    table = niu2006.format_table(40, result)
    for expected in ("FDM [28]", "Niu et al.", "this", "1.589", "4.52", "53.86"):
        assert expected in table
    # our Cd is 5.1% above the FDM reference 1.522
    assert "5.1" in table
