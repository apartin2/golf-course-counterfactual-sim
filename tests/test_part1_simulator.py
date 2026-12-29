"""Offline unit tests for Part 1: 3-yr cohorts, 3D RK4 flight physics, Shapely hole grids & Bellman DP solver."""

from __future__ import annotations

import numpy as np

from course_sim.cohorts import DEFAULT_OFFLINE_COHORTS, _fw_pct_to_lat_disp_deg
from course_sim.geometry import (
    LIE_FAIRWAY,
    LIE_FW_BUNKER,
    LIE_GREEN,
    LIE_WATER,
    make_par3_template,
    make_par4_template,
    make_par5_template,
)
from course_sim.physics import (
    DEFAULT_CLUB_BAG,
    EnvironmentalConditions,
    build_dispersion_quadrature_stencil,
    compute_club_flight_profile,
    simulate_3d_flight_rk4,
)
from course_sim.solver import expected_putts_on_green, solve_hole_bellman


def test_aerodynamic_3d_flight_physics_signs_and_scaling() -> None:
    calm = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=0.0, wind_head_mph=0.0, wind_cross_mph=0.0)
    head = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=0.0, wind_head_mph=15.0, wind_cross_mph=0.0)
    tail = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=0.0, wind_head_mph=-15.0, wind_cross_mph=0.0)
    fade = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=8.0, wind_head_mph=0.0, wind_cross_mph=0.0)
    draw = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=-8.0, wind_head_mph=0.0, wind_cross_mph=0.0)
    high_alt = simulate_3d_flight_rk4(173.0, 10.8, 2550.0, spin_axis_deg=0.0, altitude_ft=5280.0)

    assert 260.0 < calm["carry_yd"] < 305.0
    assert 25.0 < calm["apex_yd"] < 45.0
    assert tail["carry_yd"] > calm["carry_yd"] + 10.0
    assert head["carry_yd"] < calm["carry_yd"] - 10.0
    assert fade["lateral_curve_yd"] > 5.0
    assert draw["lateral_curve_yd"] < -5.0
    assert high_alt["carry_yd"] > calm["carry_yd"] + 5.0


def test_cohorts_dispersion_ordering_and_quadrature_weights() -> None:
    by_id = {c.cohort_id: c for c in DEFAULT_OFFLINE_COHORTS}
    bomber = by_id["tour_bomber"]
    prec = by_id["tour_precision"]
    scratch = by_id["scratch_amateur"]

    assert bomber.yards_per_drive > prec.yards_per_drive + 15.0
    assert prec.tee_lat_disp_deg < bomber.tee_lat_disp_deg
    assert scratch.approach_disp_scale > by_id["tour_balanced_elite"].approach_disp_scale
    assert _fw_pct_to_lat_disp_deg(0.75) < _fw_pct_to_lat_disp_deg(0.50)

    zl, zt, w = build_dispersion_quadrature_stencil()
    assert len(zl) == 25 and abs(float(np.sum(w)) - 1.0) < 1e-10
    assert abs(float(np.sum(w * zl))) < 1e-10
    assert abs(float(np.sum(w * (zl**2))) - 1.0) < 1e-6

    drv = DEFAULT_CLUB_BAG[0]
    p_soft = compute_club_flight_profile(bomber, drv, EnvironmentalConditions(firmness="soft"))
    p_firm = compute_club_flight_profile(bomber, drv, EnvironmentalConditions(firmness="firm_major"))
    assert p_firm.fairway_roll_yd > p_soft.fairway_roll_yd + 8.0


def test_hole_templates_rasterize_all_lie_classes() -> None:
    g3 = make_par3_template().rasterize(resolution_yd=1.0)
    g4 = make_par4_template(include_right_water=True).rasterize(resolution_yd=1.0)
    g5 = make_par5_template().rasterize(resolution_yd=1.0)

    for g in (g3, g4, g5):
        assert np.any(g.lie_grid == LIE_GREEN)
        assert np.any(g.lie_grid == LIE_WATER)
    assert np.any(g4.lie_grid == LIE_FAIRWAY)
    assert np.any(g4.lie_grid == LIE_FW_BUNKER)
    # Pin lies on the green
    assert int(g4.query_lies(np.array([g4.pin_xy[0]]), np.array([g4.pin_xy[1]]))[0]) == LIE_GREEN


def test_bellman_solver_adapts_to_hazards_and_orders_skill_cohorts() -> None:
    by_id = {c.cohort_id: c for c in DEFAULT_OFFLINE_COHORTS}
    elite = by_id["tour_balanced_elite"]
    scratch = by_id["scratch_amateur"]

    # Putting curve sanity
    putts = expected_putts_on_green(np.array([0.33, 2.67, 10.0]))
    assert 1.0 <= putts[0] < 1.15 and 1.40 < putts[1] < 1.62 and 1.90 < putts[2] < 2.15

    g4_open = make_par4_template(yardage=440.0, fairway_width_yd=32.0, include_right_water=False).rasterize(1.0)
    g4_hard = make_par4_template(yardage=440.0, fairway_width_yd=26.0, pinch_width_yd=21.0, include_right_water=True).rasterize(1.0)

    sol_elite_open = solve_hole_bellman(g4_open, elite, n_mc_rounds=600, seed=10)
    sol_elite_hard = solve_hole_bellman(g4_hard, elite, n_mc_rounds=600, seed=10)
    sol_scratch_open = solve_hole_bellman(g4_open, scratch, n_mc_rounds=600, seed=10)

    # Optimal Bellman policy must be <= static centerline policy
    assert sol_elite_hard.report.bellman_expected_strokes <= sol_elite_hard.report.static_expected_strokes + 1e-4
    # Harder pinched + water hole raises expected strokes
    assert sol_elite_hard.report.bellman_expected_strokes > sol_elite_open.report.bellman_expected_strokes
    # Elite Tour pro beats Scratch amateur on the exact same hole
    assert sol_elite_open.report.bellman_expected_strokes < sol_scratch_open.report.bellman_expected_strokes
    # Reasonable PGA Tour Par 4 scoring range (3.70..4.30)
    assert 3.70 < sol_elite_open.report.mc_expected_strokes < 4.30
