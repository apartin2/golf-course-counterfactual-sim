"""Offline unit & integration tests for Part 2: OSM real holes, Architect Edit Sweep & NSGA-II Pareto Optimizer."""

from __future__ import annotations

import math

from course_sim.cohorts import DEFAULT_OFFLINE_COHORTS
from course_sim.geometry import LIE_GREEN, LIE_GS_BUNKER, LIE_WATER, HoleLayout, make_par4_template
from course_sim.osm_import import get_bundled_osm_hole, latlon_to_local_yd, load_bundled_osm_holes
from course_sim.optimizer import (
    apply_fairway_pinch,
    apply_tee_shift,
    build_default_edit_catalog,
    measure_min_landing_zone_width,
    optimize_hole_pareto,
    run_architect_edit_sweep,
)
from course_sim.solver import solve_hole_bellman


def _cohort_map():
    return {c.cohort_id: c for c in DEFAULT_OFFLINE_COHORTS}


def test_osm_geodesic_projection_and_bundled_fixtures_integrity():
    # Origin maps to (0, 0); heading due North (pi/2) maps northward step to (+x, 0) and westward step to (0, +y)
    x0, y0 = latlon_to_local_yd(30.19367, -81.39018, 30.19367, -81.39018, math.pi / 2.0)
    assert abs(x0) < 1e-6 and abs(y0) < 1e-6
    xn, yn = latlon_to_local_yd(30.19467, -81.39018, 30.19367, -81.39018, math.pi / 2.0)
    assert xn > 100.0 and abs(yn) < 1e-3

    holes = load_bundled_osm_holes()
    assert set(holes.keys()) >= {"tpc_sawgrass_17", "tpc_sawgrass_10", "tpc_sawgrass_16", "bethpage_black_18"}

    # Round-trip JSON serialization
    sg17 = get_bundled_osm_hole("tpc_sawgrass_17")
    rt = HoleLayout.from_dict(sg17.to_dict())
    assert rt.hole_id == sg17.hole_id
    assert abs(rt.yardage - sg17.yardage) < 0.1

    # Island Green GIS keepout check: green and island pot bunker must survive above enclosing water
    g17 = sg17.rasterize(resolution_yd=1.0)
    assert int((g17.lie_grid == LIE_GREEN).sum()) > 350
    assert int((g17.lie_grid == LIE_WATER).sum()) > 3_000
    assert int((g17.lie_grid == LIE_GS_BUNKER).sum()) >= 3


def test_real_osm_holes_bellman_solver_runs_cleanly_offline():
    cohorts = _cohort_map()
    bp18 = get_bundled_osm_hole("bethpage_black_18")
    grid = bp18.rasterize(resolution_yd=1.0)
    sol_b = solve_hole_bellman(grid, cohorts["tour_bomber"], coarse_step_yd=8.0, n_mc_rounds=0)
    sol_s = solve_hole_bellman(grid, cohorts["scratch_amateur"], coarse_step_yd=8.0, n_mc_rounds=0)
    assert 3.4 < sol_b.report.bellman_expected_strokes < 4.7
    assert sol_s.report.bellman_expected_strokes > sol_b.report.bellman_expected_strokes + 0.15


def test_layout_mutations_and_architect_edit_sweep():
    base = make_par4_template(yardage=442.0, fairway_width_yd=31.0)
    w_base = measure_min_landing_zone_width(base, x_start=260.0, x_end=320.0)
    pinched = apply_fairway_pinch(base, x_start=260.0, x_end=330.0, pinch_factor=0.72)
    w_pinched = measure_min_landing_zone_width(pinched, x_start=260.0, x_end=320.0)
    assert w_pinched < w_base - 2.5

    extended = apply_tee_shift(base, delta_yardage=25.0)
    assert abs(extended.yardage - (base.yardage + 25.0)) < 1.5

    cohorts = _cohort_map()
    subset_cohorts = {
        k: cohorts[k]
        for k in ("tour_balanced_elite", "tour_bomber", "tour_precision", "scratch_amateur")
    }
    edits = build_default_edit_catalog(base)[:3]  # baseline + pinch + right bomber bunker
    sweep = run_architect_edit_sweep(base, subset_cohorts, edits=edits, coarse_step_yd=8.0, n_mc_rounds=0, seed=11)
    assert len(sweep) == 3
    assert sweep[0].delta_field_strokes == 0.0
    # Narrowing fairway or adding bomber bunker should not make the hole dramatically easier
    assert sweep[1].delta_field_strokes >= -0.02


def test_constrained_nsga2_pareto_optimizer_finds_feasible_frontier():
    cohorts = _cohort_map()
    subset_cohorts = {
        k: cohorts[k]
        for k in ("tour_balanced_elite", "tour_bomber", "tour_precision", "scratch_amateur")
    }
    base = make_par4_template(yardage=442.0, fairway_width_yd=31.0)
    res = optimize_hole_pareto(
        base_layout=base,
        cohorts=subset_cohorts,
        target_score=4.05,
        pop_size=6,
        n_generations=1,
        coarse_step_yd=12.0,
        verify_mc_rounds=0,
        seed=7,
    )
    assert res.n_evaluations == 12  # pop_size * (1 + n_generations)
    assert res.n_feasible >= 1
    assert len(res.pareto_frontier) >= 1
    assert {"neutralizer", "skill_separator", "balanced_knee"} <= set(res.recommended_designs.keys())
    for d in res.pareto_frontier:
        assert d.feasible
        assert d.min_landing_fw_width_yd >= 16.0
        assert d.precision_penalty_rate <= 0.14
        assert d.scratch_over_par <= 1.15
