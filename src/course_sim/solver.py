"""Bellman Dynamic Programming Optimal Strategy Solver & Policy-Conditioned Counterfactual Hole Simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from course_sim.cohorts import PlayerCohort
from course_sim.geometry import (
    LIE_FAIRWAY,
    LIE_FW_BUNKER,
    LIE_GREEN,
    LIE_GS_BUNKER,
    LIE_OB_TREES,
    LIE_ROUGH,
    LIE_WATER,
    HoleGrid,
)
from course_sim.physics import (
    DEFAULT_CLUB_BAG,
    ClubFlightProfile,
    EnvironmentalConditions,
    build_dispersion_quadrature_stencil,
    compute_club_flight_profile,
    project_shot_cloud,
)


@dataclass(frozen=True)
class TeePolicyDecision:
    """Optimal tee-shot club & aim point chosen by Bellman DP for a cohort on a hole."""

    club_id: str
    aim_xy: tuple[float, float]
    expected_strokes: float
    mean_landing_xy: tuple[float, float]
    sigma_long_yd: float
    sigma_lat_yd: float
    fairway_prob: float
    green_prob: float
    bunker_prob: float
    water_prob: float
    ob_prob: float


@dataclass(frozen=True)
class HoleOutcomeReport:
    """Full counterfactual outcome distribution for one (hole, cohort, conditions)."""

    hole_id: str
    par: int
    cohort_id: str
    cohort_name: str
    bellman_expected_strokes: float
    static_expected_strokes: float
    adaptation_value_strokes: float  # static - bellman (how much re-aiming saves)
    mc_expected_strokes: float
    score_std: float
    score_to_par: float
    eagle_pct: float
    birdie_pct: float
    par_pct: float
    bogey_pct: float
    double_plus_pct: float
    fw_pct: float
    gir_pct: float
    bunker_pct: float
    water_pct: float
    ob_pct: float
    tee_decision: TeePolicyDecision
    static_tee_decision: TeePolicyDecision


@dataclass
class BellmanHoleSolution:
    """Solved 2D expected-strokes value surface V*(x, y) plus full outcome report."""

    report: HoleOutcomeReport
    value_map_xy: np.ndarray  # (Ny_c, Nx_c) expected strokes from fairway/rough lie on coarse grid
    coarse_xs: np.ndarray
    coarse_ys: np.ndarray


def expected_putts_on_green(dist_yd: np.ndarray, putting_mult: float = 1.0) -> np.ndarray:
    """
    Broadie / 3-year PGA Tour expected putts to hole out from distance on the green.

    Anchored to PGA Tour Strokes Gained Putting:
    - 1 ft (0.33 yd) -> 1.005 putts
    - 8 ft (2.67 yd) -> 1.50 putts
    - 20 ft (6.67 yd) -> 1.87 putts
    - 35 ft (11.67 yd) -> 2.04 putts
    - 60 ft (20.0 yd) -> 2.22 putts
    """
    d_ft = np.maximum(0.0, dist_yd * 3.0)
    base = 1.0 + 1.02 * (1.0 - np.exp(-d_ft / 11.8)) + 0.0042 * np.maximum(0.0, d_ft - 20.0)
    return 1.0 + (base - 1.0) * float(putting_mult)


# Broadie / PGA Tour ShotLink empirical expected strokes from fairway by distance (yards)
_BROADIE_DIST_YD = np.array([0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 350.0, 450.0])
_BROADIE_FW_VAL = np.array([1.85, 2.18, 2.40, 2.52, 2.66, 2.74, 2.80, 2.88, 2.98, 3.09, 3.21, 3.35, 3.50, 3.64, 3.75, 3.94, 4.30])


def expected_strokes_short_game(
    dist_yd: np.ndarray,
    lie_codes: np.ndarray,
    cohort: PlayerCohort,
    rough_severity: float = 1.0,
) -> np.ndarray:
    """
    Broadie-calibrated expected strokes to hole out from any point (used directly on green and
    inside 40 yd, and as the base terminal value for longer approach/layup Bellman passes).
    """
    d = np.maximum(0.0, dist_yd.astype(np.float64))
    v = np.empty_like(d, dtype=np.float64)

    # Green
    v_green = expected_putts_on_green(d, putting_mult=cohort.putting_mult)

    # Fairway baseline anchored to Broadie PGA Tour ShotLink curve, scaled by cohort skill
    sg = cohort.short_game_mult
    app = cohort.approach_disp_scale
    base_fw = np.interp(d, _BROADIE_DIST_YD, _BROADIE_FW_VAL)
    # Blend short-game skill inside 40 yd and approach/long-game skill outside 40 yd
    w_short = np.exp(-d / 40.0)
    skill_mult = w_short * (0.55 * sg + 0.45 * cohort.putting_mult) + (1.0 - w_short) * (0.55 * app + 0.45)
    v_fw = 1.0 + (base_fw - 1.0) * skill_mult

    r_pen = (0.20 + 0.0009 * np.minimum(d, 200.0)) * rough_severity
    v_rough = v_fw + r_pen * (0.55 * sg + 0.45 * app)

    v_gsb = (2.42 + 0.014 * np.minimum(d, 30.0)) * (0.65 * sg + 0.35 * cohort.putting_mult)
    v_fwb = v_fw + 0.36 * (0.5 * sg + 0.5 * app)
    v_trees = v_fw + 0.78  # punch-out recovery penalty
    v_water = v_fw + 1.15  # +1 penalty stroke + lateral drop penalty

    v[:] = v_rough
    v[lie_codes == LIE_GREEN] = v_green[lie_codes == LIE_GREEN]
    v[lie_codes == LIE_FAIRWAY] = v_fw[lie_codes == LIE_FAIRWAY]
    v[lie_codes == LIE_GS_BUNKER] = v_gsb[lie_codes == LIE_GS_BUNKER]
    v[lie_codes == LIE_FW_BUNKER] = v_fwb[lie_codes == LIE_FW_BUNKER]
    v[lie_codes == LIE_OB_TREES] = v_trees[lie_codes == LIE_OB_TREES]
    v[lie_codes == LIE_WATER] = v_water[lie_codes == LIE_WATER]
    return v


def _apply_rollout_vectorized(
    grid: HoleGrid,
    carry_x: np.ndarray,
    carry_y: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    profile: ClubFlightProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply lie-dependent bounce & roll-out from carry coordinates `(carry_x, carry_y)`.

    Water, bunkers, and OB/trees stop the ball immediately; fairway, rough, and green roll
    along `(ux, uy)` (stopping if the rolling ball enters water or a bunker).
    """
    carry_lies = grid.query_lies(carry_x, carry_y)
    roll = np.zeros_like(carry_x, dtype=np.float64)
    roll[carry_lies == LIE_FAIRWAY] = profile.fairway_roll_yd
    roll[carry_lies == LIE_ROUGH] = profile.rough_roll_yd
    roll[carry_lies == LIE_GREEN] = profile.green_roll_yd

    # 2-step roll check so a ball rolling into a bunker/water stops inside the hazard rather than jumping over it
    mid_x = carry_x + 0.5 * roll * ux
    mid_y = carry_y + 0.5 * roll * uy
    mid_lies = grid.query_lies(mid_x, mid_y)
    stopped_mid = (mid_lies == LIE_WATER) | (mid_lies == LIE_FW_BUNKER) | (mid_lies == LIE_GS_BUNKER) | (mid_lies == LIE_OB_TREES)

    end_x = np.where(stopped_mid, mid_x, carry_x + roll * ux)
    end_y = np.where(stopped_mid, mid_y, carry_y + roll * uy)
    end_lies = grid.query_lies(end_x, end_y)
    return end_x, end_y, end_lies


def _build_club_profiles(
    cohort: PlayerCohort,
    conditions: EnvironmentalConditions,
) -> dict[tuple[str, str], ClubFlightProfile]:
    """Precompute aerodynamic flight profiles for every (club_id, from_lie) pair once per solve."""
    profiles: dict[tuple[str, str], ClubFlightProfile] = {}
    for from_lie in ("tee", "fairway", "rough", "fairway_bunker"):
        for club in DEFAULT_CLUB_BAG:
            if club.club_id == "Driver" and from_lie != "tee":
                continue
            profiles[(club.club_id, from_lie)] = compute_club_flight_profile(
                cohort=cohort,
                club=club,
                conditions=conditions,
                shot_heading_deg=0.0,
                from_lie=from_lie,
            )
    return profiles


def _select_best_club_for_distance(
    profiles: dict[tuple[str, str], ClubFlightProfile],
    from_lie: str,
    target_dist_yd: float,
) -> ClubFlightProfile:
    """Choose the shortest club whose nominal carry (+ green roll) reaches `target_dist_yd`."""
    cands = [p for (cid, fl), p in profiles.items() if fl == from_lie]
    cands.sort(key=lambda p: p.carry_yd)
    for p in cands:
        if p.carry_yd + 0.5 * p.green_roll_yd >= target_dist_yd * 0.96:
            return p
    return cands[-1]


def _compensate_aim_for_curve(
    from_xy: tuple[float, float],
    target_xy: tuple[float, float],
    profile: ClubFlightProfile,
    desired_carry_yd: float,
) -> tuple[float, float]:
    """Shift raw aim point opposite to aerodynamic curve (`fade/draw + crosswind`) so mean landing hits `target_xy`."""
    dx = target_xy[0] - from_xy[0]
    dy = target_xy[1] - from_xy[1]
    dist = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / dist, dy / dist
    rx, ry = uy, -ux  # +right normal
    scale = float(np.clip(desired_carry_yd / max(10.0, profile.carry_yd), 0.25, 1.05))
    curve = profile.lateral_curve_yd * (scale**1.15)
    return (target_xy[0] - curve * rx, target_xy[1] - curve * ry)


def _evaluate_shot_expected_value(
    grid: HoleGrid,
    from_xy: tuple[float, float],
    aim_xy: tuple[float, float],
    profile: ClubFlightProfile,
    z_l: np.ndarray,
    z_t: np.ndarray,
    w_q: np.ndarray,
    value_lookup_fn,
    desired_carry_yd: Optional[float] = None,
    rehit_penalty_value: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """
    Evaluate 1 + E[V(s')] via exact 25-point Gauss-Hermite quadrature over bivariate dispersion.
    Handles OB/trees stroke-and-distance and Water +1 penalty cleanly.
    """
    cx, cy, ux, uy = project_shot_cloud(from_xy, aim_xy, profile, z_l, z_t, desired_carry_yd=desired_carry_yd)
    ex, ey, lies = _apply_rollout_vectorized(grid, cx, cy, ux, uy, profile)

    p_fw = float(np.sum(w_q[lies == LIE_FAIRWAY]))
    p_grn = float(np.sum(w_q[lies == LIE_GREEN]))
    p_bnk = float(np.sum(w_q[(lies == LIE_FW_BUNKER) | (lies == LIE_GS_BUNKER)]))
    p_wat = float(np.sum(w_q[lies == LIE_WATER]))
    p_ob = float(np.sum(w_q[lies == LIE_OB_TREES]))

    vals = value_lookup_fn(ex, ey, lies)
    # Water: +1 penalty stroke + lateral drop near entry (~rough lie +0.15 extra strokes)
    water_mask = lies == LIE_WATER
    if np.any(water_mask):
        # Drop slightly short of water entry along shot vector
        drop_x = ex[water_mask] - 12.0 * ux[water_mask]
        drop_y = ey[water_mask] - 12.0 * uy[water_mask]
        drop_lies = np.full(int(np.sum(water_mask)), LIE_ROUGH, dtype=np.uint8)
        vals[water_mask] = 1.0 + value_lookup_fn(drop_x, drop_y, drop_lies)

    # OB/Trees: treat deep OB (out of bounds or heavy tree border) as +1.15 recovery / stroke-and-distance
    ob_mask = lies == LIE_OB_TREES
    if np.any(ob_mask) and rehit_penalty_value > 0.0:
        vals[ob_mask] = np.minimum(vals[ob_mask], 1.0 + rehit_penalty_value)

    ev = 1.0 + float(np.sum(w_q * vals))
    mean_xy = (float(np.sum(w_q * ex)), float(np.sum(w_q * ey)))
    stats = {
        "mean_x": mean_xy[0],
        "mean_y": mean_xy[1],
        "fw": p_fw,
        "green": p_grn,
        "bunker": p_bnk,
        "water": p_wat,
        "ob": p_ob,
    }
    return ev, stats


def solve_hole_bellman(
    grid: HoleGrid,
    cohort: PlayerCohort,
    conditions: EnvironmentalConditions = EnvironmentalConditions(),
    coarse_step_yd: float = 6.0,
    n_mc_rounds: int = 2_500,
    seed: int = 42,
) -> BellmanHoleSolution:
    """
    Solve the hole via backward-induction Bellman DP (`V*(x, y, lie)`), find the cohort's optimal
    tee club & aim point, compare against a static centerline/pin baseline, and run policy-conditioned
    Monte Carlo rollouts for exact score distributions, FW%, GIR%, and hazard rates.
    """
    profiles = _build_club_profiles(cohort, conditions)
    z_l, z_t, w_q = build_dispersion_quadrature_stencil()

    # 1. Base terminal value map on the 1-yard grid (exact on green & inside 40 yd)
    ny, nx = grid.shape
    v_terminal_1yd = expected_strokes_short_game(
        grid.dist_to_pin_grid, grid.lie_grid, cohort, rough_severity=conditions.rough_severity
    )

    def _lookup_1yd(x: np.ndarray, y: np.ndarray, lies: np.ndarray) -> np.ndarray:
        iy, ix, in_b = grid.xy_to_ij(x, y)
        d = grid.dist_to_pin_grid[iy, ix]
        # Recompute with actual passed `lies` (allows hypothetical drop evaluation)
        out = expected_strokes_short_game(d, lies, cohort, rough_severity=conditions.rough_severity)
        out[~in_b] = out[~in_b] + 0.85
        return out

    # 2. Backward-induction Bellman value map on a coarse grid covering the playable corridor
    x_min = grid.x_min
    x_max = grid.x_min + (nx - 1) * grid.resolution_yd
    y_min = grid.y_min
    y_max = grid.y_min + (ny - 1) * grid.resolution_yd
    c_xs = np.arange(x_min + 4.0, x_max - 2.0, coarse_step_yd)
    c_ys = np.arange(y_min + 4.0, y_max - 2.0, coarse_step_yd)
    cxx, cyy = np.meshgrid(c_xs, c_ys, indexing="xy")
    c_lies = grid.query_lies(cxx, cyy)
    c_dist = np.hypot(cxx - grid.pin_xy[0], cyy - grid.pin_xy[1])

    # Initialize coarse value map from terminal short-game model
    v_coarse = expected_strokes_short_game(c_dist, c_lies, cohort, rough_severity=conditions.rough_severity)

    # Candidate approach aim offsets around pin (center, safe-center-green, left, right, short, long)
    gx, gy = grid.green_center_xy
    px, py = grid.pin_xy
    app_aims = [
        (px, py),
        (gx, gy),
        (0.5 * (px + gx), 0.5 * (py + gy)),
        (px - 6.0, py),
        (px, py + 7.0),
        (px, py - 7.0),
    ]

    # Bellman pass 1: optimal 1-shot approach into the green from every cell 36..max_approach yd out
    max_approach = profiles[("3W", "fairway")].carry_yd + 15.0
    v_pass1 = v_coarse.copy()
    solved_mask = np.zeros_like(c_lies, dtype=bool)
    for iy in range(len(c_ys)):
        for ix in range(len(c_xs)):
            lie_c = int(c_lies[iy, ix])
            d_c = float(c_dist[iy, ix])
            if lie_c in (LIE_GREEN, LIE_WATER, LIE_OB_TREES) or d_c < 36.0 or d_c > max_approach:
                continue
            from_lie_str = (
                "fairway"
                if lie_c == LIE_FAIRWAY
                else ("fairway_bunker" if lie_c == LIE_FW_BUNKER else "rough")
            )
            prof = _select_best_club_for_distance(profiles, from_lie_str, d_c)
            if prof.carry_yd + prof.fairway_roll_yd < d_c * 0.88:
                continue
            best_v = float("inf")
            for ax, ay in app_aims:
                aim_d = math.hypot(ax - c_xs[ix], ay - c_ys[iy])
                des_c = max(25.0, aim_d - 0.65 * prof.green_roll_yd)
                comp_aim = _compensate_aim_for_curve((float(c_xs[ix]), float(c_ys[iy])), (ax, ay), prof, des_c)
                ev, _ = _evaluate_shot_expected_value(
                    grid, (float(c_xs[ix]), float(c_ys[iy])), comp_aim, prof, z_l, z_t, w_q, _lookup_1yd, desired_carry_yd=des_c
                )
                if ev < best_v:
                    best_v = ev
            if best_v < float("inf"):
                v_pass1[iy, ix] = best_v
                solved_mask[iy, ix] = True

    v_coarse = v_pass1.copy()

    def _make_bellman_lookup(v_grid: np.ndarray, mask_grid: np.ndarray):
        def _lookup(x: np.ndarray, y: np.ndarray, lies: np.ndarray) -> np.ndarray:
            iy_1, ix_1, in_b = grid.xy_to_ij(x, y)
            d_pin = grid.dist_to_pin_grid[iy_1, ix_1]
            base = expected_strokes_short_game(d_pin, lies, cohort, rough_severity=conditions.rough_severity)
            c_ix = np.clip(np.rint((x - c_xs[0]) / coarse_step_yd).astype(np.int64), 0, len(c_xs) - 1)
            c_iy = np.clip(np.rint((y - c_ys[0]) / coarse_step_yd).astype(np.int64), 0, len(c_ys) - 1)
            v_app = v_grid[c_iy, c_ix]
            is_solved = mask_grid[c_iy, c_ix]
            cell_lie = c_lies[c_iy, c_ix]
            lie_delta = np.zeros_like(base)
            lie_delta[(lies == LIE_ROUGH) & (cell_lie == LIE_FAIRWAY)] = 0.24 * conditions.rough_severity
            lie_delta[(lies == LIE_FAIRWAY) & (cell_lie == LIE_ROUGH)] = -0.22 * conditions.rough_severity
            lie_delta[(lies == LIE_FW_BUNKER) & (cell_lie != LIE_FW_BUNKER)] = 0.36
            use_b = is_solved & (d_pin >= 36.0) & ((lies == LIE_FAIRWAY) | (lies == LIE_ROUGH) | (lies == LIE_FW_BUNKER)) & in_b
            out = np.where(use_b, v_app + lie_delta, base)
            out[~in_b] = base[~in_b] + 0.85
            return out

        return _lookup

    _lookup_pass1 = _make_bellman_lookup(v_pass1, solved_mask)

    # Optional Bellman pass 2 for Par 5 second shots (200..390 yd from pin: go-for-green vs layup to 95-115 yd)
    if grid.par >= 5:
        v_pass2 = v_pass1.copy()
        solved_mask2 = solved_mask.copy()
        layup_targets = [
            (px - 105.0, gy + 4.0),
            (px - 95.0, gy),
            (px - 115.0, gy - 4.0),
            (gx, gy + 4.0),
            (gx, gy),
        ]
        for iy in range(len(c_ys)):
            for ix in range(len(c_xs)):
                lie_c = int(c_lies[iy, ix])
                d_c = float(c_dist[iy, ix])
                if lie_c not in (LIE_FAIRWAY, LIE_ROUGH, LIE_FW_BUNKER) or d_c < 200.0 or d_c > 390.0:
                    continue
                from_lie_str = "fairway" if lie_c == LIE_FAIRWAY else ("fairway_bunker" if lie_c == LIE_FW_BUNKER else "rough")
                best_v = float(v_pass1[iy, ix]) if solved_mask[iy, ix] else float("inf")
                for ax, ay in layup_targets:
                    aim_d = math.hypot(ax - c_xs[ix], ay - c_ys[iy])
                    if aim_d < 80.0:
                        continue
                    prof = _select_best_club_for_distance(profiles, from_lie_str, aim_d)
                    if prof.carry_yd + prof.fairway_roll_yd < aim_d * 0.85:
                        continue
                    des_c = min(prof.carry_yd, max(60.0, aim_d - 0.5 * prof.fairway_roll_yd))
                    comp_aim = _compensate_aim_for_curve((float(c_xs[ix]), float(c_ys[iy])), (ax, ay), prof, des_c)
                    ev, _ = _evaluate_shot_expected_value(
                        grid,
                        (float(c_xs[ix]), float(c_ys[iy])),
                        comp_aim,
                        prof,
                        z_l,
                        z_t,
                        w_q,
                        _lookup_pass1,
                        desired_carry_yd=des_c,
                    )
                    if ev < best_v:
                        best_v = ev
                if best_v < float("inf"):
                    v_pass2[iy, ix] = best_v
                    solved_mask2[iy, ix] = True
        v_coarse = v_pass2
        solved_mask = solved_mask2

    _lookup_bellman = _make_bellman_lookup(v_coarse, solved_mask)

    # 3. Optimize Tee Shot Policy (club + 2D aim point) via Bellman DP
    tx, ty = grid.tee_xy
    best_tee: Optional[TeePolicyDecision] = None

    if grid.par == 3:
        d_tee = grid.yardage
        # Evaluate the 3 closest irons/hybrids around Par 3 yardage across 15 aim points around the green
        cand_clubs = sorted(
            [profiles[(c.club_id, "tee")] for c in DEFAULT_CLUB_BAG if c.club_id != "Driver"],
            key=lambda p: abs(p.carry_yd - d_tee),
        )[:3]
        aim_grid = [(gx + dx, gy + dy) for dx in (-9.0, -3.0, 3.0, 9.0) for dy in (-10.0, -5.0, 0.0, 5.0, 10.0)]
        aim_grid.append((px, py))
        for prof in cand_clubs:
            for ax, ay in aim_grid:
                aim_d = math.hypot(ax - tx, ay - ty)
                des_c = max(70.0, aim_d - 0.60 * prof.green_roll_yd)
                ev, st = _evaluate_shot_expected_value(
                    grid, (tx, ty), (ax, ay), prof, z_l, z_t, w_q, _lookup_1yd, desired_carry_yd=des_c
                )
                if best_tee is None or ev < best_tee.expected_strokes:
                    best_tee = TeePolicyDecision(
                        club_id=prof.club_id,
                        aim_xy=(round(ax, 1), round(ay, 1)),
                        expected_strokes=round(ev, 4),
                        mean_landing_xy=(round(st["mean_x"], 1), round(st["mean_y"], 1)),
                        sigma_long_yd=prof.sigma_long_yd,
                        sigma_lat_yd=prof.sigma_lat_yd,
                        fairway_prob=round(st["fw"], 4),
                        green_prob=round(st["green"], 4),
                        bunker_prob=round(st["bunker"], 4),
                        water_prob=round(st["water"], 4),
                        ob_prob=round(st["ob"], 4),
                    )
        # Static baseline on Par 3: aim dead at the pin with nearest club
        p_stat = cand_clubs[0]
        ev_s, st_s = _evaluate_shot_expected_value(
            grid,
            (tx, ty),
            (px, py),
            p_stat,
            z_l,
            z_t,
            w_q,
            _lookup_1yd,
            desired_carry_yd=max(70.0, d_tee - 0.60 * p_stat.green_roll_yd),
        )
        static_tee = TeePolicyDecision(
            club_id=p_stat.club_id,
            aim_xy=(round(px, 1), round(py, 1)),
            expected_strokes=round(ev_s, 4),
            mean_landing_xy=(round(st_s["mean_x"], 1), round(st_s["mean_y"], 1)),
            sigma_long_yd=p_stat.sigma_long_yd,
            sigma_lat_yd=p_stat.sigma_lat_yd,
            fairway_prob=round(st_s["fw"], 4),
            green_prob=round(st_s["green"], 4),
            bunker_prob=round(st_s["bunker"], 4),
            water_prob=round(st_s["water"], 4),
            ob_prob=round(st_s["ob"], 4),
        )
    else:
        # Par 4 / Par 5: dynamically span fairway y-range (handles sharp doglegs) plus crosswind aim margin
        tee_clubs = [profiles[(cid, "tee")] for cid in ("Driver", "3W", "5W_Hyb", "4i")]
        fw_iy, fw_ix = np.where(grid.lie_grid == LIE_FAIRWAY)
        if len(fw_iy) > 0:
            fw_xs = grid.x_min + fw_ix * grid.resolution_yd
            fw_ys = grid.y_min + fw_iy * grid.resolution_yd
            lat_lo = max(y_min + 6.0, min(-38.0, float(np.percentile(fw_ys, 5)) - 22.0))
            lat_hi = min(y_max - 6.0, max(38.0, float(np.percentile(fw_ys, 95)) + 22.0))
            # Centerline y in the primary tee landing zone (220..310 yd) for static baseline
            lz_mask = (fw_xs >= 210.0) & (fw_xs <= 310.0)
            static_y = float(np.median(fw_ys[lz_mask])) if np.any(lz_mask) else float(np.median(fw_ys))
        else:
            lat_lo, lat_hi, static_y = -38.0, 38.0, 0.0
        n_lat = max(31, int(math.ceil((lat_hi - lat_lo) / 2.5)) + 1)
        lat_offsets = np.linspace(lat_lo, lat_hi, n_lat)
        for prof in tee_clubs:
            aim_x = min(gx - 15.0, tx + prof.carry_yd)
            for ay in lat_offsets:
                ev, st = _evaluate_shot_expected_value(
                    grid, (tx, ty), (float(aim_x), float(ay)), prof, z_l, z_t, w_q, _lookup_bellman, rehit_penalty_value=grid.par + 0.3
                )
                if best_tee is None or ev < best_tee.expected_strokes:
                    best_tee = TeePolicyDecision(
                        club_id=prof.club_id,
                        aim_xy=(round(float(aim_x), 1), round(float(ay), 1)),
                        expected_strokes=round(ev, 4),
                        mean_landing_xy=(round(st["mean_x"], 1), round(st["mean_y"], 1)),
                        sigma_long_yd=prof.sigma_long_yd,
                        sigma_lat_yd=prof.sigma_lat_yd,
                        fairway_prob=round(st["fw"], 4),
                        green_prob=round(st["green"], 4),
                        bunker_prob=round(st["bunker"], 4),
                        water_prob=round(st["water"], 4),
                        ob_prob=round(st["ob"], 4),
                    )
        # Static baseline on Par 4/5: always hit Driver down the landing-zone fairway centerline
        p_drv = profiles[("Driver", "tee")]
        ev_s, st_s = _evaluate_shot_expected_value(
            grid,
            (tx, ty),
            (min(gx - 15.0, tx + p_drv.carry_yd), static_y),
            p_drv,
            z_l,
            z_t,
            w_q,
            _lookup_bellman,
            rehit_penalty_value=grid.par + 0.3,
        )
        static_tee = TeePolicyDecision(
            club_id="Driver",
            aim_xy=(round(min(gx - 15.0, tx + p_drv.carry_yd), 1), round(static_y, 1)),
            expected_strokes=round(ev_s, 4),
            mean_landing_xy=(round(st_s["mean_x"], 1), round(st_s["mean_y"], 1)),
            sigma_long_yd=p_drv.sigma_long_yd,
            sigma_lat_yd=p_drv.sigma_lat_yd,
            fairway_prob=round(st_s["fw"], 4),
            green_prob=round(st_s["green"], 4),
            bunker_prob=round(st_s["bunker"], 4),
            water_prob=round(st_s["water"], 4),
            ob_prob=round(st_s["ob"], 4),
        )

    assert best_tee is not None

    # Fast deterministic path for multi-objective optimization (n_mc_rounds == 0)
    if int(n_mc_rounds) <= 0:
        report = HoleOutcomeReport(
            hole_id=grid.hole_id,
            par=grid.par,
            cohort_id=cohort.cohort_id,
            cohort_name=cohort.display_name,
            bellman_expected_strokes=best_tee.expected_strokes,
            static_expected_strokes=static_tee.expected_strokes,
            adaptation_value_strokes=round(static_tee.expected_strokes - best_tee.expected_strokes, 4),
            mc_expected_strokes=best_tee.expected_strokes,
            score_std=0.0,
            score_to_par=round(best_tee.expected_strokes - grid.par, 4),
            eagle_pct=0.0,
            birdie_pct=0.0,
            par_pct=0.0,
            bogey_pct=0.0,
            double_plus_pct=0.0,
            fw_pct=best_tee.fairway_prob if grid.par >= 4 else 0.0,
            gir_pct=best_tee.green_prob if grid.par == 3 else 0.0,
            bunker_pct=best_tee.bunker_prob,
            water_pct=best_tee.water_prob,
            ob_pct=best_tee.ob_prob,
            tee_decision=best_tee,
            static_tee_decision=static_tee,
        )
        return BellmanHoleSolution(
            report=report,
            value_map_xy=v_coarse,
            coarse_xs=c_xs,
            coarse_ys=c_ys,
        )

    # 4. Policy-Conditioned Vectorized Monte Carlo Rollouts (N rounds) for exact score distribution, FW%, GIR%
    rng = np.random.default_rng(seed)
    n = int(n_mc_rounds)
    strokes = np.zeros(n, dtype=np.int32)
    cur_x = np.full(n, tx, dtype=np.float64)
    cur_y = np.full(n, ty, dtype=np.float64)
    cur_lie = np.full(n, LIE_FAIRWAY, dtype=np.uint8)
    on_green = np.zeros(n, dtype=bool)
    hit_fw = np.zeros(n, dtype=bool)
    hit_gir = np.zeros(n, dtype=bool)
    hit_bunker = np.zeros(n, dtype=bool)
    hit_water = np.zeros(n, dtype=bool)
    hit_ob = np.zeros(n, dtype=bool)

    # Shot 1: Optimal Bellman Tee Policy
    p1 = profiles[(best_tee.club_id, "tee")]
    z1_l = rng.normal(0.0, 1.0, size=n)
    z1_t = rng.normal(0.0, 1.0, size=n)
    des1 = max(70.0, math.hypot(best_tee.aim_xy[0] - tx, best_tee.aim_xy[1] - ty) - 0.60 * p1.green_roll_yd) if grid.par == 3 else None
    cx1, cy1, ux1, uy1 = project_shot_cloud((tx, ty), best_tee.aim_xy, p1, z1_l, z1_t, desired_carry_yd=des1)
    ex1, ey1, l1 = _apply_rollout_vectorized(grid, cx1, cy1, ux1, uy1, p1)
    strokes += 1

    hit_fw = l1 == LIE_FAIRWAY
    hit_bunker |= (l1 == LIE_FW_BUNKER) | (l1 == LIE_GS_BUNKER)
    hit_water |= l1 == LIE_WATER
    hit_ob |= l1 == LIE_OB_TREES

    # Apply water (+1 + drop) and OB (+1 recovery back to fairway edge)
    w_m = l1 == LIE_WATER
    if np.any(w_m):
        strokes[w_m] += 1
        ex1[w_m] -= 12.0 * ux1[w_m]
        ey1[w_m] -= 12.0 * uy1[w_m]
        l1[w_m] = LIE_ROUGH
    o_m = l1 == LIE_OB_TREES
    if np.any(o_m):
        strokes[o_m] += 1
        ey1[o_m] *= 0.65
        l1[o_m] = LIE_ROUGH

    cur_x, cur_y, cur_lie = ex1, ey1, l1
    on_green = cur_lie == LIE_GREEN
    if grid.par == 3:
        hit_gir |= on_green & (strokes == 1)

    # Subsequent full/approach shots up to max 3 full shots before short-game/putting resolution
    max_full_shots = 2 if grid.par == 3 else (3 if grid.par == 4 else 4)
    for shot_num in range(2, max_full_shots + 1):
        d_rem = np.hypot(cur_x - px, cur_y - py)
        active = (~on_green) & (d_rem >= 36.0)
        if not np.any(active):
            break
        idx_act = np.where(active)[0]
        # Group by lie type for vectorized projection
        for lie_code, lie_str in ((LIE_FAIRWAY, "fairway"), (LIE_ROUGH, "rough"), (LIE_FW_BUNKER, "fairway_bunker")):
            sub_idx = idx_act[cur_lie[idx_act] == lie_code]
            if len(sub_idx) == 0:
                continue
            for ii in sub_idx:
                d_i = float(d_rem[ii])
                # On Par 5 shot 2 if out of reach (> 270 yd), lay up to 100 yd; otherwise aim at green center/pin
                if grid.par >= 5 and shot_num == 2 and d_i > profiles[("3W", lie_str)].carry_yd + 12.0:
                    aim_t = (px - 102.0, gy)
                    aim_d = math.hypot(aim_t[0] - cur_x[ii], aim_t[1] - cur_y[ii])
                    prof = _select_best_club_for_distance(profiles, lie_str, aim_d)
                    des_c = min(prof.carry_yd, max(50.0, aim_d - 0.5 * prof.fairway_roll_yd))
                else:
                    # Slight conservative bias toward green center on long approaches
                    w_center = 0.55 if d_i > 175.0 else 0.25
                    aim_t = (w_center * gx + (1.0 - w_center) * px, w_center * gy + (1.0 - w_center) * py)
                    aim_d = math.hypot(aim_t[0] - cur_x[ii], aim_t[1] - cur_y[ii])
                    prof = _select_best_club_for_distance(profiles, lie_str, aim_d)
                    des_c = max(25.0, aim_d - 0.65 * prof.green_roll_yd)

                aim_comp = _compensate_aim_for_curve((cur_x[ii], cur_y[ii]), aim_t, prof, des_c)
                zl_i = np.array([rng.normal(0.0, 1.0)])
                zt_i = np.array([rng.normal(0.0, 1.0)])
                cxi, cyi, uxi, uyi = project_shot_cloud((cur_x[ii], cur_y[ii]), aim_comp, prof, zl_i, zt_i, desired_carry_yd=des_c)
                exi, eyi, li = _apply_rollout_vectorized(grid, cxi, cyi, uxi, uyi, prof)
                strokes[ii] += 1
                lv = int(li[0])
                if lv in (LIE_FW_BUNKER, LIE_GS_BUNKER):
                    hit_bunker[ii] = True
                if lv == LIE_WATER:
                    hit_water[ii] = True
                    strokes[ii] += 1
                    exi[0] -= 12.0 * uxi[0]
                    eyi[0] -= 12.0 * uyi[0]
                    lv = LIE_ROUGH
                elif lv == LIE_OB_TREES:
                    hit_ob[ii] = True
                    strokes[ii] += 1
                    eyi[0] *= 0.65
                    lv = LIE_ROUGH
                cur_x[ii], cur_y[ii], cur_lie[ii] = float(exi[0]), float(eyi[0]), lv
                if lv == LIE_GREEN:
                    on_green[ii] = True
                    if strokes[ii] <= (grid.par - 2):
                        hit_gir[ii] = True

    # Resolve remaining strokes from green or short-game (<36 yd) using calibrated stochastic hole-out
    d_final = np.hypot(cur_x - px, cur_y - py)
    ev_rem = expected_strokes_short_game(d_final, cur_lie, cohort, rough_severity=conditions.rough_severity)
    # Sample integer remaining strokes matching exact conditional mean `ev_rem`
    floor_s = np.floor(ev_rem).astype(np.int32)
    frac_s = np.clip(ev_rem - floor_s, 0.0, 1.0)
    # Add realistic variance (occasional 1-putt / 3-putt / chip-in while preserving exact mean!)
    rem_strokes = floor_s + (rng.random(n) < frac_s).astype(np.int32)
    # Mild symmetric ±1 dispersion on ~12% of putts/chips >= 2 to capture birdie/bogey tail realism
    tail_elig = (rem_strokes >= 2) & (d_final > 1.5)
    u_tail = rng.random(n)
    rem_strokes[tail_elig & (u_tail < 0.06)] -= 1
    rem_strokes[tail_elig & (u_tail >= 0.06) & (u_tail < 0.12)] += 1
    total_scores = strokes + np.maximum(1, rem_strokes)

    rel_par = total_scores - grid.par
    report = HoleOutcomeReport(
        hole_id=grid.hole_id,
        par=grid.par,
        cohort_id=cohort.cohort_id,
        cohort_name=cohort.display_name,
        bellman_expected_strokes=best_tee.expected_strokes,
        static_expected_strokes=static_tee.expected_strokes,
        adaptation_value_strokes=round(static_tee.expected_strokes - best_tee.expected_strokes, 4),
        mc_expected_strokes=round(float(np.mean(total_scores)), 4),
        score_std=round(float(np.std(total_scores, ddof=1)), 4),
        score_to_par=round(float(np.mean(rel_par)), 4),
        eagle_pct=round(float(np.mean(rel_par <= -2)), 4),
        birdie_pct=round(float(np.mean(rel_par == -1)), 4),
        par_pct=round(float(np.mean(rel_par == 0)), 4),
        bogey_pct=round(float(np.mean(rel_par == 1)), 4),
        double_plus_pct=round(float(np.mean(rel_par >= 2)), 4),
        fw_pct=round(float(np.mean(hit_fw)), 4) if grid.par >= 4 else 0.0,
        gir_pct=round(float(np.mean(hit_gir)), 4),
        bunker_pct=round(float(np.mean(hit_bunker)), 4),
        water_pct=round(float(np.mean(hit_water)), 4),
        ob_pct=round(float(np.mean(hit_ob)), 4),
        tee_decision=best_tee,
        static_tee_decision=static_tee,
    )
    return BellmanHoleSolution(
        report=report,
        value_map_xy=v_coarse,
        coarse_xs=c_xs,
        coarse_ys=c_ys,
    )
