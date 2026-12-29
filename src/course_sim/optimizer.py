"""Architect Edit Sweep & Constrained Multi-Objective Pareto Optimizer (NSGA-II).

Supports both parametric hole templates and real OpenStreetMap tournament holes:
1. `run_architect_edit_sweep`: Evaluates an interpretable catalog of discrete architectural
   edits (fairway pinch, strategic bunkers, water hazards, tee extensions, pin tucks, major setup)
   and reports per-cohort counterfactual deltas.
2. `optimize_hole_pareto`: Constrained NSGA-II multi-objective optimizer searching over continuous
   hazard placement, fairway pinch, and tee yardage subject to non-overlap, minimum corridor width,
   and playability constraints across 3 competing architect objectives:
     - Neutralize Bomber vs. Precision bias (`|E[Precision] - E[Bomber]|`, minimize)
     - Maximize championship skill separation (`E[Scratch] - E[Balanced Elite]`, maximize)
     - Match target scoring difficulty (`|E[TourField] - target_score|`, minimize)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Callable, Optional

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from course_sim.cohorts import PlayerCohort
from course_sim.geometry import HoleLayout, make_ellipse_polygon
from course_sim.physics import EnvironmentalConditions
from course_sim.solver import HoleOutcomeReport, solve_hole_bellman


# ---------------------------------------------------------------------------
# Layout Mutation & Geometry Measurement Helpers (works on templates & OSM holes)
# ---------------------------------------------------------------------------


def clone_layout(layout: HoleLayout, new_hole_id: Optional[str] = None, new_name: Optional[str] = None) -> HoleLayout:
    """Shallow-copy a HoleLayout with fresh mutable hazard lists."""
    return replace(
        layout,
        hole_id=new_hole_id or layout.hole_id,
        name=new_name or layout.name,
        fairway_bunkers=list(layout.fairway_bunkers),
        greenside_bunkers=list(layout.greenside_bunkers),
        water_hazards=list(layout.water_hazards),
        trees_ob=list(layout.trees_ob),
        metadata=dict(layout.metadata),
    )


def measure_fairway_slice_stats(
    fairway: Optional[Polygon | MultiPolygon],
    x_coord: float,
    y_bounds: tuple[float, float] = (-90.0, 90.0),
) -> tuple[float, float]:
    """Return `(width_yd, center_y)` of a fairway cross-section at downrange coordinate `x_coord`."""
    if fairway is None or fairway.is_empty:
        return (0.0, 0.0)
    transect = LineString([(x_coord, y_bounds[0]), (x_coord, y_bounds[1])])
    inter = fairway.intersection(transect)
    if inter.is_empty:
        return (0.0, 0.0)
    minx, miny, maxx, maxy = inter.bounds
    return (float(inter.length), 0.5 * (miny + maxy))


def measure_min_landing_zone_width(
    layout: HoleLayout,
    x_start: float = 250.0,
    x_end: float = 320.0,
    step_yd: float = 10.0,
) -> float:
    """Measure the narrowest playable fairway width (excluding bunkers/water) across `[x_start, x_end]`."""
    if layout.fairway is None or layout.fairway.is_empty:
        return 0.0
    playable = layout.fairway
    obstacles = list(layout.fairway_bunkers) + list(layout.water_hazards)
    if obstacles:
        playable = playable.difference(unary_union(obstacles)).buffer(0.0)
    widths = []
    for xv in np.arange(x_start, x_end + 1e-6, step_yd):
        w, _ = measure_fairway_slice_stats(playable, float(xv), y_bounds=layout.y_bounds)
        if w > 0.5:
            widths.append(w)
    return float(min(widths)) if widths else 0.0


def apply_fairway_pinch(
    layout: HoleLayout,
    x_start: float = 260.0,
    x_end: float = 335.0,
    pinch_factor: float = 0.78,
) -> HoleLayout:
    """
    Smoothly pinch (pinch_factor < 1) or widen (pinch_factor > 1) any fairway polygon inside
    `[x_start, x_end]` toward its local centerline `y_mid(x)` using a cosine taper.
    """
    out = clone_layout(layout)
    if out.fairway is None or out.fairway.is_empty or abs(pinch_factor - 1.0) < 1e-4:
        return out

    # Precompute local fairway center y(x) across x_bounds
    sample_xs = np.linspace(x_start - 20.0, x_end + 20.0, 25)
    valid_x, valid_y = [], []
    for xv in sample_xs:
        w, cy = measure_fairway_slice_stats(out.fairway, float(xv), y_bounds=out.y_bounds)
        if w > 1.0:
            valid_x.append(float(xv))
            valid_y.append(float(cy))
    if not valid_x:
        return out

    def _y_mid(x_val: float) -> float:
        return float(np.interp(x_val, valid_x, valid_y))

    span = max(1.0, x_end - x_start)

    def _transform_poly(poly: Polygon) -> Polygon:
        # Densify exterior slightly so long fairway edges bend smoothly in the landing zone
        ext = LineString(poly.exterior.coords)
        n_pts = max(len(poly.exterior.coords), int(ext.length / 4.0))
        pts = [ext.interpolate(i / n_pts, normalized=True) for i in range(n_pts)]
        new_coords = []
        for pt in pts:
            x, y = pt.x, pt.y
            if x_start <= x <= x_end:
                # Smooth raised-cosine weight: 0 at edges, 1 in middle of landing zone
                u = (x - x_start) / span
                w_cos = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
                scale_y = 1.0 + (pinch_factor - 1.0) * w_cos
                ym = _y_mid(x)
                y = ym + (y - ym) * scale_y
            new_coords.append((x, y))
        p_new = Polygon(new_coords).buffer(0.0)
        if isinstance(p_new, MultiPolygon):
            p_new = max(p_new.geoms, key=lambda g: g.area)
        return p_new

    if isinstance(out.fairway, Polygon):
        out.fairway = _transform_poly(out.fairway)
    elif isinstance(out.fairway, MultiPolygon):
        out.fairway = unary_union([_transform_poly(g) for g in out.fairway.geoms]).buffer(0.0)
    return out


def apply_tee_shift(layout: HoleLayout, delta_yardage: float) -> HoleLayout:
    """Move the tee back (`delta_yardage > 0`, longer hole) or forward (`delta_yardage < 0`)."""
    out = clone_layout(layout)
    new_tx = out.tee_xy[0] - float(delta_yardage)
    out.tee_xy = (round(new_tx, 2), out.tee_xy[1])
    out.x_bounds = (min(out.x_bounds[0], new_tx - 15.0), out.x_bounds[1])
    return out


def add_fairway_bunker(
    layout: HoleLayout,
    cx: float,
    cy: float,
    rx: float = 11.5,
    ry: float = 5.2,
    angle_deg: float = 0.0,
) -> HoleLayout:
    """Add an elliptical fairway bunker polygon at `(cx, cy)`."""
    out = clone_layout(layout)
    out.fairway_bunkers.append(make_ellipse_polygon(cx, cy, rx, ry, angle_deg=angle_deg))
    return out


def add_water_hazard(
    layout: HoleLayout,
    cx: float,
    cy: float,
    rx: float = 38.0,
    ry: float = 11.0,
    angle_deg: float = 0.0,
) -> HoleLayout:
    """Add a water hazard polygon at `(cx, cy)` (trimmed away from the green)."""
    out = clone_layout(layout)
    w_poly = make_ellipse_polygon(cx, cy, rx, ry, angle_deg=angle_deg)
    w_poly = w_poly.difference(out.green.buffer(2.0)).buffer(0.0)
    if isinstance(w_poly, Polygon) and not w_poly.is_empty:
        out.water_hazards.append(w_poly)
    elif isinstance(w_poly, MultiPolygon):
        out.water_hazards.extend([g for g in w_poly.geoms if not g.is_empty])
    return out


def shift_pin_location(layout: HoleLayout, dx: float, dy: float) -> HoleLayout:
    """Move pin relative to `green_center_xy`, clamped safely inside the green surface."""
    out = clone_layout(layout)
    cand = Point(out.green_center_xy[0] + dx, out.green_center_xy[1] + dy)
    safe_green = out.green.buffer(-2.2)
    if safe_green.is_empty:
        safe_green = out.green
    if safe_green.contains(cand):
        out.pin_xy = (round(cand.x, 2), round(cand.y, 2))
    else:
        # Project onto safe green boundary
        nearest = safe_green.exterior.interpolate(safe_green.exterior.project(cand))
        out.pin_xy = (round(nearest.x, 2), round(nearest.y, 2))
    return out


# ---------------------------------------------------------------------------
# Mode 1: Interpretable Architect Edit Sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchitectEditSpec:
    """Definition of a single interpretable architectural or setup counterfactual."""

    edit_id: str
    label: str
    description: str
    transform_layout: Callable[[HoleLayout], HoleLayout]
    conditions: EnvironmentalConditions = field(default_factory=EnvironmentalConditions)


@dataclass
class ArchitectEditResult:
    """Counterfactual outcome of one architect edit across all evaluated cohorts."""

    edit_id: str
    label: str
    description: str
    yardage: float
    min_landing_fw_width_yd: float
    field_mean_strokes: float
    delta_field_strokes: float
    bomber_edge_strokes: float  # E[Precision] - E[Bomber] (+ favors Bomber)
    delta_bomber_edge: float
    skill_separation_strokes: float  # E[Scratch] - E[Balanced Elite]
    delta_skill_separation: float
    bomber_club: str
    precision_club: str
    strategic_variety: bool
    cohort_reports: dict[str, HoleOutcomeReport]


def build_default_edit_catalog(base_layout: HoleLayout) -> list[ArchitectEditSpec]:
    """
    Build a standard 8-edit architectural catalog automatically anchored to `base_layout`'s
    actual landing-zone geometry (works identically on templates and real OSM holes).
    """
    # Anchor landing zone to actual fairway centerline around 280-305 yd (or 68% of yardage)
    lz_x = min(base_layout.yardage - 105.0, 292.0)
    w_lz, cy_lz = measure_fairway_slice_stats(base_layout.fairway, lz_x, y_bounds=base_layout.y_bounds)
    hw = max(12.0, 0.5 * w_lz) if w_lz > 4.0 else 15.0

    return [
        ArchitectEditSpec(
            edit_id="baseline",
            label="Baseline Design",
            description="Unmodified hole layout under calm tour-standard conditions.",
            transform_layout=lambda lay: clone_layout(lay, new_hole_id=f"{lay.hole_id}_baseline"),
        ),
        ArchitectEditSpec(
            edit_id="pinch_landing_25pct",
            label="Fairway Pinch (-25%)",
            description=f"Narrow fairway corridor by 25% across {int(lz_x - 35)}-{int(lz_x + 35)} yd.",
            transform_layout=lambda lay: apply_fairway_pinch(
                lay, x_start=lz_x - 35.0, x_end=lz_x + 35.0, pinch_factor=0.75
            ),
        ),
        ArchitectEditSpec(
            edit_id="bomber_right_bunker",
            label="Right Bomber Bunker",
            description=f"Add strategic fade-catching fairway bunker at ({int(lz_x + 12)}, {cy_lz - hw + 2.0:+.0f}).",
            transform_layout=lambda lay: add_fairway_bunker(
                lay, cx=lz_x + 12.0, cy=cy_lz - hw + 2.0, rx=13.0, ry=5.5, angle_deg=6.0
            ),
        ),
        ArchitectEditSpec(
            edit_id="bomber_left_bunker",
            label="Left Line Bunker",
            description=f"Add aggressive-line fairway bunker at ({int(lz_x + 4)}, {cy_lz + hw - 2.0:+.0f}).",
            transform_layout=lambda lay: add_fairway_bunker(
                lay, cx=lz_x + 4.0, cy=cy_lz + hw - 2.0, rx=12.5, ry=5.5, angle_deg=-6.0
            ),
        ),
        ArchitectEditSpec(
            edit_id="right_lateral_water",
            label="Right Lateral Water",
            description=f"Introduce lateral water guarding right misses around {int(lz_x + 8)} yd.",
            transform_layout=lambda lay: add_water_hazard(
                lay, cx=lz_x + 8.0, cy=cy_lz - hw - 12.5, rx=42.0, ry=10.5, angle_deg=0.0
            ),
        ),
        ArchitectEditSpec(
            edit_id="tee_back_25yd",
            label="Back Tee (+25 yd)",
            description="Extend championship tee box by +25 yards.",
            transform_layout=lambda lay: apply_tee_shift(lay, delta_yardage=25.0),
        ),
        ArchitectEditSpec(
            edit_id="tucked_sunday_pin",
            label="Tucked Sunday Pin",
            description="Shift pin near edge of green complex (+5 yd deep, -6 yd right).",
            transform_layout=lambda lay: shift_pin_location(lay, dx=5.0, dy=-6.0),
        ),
        ArchitectEditSpec(
            edit_id="major_firm_rough",
            label="Major Setup (Firm+Rough)",
            description="Tournament firmness (firm_major 1.55x roll) and thick major rough (1.35x penalty).",
            transform_layout=lambda lay: clone_layout(lay, new_hole_id=f"{lay.hole_id}_major"),
            conditions=EnvironmentalConditions(firmness="firm_major", rough_severity=1.35),
        ),
    ]


def run_architect_edit_sweep(
    base_layout: HoleLayout,
    cohorts: dict[str, PlayerCohort],
    edits: Optional[list[ArchitectEditSpec]] = None,
    coarse_step_yd: float = 6.0,
    n_mc_rounds: int = 2_000,
    seed: int = 42,
) -> list[ArchitectEditResult]:
    """
    Run a systematic counterfactual sweep over discrete architectural edits.

    Requires cohorts containing keys `tour_balanced_elite`, `tour_bomber`, `tour_precision`,
    and `scratch_amateur` (falls back gracefully to available cohorts if a subset is passed).
    """
    edit_list = edits if edits is not None else build_default_edit_catalog(base_layout)
    results: list[ArchitectEditResult] = []
    base_field = 0.0
    base_bomber_edge = 0.0
    base_skill_sep = 0.0

    for idx, spec in enumerate(edit_list):
        mod_layout = spec.transform_layout(base_layout)
        grid = mod_layout.rasterize(resolution_yd=1.0)
        reports: dict[str, HoleOutcomeReport] = {}
        for cid, cohort in cohorts.items():
            sol = solve_hole_bellman(
                grid,
                cohort,
                conditions=spec.conditions,
                coarse_step_yd=coarse_step_yd,
                n_mc_rounds=n_mc_rounds,
                seed=seed + idx * 17,
            )
            reports[cid] = sol.report

        # Use exact Bellman expected strokes for variance-free counterfactual deltas
        tour_keys = [k for k in reports if k.startswith("tour_") and k != "tour_field_avg"]
        field_ev = float(np.mean([reports[k].bellman_expected_strokes for k in tour_keys])) if tour_keys else float(
            np.mean([r.bellman_expected_strokes for r in reports.values()])
        )
        bomber_ev = reports["tour_bomber"].bellman_expected_strokes if "tour_bomber" in reports else field_ev
        prec_ev = reports["tour_precision"].bellman_expected_strokes if "tour_precision" in reports else field_ev
        elite_ev = reports["tour_balanced_elite"].bellman_expected_strokes if "tour_balanced_elite" in reports else field_ev
        scratch_ev = reports["scratch_amateur"].bellman_expected_strokes if "scratch_amateur" in reports else field_ev + 0.30

        bomber_edge = prec_ev - bomber_ev
        skill_sep = scratch_ev - elite_ev

        if idx == 0:
            base_field = field_ev
            base_bomber_edge = bomber_edge
            base_skill_sep = skill_sep

        b_rep = reports.get("tour_bomber")
        p_rep = reports.get("tour_precision")
        b_club = b_rep.tee_decision.club_id if b_rep else "N/A"
        p_club = p_rep.tee_decision.club_id if p_rep else "N/A"
        aim_diff = (
            abs(b_rep.tee_decision.aim_xy[1] - p_rep.tee_decision.aim_xy[1]) if (b_rep and p_rep) else 0.0
        )
        variety = (b_club != p_club) or (aim_diff >= 6.0)
        lz_w = measure_min_landing_zone_width(mod_layout, x_start=250.0, x_end=min(320.0, mod_layout.yardage - 95.0))

        results.append(
            ArchitectEditResult(
                edit_id=spec.edit_id,
                label=spec.label,
                description=spec.description,
                yardage=round(mod_layout.yardage, 1),
                min_landing_fw_width_yd=round(lz_w, 1),
                field_mean_strokes=round(field_ev, 4),
                delta_field_strokes=round(field_ev - base_field, 4),
                bomber_edge_strokes=round(bomber_edge, 4),
                delta_bomber_edge=round(bomber_edge - base_bomber_edge, 4),
                skill_separation_strokes=round(skill_sep, 4),
                delta_skill_separation=round(skill_sep - base_skill_sep, 4),
                bomber_club=b_club,
                precision_club=p_club,
                strategic_variety=bool(variety),
                cohort_reports=reports,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Mode 2: Constrained Multi-Objective Pareto Optimizer (NSGA-II)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DesignParams:
    """7 continuous architectural decision variables for hole renovation optimization."""

    bunker_a_x: float
    bunker_a_y: float
    bunker_a_rx: float
    bunker_b_x: float
    bunker_b_y: float
    pinch_factor: float
    tee_shift_yd: float

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.bunker_a_x,
                self.bunker_a_y,
                self.bunker_a_rx,
                self.bunker_b_x,
                self.bunker_b_y,
                self.pinch_factor,
                self.tee_shift_yd,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "DesignParams":
        return cls(
            bunker_a_x=float(v[0]),
            bunker_a_y=float(v[1]),
            bunker_a_rx=float(v[2]),
            bunker_b_x=float(v[3]),
            bunker_b_y=float(v[4]),
            pinch_factor=float(v[5]),
            tee_shift_yd=float(v[6]),
        )


@dataclass
class EvaluatedDesign:
    """One evaluated candidate hole layout from the constrained NSGA-II optimizer."""

    design_id: int
    params: DesignParams
    objectives: tuple[float, float, float]  # (|Precision - Bomber|, -(Scratch - Elite), |Field - target| - variety)
    bomber_bias_abs: float
    bomber_edge_signed: float  # Precision - Bomber
    skill_separation: float  # Scratch - Balanced Elite
    field_expected_strokes: float
    target_score_error: float
    min_landing_fw_width_yd: float
    precision_penalty_rate: float
    scratch_over_par: float
    bomber_club: str
    precision_club: str
    strategic_variety: bool
    constraint_violation: float
    feasible: bool
    is_pareto_optimal: bool = False
    verified_reports: dict[str, HoleOutcomeReport] = field(default_factory=dict)


@dataclass
class ParetoOptimizationResult:
    """Full output of constrained NSGA-II multi-objective hole design optimization."""

    base_hole_id: str
    target_score: float
    n_generations: int
    pop_size: int
    n_evaluations: int
    n_feasible: int
    baseline_design: EvaluatedDesign
    all_designs: list[EvaluatedDesign]
    pareto_frontier: list[EvaluatedDesign]
    recommended_designs: dict[str, EvaluatedDesign]  # e.g. 'neutralizer', 'skill_separator', 'balanced_knee'


def materialize_candidate_layout(
    base_layout: HoleLayout,
    params: DesignParams,
    design_id: int = 0,
    x_pinch_window: tuple[float, float] = (260.0, 335.0),
) -> HoleLayout:
    """Apply a 7-parameter `DesignParams` renovation to `base_layout`."""
    lay = clone_layout(base_layout, new_hole_id=f"{base_layout.hole_id}_opt_{design_id}")
    lay = apply_fairway_pinch(lay, x_start=x_pinch_window[0], x_end=x_pinch_window[1], pinch_factor=params.pinch_factor)
    lay = apply_tee_shift(lay, delta_yardage=params.tee_shift_yd)
    lay = add_fairway_bunker(lay, cx=params.bunker_a_x, cy=params.bunker_a_y, rx=params.bunker_a_rx, ry=5.2, angle_deg=-5.0)
    lay = add_fairway_bunker(lay, cx=params.bunker_b_x, cy=params.bunker_b_y, rx=11.0, ry=5.0, angle_deg=6.0)
    return lay


def _constrained_dominates(a: EvaluatedDesign, b: EvaluatedDesign) -> bool:
    """Deb's feasibility-first constrained Pareto dominance: returns True if `a` dominates `b`."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    if not a.feasible and not b.feasible:
        return a.constraint_violation < b.constraint_violation
    # Both feasible: minimize all 3 objectives
    le_all = all(x <= y + 1e-9 for x, y in zip(a.objectives, b.objectives))
    lt_any = any(x < y - 1e-9 for x, y in zip(a.objectives, b.objectives))
    return le_all and lt_any


def _fast_non_dominated_sort(pop: list[EvaluatedDesign]) -> list[list[int]]:
    """Standard NSGA-II fast non-dominated sorting returning rank fronts of indices."""
    n = len(pop)
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _constrained_dominates(pop[p], pop[q]):
                dom_sets[p].append(q)
            elif _constrained_dominates(pop[q], pop[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return [f for f in fronts if f]


def _crowding_distances(pop: list[EvaluatedDesign], front: list[int]) -> dict[int, float]:
    """Compute NSGA-II crowding distance across the 3 objectives for a single rank front."""
    dists = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            dists[idx] = float("inf")
        return dists
    for m in range(3):
        ordered = sorted(front, key=lambda i: pop[i].objectives[m])
        dists[ordered[0]] = float("inf")
        dists[ordered[-1]] = float("inf")
        f_min = pop[ordered[0]].objectives[m]
        f_max = pop[ordered[-1]].objectives[m]
        span = max(1e-9, f_max - f_min)
        for k in range(1, len(ordered) - 1):
            if math.isinf(dists[ordered[k]]):
                continue
            dists[ordered[k]] += (pop[ordered[k + 1]].objectives[m] - pop[ordered[k - 1]].objectives[m]) / span
    return dists


def optimize_hole_pareto(
    base_layout: HoleLayout,
    cohorts: dict[str, PlayerCohort],
    target_score: float = 4.10,
    conditions: EnvironmentalConditions = EnvironmentalConditions(),
    pop_size: int = 16,
    n_generations: int = 7,
    coarse_step_yd: float = 8.0,
    verify_mc_rounds: int = 2_000,
    seed: int = 42,
) -> ParetoOptimizationResult:
    """
    Run constrained NSGA-II multi-objective optimization on `base_layout`.

    Uses exact deterministic Bellman DP (`n_mc_rounds=0`) during search for speed and zero
    Monte Carlo noise, then re-verifies the baseline and selected Pareto-optimal knee designs
    with full Monte Carlo rollouts (`verify_mc_rounds`).
    """
    rng = np.random.default_rng(seed)

    # Anchor parameter bounds to base_layout's actual fairway corridor
    lz_x = min(base_layout.yardage - 110.0, 292.0)
    _, cy_lz = measure_fairway_slice_stats(base_layout.fairway, lz_x, y_bounds=base_layout.y_bounds)
    x_lo = max(230.0, lz_x - 35.0)
    x_hi = min(base_layout.green_center_xy[0] - 42.0, lz_x + 35.0)
    pinch_win = (max(210.0, lz_x - 38.0), min(base_layout.green_center_xy[0] - 35.0, lz_x + 38.0))

    lower = np.array([x_lo, cy_lz - 22.0, 7.5, x_lo, cy_lz - 22.0, 0.68, -15.0], dtype=np.float64)
    upper = np.array([x_hi, cy_lz + 22.0, 15.5, x_hi, cy_lz + 22.0, 1.12, 30.0], dtype=np.float64)

    opt_cohorts = {
        "tour_balanced_elite": cohorts["tour_balanced_elite"],
        "tour_bomber": cohorts["tour_bomber"],
        "tour_precision": cohorts["tour_precision"],
        "scratch_amateur": cohorts["scratch_amateur"],
    }

    eval_counter = 0

    def _evaluate_layout(
        lay: HoleLayout,
        params: DesignParams,
        is_baseline: bool = False,
    ) -> EvaluatedDesign:
        nonlocal eval_counter
        eval_counter += 1
        did = 0 if is_baseline else eval_counter

        # 1. Geometric hard constraints (checked before/alongside Bellman DP)
        cv = 0.0
        if not is_baseline:
            ba = make_ellipse_polygon(params.bunker_a_x, params.bunker_a_y, params.bunker_a_rx, 5.2, angle_deg=-5.0)
            bb = make_ellipse_polygon(params.bunker_b_x, params.bunker_b_y, 11.0, 5.0, angle_deg=6.0)
            # Non-overlap between new bunker pair (>= 10 yd clearance)
            pair_sep = ba.distance(bb)
            if pair_sep < 10.0:
                cv += (10.0 - pair_sep) * 0.15
            # Green clearance (>= 22 yd from green edge)
            g_clear = min(ba.distance(lay.green), bb.distance(lay.green))
            if g_clear < 22.0:
                cv += (22.0 - g_clear) * 0.20

        min_fw_w = measure_min_landing_zone_width(lay, x_start=pinch_win[0], x_end=pinch_win[1])
        if min_fw_w < 16.0:
            cv += (16.0 - min_fw_w) * 0.25

        # 2. Fast exact Bellman DP solve (n_mc_rounds=0) across 4 cohorts
        grid = lay.rasterize(resolution_yd=1.0)
        reps: dict[str, HoleOutcomeReport] = {}
        for cid, coh in opt_cohorts.items():
            sol = solve_hole_bellman(
                grid,
                coh,
                conditions=conditions,
                coarse_step_yd=coarse_step_yd,
                n_mc_rounds=0,
                seed=seed,
            )
            reps[cid] = sol.report

        elite_ev = reps["tour_balanced_elite"].bellman_expected_strokes
        bomber_ev = reps["tour_bomber"].bellman_expected_strokes
        prec_ev = reps["tour_precision"].bellman_expected_strokes
        scratch_ev = reps["scratch_amateur"].bellman_expected_strokes
        field_ev = (elite_ev + bomber_ev + prec_ev) / 3.0

        prec_pen = reps["tour_precision"].water_pct + reps["tour_precision"].ob_pct
        scratch_over = scratch_ev - float(lay.par)

        # Playability & fairness hard constraints
        if prec_pen > 0.14:
            cv += (prec_pen - 0.14) * 10.0
        if scratch_over > 1.15:
            cv += (scratch_over - 1.15) * 4.0

        bomber_edge = prec_ev - bomber_ev
        bomber_bias_abs = abs(bomber_edge)
        skill_sep = scratch_ev - elite_ev
        target_err = abs(field_ev - target_score)

        b_club = reps["tour_bomber"].tee_decision.club_id
        p_club = reps["tour_precision"].tee_decision.club_id
        aim_diff = abs(reps["tour_bomber"].tee_decision.aim_xy[1] - reps["tour_precision"].tee_decision.aim_xy[1])
        variety = (b_club != p_club) or (aim_diff >= 6.0)
        variety_bonus = 0.012 if variety else 0.0

        objs = (
            round(bomber_bias_abs, 5),
            round(-skill_sep, 5),
            round(max(0.0, target_err - variety_bonus), 5),
        )
        return EvaluatedDesign(
            design_id=did,
            params=params,
            objectives=objs,
            bomber_bias_abs=round(bomber_bias_abs, 4),
            bomber_edge_signed=round(bomber_edge, 4),
            skill_separation=round(skill_sep, 4),
            field_expected_strokes=round(field_ev, 4),
            target_score_error=round(target_err, 4),
            min_landing_fw_width_yd=round(min_fw_w, 1),
            precision_penalty_rate=round(prec_pen, 4),
            scratch_over_par=round(scratch_over, 4),
            bomber_club=b_club,
            precision_club=p_club,
            strategic_variety=bool(variety),
            constraint_violation=round(cv, 4),
            feasible=(cv <= 1e-6),
        )

    # Evaluate baseline design first
    base_params = DesignParams(
        bunker_a_x=lz_x,
        bunker_a_y=cy_lz + 18.0,
        bunker_a_rx=10.0,
        bunker_b_x=lz_x + 12.0,
        bunker_b_y=cy_lz - 18.0,
        pinch_factor=1.0,
        tee_shift_yd=0.0,
    )
    baseline_design = _evaluate_layout(base_layout, base_params, is_baseline=True)

    # Initialize population with Latin-like stratified draws + strategic architect seeds
    init_vecs: list[np.ndarray] = [
        np.array([lz_x + 10.0, cy_lz - 13.0, 13.0, lz_x - 4.0, cy_lz + 14.0, 0.76, 15.0]),
        np.array([lz_x + 18.0, cy_lz - 11.0, 14.0, lz_x + 2.0, cy_lz + 13.0, 0.72, 22.0]),
        np.array([lz_x - 10.0, cy_lz - 15.0, 11.0, lz_x + 15.0, cy_lz + 12.0, 0.85, 8.0]),
        np.array([lz_x + 8.0, cy_lz - 10.0, 12.0, lz_x + 8.0, cy_lz + 11.0, 0.80, -5.0]),
    ]
    while len(init_vecs) < pop_size:
        init_vecs.append(rng.uniform(lower, upper))

    pop: list[EvaluatedDesign] = []
    archive: list[EvaluatedDesign] = []
    for vec in init_vecs:
        v_c = np.clip(vec, lower, upper)
        p = DesignParams.from_vector(v_c)
        lay = materialize_candidate_layout(base_layout, p, design_id=eval_counter + 1, x_pinch_window=pinch_win)
        ev_d = _evaluate_layout(lay, p)
        pop.append(ev_d)
        archive.append(ev_d)

    # NSGA-II generational loop
    for _gen in range(n_generations):
        fronts = _fast_non_dominated_sort(pop)
        rank_of: dict[int, int] = {}
        crowd_of: dict[int, float] = {}
        for r, front in enumerate(fronts):
            cd = _crowding_distances(pop, front)
            for idx in front:
                rank_of[idx] = r
                crowd_of[idx] = cd[idx]

        def _tournament() -> EvaluatedDesign:
            i, j = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
            if rank_of[i] < rank_of[j]:
                return pop[i]
            if rank_of[j] < rank_of[i]:
                return pop[j]
            return pop[i] if crowd_of[i] >= crowd_of[j] else pop[j]

        offspring: list[EvaluatedDesign] = []
        while len(offspring) < pop_size:
            p1, p2 = _tournament(), _tournament()
            v1, v2 = p1.params.to_vector(), p2.params.to_vector()
            # Blend crossover (BLX-alpha) + Gaussian mutation
            alpha = rng.uniform(-0.15, 1.15, size=len(v1))
            child_v = alpha * v1 + (1.0 - alpha) * v2
            mut_mask = rng.random(len(v1)) < 0.45
            sigma = 0.14 * (upper - lower)
            child_v = child_v + mut_mask * rng.normal(0.0, sigma)
            child_v = np.clip(child_v, lower, upper)
            cp = DesignParams.from_vector(child_v)
            c_lay = materialize_candidate_layout(base_layout, cp, design_id=eval_counter + 1, x_pinch_window=pinch_win)
            c_ev = _evaluate_layout(c_lay, cp)
            offspring.append(c_ev)
            archive.append(c_ev)

        # Elitist (mu + lambda) survival selection
        combined = pop + offspring
        c_fronts = _fast_non_dominated_sort(combined)
        next_pop: list[EvaluatedDesign] = []
        for front in c_fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend([combined[i] for i in front])
            else:
                cd = _crowding_distances(combined, front)
                ordered = sorted(front, key=lambda i: cd[i], reverse=True)
                need = pop_size - len(next_pop)
                next_pop.extend([combined[i] for i in ordered[:need]])
                break
        pop = next_pop

    # Extract final exact Pareto frontier across the entire evaluated archive
    feas_archive = [d for d in archive if d.feasible]
    pareto_frontier: list[EvaluatedDesign] = []
    if feas_archive:
        arch_fronts = _fast_non_dominated_sort(feas_archive)
        for idx in arch_fronts[0]:
            feas_archive[idx].is_pareto_optimal = True
            pareto_frontier.append(feas_archive[idx])
        pareto_frontier.sort(key=lambda d: (d.bomber_bias_abs, -d.skill_separation))

    # Select 3 distinct architect-interpretable knee designs on the Pareto frontier
    recommended: dict[str, EvaluatedDesign] = {}
    if pareto_frontier:
        recommended["neutralizer"] = min(pareto_frontier, key=lambda d: (d.bomber_bias_abs, d.target_score_error))
        recommended["skill_separator"] = max(pareto_frontier, key=lambda d: (d.skill_separation, -d.bomber_bias_abs))
        # Balanced knee: minimize normalized L2 distance to utopia point on frontier
        f0 = np.array([d.objectives[0] for d in pareto_frontier])
        f1 = np.array([d.objectives[1] for d in pareto_frontier])
        f2 = np.array([d.objectives[2] for d in pareto_frontier])
        n0 = (f0 - f0.min()) / max(1e-9, f0.max() - f0.min())
        n1 = (f1 - f1.min()) / max(1e-9, f1.max() - f1.min())
        n2 = (f2 - f2.min()) / max(1e-9, f2.max() - f2.min())
        knee_idx = int(np.argmin(np.sqrt(n0**2 + n1**2 + n2**2)))
        recommended["balanced_knee"] = pareto_frontier[knee_idx]

    # Full-resolution Monte Carlo verification on baseline + recommended Pareto knees
    if verify_mc_rounds > 0:
        to_verify: list[tuple[EvaluatedDesign, HoleLayout]] = [(baseline_design, base_layout)]
        seen_ids = {baseline_design.design_id}
        for rec in recommended.values():
            if rec.design_id not in seen_ids:
                seen_ids.add(rec.design_id)
                rec_lay = materialize_candidate_layout(base_layout, rec.params, design_id=rec.design_id, x_pinch_window=pinch_win)
                to_verify.append((rec, rec_lay))
        for des, lay in to_verify:
            g_full = lay.rasterize(resolution_yd=1.0)
            v_reps: dict[str, HoleOutcomeReport] = {}
            for cid, coh in opt_cohorts.items():
                sol = solve_hole_bellman(
                    g_full,
                    coh,
                    conditions=conditions,
                    coarse_step_yd=6.0,
                    n_mc_rounds=verify_mc_rounds,
                    seed=seed + des.design_id,
                )
                v_reps[cid] = sol.report
            des.verified_reports = v_reps

    return ParetoOptimizationResult(
        base_hole_id=base_layout.hole_id,
        target_score=float(target_score),
        n_generations=int(n_generations),
        pop_size=int(pop_size),
        n_evaluations=len(archive),
        n_feasible=len(feas_archive),
        baseline_design=baseline_design,
        all_designs=archive,
        pareto_frontier=pareto_frontier,
        recommended_designs=recommended,
    )
