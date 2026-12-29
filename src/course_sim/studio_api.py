"""FastAPI Backend for the Interactive Golf Course Architect Studio (Part 3).

Provides a local REST API + static HTML5 Canvas frontend enabling direct manipulation of
real OpenStreetMap PGA Tour holes and canonical Par 3/4/5 templates:
- Add, move, resize, rotate, or delete fairway bunkers, greenside bunkers, water hazards, and tree/OB blocks
- Drag the tee box, pin flagstick, or entire green complex in real time
- Pinch/widen the landing-zone fairway corridor and adjust wind speed/direction, firmness, and rough severity
- Compute live Bellman DP optimal clubs, aim lines, 1.5-sigma dispersion ellipses, 2D expected-strokes
  heatmaps V*(x, y), and cohort counterfactual deltas against any snapshotted baseline.

Run locally:
    uvicorn course_sim.studio_api:app --host 127.0.0.1 --port 8765 --reload
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel, Field
from shapely.affinity import rotate as shp_rotate, scale as shp_scale, translate as shp_translate
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from course_sim.cohorts import DEFAULT_OFFLINE_COHORTS, PlayerCohort, cluster_pga_cohorts, fetch_pga_3yr_stats
from course_sim.geometry import (
    HoleLayout,
    make_ellipse_polygon,
    make_par3_template,
    make_par4_template,
    make_par5_template,
)
from course_sim.optimizer import (
    apply_fairway_pinch,
    build_default_edit_catalog,
    measure_fairway_slice_stats,
    measure_min_landing_zone_width,
    run_architect_edit_sweep,
)
from course_sim.osm_import import load_bundled_osm_holes
from course_sim.physics import EnvironmentalConditions
from course_sim.solver import solve_hole_bellman

STUDIO_HTML_PATH = Path(__file__).resolve().parent / "studio" / "index.html"
REPO_DATA_CSV = Path(__file__).resolve().parents[2] / "data" / "pga_3yr_2024_2026_espn.csv"

app = FastAPI(
    title="Golf Course Architect Studio",
    description="Interactive Bellman DP & Counterfactual Hazard Design Studio (Series 8, Part 3)",
    version="0.3.0",
)

# ---------------------------------------------------------------------------
# Lazy-loaded Cohort & Preset Catalog (100% offline-safe for CI)
# ---------------------------------------------------------------------------

_COHORTS_CACHE: Optional[dict[str, PlayerCohort]] = None
_PRESETS_CACHE: Optional[dict[str, HoleLayout]] = None


def _get_cohorts() -> dict[str, PlayerCohort]:
    global _COHORTS_CACHE
    if _COHORTS_CACHE is None:
        if REPO_DATA_CSV.exists():
            try:
                df = fetch_pga_3yr_stats(cache_path=REPO_DATA_CSV)
                clist = cluster_pga_cohorts(df)
            except Exception:
                clist = list(DEFAULT_OFFLINE_COHORTS)
        else:
            clist = list(DEFAULT_OFFLINE_COHORTS)
        all_map = {c.cohort_id: c for c in clist}
        _COHORTS_CACHE = {
            k: all_map[k]
            for k in ("tour_balanced_elite", "tour_bomber", "tour_precision", "scratch_amateur")
            if k in all_map
        }
    return _COHORTS_CACHE


def _get_presets() -> dict[str, HoleLayout]:
    global _PRESETS_CACHE
    if _PRESETS_CACHE is None:
        osm = load_bundled_osm_holes()
        presets: dict[str, HoleLayout] = {}
        for hid in ("tpc_sawgrass_17", "bethpage_black_18", "tpc_sawgrass_10", "tpc_sawgrass_16"):
            if hid in osm:
                presets[hid] = osm[hid]
        p3 = make_par3_template(yardage=188.0)
        p4 = make_par4_template(yardage=442.0, fairway_width_yd=31.0)
        p5 = make_par5_template(yardage=562.0)
        presets[p3.hole_id] = p3
        presets[p4.hole_id] = p4
        presets[p5.hole_id] = p5
        _PRESETS_CACHE = presets
    return _PRESETS_CACHE


# ---------------------------------------------------------------------------
# Pydantic Schemas for Editable Hole Scene & Counterfactual Simulation
# ---------------------------------------------------------------------------


class EditableHazard(BaseModel):
    id: str
    kind: Literal["fairway_bunker", "greenside_bunker", "water", "trees_ob"]
    shape: Literal["polygon", "ellipse"] = "ellipse"
    coords: Optional[list[list[float]]] = None  # Exterior ring [[x, y], ...] for polygon hazards
    cx: float
    cy: float
    rx: float = 11.0
    ry: float = 5.2
    angle_deg: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rot_deg: float = 0.0


class EditableHoleScene(BaseModel):
    hole_id: str
    name: str
    par: int = Field(ge=3, le=5)
    tee_xy: list[float] = Field(min_length=2, max_length=2)
    pin_xy: list[float] = Field(min_length=2, max_length=2)
    green_center_xy: list[float] = Field(min_length=2, max_length=2)
    green_coords: list[list[float]]
    green_dx: float = 0.0
    green_dy: float = 0.0
    fairway_rings: list[list[list[float]]] = Field(default_factory=list)
    hazards: list[EditableHazard] = Field(default_factory=list)
    x_bounds: list[float] = Field(min_length=2, max_length=2)
    y_bounds: list[float] = Field(min_length=2, max_length=2)
    pinch_factor: float = Field(default=1.0, ge=0.60, le=1.35)
    metadata: dict = Field(default_factory=dict)


class ConditionsPayload(BaseModel):
    wind_speed_mph: float = Field(default=0.0, ge=0.0, le=30.0)
    wind_from_deg: float = Field(default=90.0, ge=0.0, le=360.0)
    firmness: Literal["soft", "tour_medium", "firm_major"] = "tour_medium"
    rough_severity: float = Field(default=1.0, ge=0.7, le=1.7)
    altitude_ft: float = Field(default=0.0, ge=0.0, le=8000.0)


class SimulateRequest(BaseModel):
    scene: EditableHoleScene
    conditions: ConditionsPayload = Field(default_factory=ConditionsPayload)
    fast_mode: bool = True
    heatmap_cohort: str = "tour_bomber"
    seed: int = 42


# ---------------------------------------------------------------------------
# HoleLayout <-> EditableHoleScene Conversion Helpers
# ---------------------------------------------------------------------------


def _poly_to_ring(poly: Polygon) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in poly.exterior.coords]


def _poly_to_editable_hazard(poly: Polygon, haz_id: str, kind: str) -> EditableHazard:
    c = poly.centroid
    minx, miny, maxx, maxy = poly.bounds
    rx = max(2.0, 0.5 * (maxx - minx))
    ry = max(2.0, 0.5 * (maxy - miny))
    return EditableHazard(
        id=haz_id,
        kind=kind,  # type: ignore[arg-type]
        shape="polygon",
        coords=_poly_to_ring(poly),
        cx=round(float(c.x), 2),
        cy=round(float(c.y), 2),
        rx=round(float(rx), 2),
        ry=round(float(ry), 2),
        angle_deg=0.0,
    )


def layout_to_scene(layout: HoleLayout) -> EditableHoleScene:
    """Convert any `HoleLayout` (OSM or canonical template) into an editable frontend scene."""
    fw_rings: list[list[list[float]]] = []
    if layout.fairway is not None and not layout.fairway.is_empty:
        if isinstance(layout.fairway, Polygon):
            fw_rings.append(_poly_to_ring(layout.fairway))
        elif isinstance(layout.fairway, MultiPolygon):
            for g in layout.fairway.geoms:
                if not g.is_empty:
                    fw_rings.append(_poly_to_ring(g))

    hazards: list[EditableHazard] = []
    for i, p in enumerate(layout.fairway_bunkers):
        hazards.append(_poly_to_editable_hazard(p, f"fwb_{i}", "fairway_bunker"))
    for i, p in enumerate(layout.greenside_bunkers):
        hazards.append(_poly_to_editable_hazard(p, f"gsb_{i}", "greenside_bunker"))
    for i, p in enumerate(layout.water_hazards):
        hazards.append(_poly_to_editable_hazard(p, f"wat_{i}", "water"))
    # Keep real woodland polygons (skip thin synthetic top/bottom border strips so user canvas stays uncluttered;
    # border OB strips are re-applied cleanly during rasterization!)
    y_min, y_max = layout.y_bounds
    for i, p in enumerate(layout.trees_ob):
        minx, miny, maxx, maxy = p.bounds
        is_border_strip = (miny >= y_max - 16.0) or (maxy <= y_min + 16.0)
        if not is_border_strip:
            hazards.append(_poly_to_editable_hazard(p, f"tr_{i}", "trees_ob"))

    return EditableHoleScene(
        hole_id=layout.hole_id,
        name=layout.name,
        par=layout.par,
        tee_xy=[round(float(layout.tee_xy[0]), 2), round(float(layout.tee_xy[1]), 2)],
        pin_xy=[round(float(layout.pin_xy[0]), 2), round(float(layout.pin_xy[1]), 2)],
        green_center_xy=[round(float(layout.green_center_xy[0]), 2), round(float(layout.green_center_xy[1]), 2)],
        green_coords=_poly_to_ring(layout.green),
        fairway_rings=fw_rings,
        hazards=hazards,
        x_bounds=[round(float(layout.x_bounds[0]), 1), round(float(layout.x_bounds[1]), 1)],
        y_bounds=[round(float(layout.y_bounds[0]), 1), round(float(layout.y_bounds[1]), 1)],
        pinch_factor=1.0,
        metadata=dict(layout.metadata),
    )


def _hazard_to_polygon(h: EditableHazard) -> Optional[Polygon]:
    if h.shape == "polygon" and h.coords and len(h.coords) >= 3:
        poly = Polygon(h.coords).buffer(0.0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.is_empty:
            return None
        origin = (h.cx, h.cy)
        if abs(h.scale_x - 1.0) > 1e-4 or abs(h.scale_y - 1.0) > 1e-4:
            poly = shp_scale(poly, xfact=max(0.25, h.scale_x), yfact=max(0.25, h.scale_y), origin=origin)
        if abs(h.rot_deg) > 1e-4:
            poly = shp_rotate(poly, h.rot_deg, origin=origin)
        if abs(h.dx) > 1e-4 or abs(h.dy) > 1e-4:
            poly = shp_translate(poly, xoff=h.dx, yoff=h.dy)
        return poly.buffer(0.0) if isinstance(poly, Polygon) else None
    return make_ellipse_polygon(
        cx=h.cx + h.dx,
        cy=h.cy + h.dy,
        rx=max(2.0, h.rx * h.scale_x),
        ry=max(2.0, h.ry * h.scale_y),
        angle_deg=h.angle_deg + h.rot_deg,
    )


def scene_to_layout(scene: EditableHoleScene) -> HoleLayout:
    """Reconstruct a simulation-ready `HoleLayout` from an edited frontend `EditableHoleScene`."""
    green_poly = Polygon(scene.green_coords).buffer(0.0)
    if isinstance(green_poly, MultiPolygon):
        green_poly = max(green_poly.geoms, key=lambda g: g.area)
    if abs(scene.green_dx) > 1e-4 or abs(scene.green_dy) > 1e-4:
        green_poly = shp_translate(green_poly, xoff=scene.green_dx, yoff=scene.green_dy)

    g_cent = green_poly.centroid
    green_center = (float(g_cent.x), float(g_cent.y))

    # Clamp pin inside the green (preserving user's dragged pin location)
    pin_pt = Point(float(scene.pin_xy[0]), float(scene.pin_xy[1]))
    safe_green = green_poly.buffer(-1.2)
    if safe_green.is_empty:
        safe_green = green_poly
    if safe_green.contains(pin_pt):
        pin_xy = (float(pin_pt.x), float(pin_pt.y))
    else:
        nearest = safe_green.exterior.interpolate(safe_green.exterior.project(pin_pt))
        pin_xy = (float(nearest.x), float(nearest.y))

    fw_polys = []
    for ring in scene.fairway_rings:
        if len(ring) >= 3:
            p = Polygon(ring).buffer(0.0)
            if not p.is_empty:
                fw_polys.append(p)
    fairway_geom = unary_union(fw_polys).buffer(0.0) if fw_polys else None

    fwb: list[Polygon] = []
    gsb: list[Polygon] = []
    wat: list[Polygon] = []
    trees: list[Polygon] = []
    for h in scene.hazards:
        poly = _hazard_to_polygon(h)
        if poly is None or poly.is_empty:
            continue
        if h.kind == "fairway_bunker":
            fwb.append(poly)
        elif h.kind == "greenside_bunker":
            gsb.append(poly)
        elif h.kind == "water":
            wat.append(poly)
        elif h.kind == "trees_ob":
            trees.append(poly)

    # Protect green & island greenside bunkers from being covered if user drags water over green
    keepout = unary_union([green_poly.buffer(1.0)] + [b.buffer(0.4) for b in gsb])
    cleaned_wat: list[Polygon] = []
    for wp in wat:
        diff = wp.difference(keepout).buffer(0.0)
        if isinstance(diff, Polygon) and not diff.is_empty and diff.area > 5.0:
            cleaned_wat.append(diff)
        elif isinstance(diff, MultiPolygon):
            cleaned_wat.extend([g for g in diff.geoms if not g.is_empty and g.area > 5.0])

    tee_xy = (float(scene.tee_xy[0]), float(scene.tee_xy[1]))
    x_min = min(float(scene.x_bounds[0]), tee_xy[0] - 18.0, green_center[0] - 40.0)
    x_max = max(float(scene.x_bounds[1]), green_center[0] + 46.0, tee_xy[0] + 60.0)
    y_min = min(float(scene.y_bounds[0]), tee_xy[1] - 50.0, green_center[1] - 50.0)
    y_max = max(float(scene.y_bounds[1]), tee_xy[1] + 50.0, green_center[1] + 50.0)

    # Re-add clean outer OB corridor margins so wildly offline shots remain properly penalized
    trees.append(Polygon([(x_min, y_max - 8.0), (x_max, y_max - 8.0), (x_max, y_max), (x_min, y_max)]))
    trees.append(Polygon([(x_min, y_min), (x_max, y_min), (x_max, y_min + 8.0), (x_min, y_min + 8.0)]))

    layout = HoleLayout(
        hole_id=scene.hole_id,
        name=scene.name,
        par=int(scene.par),
        tee_xy=tee_xy,
        pin_xy=pin_xy,
        green_center_xy=green_center,
        fairway=fairway_geom,
        green=green_poly,
        fairway_bunkers=fwb,
        greenside_bunkers=gsb,
        water_hazards=cleaned_wat,
        trees_ob=trees,
        x_bounds=(round(x_min, 1), round(x_max, 1)),
        y_bounds=(round(y_min, 1), round(y_max, 1)),
        metadata=dict(scene.metadata),
    )

    if abs(scene.pinch_factor - 1.0) > 1e-3 and layout.fairway is not None and layout.par >= 4:
        lz_x = tee_xy[0] + min(layout.yardage - 95.0, 290.0)
        layout = apply_fairway_pinch(layout, x_start=lz_x - 38.0, x_end=lz_x + 38.0, pinch_factor=scene.pinch_factor)
    return layout


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def serve_studio_index() -> HTMLResponse:
    if not STUDIO_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Studio frontend not found at {STUDIO_HTML_PATH}")
    return HTMLResponse(content=STUDIO_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/presets")
def list_presets() -> dict:
    presets = _get_presets()
    items = []
    for hid, lay in presets.items():
        items.append(
            {
                "hole_id": hid,
                "name": lay.name,
                "par": lay.par,
                "yardage": round(lay.yardage, 1),
                "source": lay.metadata.get("source", "Canonical Parametric Template"),
                "n_fw_bunkers": len(lay.fairway_bunkers),
                "n_gs_bunkers": len(lay.greenside_bunkers),
                "n_water_hazards": len(lay.water_hazards),
            }
        )
    return {"presets": items}


@app.get("/api/preset/{preset_id}")
def get_preset_scene(preset_id: str) -> dict:
    presets = _get_presets()
    if preset_id not in presets:
        raise HTTPException(status_code=404, detail=f"Unknown preset {preset_id!r}")
    scene = layout_to_scene(presets[preset_id])
    return {"scene": scene.model_dump()}


@app.post("/api/simulate")
def simulate_edited_hole(req: SimulateRequest) -> dict:
    t0 = time.perf_counter()
    layout = scene_to_layout(req.scene)
    grid = layout.rasterize(resolution_yd=1.0)
    cohorts = _get_cohorts()
    cond = EnvironmentalConditions(
        wind_speed_mph=req.conditions.wind_speed_mph,
        wind_from_deg=req.conditions.wind_from_deg,
        firmness=req.conditions.firmness,
        rough_severity=req.conditions.rough_severity,
        altitude_ft=req.conditions.altitude_ft,
    )

    coarse_step = 10.0 if req.fast_mode else 6.0
    n_mc = 0 if req.fast_mode else 1_500

    cohort_out: dict[str, dict] = {}
    heatmap_sol = None
    for cid, coh in cohorts.items():
        sol = solve_hole_bellman(
            grid,
            coh,
            conditions=cond,
            coarse_step_yd=coarse_step,
            n_mc_rounds=n_mc,
            seed=req.seed,
        )
        if cid == req.heatmap_cohort or heatmap_sol is None:
            heatmap_sol = sol
        r = sol.report
        cohort_out[cid] = {
            "cohort_id": cid,
            "display_name": coh.display_name,
            "bellman_ev": r.bellman_expected_strokes,
            "static_ev": r.static_expected_strokes,
            "adaptation_gain": r.adaptation_value_strokes,
            "mc_ev": r.mc_expected_strokes,
            "fw_pct": r.fw_pct,
            "gir_pct": r.gir_pct,
            "bunker_pct": r.bunker_pct,
            "water_pct": r.water_pct,
            "ob_pct": r.ob_pct,
            "birdie_pct": r.birdie_pct,
            "double_plus_pct": r.double_plus_pct,
            "tee_club": r.tee_decision.club_id,
            "aim_xy": [r.tee_decision.aim_xy[0], r.tee_decision.aim_xy[1]],
            "mean_landing_xy": [r.tee_decision.mean_landing_xy[0], r.tee_decision.mean_landing_xy[1]],
            "sigma_long_yd": round(float(r.tee_decision.sigma_long_yd), 2),
            "sigma_lat_yd": round(float(r.tee_decision.sigma_lat_yd), 2),
        }

    elite_ev = cohort_out["tour_balanced_elite"]["bellman_ev"]
    bomber_ev = cohort_out["tour_bomber"]["bellman_ev"]
    prec_ev = cohort_out["tour_precision"]["bellman_ev"]
    scratch_ev = cohort_out["scratch_amateur"]["bellman_ev"]
    field_ev = (elite_ev + bomber_ev + prec_ev) / 3.0
    bomber_edge = prec_ev - bomber_ev
    skill_sep = scratch_ev - elite_ev

    min_fw = 0.0
    if layout.par >= 4 and layout.fairway is not None:
        lz_lo = layout.tee_xy[0] + min(245.0, layout.yardage * 0.55)
        lz_hi = layout.tee_xy[0] + min(320.0, layout.yardage - 90.0)
        if lz_hi > lz_lo + 10.0:
            min_fw = measure_min_landing_zone_width(layout, x_start=lz_lo, x_end=lz_hi)

    warnings: list[str] = []
    if layout.par >= 4 and 0.0 < min_fw < 16.0:
        warnings.append(f"Narrow landing zone ({min_fw:.1f} yd < 16 yd playability floor)")
    prec_pen = cohort_out["tour_precision"]["water_pct"] + cohort_out["tour_precision"]["ob_pct"]
    if prec_pen > 0.14:
        warnings.append(f"High Precision tee hazard penalty ({100.0 * prec_pen:.1f}% > 14%)")
    if scratch_ev - layout.par > 1.15:
        warnings.append(f"Severe Amateur difficulty (Scratch +{scratch_ev - layout.par:.2f} over par)")

    # Updated pinched fairway rings for accurate client rendering
    fw_rings_out: list[list[list[float]]] = []
    if layout.fairway is not None and not layout.fairway.is_empty:
        if isinstance(layout.fairway, Polygon):
            fw_rings_out.append(_poly_to_ring(layout.fairway))
        elif isinstance(layout.fairway, MultiPolygon):
            for g in layout.fairway.geoms:
                if not g.is_empty:
                    fw_rings_out.append(_poly_to_ring(g))

    assert heatmap_sol is not None
    v_map = np.round(heatmap_sol.value_map_xy, 3)

    return {
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "fast_mode": req.fast_mode,
        "hole_summary": {
            "hole_id": layout.hole_id,
            "name": layout.name,
            "par": layout.par,
            "yardage": round(layout.yardage, 1),
            "tee_xy": [round(layout.tee_xy[0], 2), round(layout.tee_xy[1], 2)],
            "pin_xy": [round(layout.pin_xy[0], 2), round(layout.pin_xy[1], 2)],
            "green_center_xy": [round(layout.green_center_xy[0], 2), round(layout.green_center_xy[1], 2)],
            "min_landing_fw_width_yd": round(min_fw, 1),
            "n_fw_bunkers": len(layout.fairway_bunkers),
            "n_gs_bunkers": len(layout.greenside_bunkers),
            "n_water_hazards": len(layout.water_hazards),
            "warnings": warnings,
            "effective_fairway_rings": fw_rings_out,
        },
        "kpis": {
            "field_mean_strokes": round(field_ev, 4),
            "bomber_edge_strokes": round(bomber_edge, 4),
            "skill_separation_strokes": round(skill_sep, 4),
            "strategic_variety": bool(
                cohort_out["tour_bomber"]["tee_club"] != cohort_out["tour_precision"]["tee_club"]
                or abs(cohort_out["tour_bomber"]["aim_xy"][1] - cohort_out["tour_precision"]["aim_xy"][1]) >= 6.0
            ),
        },
        "cohorts": cohort_out,
        "heatmap": {
            "cohort_id": req.heatmap_cohort,
            "xs": [round(float(x), 1) for x in heatmap_sol.coarse_xs],
            "ys": [round(float(y), 1) for y in heatmap_sol.coarse_ys],
            "values": v_map.tolist(),
            "vmin": round(float(np.percentile(v_map, 5)), 3),
            "vmax": round(float(np.percentile(v_map, 95)), 3),
        },
    }


@app.post("/api/quick_sweep")
def run_quick_sweep_api(req: SimulateRequest) -> dict:
    """Run a fast 5-edit Architect Edit Sweep on the user's currently edited hole."""
    t0 = time.perf_counter()
    layout = scene_to_layout(req.scene)
    cohorts = _get_cohorts()
    all_edits = build_default_edit_catalog(layout)
    # Pick the 5 highest-signal edits for interactive speed (<5s)
    pick_ids = {"baseline", "pinch_landing_25pct", "bomber_right_bunker", "tee_back_25yd", "major_firm_rough"}
    edits = [e for e in all_edits if e.edit_id in pick_ids]
    res = run_architect_edit_sweep(
        layout,
        cohorts=cohorts,
        edits=edits,
        coarse_step_yd=10.0,
        n_mc_rounds=0,
        seed=req.seed,
    )
    return {
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "edits": [
            {
                "edit_id": r.edit_id,
                "label": r.label,
                "yardage": r.yardage,
                "field_mean_strokes": r.field_mean_strokes,
                "delta_field_strokes": r.delta_field_strokes,
                "bomber_edge_strokes": r.bomber_edge_strokes,
                "delta_bomber_edge": r.delta_bomber_edge,
                "skill_separation_strokes": r.skill_separation_strokes,
                "delta_skill_separation": r.delta_skill_separation,
                "bomber_club": r.bomber_club,
                "precision_club": r.precision_club,
            }
            for r in res
        ],
    }


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Console entry point (`course-studio`) to launch the local Architect Studio."""
    import uvicorn

    uvicorn.run("course_sim.studio_api:app", host=host, port=port, reload=False)
