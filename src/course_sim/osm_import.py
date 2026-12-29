"""OpenStreetMap Overpass API Importer & Bundled Real PGA Tour Tournament Hole Fixtures.

Projects real-world OpenStreetMap golf features (`golf=hole`, `golf=fairway`, `golf=green`,
`golf=bunker`, `golf=water_hazard`, `natural=water`, `natural=wood`) from WGS84 lat/lon into
the simulator's local tee-to-green yard coordinate frame (`+x` downrange, `+y` golfer's left).

Map data attribution: © OpenStreetMap contributors (ODbL).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional
import urllib.parse
import urllib.request

from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from course_sim.geometry import HoleLayout

OVERPASS_API_URL = "https://overpass-api.de/api/interpreter"
BUNDLED_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "osm_real_holes.json"

# Predefined iconic championship course bounding boxes (south, west, north, east)
COURSE_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "tpc_sawgrass": (30.188, -81.410, 30.208, -81.385),
    "bethpage_black": (40.737, -73.465, 40.755, -73.445),
    "torrey_pines_south": (32.891, -117.259, 32.909, -117.246),
}


def latlon_to_local_yd(
    lat: float,
    lon: float,
    lat0: float,
    lon0: float,
    heading_rad: float,
) -> tuple[float, float]:
    """
    Convert WGS84 `(lat, lon)` to local hole-frame `(x, y)` yards.

    - Origin `(0, 0)` sits at `(lat0, lon0)` (the tee).
    - `+x` points along `heading_rad` (CCW from East, i.e. tee -> green centerline).
    - `+y` points to the golfer's LEFT when standing on the tee facing `+x`.
    """
    lat0_rad = math.radians(lat0)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2.0 * lat0_rad) + 1.175 * math.cos(4.0 * lat0_rad)
    m_per_deg_lon = 111412.84 * math.cos(lat0_rad) - 93.5 * math.cos(3.0 * lat0_rad)
    east_yd = (lon - lon0) * m_per_deg_lon * 1.0936132983
    north_yd = (lat - lat0) * m_per_deg_lat * 1.0936132983
    c = math.cos(heading_rad)
    s = math.sin(heading_rad)
    x = east_yd * c + north_yd * s
    y = -east_yd * s + north_yd * c
    return (float(x), float(y))


def fetch_osm_course_elements(
    bbox: tuple[float, float, float, float],
    cache_path: Optional[Path] = None,
    timeout_s: int = 35,
    overpass_url: str = OVERPASS_API_URL,
) -> dict:
    """
    Fetch OpenStreetMap golf, water, and woodland features inside `(south, west, north, east)`.

    Caches the raw JSON response to `cache_path` when provided so repeated runs are offline.
    """
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    s, w, n, e = bbox
    query = (
        f"[out:json][timeout:{int(timeout_s)}];("
        f'way["golf"]({s},{w},{n},{e});'
        f'way["natural"="water"]({s},{w},{n},{e});'
        f'relation["natural"="water"]({s},{w},{n},{e});'
        f'way["natural"="wood"]({s},{w},{n},{e});'
        f'way["landuse"="forest"]({s},{w},{n},{e});'
        f");out body geom;"
    )
    req = urllib.request.Request(
        overpass_url,
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={"User-Agent": "golf-course-counterfactual-sim/0.2 (research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s + 10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _extract_projected_polygons(
    element: dict,
    lat0: float,
    lon0: float,
    heading_rad: float,
) -> list[Polygon]:
    """Convert an OSM way or multipolygon relation into valid Shapely Polygons in local yards."""
    polys: list[Polygon] = []
    etype = element.get("type")
    if etype == "way":
        geom = element.get("geometry", [])
        if len(geom) >= 3:
            pts = [latlon_to_local_yd(p["lat"], p["lon"], lat0, lon0, heading_rad) for p in geom]
            poly = Polygon(pts).buffer(0.0)
            if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 1.0:
                polys.append(poly)
            elif isinstance(poly, MultiPolygon):
                polys.extend([g for g in poly.geoms if not g.is_empty and g.area > 1.0])
    elif etype == "relation":
        outers: list[Polygon] = []
        inners: list[Polygon] = []
        for member in element.get("members", []):
            geom = member.get("geometry", [])
            if len(geom) >= 3:
                pts = [latlon_to_local_yd(p["lat"], p["lon"], lat0, lon0, heading_rad) for p in geom]
                p = Polygon(pts).buffer(0.0)
                if not p.is_empty and p.area > 1.0:
                    (inners if member.get("role") == "inner" else outers).append(p)
        if outers:
            merged = unary_union(outers)
            if inners:
                merged = merged.difference(unary_union(inners))
            if isinstance(merged, Polygon) and not merged.is_empty and merged.area > 1.0:
                polys.append(merged)
            elif isinstance(merged, MultiPolygon):
                polys.extend([g for g in merged.geoms if not g.is_empty and g.area > 1.0])
    return polys


def extract_hole_from_osm_elements(
    osm_payload: dict,
    hole_id: str,
    display_name: str,
    match_name: Optional[str] = None,
    match_ref: Optional[str] = None,
    osm_way_id: Optional[int] = None,
    pin_offset_xy: tuple[float, float] = (0.0, 0.0),
    corridor_half_width_yd: float = 65.0,
) -> HoleLayout:
    """
    Extract and project a single real golf hole from an Overpass API JSON payload into a `HoleLayout`.

    Filters adjacent holes' fairways cleanly, splits bunkers into fairway vs. greenside, and
    handles island-green GIS edge cases (protecting green & island bunkers from enclosing lakes).
    """
    elements = osm_payload.get("elements", [])
    hole_el = None
    for el in elements:
        tags = el.get("tags", {})
        if tags.get("golf") != "hole":
            continue
        if osm_way_id is not None and el.get("id") == osm_way_id:
            hole_el = el
            break
        if match_name is not None and tags.get("name") == match_name:
            hole_el = el
            break
        if match_ref is not None and str(tags.get("ref", "")) == str(match_ref):
            hole_el = el
            break

    if hole_el is None:
        raise ValueError(
            f"Could not locate golf=hole matching name={match_name!r}, ref={match_ref!r}, id={osm_way_id!r}."
        )

    h_geom = hole_el.get("geometry", [])
    if len(h_geom) < 2:
        raise ValueError(f"OSM hole {hole_el.get('id')} has fewer than 2 geometry vertices.")

    par = int(hole_el.get("tags", {}).get("par", 4))
    lat0, lon0 = float(h_geom[0]["lat"]), float(h_geom[0]["lon"])
    lat1, lon1 = float(h_geom[-1]["lat"]), float(h_geom[-1]["lon"])

    # Compute tee -> green heading in (East, North) yards
    east_end, north_end = latlon_to_local_yd(lat1, lon1, lat0, lon0, heading_rad=0.0)
    heading_rad = math.atan2(north_end, east_end)
    centerline_pts = [latlon_to_local_yd(p["lat"], p["lon"], lat0, lon0, heading_rad) for p in h_geom]
    centerline = LineString(centerline_pts)
    gx_nom, gy_nom = centerline_pts[-1]
    green_ref_pt = Point(gx_nom, gy_nom)

    # Bounding clip box around the entire hole corridor
    xs_cl = [p[0] for p in centerline_pts]
    ys_cl = [p[1] for p in centerline_pts]
    x_min = min(-18.0, min(xs_cl) - 18.0)
    x_max = max(xs_cl) + 46.0
    y_min = min(-64.0, min(ys_cl) - corridor_half_width_yd)
    y_max = max(64.0, max(ys_cl) + corridor_half_width_yd)
    clip_box = box(x_min, y_min, x_max, y_max)

    fairway_corridor = centerline.buffer(22.0)
    hazard_corridor = centerline.buffer(corridor_half_width_yd)

    green_candidates: list[Polygon] = []
    fairway_polys: list[Polygon] = []
    bunker_polys: list[Polygon] = []
    water_polys: list[Polygon] = []
    wood_polys: list[Polygon] = []

    for el in elements:
        tags = el.get("tags", {})
        golf = tags.get("golf", "")
        nat = tags.get("natural", "")
        lu = tags.get("landuse", "")

        kind = None
        if golf == "green":
            kind = "green"
        elif golf == "fairway":
            kind = "fairway"
        elif golf == "bunker":
            kind = "bunker"
        elif golf in ("water_hazard", "lateral_water_hazard") or nat == "water":
            kind = "water"
        elif nat == "wood" or lu == "forest":
            kind = "wood"
        if kind is None:
            continue

        for poly in _extract_projected_polygons(el, lat0, lon0, heading_rad):
            if kind == "green":
                if poly.distance(green_ref_pt) < 20.0:
                    green_candidates.append(poly)
            elif kind == "fairway":
                # Keep fairway polygons that genuinely belong to this hole's centerline
                if poly.intersects(fairway_corridor):
                    inter = poly.intersection(clip_box)
                    if not inter.is_empty and inter.area > 120.0:
                        if isinstance(inter, Polygon):
                            fairway_polys.append(inter)
                        elif isinstance(inter, MultiPolygon):
                            fairway_polys.extend([g for g in inter.geoms if g.area > 120.0])
            elif kind == "bunker":
                if poly.intersects(hazard_corridor):
                    inter = poly.intersection(clip_box)
                    if isinstance(inter, Polygon) and inter.area > 4.0:
                        bunker_polys.append(inter)
                    elif isinstance(inter, MultiPolygon):
                        bunker_polys.extend([g for g in inter.geoms if g.area > 4.0])
            elif kind == "water":
                if poly.intersects(hazard_corridor):
                    inter = poly.intersection(clip_box)
                    if isinstance(inter, Polygon) and inter.area > 15.0:
                        water_polys.append(inter)
                    elif isinstance(inter, MultiPolygon):
                        water_polys.extend([g for g in inter.geoms if g.area > 15.0])
            elif kind == "wood":
                if poly.intersects(hazard_corridor):
                    inter = poly.intersection(clip_box)
                    if isinstance(inter, Polygon) and inter.area > 25.0:
                        wood_polys.append(inter)
                    elif isinstance(inter, MultiPolygon):
                        wood_polys.extend([g for g in inter.geoms if g.area > 25.0])

    if not green_candidates:
        raise ValueError(f"No OSM golf=green polygon found near end of hole {display_name!r}.")

    green_poly = min(green_candidates, key=lambda p: p.distance(green_ref_pt))
    g_cent = green_poly.centroid
    green_center_xy = (float(g_cent.x), float(g_cent.y))
    pin_xy = (green_center_xy[0] + pin_offset_xy[0], green_center_xy[1] + pin_offset_xy[1])
    if not green_poly.contains(Point(pin_xy)):
        pin_xy = green_center_xy

    # Split bunkers into greenside (within 24 yd of green) vs. fairway bunkers
    # On Par 4/5, filter out stray adjacent-hole bunkers sitting behind/beside the tee (x < 75 yd)
    fw_bunkers: list[Polygon] = []
    gs_bunkers: list[Polygon] = []
    for bp in bunker_polys:
        if par >= 4 and bp.centroid.x < 75.0:
            continue
        if bp.distance(green_poly) <= 24.0:
            gs_bunkers.append(bp)
        else:
            fw_bunkers.append(bp)

    fairway_union = unary_union(fairway_polys).buffer(0.0) if fairway_polys else None

    # GIS Island-Green Protection: subtract green collar + island greenside bunkers + tee pad from enclosing water
    island_keepout = [green_poly.buffer(1.2), Point(0.0, 0.0).buffer(8.0)]
    island_keepout.extend([b.buffer(0.5) for b in gs_bunkers])
    keepout_union = unary_union(island_keepout)

    cleaned_water: list[Polygon] = []
    for wp in water_polys:
        diff = wp.difference(keepout_union).buffer(0.0)
        if isinstance(diff, Polygon) and not diff.is_empty and diff.area > 15.0:
            cleaned_water.append(diff)
        elif isinstance(diff, MultiPolygon):
            cleaned_water.extend([g for g in diff.geoms if not g.is_empty and g.area > 15.0])

    # Add gentle outer-corridor OB borders at the extreme top/bottom of y_bounds so wildly offline shots stay bounded
    border_strip = 8.0
    wood_polys.append(box(x_min, y_max - border_strip, x_max, y_max))
    wood_polys.append(box(x_min, y_min, x_max, y_min + border_strip))

    # Simplify slightly (0.35 yd tolerance) to keep fixture JSON compact without altering 1-yd rasterization
    def _simplify_poly(p: Polygon) -> Polygon:
        s_p = p.simplify(0.35, preserve_topology=True).buffer(0.0)
        if isinstance(s_p, MultiPolygon):
            s_p = max(s_p.geoms, key=lambda g: g.area)
        return s_p

    fw_clean = None
    if fairway_union is not None and not fairway_union.is_empty:
        fw_s = fairway_union.simplify(0.35, preserve_topology=True).buffer(0.0)
        fw_clean = fw_s

    return HoleLayout(
        hole_id=hole_id,
        name=display_name,
        par=par,
        tee_xy=(0.0, 0.0),
        pin_xy=(round(pin_xy[0], 2), round(pin_xy[1], 2)),
        green_center_xy=(round(green_center_xy[0], 2), round(green_center_xy[1], 2)),
        fairway=fw_clean,
        green=_simplify_poly(green_poly),
        fairway_bunkers=[_simplify_poly(b) for b in fw_bunkers],
        greenside_bunkers=[_simplify_poly(b) for b in gs_bunkers],
        water_hazards=[_simplify_poly(w) for w in cleaned_water],
        trees_ob=[_simplify_poly(t) for t in wood_polys],
        x_bounds=(round(x_min, 1), round(x_max, 1)),
        y_bounds=(round(y_min, 1), round(y_max, 1)),
        metadata={
            "source": "OpenStreetMap Overpass API",
            "attribution": "© OpenStreetMap contributors (ODbL)",
            "osm_hole_way_id": int(hole_el["id"]),
            "osm_ref": str(hole_el.get("tags", {}).get("ref", "")),
            "osm_name": str(hole_el.get("tags", {}).get("name", "")),
            "tee_latlon": [round(lat0, 6), round(lon0, 6)],
            "green_latlon": [round(lat1, 6), round(lon1, 6)],
            "heading_deg_ccw_from_east": round(math.degrees(heading_rad), 2),
        },
    )


def load_bundled_osm_holes(fixtures_path: Path = BUNDLED_FIXTURES_PATH) -> dict[str, HoleLayout]:
    """Load all bundled real PGA Tour OpenStreetMap hole fixtures (100% offline for CI)."""
    raw = json.loads(fixtures_path.read_text(encoding="utf-8"))
    return {hid: HoleLayout.from_dict(hdata) for hid, hdata in raw["holes"].items()}


def get_bundled_osm_hole(hole_id: str, fixtures_path: Path = BUNDLED_FIXTURES_PATH) -> HoleLayout:
    """Return a single bundled real tournament hole by ID."""
    holes = load_bundled_osm_holes(fixtures_path)
    if hole_id not in holes:
        raise KeyError(f"Unknown bundled OSM hole {hole_id!r}. Available: {sorted(holes.keys())}")
    return holes[hole_id]
