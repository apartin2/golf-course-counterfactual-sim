"""2D Shapely Hole Geometry, 1-Yard Rasterized Lie/Elevation Grids & Canonical Par 3/4/5 Templates."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Optional

import numpy as np
from shapely.affinity import rotate, scale
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.prepared import prep

# Integer lie codes used in the 1-yard rasterized hole grid
LIE_OB_TREES = 0
LIE_WATER = 1
LIE_ROUGH = 2
LIE_FW_BUNKER = 3
LIE_GS_BUNKER = 4
LIE_FAIRWAY = 5
LIE_GREEN = 6

LIE_NAMES: dict[int, str] = {
    LIE_OB_TREES: "trees_ob",
    LIE_WATER: "water",
    LIE_ROUGH: "rough",
    LIE_FW_BUNKER: "fairway_bunker",
    LIE_GS_BUNKER: "greenside_bunker",
    LIE_FAIRWAY: "fairway",
    LIE_GREEN: "green",
}


def make_ellipse_polygon(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float = 0.0,
    resolution: int = 24,
) -> Polygon:
    """Create a smooth Shapely ellipse polygon centered at (cx, cy) with radii (rx, ry)."""
    circle = Point(0.0, 0.0).buffer(1.0, quad_segs=resolution)
    ell = scale(circle, xfact=max(0.5, rx), yfact=max(0.5, ry), origin=(0.0, 0.0))
    if abs(angle_deg) > 1e-6:
        ell = rotate(ell, angle_deg, origin=(0.0, 0.0))
    coords = [(x + cx, y + cy) for x, y in ell.exterior.coords]
    return Polygon(coords)


def make_corridor_polygon(
    centerline_xy: list[tuple[float, float]],
    half_widths_yd: list[float],
) -> Polygon:
    """Construct a smooth fairway polygon from centerline waypoints and per-waypoint half-widths."""
    assert len(centerline_xy) == len(half_widths_yd) and len(centerline_xy) >= 2
    left_pts = []
    right_pts = []
    n = len(centerline_xy)
    for i, ((x, y), hw) in enumerate(zip(centerline_xy, half_widths_yd)):
        if i == 0:
            dx = centerline_xy[1][0] - x
            dy = centerline_xy[1][1] - y
        elif i == n - 1:
            dx = x - centerline_xy[n - 2][0]
            dy = y - centerline_xy[n - 2][1]
        else:
            dx = centerline_xy[i + 1][0] - centerline_xy[i - 1][0]
            dy = centerline_xy[i + 1][1] - centerline_xy[i - 1][1]
        norm = max(1e-6, math.hypot(dx, dy))
        # Left normal (+y when moving along +x) is (-dy/norm, dx/norm)
        nx, ny = -dy / norm, dx / norm
        left_pts.append((x + hw * nx, y + hw * ny))
        right_pts.append((x - hw * nx, y - hw * ny))
    ring = left_pts + list(reversed(right_pts))
    poly = Polygon(ring).buffer(0.0)
    return poly if isinstance(poly, Polygon) else unary_union(poly).convex_hull


@dataclass
class HoleGrid:
    """1-yard rasterized representation of a HoleLayout for vectorized Bellman DP & Monte Carlo."""

    hole_id: str
    par: int
    yardage: float
    tee_xy: tuple[float, float]
    pin_xy: tuple[float, float]
    green_center_xy: tuple[float, float]
    x_min: float
    y_min: float
    resolution_yd: float
    lie_grid: np.ndarray  # (Ny, Nx) uint8 lie codes
    elev_grid: np.ndarray  # (Ny, Nx) float32 elevation in yards relative to tee
    dist_to_pin_grid: np.ndarray  # (Ny, Nx) float32 yards to pin

    @property
    def shape(self) -> tuple[int, int]:
        return self.lie_grid.shape

    def xy_to_ij(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map world (x, y) yards to raster indices (iy, ix) plus boolean `in_bounds` mask."""
        ny, nx = self.lie_grid.shape
        ix_f = (x - self.x_min) / self.resolution_yd
        iy_f = (y - self.y_min) / self.resolution_yd
        ix = np.rint(ix_f).astype(np.int64)
        iy = np.rint(iy_f).astype(np.int64)
        in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)
        return iy_c, ix_c, in_bounds

    def query_lies(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorized lie-code lookup; out-of-bounds points map to LIE_OB_TREES (0)."""
        iy, ix, in_b = self.xy_to_ij(x, y)
        lies = self.lie_grid[iy, ix].copy()
        lies[~in_b] = LIE_OB_TREES
        return lies

    def query_elev(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        iy, ix, _ = self.xy_to_ij(x, y)
        return self.elev_grid[iy, ix]


@dataclass
class HoleLayout:
    """
    2D Shapely geometric definition of a golf hole.

    Coordinate convention:
    - Tee sits near `(0, 0)`; primary hole corridor runs along `+x` toward the green.
    - `+y` is golfer's LEFT when standing on the tee facing `+x`; `-y` is golfer's RIGHT.
    """

    hole_id: str
    name: str
    par: int
    tee_xy: tuple[float, float]
    pin_xy: tuple[float, float]
    green_center_xy: tuple[float, float]
    fairway: Optional[Polygon | MultiPolygon]
    green: Polygon
    fairway_bunkers: list[Polygon] = field(default_factory=list)
    greenside_bunkers: list[Polygon] = field(default_factory=list)
    water_hazards: list[Polygon] = field(default_factory=list)
    trees_ob: list[Polygon] = field(default_factory=list)
    x_bounds: tuple[float, float] = (-20.0, 500.0)
    y_bounds: tuple[float, float] = (-75.0, 75.0)
    elevation_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    metadata: dict = field(default_factory=dict)

    @property
    def yardage(self) -> float:
        return float(math.hypot(self.pin_xy[0] - self.tee_xy[0], self.pin_xy[1] - self.tee_xy[1]))

    def to_dict(self) -> dict:
        """Serialize HoleLayout geometry (GeoJSON-like local yard coordinates) to a JSON-safe dict."""
        return {
            "hole_id": self.hole_id,
            "name": self.name,
            "par": int(self.par),
            "tee_xy": [float(self.tee_xy[0]), float(self.tee_xy[1])],
            "pin_xy": [float(self.pin_xy[0]), float(self.pin_xy[1])],
            "green_center_xy": [float(self.green_center_xy[0]), float(self.green_center_xy[1])],
            "fairway": mapping(self.fairway) if self.fairway is not None else None,
            "green": mapping(self.green),
            "fairway_bunkers": [mapping(p) for p in self.fairway_bunkers],
            "greenside_bunkers": [mapping(p) for p in self.greenside_bunkers],
            "water_hazards": [mapping(p) for p in self.water_hazards],
            "trees_ob": [mapping(p) for p in self.trees_ob],
            "x_bounds": [float(self.x_bounds[0]), float(self.x_bounds[1])],
            "y_bounds": [float(self.y_bounds[0]), float(self.y_bounds[1])],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HoleLayout":
        """Deserialize a HoleLayout from `to_dict()` output."""
        fw_raw = data.get("fairway")
        fw = shape(fw_raw).buffer(0.0) if fw_raw is not None else None
        grn = shape(data["green"]).buffer(0.0)
        if isinstance(grn, MultiPolygon):
            grn = max(grn.geoms, key=lambda g: g.area)

        def _load_list(items: list) -> list[Polygon]:
            out: list[Polygon] = []
            for item in items:
                g = shape(item).buffer(0.0)
                if isinstance(g, Polygon) and not g.is_empty:
                    out.append(g)
                elif isinstance(g, MultiPolygon):
                    out.extend([sub for sub in g.geoms if not sub.is_empty])
            return out

        return cls(
            hole_id=str(data["hole_id"]),
            name=str(data["name"]),
            par=int(data["par"]),
            tee_xy=(float(data["tee_xy"][0]), float(data["tee_xy"][1])),
            pin_xy=(float(data["pin_xy"][0]), float(data["pin_xy"][1])),
            green_center_xy=(float(data["green_center_xy"][0]), float(data["green_center_xy"][1])),
            fairway=fw,
            green=grn,
            fairway_bunkers=_load_list(data.get("fairway_bunkers", [])),
            greenside_bunkers=_load_list(data.get("greenside_bunkers", [])),
            water_hazards=_load_list(data.get("water_hazards", [])),
            trees_ob=_load_list(data.get("trees_ob", [])),
            x_bounds=(float(data["x_bounds"][0]), float(data["x_bounds"][1])),
            y_bounds=(float(data["y_bounds"][0]), float(data["y_bounds"][1])),
            metadata=dict(data.get("metadata", {})),
        )

    def rasterize(self, resolution_yd: float = 1.0) -> HoleGrid:
        """Rasterize Shapely polygons onto a `resolution_yd` grid with strict precedence."""
        x_min, x_max = self.x_bounds
        y_min, y_max = self.y_bounds
        nx = int(math.ceil((x_max - x_min) / resolution_yd)) + 1
        ny = int(math.ceil((y_max - y_min) / resolution_yd)) + 1

        xs = x_min + np.arange(nx, dtype=np.float64) * resolution_yd
        ys = y_min + np.arange(ny, dtype=np.float64) * resolution_yd
        xx, yy = np.meshgrid(xs, ys, indexing="xy")

        # Default playable corridor is rough (2)
        lie_grid = np.full((ny, nx), LIE_ROUGH, dtype=np.uint8)

        def _paint(polys: list[Polygon] | Optional[Polygon | MultiPolygon], code: int) -> None:
            if polys is None:
                return
            if isinstance(polys, Polygon):
                plist = [polys]
            elif isinstance(polys, MultiPolygon):
                plist = list(polys.geoms)
            else:
                plist = []
                for item in polys:
                    if isinstance(item, Polygon):
                        plist.append(item)
                    elif isinstance(item, MultiPolygon):
                        plist.extend(list(item.geoms))
            for poly in plist:
                if poly is None or poly.is_empty:
                    continue
                minx, miny, maxx, maxy = poly.bounds
                ix0 = max(0, int(math.floor((minx - x_min) / resolution_yd)))
                ix1 = min(nx - 1, int(math.ceil((maxx - x_min) / resolution_yd)))
                iy0 = max(0, int(math.floor((miny - y_min) / resolution_yd)))
                iy1 = min(ny - 1, int(math.ceil((maxy - y_min) / resolution_yd)))
                if ix1 < ix0 or iy1 < iy0:
                    continue
                sub_x = xx[iy0 : iy1 + 1, ix0 : ix1 + 1]
                sub_y = yy[iy0 : iy1 + 1, ix0 : ix1 + 1]
                try:
                    import shapely

                    mask = shapely.contains_xy(poly, sub_x, sub_y)
                except Exception:
                    p_prep = prep(poly)
                    mask = np.vectorize(lambda px, py: p_prep.contains(Point(px, py)))(sub_x, sub_y)
                lie_grid[iy0 : iy1 + 1, ix0 : ix1 + 1][mask] = code

        # Paint in strict visual & rule precedence: trees/OB -> fairway -> bunkers -> water -> green
        _paint(self.trees_ob, LIE_OB_TREES)
        _paint(self.fairway, LIE_FAIRWAY)
        _paint(self.fairway_bunkers, LIE_FW_BUNKER)
        _paint(self.greenside_bunkers, LIE_GS_BUNKER)
        _paint(self.water_hazards, LIE_WATER)
        _paint(self.green, LIE_GREEN)

        if self.elevation_fn is not None:
            elev_grid = self.elevation_fn(xx, yy).astype(np.float32)
        else:
            elev_grid = np.zeros((ny, nx), dtype=np.float32)

        dist_pin = np.hypot(xx - self.pin_xy[0], yy - self.pin_xy[1]).astype(np.float32)
        return HoleGrid(
            hole_id=self.hole_id,
            par=self.par,
            yardage=self.yardage,
            tee_xy=self.tee_xy,
            pin_xy=self.pin_xy,
            green_center_xy=self.green_center_xy,
            x_min=x_min,
            y_min=y_min,
            resolution_yd=resolution_yd,
            lie_grid=lie_grid,
            elev_grid=elev_grid,
            dist_to_pin_grid=dist_pin,
        )


# ---------------------------------------------------------------------------
# Canonical Parametric PGA Tour Hole Templates (Par 3, Par 4, Par 5)
# ---------------------------------------------------------------------------


def make_par3_template(
    yardage: float = 188.0,
    pin_offset_xy: tuple[float, float] = (2.0, -3.0),
    green_rx: float = 13.5,
    green_ry: float = 10.5,
    include_water: bool = True,
) -> HoleLayout:
    """
    Canonical championship Par 3 (`188 yd` default): front-left pond guarding short-left misses,
    two greenside bunkers protecting right and back-left pins, angled kidney-like green.
    """
    gx, gy = float(yardage), 0.0
    green = make_ellipse_polygon(gx, gy, green_rx, green_ry, angle_deg=18.0)
    pin_xy = (gx + pin_offset_xy[0], gy + pin_offset_xy[1])

    gs_bunkers = [
        make_ellipse_polygon(gx - 3.0, gy - green_ry - 5.0, 9.5, 4.5, angle_deg=-10.0),  # front-right bunker
        make_ellipse_polygon(gx + green_rx + 3.0, gy + 5.5, 5.5, 8.0, angle_deg=12.0),  # back-left bunker
    ]
    water = [make_ellipse_polygon(gx - 22.0, gy + 15.0, 22.0, 14.0, angle_deg=8.0)] if include_water else []
    trees = [
        Polygon([(-20, 48), (yardage + 45, 48), (yardage + 45, 70), (-20, 70)]),
        Polygon([(-20, -70), (yardage + 45, -70), (yardage + 45, -48), (-20, -48)]),
    ]
    return HoleLayout(
        hole_id=f"canonical_par3_{int(yardage)}",
        name=f"Championship Par 3 ({int(yardage)} yd)",
        par=3,
        tee_xy=(0.0, 0.0),
        pin_xy=pin_xy,
        green_center_xy=(gx, gy),
        fairway=make_corridor_polygon([(gx - 38.0, -2.0), (gx - 12.0, -1.0)], [11.0, 12.0]),
        green=green,
        greenside_bunkers=gs_bunkers,
        water_hazards=water,
        trees_ob=trees,
        x_bounds=(-15.0, yardage + 45.0),
        y_bounds=(-60.0, 60.0),
    )


def make_par4_template(
    yardage: float = 442.0,
    fairway_width_yd: float = 31.0,
    pinch_width_yd: Optional[float] = None,
    bunker_left_x: float = 292.0,
    bunker_right_x: float = 308.0,
    pin_offset_xy: tuple[float, float] = (3.0, -4.0),
    include_right_water: bool = False,
) -> HoleLayout:
    """
    Canonical championship Par 4 (`442 yd` default): slight dogleg right, configurable fairway width
    & landing-zone pinch (290-325 yd), twin fairway bunkers flanking the bomber landing zone,
    and two greenside bunkers guarding a 30x24 yd green.
    """
    hw = fairway_width_yd * 0.5
    pinch_hw = (pinch_width_yd * 0.5) if pinch_width_yd is not None else hw * 0.90

    # Gentle dogleg right starting around 280 yd
    centerline = [
        (165.0, 0.0),
        (230.0, 1.0),
        (280.0, 1.5),
        (315.0, -2.0),
        (365.0, -6.0),
        (yardage - 22.0, -8.5),
    ]
    half_widths = [hw * 0.92, hw * 1.05, hw * 1.00, pinch_hw, hw * 0.92, hw * 0.80]
    fairway = make_corridor_polygon(centerline, half_widths)

    gx, gy = float(yardage), -9.0
    green = make_ellipse_polygon(gx, gy, 13.5, 10.8, angle_deg=-14.0)
    pin_xy = (gx + pin_offset_xy[0], gy + pin_offset_xy[1])

    fw_bunkers = [
        # Left fairway bunker catching pulled/straight drives at ~292 yd
        make_ellipse_polygon(bunker_left_x, hw + 2.5, 11.5, 5.2, angle_deg=-8.0),
        # Right fairway bunker catching bomber fades at ~308 yd
        make_ellipse_polygon(bunker_right_x, -pinch_hw - 4.0, 12.5, 5.5, angle_deg=10.0),
    ]
    gs_bunkers = [
        make_ellipse_polygon(gx - 8.0, gy - 14.5, 9.5, 4.8, angle_deg=-15.0),
        make_ellipse_polygon(gx + 3.0, gy + 14.5, 9.0, 4.5, angle_deg=12.0),
    ]
    water = [make_ellipse_polygon(310.0, -pinch_hw - 20.0, 48.0, 12.0, angle_deg=-4.0)] if include_right_water else []
    trees = [
        Polygon([(-20, 46), (yardage + 45, 46), (yardage + 45, 72), (-20, 72)]),
        Polygon([(-20, -72), (yardage + 45, -72), (yardage + 45, -48), (-20, -48)]),
    ]
    return HoleLayout(
        hole_id=f"canonical_par4_{int(yardage)}",
        name=f"Championship Par 4 ({int(yardage)} yd)",
        par=4,
        tee_xy=(0.0, 0.0),
        pin_xy=pin_xy,
        green_center_xy=(gx, gy),
        fairway=fairway,
        green=green,
        fairway_bunkers=fw_bunkers,
        greenside_bunkers=gs_bunkers,
        water_hazards=water,
        trees_ob=trees,
        x_bounds=(-15.0, yardage + 45.0),
        y_bounds=(-68.0, 68.0),
    )


def make_par5_template(
    yardage: float = 562.0,
    fairway_width_yd: float = 33.0,
    include_approach_water: bool = True,
    pin_offset_xy: tuple[float, float] = (2.0, -4.0),
) -> HoleLayout:
    """
    Canonical risk-reward Par 5 (`562 yd` default): wide inviting drive with bunkers at 295-315 yd,
    water hazard fronting the right half of the green to create a genuine go-for-it vs. layup tradeoff.
    """
    hw = fairway_width_yd * 0.5
    centerline = [
        (170.0, 0.0),
        (250.0, 0.0),
        (310.0, 2.0),
        (395.0, 5.0),
        (465.0, 6.0),
        (yardage - 26.0, 1.0),
    ]
    half_widths = [hw * 0.95, hw * 1.05, hw * 0.98, hw * 0.95, hw * 1.02, hw * 0.72]
    fairway = make_corridor_polygon(centerline, half_widths)

    gx, gy = float(yardage), 0.0
    green = make_ellipse_polygon(gx, gy, 14.5, 11.5, angle_deg=10.0)
    pin_xy = (gx + pin_offset_xy[0], gy + pin_offset_xy[1])

    fw_bunkers = [
        make_ellipse_polygon(298.0, hw + 4.0, 12.0, 5.0, angle_deg=5.0),
        make_ellipse_polygon(314.0, -hw - 1.5, 13.0, 5.5, angle_deg=-5.0),
        make_ellipse_polygon(460.0, hw + 8.5, 10.0, 4.8, angle_deg=0.0),
    ]
    gs_bunkers = [
        make_ellipse_polygon(gx + 5.0, gy + 15.5, 10.5, 5.0, angle_deg=8.0),
    ]
    water = [make_ellipse_polygon(gx - 28.0, gy - 16.0, 28.0, 13.5, angle_deg=-10.0)] if include_approach_water else []
    trees = [
        Polygon([(-20, 52), (yardage + 45, 52), (yardage + 45, 76), (-20, 76)]),
        Polygon([(-20, -76), (yardage + 45, -76), (yardage + 45, -52), (-20, -52)]),
    ]
    return HoleLayout(
        hole_id=f"canonical_par5_{int(yardage)}",
        name=f"Risk-Reward Par 5 ({int(yardage)} yd)",
        par=5,
        tee_xy=(0.0, 0.0),
        pin_xy=pin_xy,
        green_center_xy=(gx, gy),
        fairway=fairway,
        green=green,
        fairway_bunkers=fw_bunkers,
        greenside_bunkers=gs_bunkers,
        water_hazards=water,
        trees_ob=trees,
        x_bounds=(-15.0, yardage + 45.0),
        y_bounds=(-70.0, 70.0),
    )
