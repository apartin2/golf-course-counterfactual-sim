"""Aerodynamic 3D Ball-Flight Lookup (Drag + Magnus Spin + Wind + Firmness Roll-Out) & Bivariate Dispersion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from course_sim.cohorts import PlayerCohort

Firmness = Literal["soft", "tour_medium", "firm_major"]

# Physical constants for a USGA-conforming golf ball (mass = 45.93 g, diam = 42.67 mm)
BALL_MASS_KG = 0.04593
BALL_RADIUS_M = 0.021335
BALL_AREA_M2 = math.pi * BALL_RADIUS_M**2
GRAVITY_MS2 = 9.80665
MPH_TO_MS = 0.44704
M_TO_YD = 1.0936133
YD_TO_M = 1.0 / M_TO_YD


@dataclass(frozen=True)
class EnvironmentalConditions:
    """Course setup & meteorological conditions affecting ball flight, curve, and turf roll-out."""

    wind_speed_mph: float = 0.0
    # 0 = pure headwind, 180 = tailwind, 90 = L-to-R crosswind, 270 = R-to-L crosswind
    wind_from_deg: float = 0.0
    firmness: Firmness = "tour_medium"
    altitude_ft: float = 0.0
    rough_severity: float = 1.0  # 1.0 = PGA Tour standard; 1.35 = US Open thick rough


@dataclass(frozen=True)
class ClubSpec:
    """Nominal club launch characteristics scaled from the golfer's driver ball speed."""

    club_id: str
    ball_speed_ratio: float  # relative to cohort.driver_ball_speed_mph
    launch_deg: float
    spin_rpm: float
    spin_axis_mult: float  # fades/draws curve less on lofted wedges than driver
    lat_disp_mult: float  # shorter clubs have tighter lateral angle dispersion
    long_disp_mult: float  # longitudinal dispersion multiplier
    is_tee_club: bool = False


# Realistic 10-club bag spanning tee clubs + full approach/layup ladder
DEFAULT_CLUB_BAG: tuple[ClubSpec, ...] = (
    ClubSpec("Driver", 1.000, 10.8, 2550.0, 1.00, 1.00, 1.00, is_tee_club=True),
    ClubSpec("3W", 0.935, 11.6, 3350.0, 0.85, 0.88, 0.96, is_tee_club=True),
    ClubSpec("5W_Hyb", 0.880, 13.0, 4150.0, 0.75, 0.80, 0.94, is_tee_club=True),
    ClubSpec("4i", 0.825, 14.2, 4800.0, 0.65, 0.75, 0.92, is_tee_club=True),
    ClubSpec("6i", 0.765, 16.5, 6100.0, 0.55, 0.70, 0.90, is_tee_club=True),
    ClubSpec("7i", 0.725, 18.2, 7000.0, 0.48, 0.67, 0.88, is_tee_club=True),
    ClubSpec("8i", 0.680, 20.5, 7900.0, 0.42, 0.65, 0.86, is_tee_club=True),
    ClubSpec("9i", 0.630, 23.0, 8800.0, 0.36, 0.62, 0.85, is_tee_club=True),
    ClubSpec("PW", 0.575, 26.2, 9500.0, 0.30, 0.60, 0.85, is_tee_club=False),
    ClubSpec("GW_SW", 0.490, 30.5, 10200.0, 0.22, 0.58, 0.88, is_tee_club=False),
)


@dataclass(frozen=True)
class ClubFlightProfile:
    """Precomputed aerodynamic flight + dispersion summary for one (cohort, club, lie, conditions)."""

    club_id: str
    carry_yd: float
    fairway_roll_yd: float
    rough_roll_yd: float
    green_roll_yd: float
    lateral_curve_yd: float  # + right, - left (includes spin-axis fade/draw + crosswind drift)
    apex_yd: float
    land_angle_deg: float
    sigma_long_yd: float
    sigma_lat_yd: float
    rho_corr: float  # slight pull-long / fade-short correlation (~-0.18 for driver)


def simulate_3d_flight_rk4(
    ball_speed_mph: float,
    launch_deg: float,
    backspin_rpm: float,
    spin_axis_deg: float = 0.0,
    wind_head_mph: float = 0.0,
    wind_cross_mph: float = 0.0,
    delta_elev_yd: float = 0.0,
    altitude_ft: float = 0.0,
    dt: float = 0.025,
) -> dict[str, float]:
    """
    Lightweight 3D RK4 aerodynamic golf-ball trajectory integrator (Drag + Magnus Lift/Curve + Wind).

    Coordinate frame: +x = downrange toward aim target, +y = right of aim line, +z = upward.
    `wind_head_mph > 0` blows opposite +x (into golfer); `wind_cross_mph > 0` blows toward +y (L-to-R).
    """
    # Air density scales exponentially with altitude (~1.225 kg/m^3 at sea level)
    rho = 1.225 * math.exp(-altitude_ft / 30500.0)
    k_aero = 0.5 * rho * BALL_AREA_M2 / BALL_MASS_KG

    v0 = ball_speed_mph * MPH_TO_MS
    th = math.radians(launch_deg)
    vx, vy, vz = v0 * math.cos(th), 0.0, v0 * math.sin(th)
    x, y, z = 0.0, 0.0, 0.0
    z_target = delta_elev_yd * YD_TO_M

    # Spin vector omega (rad/s): pure backspin is along -y (so omega x v gives +z lift).
    # Positive spin_axis_deg tilts spin axis right-side-down (fade: +y rightward Magnus curve).
    omega0 = backspin_rpm * (2.0 * math.pi / 60.0)
    sa = math.radians(spin_axis_deg)
    wx0 = 0.0
    wy0 = -omega0 * math.cos(sa)
    wz0 = omega0 * math.sin(sa)

    w_vx = -wind_head_mph * MPH_TO_MS
    w_vy = wind_cross_mph * MPH_TO_MS

    def _deriv(state: tuple[float, ...], t_now: float) -> tuple[float, ...]:
        _, _, _, cvx, cvy, cvz = state
        rvx = cvx - w_vx
        rvy = cvy - w_vy
        rvz = cvz
        spd = math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        if spd < 1e-4:
            return (cvx, cvy, cvz, 0.0, 0.0, -GRAVITY_MS2)

        # Mild spin decay (~3.5%/s)
        decay = math.exp(-0.035 * t_now)
        wx, wy, wz = wx0 * decay, wy0 * decay, wz0 * decay
        w_mag = math.sqrt(wx * wx + wy * wy + wz * wz)
        spin_ratio = (BALL_RADIUS_M * w_mag) / spd

        # Empirical dimpled golf ball Cd and Cl (Bearman & Harvey / TrackMan-aligned)
        cd = 0.215 + 0.145 * min(0.65, spin_ratio)
        cl = min(0.32, 0.065 + 0.82 * spin_ratio)

        # Drag opposes relative velocity
        ax_d = -k_aero * cd * spd * rvx
        ay_d = -k_aero * cd * spd * rvy
        az_d = -k_aero * cd * spd * rvz

        # Magnus direction = (omega x v_rel) / |omega x v_rel|
        mx = wy * rvz - wz * rvy
        my = wz * rvx - wx * rvz
        mz = wx * rvy - wy * rvx
        m_mag = math.sqrt(mx * mx + my * my + mz * mz)
        if m_mag > 1e-8:
            mag_coeff = k_aero * cl * (spd * spd) / m_mag
            ax_m, ay_m, az_m = mag_coeff * mx, mag_coeff * my, mag_coeff * mz
        else:
            ax_m = ay_m = az_m = 0.0

        return (cvx, cvy, cvz, ax_d + ax_m, ay_d + ay_m, az_d + az_m - GRAVITY_MS2)

    state = (x, y, z, vx, vy, vz)
    t = 0.0
    max_z = 0.0
    prev_state = state

    for _ in range(450):  # up to 11.25s flight
        k1 = _deriv(state, t)
        s2 = tuple(state[i] + 0.5 * dt * k1[i] for i in range(6))
        k2 = _deriv(s2, t + 0.5 * dt)
        s3 = tuple(state[i] + 0.5 * dt * k2[i] for i in range(6))
        k3 = _deriv(s3, t + 0.5 * dt)
        s4 = tuple(state[i] + dt * k3[i] for i in range(6))
        k4 = _deriv(s4, t + dt)

        prev_state = state
        state = tuple(state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6))
        t += dt
        if state[2] > max_z:
            max_z = state[2]
        if t > 0.25 and state[2] <= z_target and state[5] < 0.0:
            # Linear interpolation to exact z = z_target ground crossing
            z0_p, z1_p = prev_state[2], state[2]
            alpha = (z_target - z0_p) / (z1_p - z0_p) if abs(z1_p - z0_p) > 1e-8 else 1.0
            alpha = max(0.0, min(1.0, alpha))
            state = tuple(prev_state[i] + alpha * (state[i] - prev_state[i]) for i in range(6))
            break

    carry_yd = state[0] * M_TO_YD
    curve_yd = state[1] * M_TO_YD
    apex_yd = max_z * M_TO_YD
    v_horiz = math.hypot(state[3], state[4])
    land_angle_deg = math.degrees(math.atan2(max(0.0, -state[5]), max(1e-4, v_horiz)))
    land_speed_mph = math.sqrt(state[3] ** 2 + state[4] ** 2 + state[5] ** 2) / MPH_TO_MS
    return {
        "carry_yd": float(carry_yd),
        "lateral_curve_yd": float(curve_yd),
        "apex_yd": float(apex_yd),
        "land_angle_deg": float(land_angle_deg),
        "land_speed_mph": float(land_speed_mph),
    }


def compute_club_flight_profile(
    cohort: PlayerCohort,
    club: ClubSpec,
    conditions: EnvironmentalConditions,
    shot_heading_deg: float = 0.0,
    from_lie: str = "fairway",
    delta_elev_yd: float = 0.0,
) -> ClubFlightProfile:
    """
    Build a precomputed aerodynamic flight & bivariate dispersion profile for a (cohort, club, lie).

    `shot_heading_deg = 0` means aiming straight along +x (tee-to-green axis).
    """
    # Lie modifiers for launch speed, backspin, and dispersion
    lie_speed_mult = 1.0
    lie_spin_mult = 1.0
    lie_disp_mult = 1.0
    if from_lie == "rough":
        # Rough reduces ball speed slightly and cuts spin (flyer/reduced control)
        lie_speed_mult = 1.0 - 0.075 * conditions.rough_severity
        lie_spin_mult = 0.68
        lie_disp_mult = 1.24 * math.sqrt(conditions.rough_severity)
    elif from_lie == "fairway_bunker":
        lie_speed_mult = 0.90
        lie_spin_mult = 0.85
        lie_disp_mult = 1.38
    elif from_lie == "trees":
        lie_speed_mult = 0.65
        lie_spin_mult = 0.60
        lie_disp_mult = 1.45

    bs = cohort.driver_ball_speed_mph * club.ball_speed_ratio * lie_speed_mult
    launch = cohort.driver_launch_deg if club.club_id == "Driver" else club.launch_deg
    spin = (cohort.driver_spin_rpm if club.club_id == "Driver" else club.spin_rpm) * lie_spin_mult
    spin_ax = cohort.driver_spin_axis_deg * club.spin_axis_mult

    # Decompose wind relative to shot heading
    rel_wind_rad = math.radians(conditions.wind_from_deg - shot_heading_deg)
    wind_head = conditions.wind_speed_mph * math.cos(rel_wind_rad)
    wind_cross = conditions.wind_speed_mph * math.sin(rel_wind_rad)

    flight = simulate_3d_flight_rk4(
        ball_speed_mph=bs,
        launch_deg=launch,
        backspin_rpm=spin,
        spin_axis_deg=spin_ax,
        wind_head_mph=wind_head,
        wind_cross_mph=wind_cross,
        delta_elev_yd=delta_elev_yd,
        altitude_ft=conditions.altitude_ft,
    )
    carry = max(15.0, flight["carry_yd"])
    land_ang = flight["land_angle_deg"]

    # Lie- and firmness-dependent roll-out model calibrated to PGA Tour TrackMan carry-to-total ratios
    firm_mult = {"soft": 0.55, "tour_medium": 1.00, "firm_major": 1.55}[conditions.firmness]
    shallow_factor = max(0.0, (52.0 - land_ang) / 22.0)  # shallower landing angles roll further
    fw_roll = float(np.clip(carry * 0.082 * shallow_factor * firm_mult, 1.0, 42.0))
    rough_roll = float(np.clip(fw_roll * (0.28 / max(0.6, conditions.rough_severity)), 0.5, 10.0))
    # Greens hold lofted shots tightly (spin checks), roll slightly on shallow long irons/woods
    green_roll = float(np.clip(max(0.0, (48.0 - land_ang) * 0.45) * firm_mult, 0.0, 14.0))

    # Bivariate Gaussian dispersion:
    # - Tee woods scale from empirical FW%-inverted angular dispersion (`tee_lat_disp_deg`)
    # - Approach irons/wedges match Broadie ShotLink PGA Tour proximity (~24 ft @ 150 yd, ~34 ft @ 190 yd)
    if club.club_id in ("Driver", "3W", "5W_Hyb") and from_lie in ("tee", "fairway"):
        sigma_lat = carry * math.tan(math.radians(cohort.tee_lat_disp_deg * club.lat_disp_mult)) * lie_disp_mult
        sigma_long = carry * cohort.tee_long_disp_pct * club.long_disp_mult * lie_disp_mult
    else:
        sigma_lat = carry * 0.044 * cohort.approach_disp_scale * lie_disp_mult
        sigma_long = carry * 0.040 * cohort.approach_disp_scale * lie_disp_mult

    rho = -0.18 if club.club_id in ("Driver", "3W") else -0.08
    return ClubFlightProfile(
        club_id=club.club_id,
        carry_yd=round(carry, 2),
        fairway_roll_yd=round(fw_roll, 2),
        rough_roll_yd=round(rough_roll, 2),
        green_roll_yd=round(green_roll, 2),
        lateral_curve_yd=round(flight["lateral_curve_yd"], 2),
        apex_yd=round(flight["apex_yd"], 2),
        land_angle_deg=round(land_ang, 2),
        sigma_long_yd=round(max(2.0, sigma_long), 2),
        sigma_lat_yd=round(max(2.0, sigma_lat), 2),
        rho_corr=rho,
    )


def build_dispersion_quadrature_stencil() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an exact 25-point 2D Gauss-Hermite quadrature stencil `(z_long, z_lat, weights)` for
    zero-Monte-Carlo-noise integration over a standard bivariate normal inside Bellman DP.
    """
    nodes_1d, w_1d = np.polynomial.hermite.hermgauss(5)
    z_1d = math.sqrt(2.0) * nodes_1d
    p_1d = w_1d / math.sqrt(math.pi)
    zl, zt = np.meshgrid(z_1d, z_1d, indexing="ij")
    w2 = np.outer(p_1d, p_1d)
    return zl.ravel().astype(np.float64), zt.ravel().astype(np.float64), w2.ravel().astype(np.float64)


def project_shot_cloud(
    from_xy: tuple[float, float],
    aim_xy: tuple[float, float],
    profile: ClubFlightProfile,
    z_long: np.ndarray,
    z_lat: np.ndarray,
    desired_carry_yd: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project a normalized bivariate Gaussian sample/stencil `(z_long, z_lat)` into world `(x, y)`
    carry points and unit direction `(ux, uy)` along the aim line.

    When `desired_carry_yd` is supplied (e.g. partial wedge / approach scaled to exact distance),
    scales carry, curve, and dispersion smoothly to that distance.
    """
    dx = float(aim_xy[0]) - float(from_xy[0])
    dy = float(aim_xy[1]) - float(from_xy[1])
    aim_dist = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / aim_dist, dy / aim_dist
    # Right-hand perpendicular vector (+y is right of aim when aiming along +x)
    rx, ry = uy, -ux

    if desired_carry_yd is not None:
        scale = float(np.clip(desired_carry_yd / max(10.0, profile.carry_yd), 0.25, 1.05))
    else:
        scale = 1.0

    c_mean = profile.carry_yd * scale
    curve = profile.lateral_curve_yd * (scale**1.15)
    s_long = profile.sigma_long_yd * scale
    s_lat = profile.sigma_lat_yd * scale

    # Correlated bivariate normal: d_long = s_long * z_long, d_lat = s_lat * (rho*z_long + sqrt(1-rho^2)*z_lat)
    d_long = c_mean + s_long * z_long
    d_lat = curve + s_lat * (profile.rho_corr * z_long + math.sqrt(max(1e-6, 1.0 - profile.rho_corr**2)) * z_lat)

    land_x = float(from_xy[0]) + d_long * ux + d_lat * rx
    land_y = float(from_xy[1]) + d_long * uy + d_lat * ry
    return land_x, land_y, np.full_like(land_x, ux), np.full_like(land_y, uy)
