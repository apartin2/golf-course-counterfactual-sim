"""Part 1 Benchmark: 3-Year PGA Tour Cohorts, Par 3/4/5 Validation & First Counterfactual Hazard Demo."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse, Patch
import numpy as np

from course_sim.cohorts import (
    TOUR_PAR_BASELINES,
    PlayerCohort,
    cluster_pga_cohorts,
    fetch_pga_3yr_stats,
)
from course_sim.geometry import (
    LIE_FAIRWAY,
    LIE_FW_BUNKER,
    LIE_GREEN,
    LIE_GS_BUNKER,
    LIE_OB_TREES,
    LIE_ROUGH,
    LIE_WATER,
    HoleGrid,
    make_par3_template,
    make_par4_template,
    make_par5_template,
)
from course_sim.physics import EnvironmentalConditions
from course_sim.solver import BellmanHoleSolution, solve_hole_bellman

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Clean top-down golf course color palette matching LIE_OB_TREES..LIE_GREEN (0..6)
HOLE_CMAP = ListedColormap(
    [
        "#1b4332",  # 0: trees / OB (deep forest)
        "#2e86c1",  # 1: water hazard (lake blue)
        "#527942",  # 2: rough (medium-dark olive)
        "#f4d58d",  # 3: fairway bunker (sand)
        "#f9e79f",  # 4: greenside bunker (light sand)
        "#74c655",  # 5: fairway (lush green)
        "#a8e68c",  # 6: putting green (bright manicured green)
    ]
)


def _plot_fig01_cohorts(player_df, cohorts: list[PlayerCohort], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=160)
    fig.suptitle(
        f"3-Year Qualified PGA Tour Player Cohorts (2024–2026 ESPN Stats, N = {len(player_df)} Golfers, >=45 Rounds)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Driving Distance vs. Fairways Hit % with archetype centroids
    ax1.scatter(
        player_df["yards_per_drive"],
        player_df["fw_pct"] * 100.0,
        c="#95a5a6",
        alpha=0.45,
        s=26,
        edgecolors="none",
        label="Individual 3-Yr Tour Players",
    )
    arch_colors = {
        "tour_bomber": "#c0392b",
        "tour_precision": "#1f618d",
        "tour_balanced_elite": "#1e8449",
        "tour_scrambler": "#d68910",
        "tour_field_avg": "#2c3e50",
    }
    for c in cohorts:
        if c.tier != "tour":
            continue
        mk = "*" if c.cohort_id == "tour_field_avg" else "D"
        sz = 210 if c.cohort_id == "tour_field_avg" else 120
        ax1.scatter(
            [c.yards_per_drive],
            [c.fw_pct * 100.0],
            c=arch_colors[c.cohort_id],
            s=sz,
            marker=mk,
            edgecolors="white",
            linewidths=1.2,
            zorder=6,
            label=f"{c.display_name} ({c.yards_per_drive:.1f} yd, {c.fw_pct*100:.1f}% FW)",
        )
        dx = 0.6 if c.cohort_id != "tour_precision" else -1.2
        dy = 1.1 if c.cohort_id != "tour_scrambler" else -1.7
        ax1.annotate(
            c.display_name.replace("TOUR ", ""),
            (c.yards_per_drive, c.fw_pct * 100.0),
            xytext=(c.yards_per_drive + dx, c.fw_pct * 100.0 + dy),
            fontsize=8.2,
            fontweight="bold",
            color=arch_colors[c.cohort_id],
        )

    ax1.set_xlabel("3-Year Driving Distance (yards)", fontsize=10)
    ax1.set_ylabel("3-Year Fairways Hit (%)", fontsize=10)
    ax1.set_title("A. Off-the-Tee Distance vs. Accuracy Tradeoff", fontsize=11, fontweight="bold")
    ax1.grid(ls=":", alpha=0.5)
    ax1.legend(fontsize=7.6, loc="lower left")

    # Panel B: GIR % vs. Scoring Average
    ax2.scatter(
        player_df["gir_pct"] * 100.0,
        player_df["scoring_avg"],
        c="#95a5a6",
        alpha=0.45,
        s=26,
        edgecolors="none",
    )
    for c in cohorts:
        if c.tier != "tour":
            continue
        mk = "*" if c.cohort_id == "tour_field_avg" else "D"
        sz = 210 if c.cohort_id == "tour_field_avg" else 120
        ax2.scatter(
            [c.gir_pct * 100.0],
            [c.scoring_avg],
            c=arch_colors[c.cohort_id],
            s=sz,
            marker=mk,
            edgecolors="white",
            linewidths=1.2,
            zorder=6,
            label=f"{c.display_name} ({c.gir_pct*100:.1f}% GIR, {c.scoring_avg:.2f} avg)",
        )
    ax2.invert_yaxis()  # Lower scoring average is better -> higher on chart
    ax2.set_xlabel("3-Year Greens in Regulation (%)", fontsize=10)
    ax2.set_ylabel("3-Year Scoring Average (lower = better)", fontsize=10)
    ax2.set_title("B. Approach Precision (GIR%) vs. Scoring Average", fontsize=11, fontweight="bold")
    ax2.grid(ls=":", alpha=0.5)
    ax2.legend(fontsize=7.6, loc="lower right")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _draw_hole_panel(
    ax,
    grid: HoleGrid,
    sol_bomber: BellmanHoleSolution,
    sol_prec: BellmanHoleSolution,
    title: str,
) -> None:
    ny, nx = grid.shape
    extent = [
        grid.x_min,
        grid.x_min + (nx - 1) * grid.resolution_yd,
        grid.y_min,
        grid.y_min + (ny - 1) * grid.resolution_yd,
    ]
    ax.imshow(grid.lie_grid, origin="lower", extent=extent, cmap=HOLE_CMAP, vmin=0, vmax=6, aspect="equal")

    # Overlay subtle Bellman expected-strokes contour lines for Balanced/Bomber value surface
    cs = ax.contour(
        sol_bomber.coarse_xs,
        sol_bomber.coarse_ys,
        sol_bomber.value_map_xy,
        levels=np.arange(2.2, 4.6, 0.35),
        colors="white",
        linewidths=0.7,
        alpha=0.55,
    )
    ax.clabel(cs, fmt="%.1f", fontsize=6.5, inline=True)

    # Tee & Pin markers
    ax.scatter([grid.tee_xy[0]], [grid.tee_xy[1]], c="white", edgecolors="#111111", s=45, marker="s", zorder=7)
    ax.scatter([grid.pin_xy[0]], [grid.pin_xy[1]], c="#e74c3c", edgecolors="white", s=55, marker="*", zorder=8)

    # Plot Bomber (red) and Precision (navy) optimal tee aim + 1.5-sigma landing ellipses
    for sol, col, lbl in ((sol_bomber, "#c0392b", "Bomber"), (sol_prec, "#154360", "Precision")):
        td = sol.report.tee_decision
        mx, my = td.mean_landing_xy
        ax.plot([grid.tee_xy[0], mx], [grid.tee_xy[1], my], color=col, ls="--", lw=1.6, zorder=6)
        ax.scatter([mx], [my], c=col, edgecolors="white", s=34, zorder=7)
        # 1.5-sigma ellipse (~68% bivariate containment)
        ell = Ellipse(
            (mx, my),
            width=3.0 * td.sigma_long_yd,
            height=3.0 * td.sigma_lat_yd,
            angle=0.0,
            edgecolor=col,
            facecolor=col,
            alpha=0.22,
            lw=1.8,
            zorder=5,
            label=f"{lbl}: {td.club_id} (E={sol.report.bellman_expected_strokes:.2f})",
        )
        ax.add_patch(ell)
        # Crisp outline ring
        ell_ring = Ellipse(
            (mx, my),
            width=3.0 * td.sigma_long_yd,
            height=3.0 * td.sigma_lat_yd,
            angle=0.0,
            edgecolor=col,
            facecolor="none",
            lw=1.7,
            zorder=6,
        )
        ax.add_patch(ell_ring)

    ax.set_title(title, fontsize=10.0, fontweight="bold")
    ax.set_xlabel("Downrange Distance from Tee (yards)", fontsize=8.8)
    ax.set_ylabel("Lateral (+Left / -Right, yd)", fontsize=8.8)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.88)


def _plot_fig02_hole_maps(
    grids: dict[str, HoleGrid],
    sols_bomber: dict[str, BellmanHoleSolution],
    sols_prec: dict[str, BellmanHoleSolution],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13.6, 11.4), dpi=160)
    fig.suptitle(
        "Bellman DP Expected-Strokes Contours & Optimal Tee Dispersion Ellipses (1.5σ): TOUR Bomber vs. TOUR Precision",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    _draw_hole_panel(axes[0], grids["par3"], sols_bomber["par3"], sols_prec["par3"], "A. Championship Par 3 (188 yd) — Front-Left Water & Twin Greenside Bunkers")
    _draw_hole_panel(axes[1], grids["par4"], sols_bomber["par4"], sols_prec["par4"], "B. Championship Par 4 (442 yd) — Dogleg Right & Landing-Zone Bunkers")
    _draw_hole_panel(axes[2], grids["par5"], sols_bomber["par5"], sols_prec["par5"], "C. Risk-Reward Par 5 (562 yd) — Reachable Green Guarded by Front-Right Water")

    legend_patches = [
        Patch(facecolor="#74c655", label="Fairway"),
        Patch(facecolor="#a8e68c", label="Green"),
        Patch(facecolor="#527942", label="Rough"),
        Patch(facecolor="#f4d58d", label="Bunkers"),
        Patch(facecolor="#2e86c1", label="Water"),
        Patch(facecolor="#1b4332", label="Trees/OB"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=6, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.008))
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig03_validation_and_counterfactual(
    par_val: dict,
    cf_results: dict,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=160)
    fig.suptitle(
        "Part 1 Calibration & Counterfactual Proof: Par 3/4/5 Reality Check + Hazard/Wind Strategy Shifts",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Simulated TOUR Field Avg vs. 3-Year PGA Tour Par 3 / 4 / 5 Scoring Averages
    pars = ["Par 3 (188 yd)", "Par 4 (442 yd)", "Par 5 (562 yd)"]
    keys = ["par3", "par4", "par5"]
    sim_scores = [par_val[k]["tour_field_avg"]["mc_expected_strokes"] for k in keys]
    ref_scores = [TOUR_PAR_BASELINES[p]["scoring_avg"] for p in (3, 4, 5)]
    sim_gir = [par_val[k]["tour_field_avg"]["gir_pct"] * 100.0 for k in keys]
    ref_gir = [TOUR_PAR_BASELINES[p]["gir_pct"] * 100.0 for p in (3, 4, 5)]

    x = np.arange(3)
    w = 0.34
    b1 = ax1.bar(x - w * 0.5, ref_scores, width=w, color="#7f8c8d", label="3-Yr PGA Tour Reference", edgecolor="white")
    b2 = ax1.bar(x + w * 0.5, sim_scores, width=w, color="#1e8449", label="Simulator (TOUR Field Avg)", edgecolor="white")
    for bar, v, g in zip(b1, ref_scores, ref_gir):
        ax1.text(bar.get_x() + bar.get_width() * 0.5, v + 0.06, f"{v:.2f}\n({g:.0f}% GIR)", ha="center", va="bottom", fontsize=7.8)
    for bar, v, g in zip(b2, sim_scores, sim_gir):
        ax1.text(bar.get_x() + bar.get_width() * 0.5, v + 0.06, f"{v:.2f}\n({g:.0f}% GIR)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#145a32")

    ax1.set_xticks(x)
    ax1.set_xticklabels(pars, fontsize=9.6)
    ax1.set_ylabel("Expected Strokes per Hole", fontsize=10)
    ax1.set_title("A. Par 3 / 4 / 5 Calibration vs. 3-Year PGA Tour Norms", fontsize=11, fontweight="bold")
    ax1.set_ylim(2.4, 5.35)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Panel B: Counterfactual Par 4 setups — Bomber vs. Precision (Bellman Adaptive vs. Static Aim)
    setups = [
        ("baseline_par4", "Baseline Par 4\n(31 yd FW, Calm)"),
        ("pinch_water_firm", "Pinched 22 yd FW\n+ Right Water + Firm"),
        ("crosswind_major", "15 mph L->R Wind\n+ Major Rough (1.35x)"),
    ]
    sx = np.arange(len(setups))
    bw = 0.25
    b_adapt = [cf_results[k]["tour_bomber"]["bellman_expected_strokes"] for k, _ in setups]
    p_adapt = [cf_results[k]["tour_precision"]["bellman_expected_strokes"] for k, _ in setups]
    b_stat = [cf_results[k]["tour_bomber"]["static_expected_strokes"] for k, _ in setups]

    r1 = ax2.bar(sx - bw, b_adapt, width=bw, color="#c0392b", label="Bomber (Bellman Adaptive)", edgecolor="white")
    r2 = ax2.bar(sx, p_adapt, width=bw, color="#1f618d", label="Precision (Bellman Adaptive)", edgecolor="white")
    r3 = ax2.bar(sx + bw, b_stat, width=bw, color="#e6b0aa", hatch="//", edgecolor="#922b21", label="Bomber (Naive Static Aim)")

    for bars in (r1, r2, r3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() * 0.5, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.axhline(4.0, color="#2c3e50", ls="--", lw=1.1, alpha=0.7)
    ax2.set_xticks(sx)
    ax2.set_xticklabels([lbl for _, lbl in setups], fontsize=9.0)
    ax2.set_ylabel("Expected Strokes on Par 4 (lower is better)", fontsize=10)
    ax2.set_title("B. Counterfactual Edits: Hazard Impact & Player Adaptation", fontsize=11, fontweight="bold")
    ax2.set_ylim(3.55, max(b_stat) + 0.30)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Fetching & clustering 3-year PGA Tour stats (2024-2026 ESPN public API)...")
    player_df = fetch_pga_3yr_stats(DATA_DIR, seasons=(2024, 2025, 2026), min_rounds_per_season=30)
    cohorts = cluster_pga_cohorts(player_df, seed=42)
    by_id = {c.cohort_id: c for c in cohorts}
    for c in cohorts:
        print(
            f"   {c.display_name:26s} (n={c.n_players:3d}) | DD={c.yards_per_drive:5.1f} yd | FW={c.fw_pct*100:4.1f}% | "
            f"GIR={c.gir_pct*100:4.1f}% | Avg={c.scoring_avg:5.2f} | lat_sig={c.tee_lat_disp_deg:.2f} deg | e.g. {', '.join(c.example_players[:3])}"
        )

    print("\n2. Building canonical Par 3 (188 yd), Par 4 (442 yd), and Par 5 (562 yd) 1-yd rasterized grids...")
    grids = {
        "par3": make_par3_template(yardage=188.0).rasterize(1.0),
        "par4": make_par4_template(yardage=442.0, fairway_width_yd=31.0).rasterize(1.0),
        "par5": make_par5_template(yardage=562.0, fairway_width_yd=33.0).rasterize(1.0),
    }

    print("\n3. Running Bellman DP + Monte Carlo validation across all 6 cohorts on Par 3 / 4 / 5...")
    par_results = {}
    sols_bomber = {}
    sols_prec = {}
    for hk, grid in grids.items():
        par_results[hk] = {}
        print(f"   --- {hk.upper()} ({grid.yardage:.0f} yd) ---")
        for c in cohorts:
            sol = solve_hole_bellman(grid, c, EnvironmentalConditions(), n_mc_rounds=3_000, seed=42)
            r = sol.report
            par_results[hk][c.cohort_id] = asdict(r)
            if c.cohort_id == "tour_bomber":
                sols_bomber[hk] = sol
            elif c.cohort_id == "tour_precision":
                sols_prec[hk] = sol
            print(
                f"     {c.display_name:26s} | Bell={r.bellman_expected_strokes:.3f} (MC={r.mc_expected_strokes:.3f}) | "
                f"Tee={r.tee_decision.club_id:6s} aim_y={r.tee_decision.aim_xy[1]:+5.1f} | "
                f"FW={r.fw_pct*100:4.1f}% | GIR={r.gir_pct*100:4.1f}% | Birdie={r.birdie_pct*100:4.1f}% | Adapt={r.adaptation_value_strokes:+.3f}"
            )

    print("\n4. Running Par 4 Counterfactual Setup Demo (Baseline vs. Pinch+Water+Firm vs. 15mph Crosswind+Rough)...")
    cf_configs = {
        "baseline_par4": (
            make_par4_template(yardage=442.0, fairway_width_yd=31.0, include_right_water=False).rasterize(1.0),
            EnvironmentalConditions(wind_speed_mph=0.0, firmness="tour_medium", rough_severity=1.0),
        ),
        "pinch_water_firm": (
            make_par4_template(yardage=442.0, fairway_width_yd=30.0, pinch_width_yd=22.0, include_right_water=True).rasterize(1.0),
            EnvironmentalConditions(wind_speed_mph=0.0, firmness="firm_major", rough_severity=1.15),
        ),
        "crosswind_major": (
            make_par4_template(yardage=442.0, fairway_width_yd=30.0, include_right_water=True).rasterize(1.0),
            EnvironmentalConditions(wind_speed_mph=15.0, wind_from_deg=90.0, firmness="firm_major", rough_severity=1.35),
        ),
    }
    cf_results = {}
    for sk, (g_cf, cond_cf) in cf_configs.items():
        cf_results[sk] = {}
        for cid in ("tour_bomber", "tour_precision", "tour_balanced_elite", "tour_field_avg", "scratch_amateur"):
            sol = solve_hole_bellman(g_cf, by_id[cid], cond_cf, n_mc_rounds=3_000, seed=42)
            cf_results[sk][cid] = asdict(sol.report)
        b_e = cf_results[sk]["tour_bomber"]["bellman_expected_strokes"]
        p_e = cf_results[sk]["tour_precision"]["bellman_expected_strokes"]
        b_ad = cf_results[sk]["tour_bomber"]["adaptation_value_strokes"]
        b_cl = cf_results[sk]["tour_bomber"]["tee_decision"]["club_id"]
        b_ay = cf_results[sk]["tour_bomber"]["tee_decision"]["aim_xy"][1]
        print(
            f"   [{sk:18s}] Bomber={b_e:.3f} ({b_cl}, aim_y={b_ay:+.1f}, adapt={b_ad:+.3f}) | "
            f"Precision={p_e:.3f} | Gap (Prec - Bomb)={p_e - b_e:+.3f}"
        )

    print("\n5. Rendering figures 01, 02, 03...")
    _plot_fig01_cohorts(player_df, cohorts, FIGURES_DIR / "01_pga_3yr_player_cohorts.png")
    _plot_fig02_hole_maps(grids, sols_bomber, sols_prec, FIGURES_DIR / "02_bellman_hole_value_maps_and_ellipses.png")
    _plot_fig03_validation_and_counterfactual(par_results, cf_results, FIGURES_DIR / "03_par_calibration_and_counterfactual_shifts.png")

    total_s = round(time.perf_counter() - t0, 2)
    payload = {
        "total_runtime_seconds": total_s,
        "pga_3yr_dataset": {
            "seasons": [2024, 2025, 2026],
            "unique_qualified_players": int(len(player_df)),
            "min_rounds_total": 45,
        },
        "cohorts": [asdict(c) for c in cohorts],
        "tour_par_reference_baselines": TOUR_PAR_BASELINES,
        "par_calibration_results": par_results,
        "par4_counterfactual_demo": cf_results,
    }
    (RESULTS_DIR / "part1_calibration_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {total_s}s! Saved results/part1_calibration_benchmark.json and figures 01-03.")


if __name__ == "__main__":
    main()
