"""Part 2 Benchmark: Real OpenStreetMap PGA Tour Holes, Architect Edit Sweep & Constrained NSGA-II Pareto Optimization.

Produces:
- results/part2_osm_pareto_benchmark.json
- figures/04_osm_real_tournament_holes_bellman.png
- figures/05_architect_edit_sweep_counterfactuals.png
- figures/06_pareto_frontier_and_optimized_layouts.png
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse
import numpy as np

from course_sim.cohorts import (
    DEFAULT_OFFLINE_COHORTS,
    cluster_pga_cohorts,
    fetch_pga_3yr_stats,
)
from course_sim.geometry import make_par4_template
from course_sim.osm_import import load_bundled_osm_holes
from course_sim.optimizer import (
    materialize_candidate_layout,
    optimize_hole_pareto,
    run_architect_edit_sweep,
)
from course_sim.physics import EnvironmentalConditions
from course_sim.solver import solve_hole_bellman

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
DATA_DIR = REPO_ROOT / "data"

LIE_CMAP = ListedColormap(
    [
        "#1b3b24",  # 0: trees/OB
        "#1d6fa5",  # 1: water
        "#4c8a3b",  # 2: rough
        "#e8d59b",  # 3: fairway bunker
        "#f3e2ad",  # 4: greenside bunker
        "#77bf4e",  # 5: fairway
        "#b5e878",  # 6: green
    ]
)


def _load_cohorts():
    cache_csv = DATA_DIR / "pga_3yr_2024_2026_espn.csv"
    if cache_csv.exists():
        df = fetch_pga_3yr_stats(cache_path=cache_csv)
        clist = cluster_pga_cohorts(df)
    else:
        clist = list(DEFAULT_OFFLINE_COHORTS)
    return {c.cohort_id: c for c in clist}


def _draw_ellipse_1sigma(ax, mean_xy, sig_long, sig_lat, color, label, linestyle="-"):
    # 1.5-sigma ellipse covers ~68% bivariate probability mass
    e = Ellipse(
        xy=mean_xy,
        width=2.0 * 1.5 * sig_long,
        height=2.0 * 1.5 * sig_lat,
        edgecolor=color,
        facecolor=color,
        alpha=0.20,
        linewidth=2.0,
        linestyle=linestyle,
        zorder=6,
    )
    ax.add_patch(e)
    ax.add_patch(
        Ellipse(
            xy=mean_xy,
            width=2.0 * 1.5 * sig_long,
            height=2.0 * 1.5 * sig_lat,
            edgecolor=color,
            facecolor="none",
            linewidth=2.0,
            linestyle=linestyle,
            zorder=7,
            label=label,
        )
    )
    ax.scatter([mean_xy[0]], [mean_xy[1]], c=color, s=36, edgecolors="white", linewidths=0.8, zorder=8)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cohorts_all = _load_cohorts()
    key_cohorts = {
        "tour_balanced_elite": cohorts_all["tour_balanced_elite"],
        "tour_bomber": cohorts_all["tour_bomber"],
        "tour_precision": cohorts_all["tour_precision"],
        "scratch_amateur": cohorts_all["scratch_amateur"],
    }

    # ------------------------------------------------------------------
    # Experiment A: 4 Real OpenStreetMap PGA Tour Championship Holes
    # ------------------------------------------------------------------
    print("[1/3] Evaluating 4 real OpenStreetMap PGA Tour holes...")
    osm_holes = load_bundled_osm_holes()
    osm_order = ["tpc_sawgrass_17", "tpc_sawgrass_10", "tpc_sawgrass_16", "bethpage_black_18"]
    osm_results: dict[str, dict] = {}
    osm_solutions: dict[str, dict] = {}

    for hid in osm_order:
        lay = osm_holes[hid]
        grid = lay.rasterize(resolution_yd=1.0)
        osm_solutions[hid] = {}
        coh_out = {}
        for cid, coh in key_cohorts.items():
            sol = solve_hole_bellman(
                grid,
                coh,
                conditions=EnvironmentalConditions(),
                coarse_step_yd=6.0,
                n_mc_rounds=2_500,
                seed=101,
            )
            osm_solutions[hid][cid] = sol
            r = sol.report
            coh_out[cid] = {
                "bellman_ev": r.bellman_expected_strokes,
                "static_ev": r.static_expected_strokes,
                "adaptation_gain": r.adaptation_value_strokes,
                "mc_ev": r.mc_expected_strokes,
                "fw_pct": r.fw_pct,
                "gir_pct": r.gir_pct,
                "bunker_pct": r.bunker_pct,
                "water_pct": r.water_pct,
                "birdie_pct": r.birdie_pct,
                "double_plus_pct": r.double_plus_pct,
                "tee_club": r.tee_decision.club_id,
                "aim_xy": list(r.tee_decision.aim_xy),
                "mean_landing_xy": list(r.tee_decision.mean_landing_xy),
            }
        # Extra wind stress test on TPC Sawgrass #17 Island Green (15 mph L->R wind)
        extra_wind = {}
        if hid == "tpc_sawgrass_17":
            w_cond = EnvironmentalConditions(wind_speed_mph=15.0, wind_from_deg=90.0)
            for cid in ("tour_balanced_elite", "tour_bomber", "tour_precision", "scratch_amateur"):
                sol_w = solve_hole_bellman(grid, key_cohorts[cid], conditions=w_cond, coarse_step_yd=6.0, n_mc_rounds=2_500, seed=107)
                rw = sol_w.report
                extra_wind[cid] = {
                    "bellman_ev": rw.bellman_expected_strokes,
                    "static_ev": rw.static_expected_strokes,
                    "adaptation_gain": rw.adaptation_value_strokes,
                    "mc_ev": rw.mc_expected_strokes,
                    "gir_pct": rw.gir_pct,
                    "water_pct": rw.water_pct,
                    "double_plus_pct": rw.double_plus_pct,
                    "tee_club": rw.tee_decision.club_id,
                }
        osm_results[hid] = {
            "name": lay.name,
            "par": lay.par,
            "yardage": round(lay.yardage, 1),
            "osm_way_id": lay.metadata.get("osm_hole_way_id"),
            "n_fw_bunkers": len(lay.fairway_bunkers),
            "n_gs_bunkers": len(lay.greenside_bunkers),
            "n_water_hazards": len(lay.water_hazards),
            "cohorts": coh_out,
            "wind_15mph_stress": extra_wind,
        }
        b_ev = coh_out["tour_bomber"]["bellman_ev"]
        p_ev = coh_out["tour_precision"]["bellman_ev"]
        e_ev = coh_out["tour_balanced_elite"]["bellman_ev"]
        s_ev = coh_out["scratch_amateur"]["bellman_ev"]
        print(
            f"  {lay.name}: Elite={e_ev:.3f}, Bomber={b_ev:.3f} ({coh_out['tour_bomber']['tee_club']}), "
            f"Prec={p_ev:.3f} ({coh_out['tour_precision']['tee_club']}), Scratch={s_ev:.3f}, "
            f"BomberEdge={p_ev - b_ev:+.3f}"
        )

    # ------------------------------------------------------------------
    # Figure 04: 4 Real OSM PGA Tour Holes + Bellman Optimal Ellipses
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), dpi=160)
    for ax, hid in zip(axes.flat, osm_order):
        lay = osm_holes[hid]
        grid = lay.rasterize(resolution_yd=1.0)
        extent = [grid.x_min, grid.x_min + grid.shape[1] - 1, grid.y_min, grid.y_min + grid.shape[0] - 1]
        ax.imshow(grid.lie_grid, origin="lower", extent=extent, cmap=LIE_CMAP, vmin=0, vmax=6, aspect="equal")
        ax.scatter([lay.tee_xy[0]], [lay.tee_xy[1]], c="white", edgecolors="black", s=70, zorder=9)
        ax.scatter([lay.pin_xy[0]], [lay.pin_xy[1]], c="#d90429", marker="^", edgecolors="black", s=85, zorder=9)

        sol_b = osm_solutions[hid]["tour_bomber"]
        sol_p = osm_solutions[hid]["tour_precision"]
        tb = sol_b.report.tee_decision
        tp = sol_p.report.tee_decision

        _draw_ellipse_1sigma(
            ax,
            tb.mean_landing_xy,
            tb.sigma_long_yd,
            tb.sigma_lat_yd,
            color="#d90429",
            label=f"Bomber: {tb.club_id} (E={tb.expected_strokes:.2f})",
            linestyle="-",
        )
        _draw_ellipse_1sigma(
            ax,
            tp.mean_landing_xy,
            tp.sigma_long_yd,
            tp.sigma_lat_yd,
            color="#1d4ed8",
            label=f"Precision: {tp.club_id} (E={tp.expected_strokes:.2f})",
            linestyle="--",
        )

        # Metrics callout box
        r_e = osm_solutions[hid]["tour_balanced_elite"].report
        r_s = osm_solutions[hid]["scratch_amateur"].report
        edge = tp.expected_strokes - tb.expected_strokes
        txt = (
            f"Elite: {r_e.bellman_expected_strokes:.2f} | Scratch: {r_s.bellman_expected_strokes:.2f}\n"
            f"Bomber Edge: {edge:+.3f} | Water(B/P): {100*tb.water_prob:.1f}%/{100*tp.water_prob:.1f}%"
        )
        ax.text(
            0.02,
            0.96,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#334155", alpha=0.92),
            zorder=10,
        )
        ax.set_title(
            f"{lay.name} — Par {lay.par}, {lay.yardage:.0f} yd (OSM way #{lay.metadata.get('osm_hole_way_id')})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Downrange (yd)")
        ax.set_ylabel("Lateral (yd, +L / -R)")
        ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Real OpenStreetMap PGA Tour Holes: Bellman DP Optimal Tee Strategy & 1.5-Sigma Dispersion Ellipses",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "Geometry source: OpenStreetMap Overpass API (© OpenStreetMap contributors, ODbL) | Calm tour conditions, 3-yr PGA Tour cohorts (2024-2026).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.965])
    fig.savefig(FIGURES_DIR / "04_osm_real_tournament_holes_bellman.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Experiment B: Architect Edit Sweep on Bethpage Black #18 (Real OSM)
    # ------------------------------------------------------------------
    print("[2/3] Running 8-edit Architect Edit Sweep on Bethpage Black #18...")
    bethpage_18 = osm_holes["bethpage_black_18"]
    sweep_results = run_architect_edit_sweep(
        bethpage_18,
        cohorts=key_cohorts,
        coarse_step_yd=6.0,
        n_mc_rounds=2_000,
        seed=202,
    )
    sweep_json = []
    for res in sweep_results:
        print(
            f"  {res.edit_id:22s}: Field={res.field_mean_strokes:.3f} ({res.delta_field_strokes:+.3f}), "
            f"BomberEdge={res.bomber_edge_strokes:+.3f} ({res.delta_bomber_edge:+.3f}), "
            f"SkillSep={res.skill_separation_strokes:.3f}, Clubs(B/P)={res.bomber_club}/{res.precision_club}"
        )
        sweep_json.append(
            {
                "edit_id": res.edit_id,
                "label": res.label,
                "description": res.description,
                "yardage": res.yardage,
                "min_landing_fw_width_yd": res.min_landing_fw_width_yd,
                "field_mean_strokes": res.field_mean_strokes,
                "delta_field_strokes": res.delta_field_strokes,
                "bomber_edge_strokes": res.bomber_edge_strokes,
                "delta_bomber_edge": res.delta_bomber_edge,
                "skill_separation_strokes": res.skill_separation_strokes,
                "delta_skill_separation": res.delta_skill_separation,
                "bomber_club": res.bomber_club,
                "precision_club": res.precision_club,
                "strategic_variety": res.strategic_variety,
                "bomber_fw_pct": res.cohort_reports["tour_bomber"].fw_pct,
                "precision_fw_pct": res.cohort_reports["tour_precision"].fw_pct,
                "bomber_bunker_pct": res.cohort_reports["tour_bomber"].bunker_pct,
                "precision_bunker_pct": res.cohort_reports["tour_precision"].bunker_pct,
                "scratch_ev": res.cohort_reports["scratch_amateur"].bellman_expected_strokes,
                "elite_ev": res.cohort_reports["tour_balanced_elite"].bellman_expected_strokes,
            }
        )

    # Figure 05: Architect Edit Sweep Counterfactuals
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})
    non_base = sweep_results[1:]
    labels = [r.label for r in non_base][::-1]
    d_field = [r.delta_field_strokes for r in non_base][::-1]
    d_edge = [r.delta_bomber_edge for r in non_base][::-1]
    y_pos = np.arange(len(labels))

    h = 0.36
    bars1 = ax1.barh(y_pos + h / 2, d_field, height=h, color="#0f766e", alpha=0.88, label="Delta Tour Field E[Strokes]")
    bars2 = ax1.barh(y_pos - h / 2, d_edge, height=h, color="#dc2626", alpha=0.88, label="Delta Bomber Edge (Prec - Bomber)")
    ax1.axvline(0.0, color="#0f172a", linewidth=1.1)
    for b, val in zip(bars1, d_field):
        ax1.text(val + (0.004 if val >= 0 else -0.004), b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.2, color="#0f766e", fontweight="bold")
    for b, val in zip(bars2, d_edge):
        ax1.text(val + (0.004 if val >= 0 else -0.004), b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.2, color="#b91c1c", fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.set_xlabel("Counterfactual Shift vs. Baseline Bethpage Black #18 (strokes / hole)")
    ax1.set_title("A. Scoring Difficulty vs. Bomber Advantage Shifts", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.6)
    ax1.set_xlim(min(min(d_field), min(d_edge)) - 0.055, max(max(d_field), max(d_edge)) + 0.065)

    # Panel B: Cohort expected strokes & club shifts across all 8 designs
    all_labels = [r.label for r in sweep_results]
    x_idx = np.arange(len(all_labels))
    elite_s = [r.cohort_reports["tour_balanced_elite"].bellman_expected_strokes for r in sweep_results]
    bomber_s = [r.cohort_reports["tour_bomber"].bellman_expected_strokes for r in sweep_results]
    prec_s = [r.cohort_reports["tour_precision"].bellman_expected_strokes for r in sweep_results]
    scratch_s = [r.cohort_reports["scratch_amateur"].bellman_expected_strokes for r in sweep_results]

    ax2.plot(x_idx, scratch_s, marker="s", color="#64748b", linewidth=2.0, label="Scratch Amateur")
    ax2.plot(x_idx, prec_s, marker="^", color="#1d4ed8", linewidth=2.1, label="TOUR Precision")
    ax2.plot(x_idx, bomber_s, marker="o", color="#dc2626", linewidth=2.1, label="TOUR Bomber")
    ax2.plot(x_idx, elite_s, marker="D", color="#059669", linewidth=2.0, label="TOUR Balanced Elite")
    for i, r in enumerate(sweep_results):
        club_tag = f"B:{r.bomber_club}\nP:{r.precision_club}"
        ax2.annotate(
            club_tag,
            (i, min(bomber_s[i], elite_s[i]) - 0.025),
            ha="center",
            va="top",
            fontsize=7.0,
            color="#334155",
        )
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(all_labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Bellman Optimal Expected Strokes")
    ax2.set_title("B. Cohort Scoring Separation & Optimal Tee Club Adaptation", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.set_ylim(min(elite_s) - 0.14, max(scratch_s) + 0.08)
    ax2.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Architect Edit Sweep on Real OpenStreetMap Bethpage Black #18 (Par 4, 415 yd, 15 Fairway Bunkers)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIGURES_DIR / "05_architect_edit_sweep_counterfactuals.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Experiment C: Constrained Multi-Objective Pareto Optimizer (NSGA-II)
    # ------------------------------------------------------------------
    print("[3/3] Running Constrained NSGA-II Pareto Optimizer on Canonical Par 4...")
    base_par4 = make_par4_template(yardage=442.0, fairway_width_yd=31.0, include_right_water=False)
    pareto_res = optimize_hole_pareto(
        base_layout=base_par4,
        cohorts=key_cohorts,
        target_score=4.05,
        conditions=EnvironmentalConditions(),
        pop_size=16,
        n_generations=7,
        coarse_step_yd=9.0,
        verify_mc_rounds=2_500,
        seed=303,
    )
    print(
        f"  NSGA-II complete: {pareto_res.n_evaluations} evals, {pareto_res.n_feasible} feasible, "
        f"{len(pareto_res.pareto_frontier)} Pareto-optimal designs."
    )
    b0 = pareto_res.baseline_design
    print(
        f"  Baseline : Field={b0.field_expected_strokes:.3f}, |BomberBias|={b0.bomber_bias_abs:.4f} "
        f"(edge={b0.bomber_edge_signed:+.4f}), SkillSep={b0.skill_separation:.3f}, Clubs(B/P)={b0.bomber_club}/{b0.precision_club}"
    )
    for k_name, d in pareto_res.recommended_designs.items():
        print(
            f"  {k_name:16s} (#{d.design_id:3d}): Field={d.field_expected_strokes:.3f}, "
            f"|BomberBias|={d.bomber_bias_abs:.4f} (edge={d.bomber_edge_signed:+.4f}), "
            f"SkillSep={d.skill_separation:.3f}, FW_min={d.min_landing_fw_width_yd:.1f}yd, "
            f"TeeShift={d.params.tee_shift_yd:+.1f}yd, Clubs(B/P)={d.bomber_club}/{d.precision_club}"
        )

    # Figure 06: Pareto Frontier + Baseline vs. Optimized Balanced Knee Course Maps
    fig = plt.figure(figsize=(16, 6.2), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0])
    ax_p = fig.add_subplot(gs[0, 0])
    ax_base = fig.add_subplot(gs[0, 1])
    ax_opt = fig.add_subplot(gs[0, 2])

    feas = [d for d in pareto_res.all_designs if d.feasible]
    infeas = [d for d in pareto_res.all_designs if not d.feasible]
    if infeas:
        ax_p.scatter(
            [d.bomber_bias_abs for d in infeas],
            [d.skill_separation for d in infeas],
            c="#cbd5e1",
            marker="x",
            s=28,
            alpha=0.75,
            label=f"Infeasible ({len(infeas)})",
            zorder=2,
        )
    sc = ax_p.scatter(
        [d.bomber_bias_abs for d in feas],
        [d.skill_separation for d in feas],
        c=[d.field_expected_strokes for d in feas],
        cmap="viridis",
        s=38,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.4,
        label=f"Feasible ({len(feas)})",
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax_p, pad=0.02, shrink=0.88)
    cbar.set_label("Tour Field E[Strokes] (target=4.05)", fontsize=8.5)

    pf = sorted(pareto_res.pareto_frontier, key=lambda d: (d.bomber_bias_abs, -d.skill_separation))
    if pf:
        # Plot all 3-objective Pareto-optimal designs
        ax_p.scatter(
            [d.bomber_bias_abs for d in pf],
            [d.skill_separation for d in pf],
            facecolors="#ef4444",
            edgecolors="#7f1d1d",
            s=58,
            linewidths=1.1,
            label=f"3-Obj Pareto Frontier ({len(pf)})",
            zorder=5,
        )
        # Clean monotonic 2D upper-left envelope connecting non-dominated (bias, skill_sep) points
        env_2d = []
        best_sep = -1e9
        for d in pf:
            if d.skill_separation > best_sep + 1e-6:
                env_2d.append(d)
                best_sep = d.skill_separation
        if len(env_2d) >= 2:
            ax_p.plot(
                [d.bomber_bias_abs for d in env_2d],
                [d.skill_separation for d in env_2d],
                color="#dc2626",
                linewidth=2.0,
                linestyle="--",
                zorder=4,
            )
    ax_p.scatter(
        [b0.bomber_bias_abs],
        [b0.skill_separation],
        c="#f59e0b",
        marker="*",
        s=230,
        edgecolors="black",
        linewidths=0.9,
        label="Baseline Par 4",
        zorder=7,
    )
    knee = pareto_res.recommended_designs["balanced_knee"]
    ssep = pareto_res.recommended_designs["skill_separator"]
    ax_p.scatter(
        [knee.bomber_bias_abs],
        [knee.skill_separation],
        c="#dc2626",
        marker="D",
        s=115,
        edgecolors="black",
        linewidths=1.0,
        label=f"Balanced Knee (#{knee.design_id})",
        zorder=8,
    )
    ax_p.annotate(
        f"Baseline Par 4\n(Bias {b0.bomber_bias_abs:.3f}, Sep {b0.skill_separation:.2f})",
        (b0.bomber_bias_abs, b0.skill_separation),
        xytext=(b0.bomber_bias_abs + 0.005, b0.skill_separation - 0.028),
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color="#b45309",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#f59e0b", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.1),
        zorder=9,
    )
    ax_p.annotate(
        f"Balanced Knee #{knee.design_id}\n(Bias {knee.bomber_bias_abs:.3f}, Sep {knee.skill_separation:.2f})",
        (knee.bomber_bias_abs, knee.skill_separation),
        xytext=(0.019, 0.402),
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#dc2626", alpha=0.90),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
        zorder=9,
    )
    ax_p.annotate(
        f"Max Skill-Sep #{ssep.design_id}\n(Bias {ssep.bomber_bias_abs:.3f}, Sep {ssep.skill_separation:.2f})",
        (ssep.bomber_bias_abs, ssep.skill_separation),
        xytext=(0.021, 0.460),
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#991b1b", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
        zorder=9,
    )
    ax_p.set_ylim(0.285, 0.485)
    ax_p.set_xlabel("|E[Precision] - E[Bomber]| Bias (strokes, lower = fairer)")
    ax_p.set_ylabel("Skill Separation: E[Scratch] - E[Elite] (higher = better)")
    ax_p.set_title("A. Constrained NSGA-II Pareto Trade-Off Frontier", fontsize=10.8, fontweight="bold")
    ax_p.grid(True, linestyle=":", alpha=0.5)
    ax_p.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Panel B & C: Baseline vs. Balanced Knee Course Maps with Bellman Ellipses
    pinch_win = (254.0, 330.0)
    knee_lay = materialize_candidate_layout(base_par4, knee.params, design_id=knee.design_id, x_pinch_window=pinch_win)
    for ax_m, lay_m, des_m, title_m in [
        (ax_base, base_par4, b0, "B. Baseline Par 4 (442 yd)"),
        (ax_opt, knee_lay, knee, f"C. Pareto Balanced Knee #{knee.design_id} ({knee_lay.yardage:.0f} yd)"),
    ]:
        g_m = lay_m.rasterize(resolution_yd=1.0)
        ext = [g_m.x_min, g_m.x_min + g_m.shape[1] - 1, g_m.y_min, g_m.y_min + g_m.shape[0] - 1]
        ax_m.imshow(g_m.lie_grid, origin="lower", extent=ext, cmap=LIE_CMAP, vmin=0, vmax=6, aspect="auto")
        ax_m.scatter([lay_m.tee_xy[0]], [lay_m.tee_xy[1]], c="white", edgecolors="black", s=65, zorder=9)
        ax_m.scatter([lay_m.pin_xy[0]], [lay_m.pin_xy[1]], c="#d90429", marker="^", edgecolors="black", s=80, zorder=9)

        rb = des_m.verified_reports["tour_bomber"]
        rp = des_m.verified_reports["tour_precision"]
        _draw_ellipse_1sigma(
            ax_m,
            rb.tee_decision.mean_landing_xy,
            rb.tee_decision.sigma_long_yd,
            rb.tee_decision.sigma_lat_yd,
            color="#d90429",
            label=f"Bomber: {rb.tee_decision.club_id} (E={rb.bellman_expected_strokes:.2f})",
            linestyle="-",
        )
        _draw_ellipse_1sigma(
            ax_m,
            rp.tee_decision.mean_landing_xy,
            rp.tee_decision.sigma_long_yd,
            rp.tee_decision.sigma_lat_yd,
            color="#1d4ed8",
            label=f"Precision: {rp.tee_decision.club_id} (E={rp.bellman_expected_strokes:.2f})",
            linestyle="--",
        )
        re_v = des_m.verified_reports["tour_balanced_elite"]
        rs_v = des_m.verified_reports["scratch_amateur"]
        edge_v = rp.bellman_expected_strokes - rb.bellman_expected_strokes
        sep_v = rs_v.bellman_expected_strokes - re_v.bellman_expected_strokes
        ax_m.text(
            0.03,
            0.96,
            f"Field E={des_m.field_expected_strokes:.3f} | Bomber Edge={edge_v:+.3f}\n"
            f"Skill Sep={sep_v:.3f} | Min FW={des_m.min_landing_fw_width_yd:.1f} yd",
            transform=ax_m.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#334155", alpha=0.92),
            zorder=10,
        )
        ax_m.set_title(title_m, fontsize=10.8, fontweight="bold")
        ax_m.set_xlabel("Downrange (yd)")
        ax_m.set_ylabel("Lateral (yd, +L / -R)")
        ax_m.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        f"Constrained Multi-Objective Pareto Renovation (NSGA-II, {pareto_res.n_evaluations} Candidates, Non-Overlap & Playability Constraints)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIGURES_DIR / "06_pareto_frontier_and_optimized_layouts.png", bbox_inches="tight")
    plt.close(fig)

    # Save structured JSON artifact
    def _ser_design(d):
        v_out = {}
        for cid, r in d.verified_reports.items():
            v_out[cid] = {
                "bellman_ev": r.bellman_expected_strokes,
                "mc_ev": r.mc_expected_strokes,
                "fw_pct": r.fw_pct,
                "gir_pct": r.gir_pct,
                "bunker_pct": r.bunker_pct,
                "tee_club": r.tee_decision.club_id,
                "aim_y": r.tee_decision.aim_xy[1],
            }
        return {
            "design_id": d.design_id,
            "params": {
                "bunker_a_x": round(d.params.bunker_a_x, 1),
                "bunker_a_y": round(d.params.bunker_a_y, 1),
                "bunker_a_rx": round(d.params.bunker_a_rx, 1),
                "bunker_b_x": round(d.params.bunker_b_x, 1),
                "bunker_b_y": round(d.params.bunker_b_y, 1),
                "pinch_factor": round(d.params.pinch_factor, 3),
                "tee_shift_yd": round(d.params.tee_shift_yd, 1),
            },
            "bomber_bias_abs": d.bomber_bias_abs,
            "bomber_edge_signed": d.bomber_edge_signed,
            "skill_separation": d.skill_separation,
            "field_expected_strokes": d.field_expected_strokes,
            "target_score_error": d.target_score_error,
            "min_landing_fw_width_yd": d.min_landing_fw_width_yd,
            "precision_penalty_rate": d.precision_penalty_rate,
            "scratch_over_par": d.scratch_over_par,
            "bomber_club": d.bomber_club,
            "precision_club": d.precision_club,
            "strategic_variety": d.strategic_variety,
            "feasible": d.feasible,
            "verified_reports": v_out,
        }

    out_json = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "osm_real_holes": osm_results,
        "architect_edit_sweep_bethpage_18": sweep_json,
        "pareto_optimization_canonical_par4": {
            "target_score": pareto_res.target_score,
            "n_generations": pareto_res.n_generations,
            "pop_size": pareto_res.pop_size,
            "n_evaluations": pareto_res.n_evaluations,
            "n_feasible": pareto_res.n_feasible,
            "n_pareto_optimal": len(pareto_res.pareto_frontier),
            "baseline": _ser_design(pareto_res.baseline_design),
            "recommended": {k: _ser_design(v) for k, v in pareto_res.recommended_designs.items()},
            "frontier_summary": [
                {
                    "design_id": d.design_id,
                    "bomber_bias_abs": d.bomber_bias_abs,
                    "bomber_edge_signed": d.bomber_edge_signed,
                    "skill_separation": d.skill_separation,
                    "field_expected_strokes": d.field_expected_strokes,
                    "bomber_club": d.bomber_club,
                    "precision_club": d.precision_club,
                }
                for d in pareto_res.pareto_frontier
            ],
        },
    }
    out_path = RESULTS_DIR / "part2_osm_pareto_benchmark.json"
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"Done in {out_json['runtime_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
