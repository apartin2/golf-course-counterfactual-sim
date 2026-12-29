# Golf Course Design & Hole-Level Hazard Counterfactual Simulator (`golf-course-counterfactual-sim`)

A physics-grounded, **Bellman Dynamic Programming** golf hole simulator and counterfactual course-architecture engine calibrated to **3 years of real PGA Tour player data (`2024–2026`, `260` qualified golfers)** plus USGA Scratch Amateur benchmarks.

Move a fairway bunker, pinch a landing zone at `300 yd`, add a water hazard, or dial in a `15 mph` crosswind—and measure not only how scores change, but **how different player archetypes (`Bomber`, `Precision`, `Balanced Elite`, `Short-Game / Grinder`, `Scratch`) rationally adapt their club choice and aim line**.

> **Licensing Notice (Source-Available Non-Commercial):** Free to view, study, and run for personal/academic non-commercial research **with clear attribution to Aaron Partin (`apartin2`)**. Any commercial, enterprise, consulting, tournament-operations, or paid/hosted use by parties other than the repository owner **requires a separate paid commercial license**—see [LICENSE](LICENSE).

---

## Series 8 Roadmap

* **Part 1 (Done):** *3-Year PGA Tour Cohorts, 3D Aerodynamic Shot Dispersion & Bellman DP Optimal Strategy* — Live ESPN 3-season (`2024–2026`) PGA Tour archetype clustering, 3D RK4 drag+Magnus+wind ball-flight lookup, `Shapely` 2D polygons + `1-yard` rasterized canonical Par 3/4/5 templates, Bellman backward-induction value maps `V*(x, y)`, and Par 3/4/5 calibration + hazard/wind counterfactual proof.
* **Part 2 (Done):** *Real OpenStreetMap Tournament Holes & Multi-Objective Pareto Hazard Optimizer* — Live Overpass API importer projecting real PGA Tour holes (`TPC Sawgrass Stadium #17/#10/#16` & `Bethpage Black #18`, bundled offline for CI), interpretable 8-edit **Architect Edit Sweep**, and constrained **NSGA-II** multi-objective Pareto layout optimization balancing bomber neutrality, skill separation, and championship difficulty under non-overlap and playability constraints.
* **Part 3 (Done):** *Interactive Architect Studio (`FastAPI` + HTML5 Canvas)* — Zero-build local web studio (`course-studio` / `uvicorn course_sim.studio_api:app`) for adding, moving, resizing, rotating, and deleting bunkers, water hazards, trees, tee boxes, pins, and entire green complexes on real OSM PGA Tour holes or canonical templates with live Bellman `V*(x,y)` heatmaps, dispersion ellipses, wind/firmness sliders, baseline counterfactual deltas, and a 4-lever quick sweep.

---

## Part 1 Results

### 1. Real 3-Year PGA Tour Player Cohorts (`2024–2026` Qualified Players, `N = 260`, `>= 45` Rounds)

Clustered via K-Means on standardized 3-year round-weighted `(Driving Distance, FW%, GIR%, Sand Save%, Scoring Avg)` from ESPN's public PGA Tour statistics endpoint (with bundled offline calibration in `DEFAULT_OFFLINE_COHORTS` for zero-network CI):

| Cohort Archetype | `n` | Drive (yd) | `FW%` | `GIR%` | Scoring Avg | Tee `σ_lat` (`°`) | Representative Players |
|---|---:|---:|---:|---:|---:|---:|---|
| **TOUR Balanced Elite** | 32 | 309.1 | 64.7% | **70.7%** | **69.50** | 3.09° | Scottie Scheffler, Ben James, Blades Brown |
| **TOUR Bomber** | 94 | **308.5** | 59.2% | 67.5% | 69.90 | 3.48° | Xander Schauffele, Ben Griffin, Harry Hall |
| **TOUR Precision** | 85 | 295.2 | **65.9%** | 67.6% | 70.05 | 3.16° | Collin Morikawa, Russell Henley, Si Woo Kim |
| **TOUR Short-Game / Grinder** | 49 | 302.8 | 57.3% | 64.0% | 71.03 | 3.69° | Taylor Montgomery, S.H. Kim, Thomas Detry |
| **TOUR Field Avg (3-Yr)** | 260 | 303.1 | 61.7% | 67.3% | 70.11 | 3.36° | Qualified 3-year field mean |
| **Scratch Amateur (0 Hdcp)** | — | 265.0 | 55.5% | 56.0% | 73.80 | 4.38° | USGA 0-handicap club reference |

![3-Year Qualified PGA Tour Player Cohorts](figures/01_pga_3yr_player_cohorts.png)

### 2. Bellman DP Value Maps & Par 3 / 4 / 5 Calibration (`3,000` Policy-Conditioned MC Rounds / Cohort)

Each hole is solved via backward-induction Bellman DP (`V*(x, y, lie)`) using exact 25-point 2D Gauss-Hermite quadrature over bivariate Gaussian dispersion ellipses rotated along 3D RK4 aerodynamic flight trajectories (drag, Magnus fade/draw spin axis, wind vector, altitude, and firmness-dependent bounce/roll-out):

| Hole Template | 3-Yr Tour Ref Score (`GIR%`) | Sim `TOUR Field Avg` (`GIR%`) | `Balanced Elite` | `Bomber` | `Precision` | `Scratch Amateur` |
|---|---:|---:|---:|---:|---:|---:|
| **Par 3 (`188 yd`)** | 3.06 (`57%`) | **3.09 (`63%`)** | **3.04** (`67%`) | 3.08 (`65%`) | 3.09 (`65%`) | 3.35 (`52%`) |
| **Par 4 (`442 yd`)** | 4.04 (`66%`) | **4.14 (`69%`)** | **4.05** (`75%`) | 4.11 (`67%`) | 4.14 (`65%`) | 4.47 (`43%`) |
| **Par 5 (`562 yd`)** | 4.64 (`78%`) | **4.85 (`69%`)** | **4.77** (`65%`) | 4.87 (`68%`) | 4.81 (`81%`) | 5.12 (`76%`) |

*Notice the realistic skill spread:* `TOUR Balanced Elite` posts the best score on all three holes (`3.04 / 4.05 / 4.77`), while `Scratch Amateur (0 Hdcp)` trails `TOUR Field Avg` by `+0.26` to `+0.33` strokes/hole (`~+5.2` strokes per 18 holes—matching real PGA Tour vs. scratch differentials).

![Bellman DP Expected-Strokes Contours and Optimal Tee Dispersion Ellipses](figures/02_bellman_hole_value_maps_and_ellipses.png)

### 3. Why Adaptive Bellman Strategy Matters (Par 4 Counterfactual Setup Demo)

Testing two architectural/weather interventions on the `442 yd` Par 4 shows why **static-aim Monte Carlo simulators badly mispredict hazard edits**:

| Par 4 Setup | Bomber (Bellman Adaptive) | Bomber Tee Club & Aim | Bomber (Static Centerline) | Adaptation Value | Precision (Adaptive) | Gap (`Prec − Bomb`) |
|---|---:|---|---:|---:|---:|---:|
| **Baseline (`31 yd` FW, Calm)** | 3.851 | `Driver`, `y = −2.5` | 3.893 | `+0.042` | 3.887 | **`+0.036`** (Bomber edge) |
| **Pinched `22 yd` FW + Right Water + Firm** | 3.927 | **`5W_Hyb`**, `y = +20.3` | 4.153 | **`+0.226`** | 3.929 | **`+0.003`** (**92% neutralized!**) |
| **`15 mph` L→R Crosswind + `1.35×` Rough** | 3.996 | **`3W`**, `y = +38.0` | 4.960 | **`+0.964`** | 4.004 | **`+0.008`** (Near-neutral) |

* **Architect takeaway:** Pinching the `290–325 yd` landing corridor to `22 yd` with right water and firm turf forces the Bomber to club down from `Driver` to `5W_Hyb` and aim `20 yd` left—cutting the Bomber's edge over Precision by **`92%`** (`+0.036 → +0.003` strokes/hole). A naive static-aim simulator would mispredict a `+0.26` stroke penalty on the Bomber instead of the true adaptive `+0.076`!

![Part 1 Calibration and Counterfactual Hazard Strategy Shifts](figures/03_par_calibration_and_counterfactual_shifts.png)

---

## Part 2 Results: Real OpenStreetMap Holes, Edit Sweep & Constrained NSGA-II Pareto Optimization

### 1. Real OpenStreetMap PGA Tour Holes (`osm_import.py`, `© OpenStreetMap contributors, ODbL`)

`course_sim.osm_import` fetches live golf features (`golf=hole`, `fairway`, `green`, `bunker`, `water_hazard`, `natural=water`, `natural=wood`) from Overpass API, projects WGS84 coordinates into local tee-to-green yards, filters adjacent-hole bleed, and protects island greens & pot bunkers from enclosing water polygons. Four real championship holes are bundled offline in `src/course_sim/fixtures/osm_real_holes.json`:

| Real OSM Hole (`OSM Way #`) | Par / Yds | `Balanced Elite` | `Bomber` (`Club`) | `Precision` (`Club`) | `Scratch` | Bomber Edge (`Prec − Bomb`) | Key Behavior |
|---|---:|---:|---:|---:|---:|---:|---|
| **TPC Sawgrass #17 — Calm** (`#902255233`) | 3 / 140 | **2.795** | 2.861 (`9i`) | 2.814 (`PW`) | 3.148 | **`−0.047`** | Precision beats Bomber; `3.1%` vs `8.8%` water |
| **TPC Sawgrass #17 — `15 mph` Wind** | 3 / 140 | **3.019** | 3.120 (`PW`) | 3.032 (`9i`) | 3.358 | **`−0.089`** | `+1.30` stroke adapt gain; `15.6%` Bomber water |
| **TPC Sawgrass #10** (`#902255222`) | 4 / 403 | **3.735** | 3.748 (`3W`) | 3.782 (`5W_Hyb`) | 4.168 | `+0.034` | Both club down below Pete Dye's monster bunker |
| **TPC Sawgrass #16** (`#902255232`) | 5 / 513 | **4.151** | 4.200 (`Driver`) | 4.195 (`3W`) | 4.766 | **`−0.005`** | Dead-neutral risk-reward Par 5; water right |
| **Bethpage Black #18** (`#796936188`) | 4 / 415 | **3.712** | 3.731 (`3W`) | 3.799 (`Driver`) | 4.118 | `+0.068` | 15-bunker gauntlet forces Bomber down to `3W` |

![Real OpenStreetMap PGA Tour Holes with Bellman Optimal Ellipses](figures/04_osm_real_tournament_holes_bellman.png)

### 2. Interpretable Architect Edit Sweep on Real Bethpage Black #18

Sweeping 8 concrete architectural/setup edits on real OSM **Bethpage Black #18** isolates which levers alter scoring difficulty vs. bomber advantage vs. skill separation:

* **`Major Setup (Firm + 1.35× Rough)`:** Slashes Bomber's edge by **`−0.057`** (`+0.068 → +0.011`) while expanding skill separation (`Scratch − Elite`) by **`+0.054`** (`0.407 → 0.461`).
* **`Back Tee (+25 yd)`:** Raises Tour field scoring by **`+0.076`**, forces Bomber down to `5W_Hyb`, cuts Bomber's edge by **`−0.030`**, and boosts skill separation to `0.428`.
* **`Tucked Sunday Pin`:** Adds **`+0.048`** strokes to Tour scoring with **`0.000`** shift in Bomber edge—pure approach difficulty independent of tee strategy.

![Architect Edit Sweep Counterfactuals on Bethpage Black #18](figures/05_architect_edit_sweep_counterfactuals.png)

### 3. Constrained Multi-Objective Pareto Optimizer (`NSGA-II`, 128 Candidates → 72 Feasible → 11 Pareto-Optimal)

Searching 7 continuous architectural controls (two strategic fairway bunkers' `(x, y, rx)`, landing-zone fairway pinch, and tee yardage) under hard **non-overlap (`>= 10 yd`), green clearance (`>= 22 yd`), minimum playable fairway width (`>= 16 yd`), and amateur playability (`Scratch <= Par + 1.15`)** constraints on the `442 yd` Canonical Par 4:

| Design (Full `6-yd` DP + `2,500` MC Verification) | Yardage | Min FW Width | Bomber (`Club`) | Precision (`Club`) | Bomber Edge (`Prec − Bomb`) | Skill Sep (`Scratch − Elite`) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline Canonical Par 4** | 442 yd | 24.5 yd | 3.830 (`3W`) | 3.869 (`5W_Hyb`) | `+0.039` | `0.354` |
| **Pareto Balanced Knee (`#118`, Neutralizer)** | **467 yd** (`+22 yd` tee) | **23.4 yd** | 3.923 (`5W_Hyb`) | 3.921 (`Driver`) | **`−0.002`** (**95% neutralized!**) | **`0.404`** (`+0.050`) |
| **Pareto Max Skill-Separator (`#67`)** | **466 yd** (`+21 yd` tee) | **17.2 yd** | 3.924 (`5W_Hyb`) | 3.917 (`Driver`) | **`−0.007`** | **`0.408`** (`0.447` search) |

![Constrained NSGA-II Pareto Frontier and Baseline vs Optimized Par 4 Layouts](figures/06_pareto_frontier_and_optimized_layouts.png)

---

## Part 3: Interactive Golf Course Architect Studio (`FastAPI` + HTML5 Canvas)

Part 3 wraps the entire Part 1–2 Bellman DP and OpenStreetMap engine in a zero-build, offline-capable **Interactive Architect Studio** (`src/course_sim/studio_api.py` + `src/course_sim/studio/index.html`):

* **Direct Canvas Manipulation (60 FPS vector editing):**
  * **Add Hazards:** Click `+ FW Bunker`, `+ GS Bunker`, `+ Water`, or `+ Trees / OB` and drop hazards anywhere on the hole.
  * **Move, Resize, Rotate, Duplicate, Delete:** Drag **any existing OSM or custom hazard**, the **Tee Box**, the **Pin Flagstick**, or the **entire Green Complex** directly on the canvas; adjust length/width scale & rotation in the live Inspector; press `Del` or use `✕ Delete Hazard` to remove any hazard; full **Undo / Redo** stack and **Export JSON**.
* **Live Counterfactual Intelligence:**
  * Toggle translucent **Bellman DP `V*(x, y)` expected-strokes heatmaps**, **1.5σ dispersion ellipses**, **optimal aim lines**, and a **wind compass** (`0–25 mph`, head/tail/crosswind presets, turf firmness, rough severity, and landing-zone fairway pinch).
  * Lock any hole state with **Set Baseline** to watch live `Δ vs base` KPI cards (`Tour Field E[Strokes]`, `Bomber Edge`, `Skill Separation`, `Min Fairway Width`) and per-cohort club/strategy shifts update in `~1.4–5.9s`, or trigger a **1,500-round Monte Carlo** check or **4-Lever Quick Counterfactual Sweep**.

![Architect Studio Live Edit on Bethpage Black #18 with Bellman Heatmap and 4-Lever Sweep](figures/07_architect_studio_bethpage_live_edit.png)

![Architect Studio on TPC Sawgrass #17 Island Green in 15 mph Crosswind](figures/08_architect_studio_sawgrass17_crosswind.png)

---

## Reproducing & Launching the Studio Locally

```bash
# 1. Create environment and install package + dev + UI studio dependencies
uv venv .venv --python 3.12
uv pip install -e ".[dev,ui]"

# 2. Launch the interactive Golf Course Architect Studio (http://127.0.0.1:8765)
course-studio
# or: uvicorn course_sim.studio_api:app --host 127.0.0.1 --port 8765

# 3. Run all 11 offline unit & integration tests (Part 1 + Part 2 + Part 3 FastAPI Studio)
pytest -v

# 4. Run Part 1 & Part 2 offline/cached benchmarks (regenerates Figures 01-06)
python scripts/run_part1_calibration_benchmark.py
python scripts/run_part2_osm_and_pareto_benchmark.py
```
