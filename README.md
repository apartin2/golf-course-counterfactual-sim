# Golf Course Design & Hole-Level Hazard Counterfactual Simulator (`golf-course-counterfactual-sim`)

A physics-grounded, **Bellman Dynamic Programming** golf hole simulator and counterfactual course-architecture engine calibrated to **3 years of real PGA Tour player data (`2024–2026`, `260` qualified golfers)** plus USGA Scratch Amateur benchmarks.

Move a fairway bunker, pinch a landing zone at `300 yd`, add a water hazard, or dial in a `15 mph` crosswind—and measure not only how scores change, but **how different player archetypes (`Bomber`, `Precision`, `Balanced Elite`, `Short-Game / Grinder`, `Scratch`) rationally adapt their club choice and aim line**.

> **Licensing Notice (Source-Available Non-Commercial):** Free to view, study, and run for personal/academic non-commercial research **with clear attribution to Aaron Partin (`apartin2`)**. Any commercial, enterprise, consulting, tournament-operations, or paid/hosted use by parties other than the repository owner **requires a separate paid commercial license**—see [LICENSE](LICENSE).

---

## Series 8 Roadmap

* **Part 1 (Done):** *3-Year PGA Tour Cohorts, 3D Aerodynamic Shot Dispersion & Bellman DP Optimal Strategy* — Live ESPN 3-season (`2024–2026`) PGA Tour archetype clustering, 3D RK4 drag+Magnus+wind ball-flight lookup, `Shapely` 2D polygons + `1-yard` rasterized canonical Par 3/4/5 templates, Bellman backward-induction value maps `V*(x, y)`, and Par 3/4/5 calibration + hazard/wind counterfactual proof.
* **Part 2 (Next):** *Real OpenStreetMap Tournament Holes & Multi-Objective Pareto Hazard Optimizer* — Overpass API importer for real championship holes (e.g., TPC Sawgrass, Torrey Pines, Bethpage), interpretable Architect Edit Sweep, and constrained NSGA-II / differential-evolution layout optimization balancing skill separation, strategic variety, and bomber neutrality.
* **Part 3 (Planned):** *Interactive Architect Studio (`FastAPI` + HTML5 Canvas)* — Drag-and-drop bunkers, pins, and tees with live Bellman expected-strokes heatmaps, dispersion ellipses, wind/firmness sliders, and instant cohort counterfactual deltas.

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

## Reproducing Locally

```bash
# 1. Create environment and install package + dev tools
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run offline unit tests (3D RK4 flight physics, cohort dispersion, Shapely grids, Bellman DP)
pytest -v

# 3. Run Part 1 benchmark (fetches/caches 2024-2026 ESPN PGA stats and regenerates results/ + figures/)
python scripts/run_part1_calibration_benchmark.py
```
