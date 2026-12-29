"""Offline tests for Part 3 FastAPI Architect Studio (endpoints, live edits, counterfactual deltas)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from course_sim.studio_api import app

client = TestClient(app)


def test_studio_index_and_presets_endpoints():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Golf Course Architect Studio" in resp.text
    assert "holeCanvas" in resp.text

    p_resp = client.get("/api/presets")
    assert p_resp.status_code == 200
    presets = p_resp.json()["presets"]
    ids = {p["hole_id"] for p in presets}
    assert {"tpc_sawgrass_17", "bethpage_black_18", "tpc_sawgrass_10", "tpc_sawgrass_16", "canonical_par4_442"} <= ids


def test_studio_simulate_add_move_delete_hazards_and_tee_pin():
    # 1. Load real OSM Bethpage Black #18
    scene_resp = client.get("/api/preset/bethpage_black_18")
    assert scene_resp.status_code == 200
    scene = scene_resp.json()["scene"]
    orig_n_haz = len(scene["hazards"])
    assert orig_n_haz >= 10

    # Baseline fast Bellman DP simulation
    base_sim = client.post(
        "/api/simulate",
        json={"scene": scene, "fast_mode": True, "heatmap_cohort": "tour_bomber"},
    )
    assert base_sim.status_code == 200
    base_data = base_sim.json()
    assert base_data["solve_ms"] > 0
    assert len(base_data["heatmap"]["values"]) > 5
    assert {"tour_balanced_elite", "tour_bomber", "tour_precision", "scratch_amateur"} <= set(base_data["cohorts"].keys())

    # 2. Mutate scene: move tee back +20 yd, add water hazard right, remove 1 existing bunker, move pin
    edited = dict(scene)
    edited["tee_xy"] = [scene["tee_xy"][0] - 20.0, scene["tee_xy"][1]]
    edited["pin_xy"] = [scene["green_center_xy"][0] + 4.0, scene["green_center_xy"][1] - 4.0]
    hazards = list(scene["hazards"])
    # Delete first fairway bunker
    first_fwb_idx = next(i for i, h in enumerate(hazards) if h["kind"] == "fairway_bunker")
    hazards.pop(first_fwb_idx)
    # Move another bunker slightly
    hazards[0] = dict(hazards[0], dx=5.0, dy=-3.0, scale_x=1.2)
    # Add a custom water hazard
    hazards.append(
        {
            "id": "custom_water_1",
            "kind": "water",
            "shape": "ellipse",
            "coords": None,
            "cx": 295.0,
            "cy": -22.0,
            "rx": 28.0,
            "ry": 10.0,
            "angle_deg": 0.0,
            "dx": 0.0,
            "dy": 0.0,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "rot_deg": 0.0,
        }
    )
    edited["hazards"] = hazards
    edited["pinch_factor"] = 0.85

    edit_sim = client.post(
        "/api/simulate",
        json={
            "scene": edited,
            "conditions": {"wind_speed_mph": 12.0, "wind_from_deg": 90.0, "firmness": "firm_major", "rough_severity": 1.2},
            "fast_mode": True,
            "heatmap_cohort": "tour_bomber",
        },
    )
    assert edit_sim.status_code == 200
    edit_data = edit_sim.json()
    assert edit_data["hole_summary"]["yardage"] > base_data["hole_summary"]["yardage"] + 15.0
    assert edit_data["hole_summary"]["n_water_hazards"] == base_data["hole_summary"]["n_water_hazards"] + 1
    assert edit_data["hole_summary"]["n_fw_bunkers"] == base_data["hole_summary"]["n_fw_bunkers"] - 1


def test_studio_quick_sweep_endpoint():
    scene = client.get("/api/preset/canonical_par4_442").json()["scene"]
    resp = client.post("/api/quick_sweep", json={"scene": scene, "fast_mode": True})
    assert resp.status_code == 200
    edits = resp.json()["edits"]
    assert len(edits) == 5
    assert edits[0]["edit_id"] == "baseline"
    assert edits[0]["delta_field_strokes"] == 0.0
