"""FYM-M7b: unit tests for the M7 game re-bench inventory, canon-map dedup and table gate logic.

Synthetic data only (no game repo, no meshes, no CLI runs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

INV = pytest.importorskip("m7_inventory_v01")
M7 = pytest.importorskip("m7_run_v01")
TAB = pytest.importorskip("m7_table_v01")

TIME_LOG = """\tCommand being timed: "fymesher run"
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02.50
\tMaximum resident set size (kbytes): 123456
\tExit status: 0
"""


def test_parse_elapsed_seconds_forms():
    assert INV.parse_elapsed_seconds("1:02.50") == 62.5
    assert INV.parse_elapsed_seconds("1:00:01") == 3601.0
    assert INV.parse_elapsed_seconds("7.25") == 7.25
    assert INV.parse_elapsed_seconds("x:y") is None


def test_parse_time_log(tmp_path):
    p = tmp_path / "arm.time"
    assert INV.parse_time_log(p)["time_log_present"] is False
    p.write_text(TIME_LOG)
    t = INV.parse_time_log(p)
    assert (t["rc"], t["wall_s"], t["peak_kb"], t["time_log_present"]) == (0, 62.5, 123456, True)


def _write_cell(root: Path, short: str, slug: str, lod: int, tris: int, budget: int, sha: str) -> None:
    d = root / "geo" / short / slug / f"L{lod}"
    d.mkdir(parents=True)
    (d / "out.glb").write_bytes(b"glb")
    (d / "arm.time").write_text(TIME_LOG)
    (d / "_meta.json").write_text(json.dumps({
        "arm": slug, "status": "ok", "rc": 0, "tris": tris, "budget": budget,
        "at_budget": tris <= 1.02 * budget, "mesh_sha256": sha, "glb": str(d / "out.glb"),
    }))


def test_collect_inventory_counts_present_scored_missing(tmp_path):
    short = "barrel"
    b0 = int(INV.EV.PROPS[short]["budgets"][0])
    _write_cell(tmp_path, short, "game_qem_balanced", 0, b0, b0, "aa")
    _write_cell(tmp_path, short, "builtin_decimate", 0, b0 * 3, b0, "bb")
    (tmp_path / "geo" / short / "_canon_map.json").write_text(json.dumps({"m7_game_qem_balanced_L0": "m7_game_qem_balanced_L0"}))
    sdir = tmp_path / "score" / short
    sdir.mkdir(parents=True)
    (sdir / "score_merged.json").write_text(json.dumps({"items": {
        "m7_game_qem_balanced_L0": {"s1_iou_mean": 0.99, "c_mad_flt": 0.04, "b_f1": 0.7}}}))
    slugs = ["game_qem_balanced", "builtin_decimate", "route_k3"]
    inv = INV.collect_inventory(tmp_path, slugs=slugs)
    c = inv["prop_summaries"][short]
    assert c["total"] == 3 * len(slugs)
    assert c["mesh_present"] == 2 and c["missing_mesh"] == 3 * len(slugs) - 2
    assert c["at_budget"] == 1 and c["scored"] == 1
    cell = next(x for x in inv["cells"] if x["short"] == short and x["slug"] == "game_qem_balanced" and x["lod"] == 0)
    assert cell["metrics"] == ["B", "IoU", "Rake", "F1"] and cell["rc"] == 0 and cell["wall_s"] == 62.5
    miss = next(x for x in inv["cells"] if x["short"] == short and x["slug"] == "route_k3" and x["lod"] == 0)
    assert miss["status"] == "missing" and not miss["mesh_present"]
    # other props have no directory at all: every cell missing
    assert inv["prop_summaries"]["crate"]["mesh_present"] == 0


def _item(key: str, lod: int, sha: str) -> dict:
    return {"key": key, "lod": lod, "mesh_sha256": sha}


def test_merge_canon_map_reuses_scored_mesh_and_never_rekeys():
    existing = {"m7_game_vis_qem_mild_L0": "m7_game_vis_qem_mild_L0", "m7_game_x_L0": "m7_game_vis_qem_mild_L0"}
    items = [
        # a new arm that sorts BEFORE the canonical one and has the same mesh: must not steal canonicity
        _item("m7_builtin_game_multipart_L0", 0, "h1"),
        _item("m7_game_vis_qem_mild_L0", 0, "h1"),
        _item("m7_game_x_L0", 0, "h1"),
        _item("m7_route_k3_L0", 0, "h1"),
        _item("m7_route_k3_L1", 1, "h1"),  # same hash, other LOD: not a duplicate
        _item("m7_route_k3_L2", 2, "h9"),
    ]
    merged, new = M7.merge_canon_map(existing, items)
    for k, v in existing.items():
        assert merged[k] == v
    assert merged["m7_builtin_game_multipart_L0"] == "m7_game_vis_qem_mild_L0"
    assert merged["m7_route_k3_L0"] == "m7_game_vis_qem_mild_L0"
    assert merged["m7_route_k3_L1"] == "m7_route_k3_L1"
    assert sorted(new) == ["m7_route_k3_L1", "m7_route_k3_L2"]


REF = {"status": "ok", "s1_iou_mean": 0.98, "c_mad_flt": 0.040, "b_f1": 0.60, "colour_mad": 0.020}


def _row(**kw):
    r = {"status": "ok", "at_budget": True, "kgate_ok": True, "s1_iou_mean": 0.98, "c_mad_flt": 0.040, "b_f1": 0.60, "colour_mad": 0.020}
    r.update(kw)
    return r


def test_gate_ties_exactly_at_m6_margins_pass():
    ev = TAB.eval_row_vs_ref(_row(s1_iou_mean=0.97, c_mad_flt=0.041), REF)
    assert ev["iou"] and ev["rake"] and ev["f1"] and ev["col_strict"]
    assert ev["pass_gate_strict"] and ev["blockers_strict"] == []
    assert ev["m_rake"] == pytest.approx(-1.0) and ev["m_iou"] == pytest.approx(-1.0)


@pytest.mark.parametrize("kw,blocker", [
    ({"at_budget": False}, "budget"),
    ({"s1_iou_mean": 0.9689}, "iou"),
    ({"c_mad_flt": 0.0411}, "rake"),
    ({"b_f1": 0.5999}, "f1"),
    ({"colour_mad": 0.0201}, "colour"),
])
def test_gate_fails_just_past_each_margin(kw, blocker):
    ev = TAB.eval_row_vs_ref(_row(**kw), REF)
    assert not ev["pass_gate_strict"]
    assert ev["blockers_strict"] == [blocker]


def test_colour_noise_floor_and_character_loops():
    ev = TAB.eval_row_vs_ref(_row(colour_mad=0.0249), REF)
    assert not ev["col_strict"] and ev["col_005"] and ev["pass_gate_col005"]
    ch = TAB.eval_row_vs_ref(_row(), REF, is_char=True)
    assert ch["pass_metrics_strict"] and not ch["pass_gate_strict"] and "joint_loops" in ch["blockers_strict"]
    miss = TAB.eval_row_vs_ref(None, REF)
    assert miss["blockers_strict"] == ["missing_or_failed"] and not miss["pass_gate_col005"]


def test_oracle_prefers_full_pass_then_lower_rake_and_skips_over_budget():
    good = _row(c_mad_flt=0.041)
    better_rake_but_fails_f1 = _row(c_mad_flt=0.030, b_f1=0.1)
    over_budget = _row(at_budget=False, c_mad_flt=0.001)
    cands = [(r, TAB.eval_row_vs_ref(r, REF)) for r in (better_rake_but_fails_f1, over_budget, good)]
    assert TAB.pick_oracle_row(cands)[0] is good
    assert TAB.pick_oracle_row([(over_budget, TAB.eval_row_vs_ref(over_budget, REF))]) is None


def test_no_eligible_label_says_why():
    over = {("crate", "a", 0): {"tris": 3000, "at_budget": False}, ("crate", "b", 0): {"tris": 1100, "at_budget": False}}
    assert TAB.no_eligible_label(over, "crate", 0) == "budget(all 2 meshes > 1.02x)"
    within = dict(over)
    within[("crate", "c", 0)] = {"tris": 264, "at_budget": True}
    assert TAB.no_eligible_label(within, "crate", 0) == "unscored(game scorer unavailable)"
    assert TAB.no_eligible_label(over, "crate", 1) == "no_mesh"


def _write_meta(root: Path, short: str, slug: str, lod: int, sha: str) -> None:
    d = root / "geo" / short / slug / f"L{lod}"
    d.mkdir(parents=True)
    (d / "out.glb").write_bytes(b"x")
    (d / "_meta.json").write_text(json.dumps({
        "arm": slug, "budget": 100, "tris": 100, "at_budget": True, "mesh_sha256": sha, "glb": str(d / "out.glb")}))


def test_load_canon_map_extends_stored_map_without_rekeying(tmp_path):
    """FYM-M7c: prep-eval / score / bake-measure must keep a stored canon map (a new arm whose slug sorts BEFORE the
    stored canonical one and has the same mesh must map onto the stored key, so its stored score is reused)."""
    _write_meta(tmp_path, "barrel", "game_vis_qem_mild", 0, "h1")
    _write_meta(tmp_path, "barrel", "builtin_game_multipart", 0, "h1")  # sorts first, same mesh
    _write_meta(tmp_path, "barrel", "route_k3_main", 0, "h2")
    _, fresh = M7.discover_m7_items(tmp_path, "barrel")
    assert fresh["m7_game_vis_qem_mild_L0"] == "m7_builtin_game_multipart_L0"  # a fresh map would re-key
    (tmp_path / "geo" / "barrel" / "_canon_map.json").write_text(
        json.dumps({"m7_game_vis_qem_mild_L0": "m7_game_vis_qem_mild_L0"}))
    _, cm = M7.load_canon_map(tmp_path, "barrel")
    assert cm["m7_game_vis_qem_mild_L0"] == "m7_game_vis_qem_mild_L0"
    assert cm["m7_builtin_game_multipart_L0"] == "m7_game_vis_qem_mild_L0"
    assert cm["m7_route_k3_main_L0"] == "m7_route_k3_main_L0"
    (tmp_path / "geo" / "barrel" / "_canon_map.json").unlink()
    assert M7.load_canon_map(tmp_path, "barrel")[1] == fresh


ATT = pytest.importorskip("m7_attr_arm_v03")


def test_m7d_recipes_differ_only_in_the_attribute_knob():
    a1, a2, a3 = (ATT.recipe_for(a, 500) for a in ("A1", "A2", "A3"))
    dec = [r["steps"][1]["params"] for r in (a1, a2, a3)]
    assert all(d["target_faces"] == 500 for d in dec)
    assert dec[0]["attributes"] == {"seam_mode": "slide"}
    assert dec[1]["attributes"] == {"seam_mode": "slide", "normal_weight": 0.03}
    assert dec[2]["attributes"] == {"seam_mode": "slide", "normal_creases": "cost"}
    assert [s["module"] for s in a1["steps"][:2]] == ["clean.t210", "decimate.qem"]


def test_m7d_weld_merges_seam_split_vertices_only():
    import numpy as np
    # two triangles sharing an edge whose vertices are duplicated (UV seam split) + one distinct far vertex
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [3, 5, 4]])
    Vw, Fw = ATT.weld_positions(V, F)
    assert len(Vw) == 4 and Fw.shape == (2, 3)
    assert {tuple(Vw[i]) for i in Fw[0]} & {tuple(Vw[i]) for i in Fw[1]} == {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)}


def test_m7e_free_arms_recipes():
    """FYM-M7e: F1 = seam_mode free; F2 adds normal_weight; F3 = F1 with the decimate-level stall_guard off."""
    f1, f2, f3 = (ATT.recipe_for(a, 700)["steps"][1]["params"] for a in ("F1", "F2", "F3"))
    assert f1 == {"target_faces": 700, "attributes": {"seam_mode": "free"}}
    assert f2 == {"target_faces": 700, "attributes": {"seam_mode": "free", "normal_weight": 0.03}}
    assert f3 == {"target_faces": 700, "attributes": {"seam_mode": "free"}, "stall_guard": False}
    assert set(ATT.V04_SLUGS).isdisjoint(ATT.ALL_SLUGS)


def test_m7e_boundary_edges_closed_and_open():
    import numpy as np
    tet = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
    assert ATT.boundary_edges(tet) == 0
    assert ATT.boundary_edges(tet[:3]) == 3
    assert ATT.boundary_edges(np.vstack([tet, [[1, 1, 2]]])) == 0  # degenerate face ignored


def test_m7e_watertight_guard_keeps_open_cells_out_of_the_oracle():
    T2 = pytest.importorskip("m7_table_v02")
    closed = {"boundary_edges_in": 0, "boundary_edges_out": 0, "attr_report": {"opened_seams": 0}}
    assert T2.watertight_ok(closed) is True
    assert T2.watertight_ok({**closed, "boundary_edges_out": 4}) is False
    assert T2.watertight_ok({**closed, "attr_report": {"opened_seams": 1}}) is False
    assert T2.watertight_ok({**closed, "boundary_edges_in": 9, "boundary_edges_out": 6,
                             "attr_report": {"opened_seams": 0, "boundary_loops_in": 2, "boundary_loops_out": 3}}) is False
    assert T2.watertight_ok({"boundary_edges_out": None}) is None
    good, opened = _row(c_mad_flt=0.041), _row(c_mad_flt=0.010, watertight=False)
    cells = {("barrel", 0): [(r, TAB.eval_row_vs_ref(r, REF)) for r in (opened, good)]}
    assert T2.oracle_over(cells, TAB.pick_oracle_row)[("barrel", 0)][0] is good
    assert T2.oracle_over({("barrel", 1): [(opened, TAB.eval_row_vs_ref(opened, REF))]}, TAB.pick_oracle_row) == {}
