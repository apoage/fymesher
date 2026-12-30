"""FYM-RT6: purpose rule files (`route.py --purpose`, `--screen-px`, `--m2`) and the banded lexicographic selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluate as ev  # noqa: E402
import fit_tree  # noqa: E402
import purpose as P  # noqa: E402
import route  # noqa: E402

CELLS_V1 = json.loads((HERE / "data" / "cells_v1.json").read_text())["cells"]


def test_rule_files_validate_and_list_todays_guards():
    assert set(P.available()) >= {"static_prop", "low_poly"}
    for name in ("static_prop", "low_poly"):
        d = P.load(name)
        assert [g["id"] for g in d["guards"]] == list(P.GUARD_IDS)
        assert all(g["card"] and g["evidence"] for g in d["guards"])
        assert d["cards"] and all("id" in c and "measure" in c for c in d["cards"])
    sp = P.load("static_prop")
    assert sp["families"]["allowed"] == "all"
    assert all(g["change"] == "kept" for g in sp["guards"])
    assert sp["select"]["mode"] == "lowest_mean_vis"


def test_low_poly_keeps_overlap_and_holes_guards_and_orders_keys():
    lp = P.load("low_poly")
    ch = {g["id"]: g["change"] for g in lp["guards"]}
    # open owner questions: overlapping shells / capped holes stay guarded exactly as today
    for gid in ("cmp_components_out", "abs_components_out", "boundary_edges", "watertight_kept", "manifold_kept"):
        assert ch[gid] == "kept"
    assert {g for g, c in ch.items() if c != "kept"} == {"cmp_sil_contour_px_max"}
    keys = [k["measure"] for k in lp["select"]["keys"]]
    assert keys == ["budget_reached", "sil_iou_min", "contour_px_at_screen", "m2_free_share", "mean_vis"]
    assert all(k["card"] and k["evidence"] for k in lp["select"]["keys"])
    assert "work" not in lp["families"]["allowed"] and "qem" in lp["families"]["allowed"]


def test_plan_default_unknown_duplicate_and_screen_px():
    d = P.plan(None)
    assert d["names"] == ["static_prop"] and d["families_allowed"] == "all" and d["guard_changes"] == {}
    assert P.contour_tol(d) == 1.0
    with pytest.raises(P.PurposeError, match="no rule file"):
        P.plan(["deforming"])
    with pytest.raises(P.PurposeError, match="twice"):
        P.plan(["low_poly", "low_poly"])
    with pytest.raises(P.PurposeError, match="screen-px"):
        P.plan(["low_poly"], 0)
    both = P.plan(["low_poly", "static_prop"])
    # stricter wins: static_prop keeps the contour guard, families = intersection, selection = first named
    assert both["guard_changes"] == {} and both["families_allowed"] == ["multipart", "qem", "qem_vis", "structure", "voxel"]
    assert both["select"]["mode"] == "lexicographic" and both["select_from"] == "low_poly"


def test_invalid_rule_file_fails_closed(tmp_path):
    d = P.load("low_poly")
    d["guards"][14]["change"] = "dropped"
    (tmp_path / "low_poly.json").write_text(json.dumps(d))
    with pytest.raises(P.PurposeError, match="fail closed"):
        P.load("low_poly", tmp_path)
    d = P.load("low_poly")
    d["guards"] = d["guards"][:-1]
    (tmp_path / "low_poly.json").write_text(json.dumps(d))
    with pytest.raises(P.PurposeError, match="exactly"):
        P.load("low_poly", tmp_path)


def test_screen_px_scaling():
    # the object's larger extent spans 512 / 1.1 px of the bench-score frame
    assert P.contour_px_at_screen(P.OBJECT_PX_IN_FRAME, 256) == pytest.approx(256)
    assert P.contour_tol_frame_px(256) == pytest.approx(512 / 1.1 / 256)
    assert P.contour_tol_frame_px(round(P.OBJECT_PX_IN_FRAME)) == pytest.approx(1.0, abs=2e-3)
    lp = P.plan(["low_poly"], 128)
    assert P.contour_tol(lp) == pytest.approx(512 / 1.1 / 128)
    m = {"sil_contour_px_max": 1.5}
    assert P.measure_value("contour_px_at_screen", m, budget=10, screen_px=256) == 0.0  # 0.82 px at 256: free
    assert P.measure_value("contour_px_at_screen", m, budget=10, screen_px=1024) == pytest.approx(1.5 * 1024 / 465.4545, rel=1e-4)


def test_guard_contour_tolerance_is_passed_through():
    cell = next(c for c in CELLS_V1 if c["model"] == "crane-blub" and c["budget"] == 710)
    selfrow, arms = cell["input_metrics"], cell["arms"]
    comp = dict(arms[route.COMPARATOR_ARM])
    row = dict(comp, sil_contour_px_max=comp["sil_contour_px_max"] + 1.5)
    assert any("sil_contour_px_max" in r for r in route.guard_reasons(row, selfrow, 710, comp))
    assert not any("sil_contour_px_max" in r
                   for r in route.guard_reasons(row, selfrow, 710, comp, sil_contour_tol=P.contour_tol_frame_px(256)))


def _row(mv, iou, px, path="x"):
    return {"guard_reasons": [], "candidate_path": path,
            "metrics": {"mean_vis": mv, "sil_iou_min": iou, "sil_contour_px_max": px, "tris_out": 100}}


def test_lexicographic_bands_and_tie_break():
    pl = P.plan(["low_poly"], 256)
    rows = [_row(0.001, 0.90, 1.0), _row(0.003, 0.95, 4.0), _row(0.002, 0.945, 1.0),
            {"guard_reasons": ["x"], "metrics": {"mean_vis": 0.0001, "sil_iou_min": 0.99}}]
    w, tr = P.select(rows, pl, 100, m2=False)
    # IoU: 0.95 best, band 0.01 keeps rows 1 and 2; contour at 256 px: row 2 = 0 (free) beats row 1 (2.2 px)
    assert w == 2
    k = {t["measure"]: t for t in tr["keys"]}
    assert k["sil_iou_min"]["out"] == [1, 2] and k["contour_px_at_screen"]["out"] == [2]
    # static_prop: lowest mean_vis among passing rows (pick_winner)
    w0, _ = P.select(rows, P.plan(None), 100)
    assert w0 == 0 == route.pick_winner(rows)


def test_m2_key_off_missing_and_measured():
    pl = P.plan(["low_poly"], 256)
    rows = [_row(0.002, 0.95, 0.5, "a"), _row(0.001, 0.95, 0.5, "b")]
    w, tr = P.select(rows, pl, 100, m2=False)
    assert w == 1 and next(t for t in tr["keys"] if t["measure"] == "m2_free_share")["skipped"].startswith("M2 switched")
    vals = {"a": 0.10, "b": 0.30}
    w, tr = P.select(rows, pl, 100, m2_fn=lambda p, s: {"value": vals[p]})
    assert w == 0  # b has the lower mean_vis but spends 0.30 of its triangles on no silhouette
    w, tr = P.select(rows, pl, 100, m2_fn=lambda p, s: {"value": vals[p] if p == "a" else None, "reason": "cap"})
    assert w == 1 and "not measured on rows" in next(t for t in tr["keys"] if t["measure"] == "m2_free_share")["skipped"]


def test_m2_measures_a_real_mesh(tmp_path):
    pytest.importorskip("trimesh")
    sys.path.insert(0, str(P.REPO / "scripts" / "topo_purpose"))
    import silhouette_budget as sb
    V, F = sb.octa_sphere(1)  # 32 triangles: every one is on the outline from some direction
    p = tmp_path / "s.obj"
    sb.save_obj(str(p), V, F)
    r = P.m2_free_share(p, 64)
    assert r["value"] == 0.0 and r["tris"] == 32
    assert P.m2_free_share(p, 64, max_tris=10) is r  # cached per (path, screen_px)
    assert P.m2_free_share(tmp_path / "missing.obj", 64)["value"] is None


@pytest.mark.parametrize("model", ["crane-blub", "ph-portable-generator"])
def test_default_purpose_is_static_prop_on_stored_cells(tmp_path, model):
    tree = fit_tree.fit_holdout(CELLS_V1, model)
    for cell in (c for c in CELLS_V1 if c["model"] == model):
        docs = []
        for i, pl in enumerate((None, P.plan(["static_prop"], 999))):
            d = ev.route_on_stored_cell(cell, tree, tmp_path / f"{cell['budget']}_{i}", arbiter=True, k=3,
                                        pick="diverse", purpose_plan=pl)
            docs.append(d)
        a, b = (json.loads(json.dumps(d, default=str).replace(str(tmp_path), "T")) for d in docs)
        for d in (a, b):
            d.pop("seconds_total")
        for d in (a, b):
            d["input"] = d["input"].replace("_0/", "/").replace("_1/", "/")
        # inner_parts_fallback: FYM-FIX299, the replay now applies the live inner-parts guard
        assert a["purpose"]["names"] == ["static_prop"]
        assert a["purpose"]["select"]["mode"] in ("lowest_mean_vis", "inner_parts_fallback")
        assert a["winner"] and b["winner"] and a["winner"]["arm"] == b["winner"]["arm"]
        assert [c["arm"] for c in a["candidates"]] == [c["arm"] for c in b["candidates"]]
        assert a["purpose"]["sil_contour_tol_frame_px"] == 1.0


def test_low_poly_never_runs_a_disallowed_family(tmp_path):
    allowed = set(P.load("low_poly")["families"]["allowed"])
    for model in ("crane-blub", "ph-dead-tree-trunk", "t10k-1483721-gopro-longboard-clamp"):
        tree = fit_tree.fit_holdout(CELLS_V1, model)
        for cell in (c for c in CELLS_V1 if c["model"] == model):
            for pick in ("diverse", "rank"):
                d = ev.route_on_stored_cell(cell, tree, tmp_path / f"{model}_{cell['budget']}_{pick}", arbiter=True,
                                            k=3, pick=pick, purpose_plan=P.plan(["low_poly"]), m2=False)
                fams = {c["family"] for c in d["candidates"] if c["status"] != "skipped_time_cap"}
                assert fams <= allowed, (model, cell["budget"], pick, fams)
                assert d["purpose"]["select"]["mode"] in ("lexicographic",) or d["winner"] is None


def test_cli_refuses_unknown_purpose(tmp_path, capsys):
    fake = tmp_path / "fymesher"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    inp = tmp_path / "in.obj"
    inp.write_text("v 0 0 0\n")
    rc = route.main(["--in", str(inp), "--budget", "10", "--out", str(tmp_path / "o"), "--fymesher", str(fake),
                     "--purpose", "deforming"])
    assert rc == route.EXIT_REFUSED
    assert "no rule file for purpose 'deforming'" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


# ---------------------------------------------------------------- purpose_labels.py (synthetic labels)
import purpose_labels as PL  # noqa: E402


def _pair(pid, a, b, repeat=False, mirror=None):
    return {"pair_id": pid, "is_repeat": repeat, "mirror_of": mirror,
            "side_A": {"mean_vis": a[0], "haus_vis": a[1], "n_faces": a[2], "quad_share": a[3]},
            "side_B": {"mean_vis": b[0], "haus_vis": b[1], "n_faces": b[2], "quad_share": b[3]},
            "scores_A": {"R3_nonquad_share": 1 - a[3]}, "scores_B": {"R3_nonquad_share": 1 - b[3]}}


def test_purpose_labels_agreement_ties_equal_and_repeats():
    pairs = [
        _pair("P1", (0.001, 0.01, 500, 0.0), (0.002, 0.01, 1000, 0.0)),  # A: lower mean_vis, fewer tris
        _pair("P2", (0.003, 0.01, 500, 0.0), (0.001, 0.01, 400, 0.0)),   # B better on both
        _pair("P3", (0.001, 0.01, 500, 0.0), (0.00101, 0.01, 900, 0.0)),  # mean_vis within 3 %: rule tie
        _pair("P4", (0.001, 0.01, 500, 0.0), (0.005, 0.01, 800, 0.0)),   # owner '='
        _pair("P5", (0.004, 0.01, 300, 0.0), (0.001, 0.01, 900, 0.0)),   # owner picks fewer tris, worse mean_vis
        _pair("R1", (0.002, 0.01, 1000, 0.0), (0.001, 0.01, 500, 0.0), repeat=True, mirror="P1"),
    ]
    labels, purpose = PL.read_labels({"schema": PL.LABELS_SCHEMA, "dataset": "x", "purpose": "low_poly", "labels": [
        {"pair_id": "P1", "choice": "A"}, {"pair_id": "P2", "choice": "B"}, {"pair_id": "P3", "choice": "a"},
        {"pair_id": "P4", "choice": "="}, {"pair_id": "P5", "choice": "A", "tag": "silhouette"},
        {"pair_id": "R1", "choice": "B"}]})
    assert purpose == "low_poly" and labels["P3"]["choice"] == "A"
    r = PL.agreement(labels, pairs, "low_poly")
    by = {x["rule"]: x for x in r["rules"]}
    mv, tr = by["mean_vis"], by["render_tris"]
    assert (mv["decidable"], mv["agree"], mv["rule_ties"], mv["owner_equal_on_decided"]) == (3, 2, 1, 1)
    assert (tr["decidable"], tr["agree"], tr["rule_ties"], tr["owner_equal_on_decided"]) == (4, 4, 0, 1)
    assert r["rules"][0]["rule"] == "render_tris"  # highest Wilson lower bound first
    assert by["sil_iou_min"]["labelled_measured"] == 0  # needs --pair-measures
    assert "haus_vis" not in by  # static_prop card, not low_poly
    assert r["repeats_consistent"] == "1 / 1" and r["labelled_primary"] == 5
    ex = {"P1": {"A": {"m2_free_share": 0.1}, "B": {"m2_free_share": 0.4}}}
    r2 = PL.agreement(labels, pairs, "low_poly", extra=ex)
    m2 = next(x for x in r2["rules"] if x["rule"] == "m2_free_share")
    assert (m2["decidable"], m2["agree"]) == (1, 1)
    assert "| render_tris |" in PL.report_md(r)


def test_purpose_labels_bad_choice_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="choice"):
        PL.read_labels({"labels": [{"pair_id": "P1", "choice": "C"}]})
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"pairs": []}))
    assert PL.main([str(tmp_path / "labels.json"), "--manifest", str(man)]) == 3
    assert PL.wilson(0, 0) == (None, None)
    lo, hi = PL.wilson(8, 10)
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95  # Wilson 95 % of 8 / 10: 0.490 - 0.943


def test_low_poly_selection_decides_the_routed_winner(tmp_path):
    # stored replay pin (purpose_eval.py stored): v1 LOMO ph-rusted-wheel-rim-01@822 default vis_qem_mild ->
    # low_poly qem_balanced (IoU min 0.937 -> 0.952: outside the 0.01 band, so the silhouette key decides)
    cell = next(c for c in CELLS_V1 if c["model"] == "ph-rusted-wheel-rim-01" and c["budget"] == 822)
    tree = fit_tree.fit_holdout(CELLS_V1, "ph-rusted-wheel-rim-01")
    # FYM-FIX299: the replay applies the inner-parts guard; low_poly drops inner parts, so compare under the same policy
    d0 = ev.route_on_stored_cell(cell, tree, tmp_path / "d", arbiter=True, k=3, pick="diverse", inner_parts="drop")
    d1 = ev.route_on_stored_cell(cell, tree, tmp_path / "l", arbiter=True, k=3, pick="diverse",
                                 purpose_plan=P.plan(["low_poly"]), m2=False)
    assert d0["winner"]["arm"].endswith("vis_qem_mild.json")
    assert d1["winner"]["arm"].endswith("qem_balanced.json")
    sel = d1["purpose"]["select"]
    assert d1["candidates"][sel["winner_index"]]["arm"] == d1["winner"]["arm"]
    assert next(k for k in sel["keys"] if k["measure"] == "sil_iou_min")["out"] == [sel["winner_index"]]


def test_wt1_opened_is_a_kept_guard_and_open_by_design_is_refused_in_a_purpose():
    """FYM-WT1: every purpose keeps the `opened` hard guard; a purpose file can never label outputs open (fail closed)."""
    for name in ("static_prop", "low_poly"):
        d = P.load(name)
        ch = {g["id"]: g["change"] for g in d["guards"]}
        assert ch["opened"] == "kept"
        bad = json.loads(json.dumps(d))
        bad["open_by_design"] = True
        with pytest.raises(P.PurposeError, match="open_by_design"):
            P.validate(bad, name)
