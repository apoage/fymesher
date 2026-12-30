"""Pure-python tests for FYM-Q2 (no Blender, no CLI)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qb  # noqa: E402
import table  # noqa: E402


def test_every_model_has_a_class_and_pick_recipe_exists():
    for mid, m in qb.MODELS.items():
        assert m["cls"] in qb.CLASS_PICK, mid
        for arm in ("ours_default", "ours_pick", "ours_flow"):
            recipe, sets = qb.ours_recipe(mid, arm)
            assert Path(recipe).is_file(), recipe
    assert set(qb.CORE6) <= set(qb.MODELS)
    assert len(qb.MODELS) == 10
    assert all(not m["rel"].startswith("private") for m in qb.MODELS.values())


def test_flow_arm_switches_the_integer_solver():
    _, sets = qb.ours_recipe("fandisk", "ours_flow")
    assert sets == ['quad.integer_solver="flow"']
    assert qb.ours_recipe("fandisk", "ours_pick")[0].endswith("quad_hardsurface.json")
    assert qb.pick_is_default("flight_helmet") and not qb.pick_is_default("bunny")


def test_voxel_size_formula():
    assert qb.voxel_size_for(100.0, 2500) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        qb.voxel_size_for(0.0, 10)


def test_budget_flag_5_percent():
    assert qb.budget_flag(5000, 2500) == {"ratio": 1.0, "flag": False}
    assert qb.budget_flag(5240, 2500)["flag"] is False
    assert qb.budget_flag(4740, 2500)["flag"] is True
    assert qb.budget_flag(None, 2500)["flag"] is True


def test_cmp_bands_and_missing():
    assert qb.cmp_lower(1.0, 1.02, 0.03) == "T"
    assert qb.cmp_lower(1.0, 1.10, 0.03) == "W"
    assert qb.cmp_lower(1.10, 1.0, 0.03) == "L"
    assert qb.cmp_higher(0.9, 0.8) == "W"
    assert qb.cmp_lower(None, 1.0) == "L" and qb.cmp_lower(1.0, None) == "W"
    assert qb.combine(["W", "L"]) == "T" and qb.combine(["W", "T"]) == "W"


def _row(**kw):
    base = dict(ok=True, mean_vis=0.001, iou_min=0.95, quad_share=0.9, sj_mean=0.8, irr_share=0.2,
                manifold=True, components=1, seconds=10.0)
    base.update(kw)
    return base


def test_families_and_failures():
    ours, theirs = _row(), _row(mean_vis=0.002, iou_min=0.90, quad_share=1.0, sj_mean=0.9, irr_share=0.1, seconds=1.0)
    f = qb.families(ours, theirs, True)
    assert f == {"SHAPE": "W", "QUAD": "L", "ROBUST": "T", "TIME": "L"}
    f = qb.families(ours, {"ok": False}, True)
    assert f == {"SHAPE": "W", "QUAD": "W", "ROBUST": "W", "TIME": "W"}
    f = qb.families(_row(components=2), _row(), True)
    assert f["ROBUST"] == "L"
    assert qb.families(_row(components=2), _row(), False)["ROBUST"] == "T"


def test_best_ours_prefers_on_budget_then_shape():
    a = _row(arm="a", mean_vis=0.001, budget_flag=True)
    b = _row(arm="b", mean_vis=0.002, budget_flag=False)
    c = _row(arm="c", mean_vis=0.0015, budget_flag=False)
    assert qb.best_ours([a, b, c])["arm"] == "c"
    assert qb.best_ours([{"ok": False, "arm": "x"}])["arm"] == "x"


def test_table_build_tallies():
    rows = []
    for arm, mv in (("ours_default", 0.001), ("ours_flow", 0.003), ("bl_qf_default", 0.002), ("bl_voxel", 0.0005)):
        rows.append(_row(arm=arm, model="fandisk", budget_q=750, mean_vis=mv, quads=700, tris=0,
                         budget_ratio=0.93, budget_flag=arm == "bl_qf_default", sj_le0=0, haus_vis=0.01,
                         hidden_area=0.0, peak_rss_mb=100))
    rows.append(_row(arm="ours_matched", model="fandisk", budget_q=750, mean_vis=0.0015, quads=650, tris=0,
                     budget_ratio=0.93, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100))
    md, s = table.build(rows)
    assert s["per_arm"]["bl_qf_default"]["SHAPE"] == "1/0/0"
    assert s["per_arm"]["bl_voxel"]["SHAPE"] == "0/0/1"
    assert s["matched"]["bl_qf_default"]["SHAPE"] == "1/0/0"
    assert s["cells"][0]["best_ours"] == "ours_default"
    assert s["per_pair"]["ours_flow|bl_qf_default"]["SHAPE"] == "0/0/1"
    assert "**ours_default**" in md and "CAD / hard-surface vs bl_voxel" in md


def test_csv_skips_roundtrip_and_keeps_failures(tmp_path):
    rows = [_row(arm="ours_default", model="hub", budget_q=750, quads=10, tris=0),
            {"arm": "bl_qf_default", "model": "hub", "budget_q": 750, "ok": False, "error": "TIMEOUT 900 s"},
            _row(arm="bl_roundtrip", model="hub", budget_q=750)]
    p = tmp_path / "t.csv"
    table.write_csv(rows, p, ["prov"])
    lines = p.read_text().splitlines()
    assert lines[0] == "# prov" and lines[1].startswith("model,class,budget_q,arm")
    assert len(lines) == 4 and "TIMEOUT 900 s" in lines[2] + lines[3]
    assert all("bl_roundtrip" not in ln for ln in lines)


def test_ours_pick_includes_multipart_cells_via_default():
    # run_bench.py skips a separate ours_pick run when pick_is_default(model) is True (multi-part models).
    # table.build must still include multi-part cells in ours_pick tallies by falling back to ours_default.
    rows = [
        _row(arm="ours_default", model="fandisk", budget_q=750, mean_vis=0.002, quads=750, tris=0,
             budget_ratio=1.0, budget_flag=False, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100),
        _row(arm="ours_pick", model="fandisk", budget_q=750, mean_vis=0.001, quads=750, tris=0,
             budget_ratio=1.0, budget_flag=False, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100),
        _row(arm="bl_qf_default", model="fandisk", budget_q=750, mean_vis=0.003, quads=750, tris=0,
             budget_ratio=1.0, budget_flag=False, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100),
        # Multi-part cell: no separate ours_pick row exists, because CLASS_PICK['multipart'] == 'quad_default'.
        _row(arm="ours_default", model="flight_helmet", budget_q=750, mean_vis=0.001, quads=750, tris=0,
             budget_ratio=1.0, budget_flag=False, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100),
        _row(arm="bl_qf_default", model="flight_helmet", budget_q=750, mean_vis=0.004, quads=750, tris=0,
             budget_ratio=1.0, budget_flag=False, sj_le0=0, haus_vis=0.01, hidden_area=0.0, peak_rss_mb=100),
    ]
    _, s = table.build(rows)
    assert s["per_pair"]["ours_pick|bl_qf_default"]["SHAPE"] == "2/0/0"

