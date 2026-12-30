"""FYM-R7v red-first validation tests for router defaults and open-input watertight-preference condition.

Decisions tested:
1. `route.DEFAULT_WT_PREFERENCE == "absolute"` (flipped from `"banded"`).
2. `route.DEFAULT_CONSOLIDATE == "off"` (kept `"off"`: 4/24 false fires on deliberate multi-part public models,
   0.084 dB score margin with 0 failing guards on crane-inigo-dragon tris, and harmful part-fusing / thin-wall collapse
   on abc-00000050 quads).
3. Input-openness condition on `--wt-preference absolute`: when the input has open boundary edges (`boundary_edges > 0`)
   and consolidation did not fire, `absolute` does NOT demote open candidates (`verdict == "skipped_open_input"`),
   preventing deliberate openings or open parts from being sealed or deleted (fixes `ph-barrel-03` +3.02 dB loss).
   Boundaryless inputs (`boundary_edges == 0`, including non-manifold inputs like `double_shell_00__gen`) and fired
   consolidation routes still apply unconditional `absolute` watertight preference (no 1 dB band).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "diagnose"))
import dg2_fixtures  # noqa: E402
import route  # noqa: E402
from test_route import BIN, SELF, metrics, needs_cli  # noqa: E402
from test_r5_consolidate import _tree  # noqa: E402
from test_r7_preferences import CONS, FakeDiag, _row, _sig, _table  # noqa: E402

# Boundaryless non-manifold input (e.g. double_shell_00__gen: watertight=False, boundary_edges=0, nonmanifold_edges=2)
NM_CLOSED_IN = dict(SELF, watertight=False, boundary_edges=0, nonmanifold_edges=2)
# Open input with deliberate boundary edges (e.g. ph-barrel-03: boundary_edges=21, 2 parts, or an open sleeve / vase)
OPEN_BOUNDARY_IN = dict(SELF, watertight=False, boundary_edges=21, nonmanifold_edges=0, components_out=2)


def _route_r7v(tmp_path: Path, table: dict, *, selfrow: dict, in_sig: dict | None = None, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeDiag(tmp_path, table, in_sig=in_sig or _sig(), selfrow=selfrow)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


def test_r7v_defaults_wt_preference_is_absolute_and_consolidate_is_off(tmp_path):
    assert route.DEFAULT_WT_PREFERENCE == "absolute"
    assert route.DEFAULT_CONSOLIDATE == "off"
    # FYM-K1 (changed on purpose): inner parts are kept by default: one diagnose of the input (+ the winner when the
    # input has inner parts; the fake input has none)
    assert route.DEFAULT_INNER_PARTS == "keep"
    # Default route on a boundaryless non-manifold input prefers watertight B even beyond +1 dB (+1.94 dB)
    doc, be = _route_r7v(tmp_path, _table(B=metrics(0.0125, watertight=True)), selfrow=NM_CLOSED_IN)
    assert len(be.layer_calls) == 1 and doc["inner_parts"]["outcome"] == "no_inner_parts"
    assert doc["consolidate"] == {"mode": "off", "fired": False, "arm": None}
    assert doc["winner"]["arm"] == "B"
    wp = doc["watertight_preference"]
    assert wp["mode"] == "absolute" and wp["verdict"] == "watertight_preferred"
    assert wp["loss_db"] == pytest.approx(20.0 * math.log10(0.0125 / 0.010), abs=1e-3)


def test_r7v_open_input_with_boundary_is_not_closed_by_absolute(tmp_path):
    # Reproduces ph-barrel-03 (+3.02 dB) and sealed sleeve/vase/window attacks: open input (boundary_edges=21),
    # consolidate off (or auto not fired); A is open (0.001501, keeps open boundary), B is watertight (0.002124, sealed/dropped)
    tbl_barrel = _table(**{
        "A": metrics(0.0015007, watertight=False, boundary_edges=6, components_out=2),
        "B": metrics(0.0021244, watertight=True, boundary_edges=0, components_out=1),
        route.COMPARATOR_ARM: metrics(0.0022128, watertight=False, boundary_edges=7, components_out=2),
    })
    doc_off, _ = _route_r7v(tmp_path / "off", tbl_barrel, selfrow=OPEN_BOUNDARY_IN, wt_preference="absolute")
    assert doc_off["winner"]["arm"] == "A"
    wp = doc_off["watertight_preference"]
    assert wp["mode"] == "absolute" and wp["verdict"] == "skipped_open_input"
    assert wp["input_boundary_edges"] == 21 and wp["demoted_rows"] == []
    assert route.wt_preference_reason("absolute") not in _row(doc_off, "A")["guard_reasons"]

    # Also holds within 1 dB (+0.42 dB) and when --consolidate auto does NOT fire
    tbl_close = _table(B=metrics(0.0105, watertight=True))
    doc_auto_nf, _ = _route_r7v(tmp_path / "auto_nf", tbl_close, selfrow=OPEN_BOUNDARY_IN,
                                in_sig=_sig(ds=0.0, cav=0, inner=0), consolidate="auto")
    assert doc_auto_nf["consolidate"]["fired"] is False
    assert doc_auto_nf["winner"]["arm"] == "A"
    assert doc_auto_nf["watertight_preference"]["verdict"] == "skipped_open_input"


def test_r7v_open_input_with_fired_consolidation_prefers_watertight_without_band(tmp_path):
    # Generated input with open patch seams (boundary_edges=65, e.g. cup_00__gen / butterfly) where layers rule FIRES:
    # generated consolidation asks for one closed skin, so absolute overrides open A even past +1.0 dB (+1.94 dB)
    tbl = _table(**{CONS: metrics(0.0125, watertight=True)})
    doc, _ = _route_r7v(tmp_path / "fired", tbl, selfrow=dict(SELF, watertight=False, boundary_edges=65),
                        in_sig=_sig(ds=0.95, cav=0, inner=0), consolidate="auto")
    assert doc["consolidate"]["fired"] is True
    assert doc["winner"]["arm"] == CONS
    assert doc["watertight_preference"]["verdict"] == "watertight_preferred"

    # Unless --purpose excludes family consolidate (e.g. low_poly skips consolidation -> stays open)
    pplan = route.purpose_mod.plan(["low_poly"], 256)
    qem_arm = "recipe:recipes/game/qem_open_boundary.json"
    vox_arm = "vc_ours"
    leaf = {"id": "L", "candidates": [{"rank": 1, "arm": qem_arm}, {"rank": 2, "arm": vox_arm}]}
    tree = {"schema": route.TREE_SCHEMA, "tree_version": "t",
            "root": {"id": "root", "branches": [{"when": {"always": True}, "node": leaf}]},
            "fit": {"global_ranking": [qem_arm, vox_arm, route.COMPARATOR_ARM]}}
    tbl_lp = {
        qem_arm: metrics(0.010, watertight=False, tris_out=90, sil_iou_min=0.98, sil_contour_px_max=0.3),
        vox_arm: metrics(0.011, watertight=True, tris_out=90, sil_iou_min=0.95, sil_contour_px_max=0.9),
        route.COMPARATOR_ARM: metrics(0.020, watertight=False, tris_out=90, sil_iou_min=0.95, sil_contour_px_max=0.9),
        CONS: metrics(0.011, watertight=True, tris_out=90),
    }
    (tmp_path / "lp").mkdir()
    mesh = tmp_path / "lp" / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeDiag(tmp_path / "lp_w", tbl_lp, in_sig=_sig(ds=0.95), selfrow=OPEN_BOUNDARY_IN)
    doc_lp = route.route(mesh, 100, tmp_path / "lp_out", backend=be, tree=tree, k=2, purpose_plan=pplan, m2=False,
                         consolidate="auto")
    assert "skipped" in doc_lp["consolidate"]
    assert doc_lp["winner"]["arm"] == qem_arm
    assert doc_lp["watertight_preference"]["verdict"] == "skipped_open_input"


def test_r7v_wt_preference_state_unit():
    assert route.wt_preference_state("banded", cons_active=False, input_boundary_edges=0) == (False, False)
    assert route.wt_preference_state("banded", cons_active=True, input_boundary_edges=21) == (True, False)
    assert route.wt_preference_state("wide", cons_active=False, input_boundary_edges=21) == (True, False)
    assert route.wt_preference_state("absolute", cons_active=False, input_boundary_edges=0) == (True, False)
    assert route.wt_preference_state("absolute", cons_active=False, input_boundary_edges=21) == (False, True)
    assert route.wt_preference_state("absolute", cons_active=True, input_boundary_edges=21) == (True, False)
    # FYM-F2 (GLM-LD3-1): a missing boundary_edges field (older binary) is unknown, not closed: absolute skips
    assert route.wt_preference_state("absolute", cons_active=False, input_boundary_edges=None) == (False, True)
    assert route.input_boundary_edges({}, {}) is None
    assert route.input_boundary_edges({"boundary_edges": 4}, {}) == 4
    assert route.input_boundary_edges({"boundary_edges": 4}, {"boundary_edges": 0}) == 0


@needs_cli
def test_r7v_cli_open_bowl_on_pedestal_not_sealed_by_default_absolute(tmp_path):
    # Open 3-part vessel (open bowl rim boundary_edges > 0 + closed stem + closed foot): default router (--wt-preference
    # absolute, --consolidate off) must record skipped_open_input rather than forcing a sealed/culled watertight mesh.
    import r6_fixtures
    fx_dir = tmp_path / "fx"
    r6_fixtures.build(fx_dir)
    out = tmp_path / "routed"
    rc = route.main(["--in", str(fx_dir / "p3b_open_vessel_pedestal.obj"), "--budget", "900", "--out", str(out),
                     "--fymesher", BIN])
    assert rc == 0
    doc = json.loads((out / "route.json").read_text(encoding="utf-8"))
    wp = doc["watertight_preference"]
    assert wp["mode"] == "absolute"
    assert wp["verdict"] == "skipped_open_input"
    assert wp["input_boundary_edges"] > 0
