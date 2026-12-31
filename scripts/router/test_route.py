"""FYM-RT1 / FYM-RT1v tests. Pure-python tests use a fake backend; CLI tests find the CLI the way the MCP tests do
(FYMESHER_BIN > <repo>/target/release > $CARGO_TARGET_DIR > PATH: fymesher_mcp.tools._bin); FYMESHER_BIN set but missing
fails, and they skip only when the CLI is truly absent (FYM-RT5: scripts/router is in the standard pytest run)."""
from __future__ import annotations

import copy
import functools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate  # noqa: E402
import fit_tree  # noqa: E402
import route  # noqa: E402

REPO = HERE.parents[1]
CELLS = HERE / "data" / "cells_v1.json"
TREE = REPO / "recipes" / "tree" / "router_v1.json"
from fymesher_mcp import tools as _mcp_tools  # noqa: E402  (pytest.ini pythonpath: mcp)


def _find_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        return explicit  # set but missing: needs_cli fails the test (never a silent skip)
    try:
        return _mcp_tools._bin()
    except FileNotFoundError:
        return ""


BIN = _find_bin()


def needs_cli(fn):
    """Same rule as mcp/tests/test_mcp_tools.py::_need_bin: FYMESHER_BIN set but missing = fail; truly absent = skip."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if os.environ.get("FYMESHER_BIN") and not Path(BIN).exists():
            pytest.fail(f"FYMESHER_BIN is set but does not exist: {BIN} (typo? unset it to fall through to the lookup)")
        if not BIN:
            pytest.skip(f"fymesher CLI truly absent; searched: {_mcp_tools._candidates()}")
        return fn(*a, **kw)
    return wrapper

SELF = {
    "manifold": True, "watertight": True, "hidden_area_share": 0.0, "sliver_area_share": 0.0,
    "sliver_tri_share": 0.0, "boundary_edges": 0, "area_ratio": 1.0, "component_coverage": 1.0,
    "pinch_vertices": 0, "components_out": 1,
}


def metrics(mv, **kw):
    m = {
        "status": "ok", "tris_out": 1000, "mean_vis": mv, "haus_vis": 0.01, "t2c_mean_vis": mv, "manifold": True,
        "watertight": True, "hidden_area_share": 0.0, "sliver_area_share": 0.0, "sliver_tri_share": 0.0,
        "boundary_edges": 0, "area_ratio": 0.99, "component_coverage": 1.0, "normal_dev_vis_deg": 3.0,
        "normal_dev_vis_p95_deg": 8.0, "back_facing_vis_share": 0.0, "bake_wrong_share": 0.0,
        "sil_iou_min": 0.95, "sil_contour_px_max": 2.0, "pinch_vertices": 0, "components_out": 1,
    }
    m.update(kw)
    return m


class Fake:
    def __init__(self, tmp, table, props=None, *, selfrow=None, dynamic_tris: bool = False):
        self.tmp, self.table, self.ran, self.calls, self.measured_budgets = tmp, table, [], [], []
        self.selfrow = dict(SELF if selfrow is None else selfrow)
        self.dynamic_tris = dynamic_tris
        self.props = props or {
            "tris": 5000, "components": 1, "boundary_edges": 0, "closed_manifold": 1,
            "boundary_edge_share": 0.0, "hidden_area_share": 0.0, "budget_ratio": 0.2,
            "tris_per_component": 1000.0, "budget": 1000, "genus": 0, "nonmanifold_edges": 0,
        }

    def measure(self, mesh, budget):
        self.measured_budgets.append(budget)
        p = dict(self.props)
        p["budget"] = int(budget)
        if p.get("tris"):
            p["budget_ratio"] = budget / p["tris"]
        if p.get("components") is not None:
            p["tris_per_component"] = budget / max(p["components"], 1)
        return p, dict(self.selfrow), [["info", str(mesh)]]

    def run(self, arm, mesh, budget, name, extra_set=()):
        self.ran.append(arm)
        self.calls.append((arm, int(budget), tuple(extra_set)))
        p = self.tmp / "fake" / f"{name}_b{budget}.glb"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"arm": arm, "budget": int(budget)}), encoding="utf-8")
        return {
            "rc": 0, "status": "ok", "candidate": str(p), "wall_s": 0.5,
            "command": ["fymesher", "run", arm, "--set", f"budget.tris={int(budget)}"],
        }

    def score(self, ref, cand, name, samples=None):
        info = json.loads(Path(cand).read_text(encoding="utf-8"))
        row = dict(self.table[info["arm"]])
        if self.dynamic_tris:
            row["tris_out"] = info["budget"]
        return row, 0.25, ["bench-score"]


def tree3(*, parent_fb=None, global_fb=None):
    leaf = {
        "id": "L",
        "candidates": [
            {"rank": 1, "arm": "A"}, {"rank": 2, "arm": "B"},
            {"rank": 3, "arm": "C"}, {"rank": 4, "arm": "D"},
        ],
    }
    root: dict = {
        "id": "r",
        "branches": [
            {
                "when": {"prop": "budget_ratio", "op": "<", "value": 0.1},
                "when_text": "budget_ratio < 0.1",
                "node": {"id": "X", "candidates": [{"rank": 1, "arm": "X1"}]},
            },
            {"when": {"always": True}, "node": leaf},
        ],
    }
    if parent_fb is not None:
        root["fallback_ranking"] = list(parent_fb)
    doc: dict = {"schema": route.TREE_SCHEMA, "tree_version": "t", "root": root}
    if global_fb is not None:
        doc["fit"] = {"global_ranking": list(global_fb)}
    return doc


@pytest.fixture
def mesh(tmp_path):
    m = tmp_path / "in" / "m.obj"
    m.parent.mkdir()
    m.write_text("v 0 0 0\n")
    return m


# ---- tree walk
def test_walk_tree_records_cut_and_measured():
    path, leaf = route.walk_tree(tree3(), {"budget_ratio": 0.05})
    assert leaf["id"] == "X"
    t = path[0]["tests"][0]
    assert (t["prop"], t["cut"], t["measured"], t["holds"]) == ("budget_ratio", 0.1, 0.05, True)
    path, leaf = route.walk_tree(tree3(), {"budget_ratio": 0.2})
    assert leaf["id"] == "L" and path[0]["branch"] == 1


def test_walk_tree_missing_property_falls_through_not_crash():
    _, leaf = route.walk_tree(tree3(), {})
    assert leaf["id"] == "L"


def test_shipped_tree_walks_for_both_wants():
    tree = json.loads(TREE.read_text())
    props = {
        "want": "tris", "boundary_edge_share": 0.0, "hidden_area_share": 0.0, "budget_ratio": 0.05,
        "tris_per_component": 100.0, "components": 1, "closed_manifold": 1,
    }
    _, leaf = route.walk_tree(tree, props)
    assert route.ranked_candidates(leaf)[0]["status"] == "fitted"
    _, qleaf = route.walk_tree(tree, dict(props, want="quads"))
    assert qleaf["id"] == "rt.quads"
    q_arms = [c["arm"] for c in route.ranked_candidates(qleaf)]
    assert "builtin:remesh-quad-dominant" in q_arms
    assert "builtin:remesh-quad" in q_arms
    assert "builtin:remesh-quad+flow" in q_arms


# ---- guards & arbiter selection (mutant killers: guard removed, arbiter picks worst)
def test_exact_slivers_only_admits_surface_preserving_decimation(tmp_path, mesh):
    plain = metrics(2e-15, haus_vis=3e-12, area_ratio=1.0, sil_iou_min=1.0, sil_contour_px_max=0,
                    normal_dev_vis_deg=4e-7, normal_dev_vis_p95_deg=1.2e-6,
                    sliver_area_share=.644, sliver_tri_share=.238)

    def run(name, **options):
        table = {"A": metrics(.003), "B": metrics(.004), "C": metrics(.005), "builtin:decimate": plain}
        return route.route(mesh, 1000, tmp_path / name, backend=Fake(tmp_path, table), tree=tree3(), **options)

    old = run("old")
    assert old["winner"]["arm"] == "A"
    new = run("new", exact_slivers=True)
    assert new["winner"]["arm"] == "builtin:decimate"
    assert new["comparator_status"] == old["comparator_status"] == "dropped_failed_abs_guards"
    assert new["candidates"][-1]["waived_sliver_reasons"] == old["comparator_guard_reasons"]
    for key, bad in [("haus_vis", .001), ("normal_dev_vis_p95_deg", .1), ("sil_iou_min", .999),
                     ("back_facing_vis_share", .001), ("watertight", False), ("area_ratio", .99),
                     ("sliver_area_share", None), ("normal_dev_vis_deg", float("nan")), ("tris_out", 1002)]:
        value = plain[key]
        plain[key] = bad
        assert run(key, exact_slivers=True)["winner"]["arm"] == "A", key
        plain[key] = value


def test_guard_failing_candidate_cannot_win(tmp_path, mesh):
    table = {
        "A": metrics(0.001, hidden_area_share=0.5),  # best error but folds hidden pockets: guard fail
        "B": metrics(0.004), "C": metrics(0.003, manifold=False), "builtin:decimate": metrics(0.005),
    }
    be = Fake(tmp_path, table)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=tree3(), k=3)
    assert doc["winner"]["arm"] == "B"
    assert not doc["widening"]["triggered"]
    byarm = {c["arm"]: c for c in doc["candidates"]}
    assert byarm["A"]["guard_reasons"] and byarm["C"]["guard_reasons"]
    assert json.loads((tmp_path / "out" / "routed.glb").read_text())["arm"] == "B"


def test_arbiter_picks_lowest_mean_vis_and_breaks_ties_by_rank(tmp_path, mesh):
    table = {
        "A": metrics(0.006),
        "B": metrics(0.002),
        "C": metrics(0.009),
        "builtin:decimate": metrics(0.007),
    }
    doc = route.route(mesh, 1000, tmp_path / "o1", backend=Fake(tmp_path / "o1", table), tree=tree3(), k=3)
    assert doc["winner"]["arm"] == "B"
    # Tie on mean_vis -> lower rank (earlier in rows) wins
    tie_table = {
        "A": metrics(0.003),
        "B": metrics(0.003),
        "C": metrics(0.005),
        "builtin:decimate": metrics(0.007),
    }
    doc2 = route.route(mesh, 1000, tmp_path / "o2", backend=Fake(tmp_path / "o2", tie_table), tree=tree3(), k=3)
    assert doc2["winner"]["arm"] == "A"


def test_comparator_guard_uses_shared_function(tmp_path, mesh):
    # candidate A's haus_vis is 3x the plain-decimation comparator's: the shared comparative guard refuses it
    table = {
        "A": metrics(0.001, haus_vis=0.03), "B": metrics(0.004), "C": metrics(0.006),
        "builtin:decimate": metrics(0.005),
    }
    doc = route.route(mesh, 1000, tmp_path / "out", backend=Fake(tmp_path, table), tree=tree3(), k=3)
    assert any("haus_vis" in r for r in {c["arm"]: c for c in doc["candidates"]}["A"]["guard_reasons"])
    assert doc["winner"]["arm"] == "B"


def test_no_candidate_passes_returns_best_failing_mesh_with_reasons(tmp_path, mesh):
    """FYM-RT2: nothing passes -> status no_candidate_passed, the best guard-FAILING candidate is returned (separate file
    name, never `routed.*`) with its failing guards; ONE wave of m, then stop."""
    bad = metrics(0.001, hidden_area_share=0.9)
    worse = metrics(0.0005, hidden_area_share=0.9, components_out=5, pinch_vertices=3)
    table = {a: bad for a in ("A", "B", "C", "D", "builtin:decimate", "G1", "G2", "G3", "G4", "G5")}
    table["B"] = worse
    tr = tree3(global_fb=["A", "B", "C", "D", "G1", "G2", "G3", "G4", "G5"])
    be = Fake(tmp_path, table)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=tr, k=3)
    assert doc["winner"] is None and doc["status"] == "no_candidate_passed"
    assert doc["widening"]["triggered"] and not doc["widening"]["rescued"]
    assert doc["widening"]["tried_arms"] == ["D", "G1", "G2"] and doc["widening"]["waves"] == 1
    assert doc["widening"]["cap"] == {"m": 3, "untried_left": 3}
    assert not {"G3", "G4", "G5"} & set(be.ran)  # the cap: no second wave
    bf = doc["best_failing"]
    assert bf["arm"] != "B" and bf["guard_reasons"] and any("hidden_area_share" in r for r in bf["guard_reasons"])
    # Under MP1 visible-area guard, hidden_area_share=0.9 also drops area_ratio_visible (2 reasons vs B's 4 reasons)
    assert len(bf["guard_reasons"]) == 2  # fewest failing guards wins, B (4 reasons) does not
    assert Path(bf["mesh"]).is_file() and Path(bf["mesh"]).name == "routed_best_failing.glb"
    assert not (tmp_path / "out" / "routed.glb").exists()


def test_widen_m_sets_the_wave_size_and_zero_disables_widening(tmp_path, mesh):
    bad = metrics(0.001, hidden_area_share=0.9)
    table = {a: bad for a in ("A", "B", "C", "D", "builtin:decimate", "G1", "G2", "G3")}
    tr = tree3(global_fb=["D", "G1", "G2", "G3"])
    be = Fake(tmp_path / "m5", table)
    doc = route.route(mesh, 1000, tmp_path / "o5", backend=be, tree=tr, k=3, widen_m=5)
    assert doc["widening"]["tried_arms"] == ["D", "G1", "G2", "G3"]
    be0 = Fake(tmp_path / "m0", table)
    doc0 = route.route(mesh, 1000, tmp_path / "o0", backend=be0, tree=tr, k=3, widen_m=0)
    assert doc0["widening"]["tried_arms"] == [] and doc0["status"] == "no_candidate_passed"
    assert doc0["widening"]["triggered"] is False and doc0["widening"]["waves"] == 0
    assert doc0["widening"]["cap"] == {"m": 0, "untried_left": 4}
    assert doc0["best_failing"]["guard_reasons"]


def test_best_failing_prefers_usable_on_budget_and_lowest_mean_vis_tiebreak(tmp_path, mesh):
    # Equal-reason failing arms: lowest mean_vis must win (catches tie-break mutant)
    table = {
        "A": metrics(0.009, hidden_area_share=0.9),
        "B": metrics(0.002, hidden_area_share=0.9),
        "C": metrics(0.005, hidden_area_share=0.9),
        "builtin:decimate": metrics(0.008, hidden_area_share=0.9),
    }
    doc = route.route(mesh, 1000, tmp_path / "tie", backend=Fake(tmp_path / "tie", table), tree=tree3(), k=3, widen_m=0)
    assert doc["status"] == "no_candidate_passed"
    assert doc["best_failing"]["arm"] == "B"

    # An on-budget mesh with 2 geometry guard failures must beat an over-budget stall (1 short-circuited tris_out
    # reason) AND an empty 0-face mesh (1 short-circuited status=empty reason)
    table2 = {
        "A": metrics(0.0001, tris_out=9000),  # stalled 9x over budget -> 1 usable_row reason
        "B": metrics(0.004, hidden_area_share=0.9, normal_dev_vis_deg=60.0),  # on-budget -> 2 geometry reasons
        "C": {**metrics(0.001), "status": "empty", "tris_out": 0, "mean_vis": None},  # 0-face empty -> 1 reason
        "builtin:decimate": metrics(0.0002, tris_out=8000),
    }
    doc2 = route.route(mesh, 1000, tmp_path / "ord", backend=Fake(tmp_path / "ord", table2), tree=tree3(), k=3, widen_m=0)
    assert doc2["status"] == "no_candidate_passed"
    assert doc2["best_failing"]["arm"] == "B"


def test_time_cap_stops_the_widening_wave(tmp_path, mesh):
    bad = metrics(0.001, hidden_area_share=0.9)
    table = {a: bad for a in ("A", "B", "C", "D", "builtin:decimate", "G1", "G2")}
    tr = tree3(global_fb=["D", "G1", "G2"])
    doc = route.route(mesh, 1000, tmp_path / "out", backend=Fake(tmp_path, table), tree=tr, k=3, time_cap_s=1e-9)  # exhausted at once (<= 0 is refused since FYM-RT3 F6)
    assert doc["status"] == "no_candidate_passed"
    assert all(r["status"] == "skipped_time_cap" for r in doc["candidates"][1:])
    assert doc["widening"]["waves"] == 0 or all(r["status"] == "skipped_time_cap" for r in doc["candidates"] if r.get("widened_from"))


def test_unacceptable_comparator_is_not_an_anchor():
    bad = metrics(0.005, normal_dev_vis_deg=70.0)  # folded normals: fails its own absolute guard
    assert route.comparator_for(bad, SELF, 1000) is None
    assert route.comparator_for(metrics(0.005), SELF, 1000) is not None
    # so a candidate is not dragged down to a bad comparator's silhouette
    cand = metrics(0.001, sil_iou_min=0.80)
    assert route.guard_reasons(cand, SELF, 1000, route.comparator_for(bad, SELF, 1000)) == []


def test_comparator_none_still_blocks_pinch_fragmentation_and_area_drop():
    # When comparator is absent (None), input-anchored pinch/components/area/normal guards must still block defects
    pinched = metrics(0.001, pinch_vertices=2)
    assert any("pinch_vertices" in r for r in route.guard_reasons(pinched, SELF, 1000, None))
    shattered = metrics(0.001, components_out=4)
    assert any("components_out" in r for r in route.guard_reasons(shattered, SELF, 1000, None))
    shrunk = metrics(0.001, area_ratio=0.50)
    assert any("area_ratio" in r for r in route.guard_reasons(shrunk, SELF, 1000, None))
    folded = metrics(0.001, normal_dev_vis_deg=60.0)
    assert any("normal_dev_vis_deg" in r for r in route.guard_reasons(folded, SELF, 1000, None))


# ---- widening fallback (point 3(iii))
def test_widening_rescues_when_all_leaf_and_comparator_fail(tmp_path, mesh):
    bad = metrics(0.001, normal_dev_vis_deg=70.0)
    table = {
        "A": bad, "B": bad, "C": bad, "D": bad,
        "builtin:decimate": bad,
        "P1": bad,
        "P2": metrics(0.004),
        "G1": metrics(0.003),
    }
    tr = tree3(global_fb=["A", "D", "P1", "P2", "G1"])
    be = Fake(tmp_path, table)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=tr, k=3)
    assert doc["status"] == "ok"
    assert doc["winner"]["arm"] == "P2"
    assert doc["widening"]["triggered"] is True
    assert doc["widening"]["rescued"] is True
    assert doc["widening"]["waves"] == 1
    assert doc["widening"]["tried_arms"] == ["D", "P1", "P2"]  # next m=3 by global rank, tried arms skipped
    assert doc["widening"]["sources_used"] == ["global"]
    assert "G1" not in be.ran
    assert (tmp_path / "out" / "routed.glb").is_file()


def test_widening_is_capped_at_one_wave_and_comparator_alone_can_pass(tmp_path, mesh):
    bad = metrics(0.001, hidden_area_share=0.9)
    # Wave (D, P1, P2) all fail; G1 would pass but sits in a second wave that must never run
    table = {
        "A": bad, "B": bad, "C": bad, "D": bad, "builtin:decimate": bad,
        "P1": bad, "P2": bad, "G1": metrics(0.0035),
    }
    tr = tree3(global_fb=["P1", "P2", "D", "G1"])
    be = Fake(tmp_path / "o1", table)
    doc = route.route(mesh, 1000, tmp_path / "o1", backend=be, tree=tr, k=3)
    assert doc["status"] == "no_candidate_passed" and doc["winner"] is None
    assert doc["widening"]["waves"] == 1 and "G1" not in be.ran

    # All leaf candidates fail while comparator alone passes with poor error -> the one wave rescues with better P1
    table2 = {
        "A": bad, "B": bad, "C": bad, "D": bad,
        "builtin:decimate": metrics(0.010),
        "P1": metrics(0.002),
        "P2": metrics(0.008),
    }
    doc2 = route.route(mesh, 1000, tmp_path / "o2", backend=Fake(tmp_path / "o2", table2), tree=tr, k=3)
    assert doc2["status"] == "ok" and doc2["winner"]["arm"] == "P1"
    assert doc2["widening"]["triggered"] is True and doc2["widening"]["rescued"] is True


def test_widening_does_not_pull_tris_arms_when_want_quads(tmp_path, mesh):
    bad = metrics(0.001, hidden_area_share=0.9)
    tr = {
        "schema": route.TREE_SCHEMA, "tree_version": "q",
        "fit": {"global_ranking": ["tris_arm_must_not_run"]},
        "root": {
            "id": "rt.root",
            "branches": [
                {
                    "when": {"prop": "want", "op": "==", "value": "quads"},
                    "node": {"id": "rt.quads", "candidates": [
                        {"rank": 1, "arm": "q1"}, {"rank": 2, "arm": "q2"}, {"rank": 3, "arm": "q3"},
                    ]},
                },
                {"when": {"always": True}, "node": {"id": "t", "candidates": [{"rank": 1, "arm": "t1"}]}},
            ],
        },
    }
    table = {"q1": bad, "q2": bad, "q3": metrics(0.004)}
    be = Fake(tmp_path, table)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=tr, k=2, want="quads")
    assert doc["winner"]["arm"] == "q3"
    assert "tris_arm_must_not_run" not in be.ran


# ---- budget passed per cell (mutant killer #4)
def test_budget_passed_per_cell_in_route_and_evaluate(tmp_path, mesh):
    # Candidate outputs 1000 tris fixed: passes at budget=1000, fails at budget=500
    fixed_table = {a: metrics(0.002 + i * 0.001, tris_out=1000) for i, a in enumerate(("A", "B", "C", "D", "builtin:decimate"))}
    b_hi = Fake(tmp_path / "hi", fixed_table)
    doc_hi = route.route(mesh, 1000, tmp_path / "out_hi", backend=b_hi, tree=tree3(), k=3)
    assert doc_hi["status"] == "ok"
    assert all(b == 1000 for _, b, _ in b_hi.calls) and b_hi.measured_budgets == [1000]

    b_lo = Fake(tmp_path / "lo", fixed_table)
    doc_lo = route.route(mesh, 500, tmp_path / "out_lo", backend=b_lo, tree=tree3(), k=3)
    assert doc_lo["status"] == "no_candidate_passed"
    assert all(b == 500 for _, b, _ in b_lo.calls) and b_lo.measured_budgets == [500]
    assert all(any("tris_out" in g for g in c["guard_reasons"]) for c in doc_lo["candidates"])

    # Also verify CliBackend.arm_command propagates budget and +flow --set
    cli = route.CliBackend("/bin/true", tmp_path / "cliwork")
    cmd500 = cli.arm_command("builtin:decimate", mesh, 500, tmp_path / "d")
    cmd1200 = cli.arm_command("builtin:decimate", mesh, 1200, tmp_path / "d")
    assert "budget.tris=500" in cmd500 and "budget.tris=1200" in cmd1200
    cmd_vc = cli.arm_command("vc_ours", mesh, 777, tmp_path / "d")
    assert "--faces" in cmd_vc and "777" in cmd_vc
    cmd_flow = cli.arm_command("builtin:remesh-quad+flow", mesh, 900, tmp_path / "d")
    assert "builtin:remesh-quad" in cmd_flow and "quad.integer_solver=flow" in cmd_flow and "budget.tris=900" in cmd_flow


# ---- static / time cap / determinism / refusals / sandbox
def test_static_runs_only_top1_arbiter_runs_k_plus_comparator(tmp_path, mesh):
    table = {a: metrics(0.002 + i * 0.001) for i, a in enumerate(("A", "B", "C", "builtin:decimate"))}
    b1 = Fake(tmp_path, table)
    route.route(mesh, 1000, tmp_path / "o1", backend=b1, tree=tree3(), k=3, arbiter=False)
    assert b1.ran == ["A"]
    b2 = Fake(tmp_path, table)
    route.route(mesh, 1000, tmp_path / "o2", backend=b2, tree=tree3(), k=3, arbiter=True)
    assert b2.ran == ["A", "B", "C", "builtin:decimate"]


def test_time_cap_skips_later_candidates(tmp_path, mesh):
    table = {a: metrics(0.002) for a in ("A", "B", "C", "builtin:decimate")}
    doc = route.route(mesh, 1000, tmp_path / "out", backend=Fake(tmp_path, table), tree=tree3(), k=3, time_cap_s=1e-9)  # exhausted at once (<= 0 is refused since FYM-RT3 F6)
    assert doc["candidates"][0]["status"] != "skipped_time_cap"  # the first candidate always runs
    assert all(c["status"] == "skipped_time_cap" for c in doc["candidates"][1:])


def test_route_json_is_deterministic(tmp_path, mesh):
    table = {a: metrics(0.002 + i * 0.001) for i, a in enumerate(("A", "B", "C", "builtin:decimate"))}

    def once(name):
        doc = route.route(mesh, 1000, tmp_path / name, backend=Fake(tmp_path / name, table), tree=tree3(), k=3)
        s = json.dumps(doc, sort_keys=True, default=str)
        return s.replace(name, "OUT")

    d = json.loads(once("o1"))
    e = json.loads(once("o2"))
    for x in (d, e):
        x.pop("seconds_total")
        for c in x["candidates"]:
            c.pop("candidate_path", None)
            c.pop("seconds")
        x["winner"].pop("mesh")
    assert d == e


def test_refusals(tmp_path, mesh):
    be = Fake(tmp_path, {})
    with pytest.raises(route.Refused):
        route.route(mesh, 1000, mesh, backend=be, tree=tree3())  # out == in
    with pytest.raises(route.Refused):
        route.route(mesh, 0, tmp_path / "o", backend=be, tree=tree3())
    with pytest.raises(route.Refused):
        route.route(mesh, 10, tmp_path / "o", backend=be, tree=tree3(), k=0)
    with pytest.raises(route.Refused):
        route.route(tmp_path / "missing.obj", 10, tmp_path / "o", backend=be, tree=tree3())
    with pytest.raises(route.Refused):
        route.route(mesh, 10, mesh.parent, backend=be, tree=tree3())  # the input lies inside --out
    with pytest.raises(route.Refused):
        route.route(mesh, 10, tmp_path / "o", backend=be, tree=tree3(), want="splines")
    assert be.ran == []


def test_writes_only_below_out(tmp_path, mesh):
    table = {a: metrics(0.002) for a in ("A", "B", "C", "builtin:decimate")}
    out = tmp_path / "sandbox" / "out"
    before = {p for p in tmp_path.rglob("*") if p.is_file() and "fake" not in p.parts}
    route.route(mesh, 1000, out, backend=Fake(tmp_path, table), tree=tree3(), k=3)
    after = {p for p in tmp_path.rglob("*") if p.is_file() and "fake" not in p.parts}
    assert all(out in p.parents for p in after - before)
    assert mesh.read_text() == "v 0 0 0\n"


# ---- held-out fitting & mechanical leak proof (point 1 + mutant killer #3)
def test_holdout_fit_never_sees_the_model(monkeypatch):
    cells = fit_tree.load_cells(CELLS)
    seen = []
    orig = fit_tree.cell_losses

    def spy(cell, pool):
        seen.append(cell["model"])
        return orig(cell, pool)

    monkeypatch.setattr(fit_tree, "cell_losses", spy)
    for m in ("crane-blub", "ph-dead-tree-trunk"):
        seen.clear()
        tree = fit_tree.fit_holdout(cells, m)
        assert m not in seen and len(seen) == 27
        assert m not in tree["fit"]["fitted_on_models"] and tree["fit"]["cells"] == 27
        # no leaf evidence names the held-out model either
        assert m not in json.dumps(tree)
    with pytest.raises(ValueError):
        fit_tree.holdout(cells, "no-such-model")


def test_fit_forbid_models_fails_if_heldout_model_in_inputs():
    cells = fit_tree.load_cells(CELLS)
    with pytest.raises(ValueError, match="crane-blub"):
        fit_tree.fit(cells, forbid_models=("crane-blub",))


def test_holdout_mechanical_non_interference_all_models():
    """Mutating EVERY field of held-out model M (props, metrics, adding an arm unique to M) must leave M's fitted
    tree, cut values, leaf/parent/global rankings, candidate pool, arm (b), and tie-breaks bit-for-bit identical."""
    cells = fit_tree.load_cells(CELLS)
    models = sorted({c["model"] for c in cells})
    assert len(models) == 10
    for m in models:
        clean_tree = fit_tree.fit_holdout(cells, m)
        poisoned = copy.deepcopy(cells)
        for c in poisoned:
            if c["model"] == m:
                c["budget"] = 999999
                for k in list(c["props"]):
                    if isinstance(c["props"][k], (int, float)):
                        c["props"][k] = 123456.789
                c["input_metrics"]["hidden_area_share"] = 0.99
                c["arms"]["recipe:recipes/game/__poison_only_in_" + m + ".json"] = metrics(1e-9, tris_out=999999)
                for a in list(c["arms"]):
                    c["arms"][a]["mean_vis"] = 1e-12
        poisoned_tree = fit_tree.fit_holdout(poisoned, m)
        assert json.dumps(clean_tree, sort_keys=True) == json.dumps(poisoned_tree, sort_keys=True)
        assert "__poison_only_in_" not in json.dumps(poisoned_tree)
        assert m not in json.dumps(poisoned_tree)


def test_evaluate_heldout_never_leaks_and_passes_budget_per_cell(tmp_path, monkeypatch):
    """Spies on fit_tree.fit inside evaluate.evaluate_dataset: catches disabled holdout filter AND missing budget."""
    synth_cells = []
    models = [f"m{i}" for i in range(5)]
    for i, m in enumerate(models):
        for b in (1000, 300):
            synth_cells.append({
                "model": m, "budget": b,
                "props": {
                    "tris": 5000, "components": 1, "boundary_edges": 0, "closed_manifold": 1,
                    "boundary_edge_share": 0.0, "hidden_area_share": 0.0 if i < 2 else 0.30,
                    "budget": b, "budget_ratio": b / 5000.0, "tris_per_component": float(b),
                },
                "input_metrics": dict(SELF),
                "arms": {
                    "builtin:decimate": metrics(0.010, tris_out=b),
                    "recipe:recipes/game/a.json": metrics(0.002 if i < 2 else 0.008, tris_out=b),
                    "recipe:recipes/game/b.json": metrics(0.008 if i < 2 else 0.002, tris_out=b),
                    "bl_collapse": metrics(0.006, tris_out=b),
                },
            })
    fit_calls = []
    orig_fit = fit_tree.fit

    def spy_fit(c_in, **kw):
        fit_calls.append((sorted({c["model"] for c in c_in}), kw.get("forbid_models")))
        return orig_fit(c_in, **kw)

    monkeypatch.setattr(fit_tree, "fit", spy_fit)
    mesh_map = {}
    for m in models:
        mp = tmp_path / "meshes" / f"{m}.obj"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("v 0 0 0\n")
        mesh_map[m] = mp

    table = {
        "builtin:decimate": metrics(0.010),
        "recipe:recipes/game/a.json": metrics(0.003),
        "recipe:recipes/game/b.json": metrics(0.004),
    }
    be = Fake(tmp_path / "be", table, dynamic_tris=True)
    heldout, insample = evaluate.evaluate_dataset(
        synth_cells, ["m0", "m2"], [0, 1], be, tmp_path / "eval_out", mesh_for_model=mesh_map
    )
    assert len(heldout) == 4 and len(insample) == 4
    # First call is insample (all 5 models), next calls are held-out for m0 and m2 (must NOT include m0 / m2)
    assert fit_calls[0][0] == models
    assert "m0" not in fit_calls[1][0] and fit_calls[1][1] == ("m0",)
    assert "m2" not in fit_calls[2][0] and fit_calls[2][1] == ("m2",)
    # Distinct budgets (1000 and 300) were passed per cell to backend.run
    ran_budgets = {b for _, b, _ in be.calls}
    assert ran_budgets == {1000, 300}
    assert {r["arms"]["d_routed_arbiter_k3"]["tris_out"] for r in heldout} == {1000, 300}


# ---- minimum-gap rule (point 3(ii))
def test_min_gap_rule_rejects_noise_cuts():
    # Construct 10 cells where hidden_area_share differs only by 7e-6 (4.8e-5 vs 5.5e-5) and components by 207 vs 210:
    # BOTH must be rejected by MIN_ABS_GAP / MIN_REL_GAP even though splitting would drop loss drastically!
    cells = []
    for i in range(10):
        lo_grp = i < 5
        cells.append({
            "model": f"m{i}", "budget": 1000,
            "props": {
                "tris": 10000, "components": 207 if lo_grp else 210, "boundary_edges": 0, "closed_manifold": 1,
                "boundary_edge_share": 0.0020 if lo_grp else 0.0023,
                "hidden_area_share": 4.8e-5 if lo_grp else 5.5e-5,
                "budget": 1000, "budget_ratio": 0.10 if lo_grp else 0.101,
                "tris_per_component": 4.83 if lo_grp else 4.76,
            },
            "input_metrics": dict(SELF),
            "arms": {
                "builtin:decimate": metrics(0.010, tris_out=1000),
                "recipe:recipes/game/a.json": metrics(0.001 if lo_grp else 0.009, tris_out=1000),
                "recipe:recipes/game/b.json": metrics(0.009 if lo_grp else 0.001, tris_out=1000),
            },
        })
    tree = fit_tree.fit(cells)
    body = tree["root"]["branches"][1]["node"]
    assert "branches" not in body, f"noise-level split should have been refused, got: {body.get('question')}"

    # Now make hidden_area_share a genuine separation (0.00 vs 0.25): split MUST be accepted
    for i, c in enumerate(cells):
        c["props"]["hidden_area_share"] = 0.0 if i < 5 else 0.25
    tree2 = fit_tree.fit(cells)
    body2 = tree2["root"]["branches"][1]["node"]
    assert "branches" in body2 and body2["branches"][0]["when"]["prop"] == "hidden_area_share"
    assert body2["branches"][0]["when"]["value"] >= 0.05


def test_held_out_tree_differs_from_full_tree_and_fit_is_deterministic():
    cells = fit_tree.load_cells(CELLS)
    full = fit_tree.fit(cells)
    assert json.dumps(full, sort_keys=True) == json.dumps(fit_tree.fit(cells), sort_keys=True)
    held = fit_tree.fit_holdout(cells, "ph-portable-generator")
    assert held["fit"]["fitted_on_models"] != full["fit"]["fitted_on_models"]


def test_shipped_router_v1_is_the_mechanical_fit():
    cells = fit_tree.load_cells(CELLS)
    assert json.loads(TREE.read_text()) == json.loads(json.dumps(fit_tree.fit(cells)))


def test_fit_uses_the_router_guard_function():
    # an arm whose stored row fails a guard must score PENALTY in the fit, however low its mean_vis
    cell = {
        "model": "m", "budget": 100, "input_metrics": dict(SELF),
        "arms": {
            "builtin:decimate": metrics(0.01, tris_out=100),
            "recipe:recipes/game/x.json": metrics(0.0001, tris_out=100, hidden_area_share=0.9),
        },
    }
    loss = fit_tree.cell_losses(cell, ["builtin:decimate", "recipe:recipes/game/x.json"])
    assert loss["builtin:decimate"] == 1.0 and loss["recipe:recipes/game/x.json"] == fit_tree.PENALTY


# ---- CLI (real binary)
# ---- FYM-RT2: properties, ranking formula, leaf size, set v2
def test_derive_properties_crease_values_come_from_cli_fields_only():
    info = {"topology": {"faces": 100, "components": 2, "boundary_edges": 0, "closed_manifold": True,
                         "nonmanifold_edges": 0, "euler": 2, "edges": 150}}
    feats = {35: {"feature_edges": 15, "feature_length_per_sqrt_area": 4.5}, 15: {"feature_edges": 60}}
    p = route.derive_properties(info, {"hidden_area_share": 0.1}, 50, feats)
    assert p["crease35_length"] == 4.5 and p["crease15_share"] == 60 / 150  # FYM-FIX306: 35 deg is a length now
    assert "crease35_share" not in p
    assert route.derive_properties(info, {}, 50)["crease35_length"] is None  # not measured -> None, never a guess
    open_info = {"topology": dict(info["topology"], closed_manifold=False)}
    assert route.derive_properties(open_info, {}, 50, feats)["genus"] is None


def test_every_fit_prop_is_named_in_the_tree_file_and_documented():
    assert {"crease35_length", "crease15_share", "genus"} <= set(fit_tree.FIT_PROPS)
    tree = json.loads(TREE.read_text())
    named = {m["name"] for m in tree["measurable_properties"]}
    assert set(fit_tree.FIT_PROPS) <= named
    assert set(fit_tree.FIT_PROPS) <= set(fit_tree.PROP_TEXT) and set(fit_tree.FIT_PROPS) <= set(fit_tree.MIN_ABS_GAP)

    def props_used(n):
        if "branches" not in n:
            return set()
        out = {b["when"]["prop"] for b in n["branches"] if "prop" in b["when"]}
        for b in n["branches"]:
            out |= props_used(b["node"])
        return out
    assert props_used(tree["root"]) <= named
    # the property the validator found missing is actually used by the shipped tree
    assert "crease35_length" in props_used(tree["root"])


def test_ranking_is_the_stated_shrunk_estimate_and_small_leaves_defer_to_the_global_ranking():
    cells = [{"model": f"m{i}"} for i in range(6)]
    losses = [{"X": 1.0, "Y": 3.0} for _ in range(5)] + [{"X": 2.5, "Y": 1.0}]
    glob = {a: sum(l[a] for l in losses) / 6 for a in ("X", "Y")}  # X 1.417, Y 2.667
    # one-model leaf {5}: leaf says Y is better; weight 1/(1+3) = 0.25 keeps the global winner X first
    ranked, score = fit_tree._rank_arms([5], cells, losses, ["X", "Y"], glob, 3.0)
    w = 1 / 4
    assert score["Y"] == pytest.approx(w * 1.0 + (1 - w) * glob["Y"]) and score["X"] == pytest.approx(w * 2.5 + (1 - w) * glob["X"])
    assert ranked == ["X", "Y"]
    # the same evidence in a leaf of 6 models is just the global ranking again, and the formula holds
    ranked6, score6 = fit_tree._rank_arms(list(range(6)), cells, losses, ["X", "Y"], glob, 3.0)
    assert score6["X"] == pytest.approx(glob["X"]) and ranked6[0] == "X"
    assert fit_tree.leaf_weight(3, 3.0) == 0.5 and fit_tree.leaf_weight(0, 3.0) == 0.0
    tree = json.loads(TREE.read_text())
    assert tree["fit"]["ranking_formula"] == fit_tree.RANKING_FORMULA and tree["fit"]["shrink_models"] == 3.0
    cand = tree["root"]["branches"][1]["node"]
    while "branches" in cand:
        cand = cand["branches"][0]["node"]
    ev = cand["candidates"][0]["evidence"]
    assert ev["leaf_weight"] == pytest.approx(fit_tree.leaf_weight(ev["leaf_n_models"], 3.0), abs=1e-4)
    assert "global_mean_loss" in ev and "mean_loss_in_leaf" in ev


def test_min_leaf_models_refuses_a_split_made_of_too_few_models():
    cells = []
    for i in range(8):  # 2 models x 4 budgets on the low side, 4 models on the high side: strong separation
        lo = i < 4
        cells.append({
            "model": f"m{i % 2}" if lo else f"h{i}", "budget": 1000 + i,
            "props": {"tris": 10000, "components": 1, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
                      "hidden_area_share": 0.0 if lo else 0.30, "budget": 1000, "budget_ratio": 0.1, "tris_per_component": 1000.0},
            "input_metrics": dict(SELF),
            "arms": {"builtin:decimate": metrics(0.010, tris_out=1000),
                     "recipe:recipes/game/a.json": metrics(0.001 if lo else 0.009, tris_out=1000),
                     "recipe:recipes/game/b.json": metrics(0.009 if lo else 0.001, tris_out=1000)},
        })
    split_ok = fit_tree.fit(cells, min_leaf_models=2)["root"]["branches"][1]["node"]
    assert "branches" in split_ok
    refused = fit_tree.fit(cells, min_leaf_models=3)["root"]["branches"][1]["node"]
    assert "branches" not in refused


def test_static_replay_on_stored_cells_beats_the_rt1v_static_pick():
    cells = fit_tree.load_cells(CELLS)
    new = evaluate.static_replay(cells)
    assert new["total"] == 30
    # RT1v (6 props, shrink 2 cells, min leaf 4 cells) documented 10W / 0T / 20L vs Blender on the same cells (GLM-R8 F1:
    # with comparator guards the real static path never runs; through the real path it was 14 / 0 / 16). FYM-RT3: the
    # replay IS route.route(arbiter=False); RT2 tree through that path: 19W / 2T / 9L (the comparator-guarded number
    # pinned here before FYM-RT3 was 15W / 2T / 13L).
    assert new["vs_blender"] == "19W / 2T / 9L"
    again = evaluate.static_replay(cells)
    assert again == new  # deterministic
    old_props = evaluate.static_replay(cells, props=fit_tree.FIT_PROPS[:6])
    # With the 34-arm pool + F1 real static path, 6-prop and 9-prop trees still pick different arms (crane-sdcc-building
    # @395/@1975) and the 9-prop tree splits at the root on a new property (crease35_share), though both differing picks
    # fail guards so aggregate W/T/L ties at 19W/2T/9L.
    assert old_props["cells"] != new["cells"]  # the new properties are used by the replay
    assert fit_tree.fit(cells)["root"]["branches"][1]["node"]["branches"][0]["when"]["prop"] in fit_tree.FIT_PROPS[6:]


def test_model_set_v2_is_out_of_family_and_budgets_follow_the_v1_rule():
    assert set(evaluate.MODELS_V2).isdisjoint(evaluate.MODELS) and len(evaluate.MODELS_V2) == 10
    text = (REPO / "docs" / "BEAT_BLENDER.md").read_text(encoding="utf-8")
    # Check v1 sections (sections 1-4, before any second held-out set section)
    sec2 = text.split("## 2. Models", 1)[1].split("## 3.", 1)[0]
    v1_cells_text = CELLS.read_text(encoding="utf-8")
    tree_text = TREE.read_text(encoding="utf-8")
    game_recipes_text = "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "recipes" / "game").glob("*.json"))
    for m in evaluate.MODELS_V2:
        assert f"`{m}`" not in sec2, f"{m} is one of the 10 v1 models of docs/BEAT_BLENDER.md section 2"
        assert m not in v1_cells_text, f"{m} leaked into cells_v1.json"
        assert m not in tree_text, f"{m} leaked into recipes/tree/router_v1.json"
        assert m not in game_recipes_text, f"{m} named in recipes/game/*.json"
        assert "private" not in evaluate.MODELS_V2[m]
    # the v1 budgets of docs/BEAT_BLENDER.md section 2 come out of the rule
    assert evaluate.budgets_for(26419) == [6605, 1321, 300] and evaluate.budgets_for(101802) == [25450, 5090, 1018]
    assert evaluate.budgets_for(14208) == [3552, 710, 300]
    with pytest.raises(ValueError):
        evaluate.build_cells_live(None, "x", Path("."), model_set="v1")
    with pytest.raises(ValueError, match="not in set v2"):
        evaluate.build_cells_live(None, "x", Path("."), model_set="v2", only_models=["crane-blub"])


def _v2_cells(models, budgets=(1000, 300)):
    out = []
    for i, m in enumerate(models):
        for b in budgets:
            out.append({
                "model": m, "budget": b,
                "props": {"tris": 5000, "components": 1, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
                          "hidden_area_share": 0.0, "budget": b, "budget_ratio": b / 5000.0, "tris_per_component": float(b)},
                "input_metrics": dict(SELF),
                "arms": {"builtin:decimate": metrics(0.010, tris_out=b)},
            })
    return out


def test_transfer_fits_on_v1_only_and_nothing_of_v2_reaches_the_fit(tmp_path, monkeypatch):
    v1 = fit_tree.load_cells(CELLS)
    v2_models = ["v2a", "v2b"]
    v2 = _v2_cells(v2_models)
    meshes = {}
    for m in v2_models:
        mp = tmp_path / "meshes" / f"{m}.obj"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("v 0 0 0\n")
        meshes[m] = mp
    table = {"builtin:decimate": metrics(0.010), **{a: metrics(0.004) for a in fit_tree.fit(v1)["fit"]["pool"]}}
    clean_tree, rows = evaluate.evaluate_transfer(v1, v2, Fake(tmp_path / "be1", table, dynamic_tris=True), tmp_path / "o1",
                                                  mesh_for_model=meshes)
    assert len(rows) == 4 and {r["model"] for r in rows} == set(v2_models)
    assert set(clean_tree["fit"]["fitted_on_models"]) == {c["model"] for c in v1}
    assert all(r["arms"]["f_blender_stored"]["vs_blender"] == "-" and r["arms"]["d_routed_arbiter_k3"]["vs_blender"] == "n/a"
               for r in rows)
    # poisoning EVERYTHING of v2 (props, arm rows, a v2-only arm) leaves the fitted tree bit-for-bit identical
    poisoned = copy.deepcopy(v2)
    for c in poisoned:
        c["props"]["hidden_area_share"] = 0.99
        c["arms"]["recipe:recipes/game/__poison_only_in_v2.json"] = metrics(1e-9)
    poisoned_tree, _ = evaluate.evaluate_transfer(v1, poisoned, Fake(tmp_path / "be2", table, dynamic_tris=True), tmp_path / "o2",
                                                  mesh_for_model=meshes)
    assert json.dumps(clean_tree, sort_keys=True) == json.dumps(poisoned_tree, sort_keys=True)
    assert "__poison_only_in_" not in json.dumps(poisoned_tree) and not any(m in json.dumps(clean_tree) for m in v2_models)
    # fail closed: a v2 model among the fit cells is refused
    with pytest.raises(ValueError, match="v2a"):
        evaluate.evaluate_transfer(v1 + _v2_cells(["v2a"]), v2, Fake(tmp_path / "be3", table), tmp_path / "o3", mesh_for_model=meshes)


def test_v2_leak_all_10_real_models_poisoned_and_fail_closed(tmp_path):
    """Extend mechanical leak invariance to ALL 10 real set-v2 models: nothing of v2 reaches the fit, and injecting
    ANY real v2 model into fit_cells raises ValueError."""
    v1 = fit_tree.load_cells(CELLS)
    v2_models = sorted(evaluate.MODELS_V2)
    assert len(v2_models) == 10
    v2 = _v2_cells(v2_models, budgets=(1000,))
    meshes = {}
    for m in v2_models:
        mp = tmp_path / "meshes" / f"{m}.obj"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("v 0 0 0\n")
        meshes[m] = mp
    v1_tree_ref = fit_tree.fit(v1)
    table = {"builtin:decimate": metrics(0.010), **{a: metrics(0.004) for a in v1_tree_ref["fit"]["pool"]}}
    poisoned = copy.deepcopy(v2)
    for c in poisoned:
        c["budget"] = 999999
        for k in list(c["props"]):
            if isinstance(c["props"][k], (int, float)):
                c["props"][k] = 123456.789
        c["input_metrics"]["hidden_area_share"] = 0.99
        c["arms"][f"recipe:recipes/game/__poison_only_in_{c['model']}.json"] = metrics(1e-12, tris_out=999999)
    tr_poison, _ = evaluate.evaluate_transfer(
        v1, poisoned, Fake(tmp_path / "bep", table, dynamic_tris=True), tmp_path / "op", mesh_for_model=meshes
    )
    assert json.dumps(tr_poison, sort_keys=True) == json.dumps(v1_tree_ref, sort_keys=True)
    tr_dump = json.dumps(tr_poison)
    assert "__poison_only_in_" not in tr_dump
    for m in v2_models:
        assert m not in tr_dump
        with pytest.raises(ValueError, match=m):
            evaluate.evaluate_transfer(v1 + _v2_cells([m], budgets=(1000,)), v2, Fake(tmp_path / f"f_{m}", table),
                                       tmp_path / f"of_{m}", mesh_for_model=meshes)


def test_equal_face_count_recount():
    def cell(m, b, bl_tris, arm_tris, vs_bl, guard_ok=True):
        return {
            "model": m, "budget": b,
            "arms": {
                **{k: {"arm": "x", "tris_out": arm_tris, "guard_ok": guard_ok, "vs_blender": vs_bl, "vs_decimate": "T", "seconds": 1.0, "widened": False}
                   for k in evaluate.ARM_KEYS[:-1]},
                "f_blender_stored": {"arm": "bl_collapse", "tris_out": bl_tris, "guard_ok": True, "vs_blender": "-", "vs_decimate": "-", "seconds": None, "widened": False},
            },
        }
    rows = [
        cell("m1", 1000, 1000, 1015, "W", True),   # +1.5% <= 2%: included (W)
        cell("m2", 1000, 1000, 980, "T", True),    # -2.0% <= 2%: included (T)
        cell("m3", 1000, 1000, 1000, "L", False),  # 0.0% <= 2%, guard fail: included (L)
        cell("m4", 1000, 1000, 950, "W", True),    # -5.0% > 2%: excluded
        cell("m5", 1000, 1000, None, "L", False),  # no winner mesh: excluded
    ]
    eq = evaluate.equal_face_summary(rows, tol=0.02)
    s = eq["d_routed_arbiter_k3"]
    assert s["equal_cells"] == 3 and s["total"] == 5 and s["guard_pass"] == 2
    assert s["vs_blender"] == {"W": 1, "T": 1, "L": 1}


def _sphere(path: Path, n=24):
    verts, faces = [], []
    for i in range(n + 1):
        th = math.pi * i / n
        for j in range(n):
            ph = 2 * math.pi * j / n
            verts.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    for i in range(n):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            faces += [(a, c, b), (b, c, d)]
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in verts) + "".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in faces))


def _cli(args, **kw):
    return subprocess.run(
        [sys.executable, str(HERE / "route.py"), "--fymesher", BIN, *args],
        capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL, **kw,
    )


def _assert_file_is_what_was_reported(mesh, reference, tris_out):
    """FYM-STR7: open the judged mesh: its face count is the reported one and it lies inside the reference's bounds."""
    trimesh = pytest.importorskip("trimesh")
    m, ref = (trimesh.load(str(p), force="mesh", process=False) for p in (mesh, reference))
    assert len(m.faces) == int(tris_out), (str(mesh), len(m.faces), tris_out)
    (lo, hi), (rlo, rhi) = m.bounds, ref.bounds
    eps = 0.005 * math.dist(rlo, rhi)
    assert all(lo[k] >= rlo[k] - eps and hi[k] <= rhi[k] + eps for k in range(3)), (str(mesh), m.bounds, ref.bounds)


def _assert_routed_mesh_keeps_the_reported_inner_parts(inp, doc, tol_share=0.02):
    """FYM-STR8P (STR5c section 1: the K1/R7 CLI tests judged `inner_parts.outcome` alone): open the winner mesh.
    Its face count is the reported one and it lies inside the input's bounds (the FYM-STR7 check); when the report says
    the inner parts were kept, the FILE still has them: as many components as the shell plus the claimed inner parts,
    and the kept volume share of those components reaches the reported kept_share. This reads the inner parts as
    "every component beyond the largest", which is what the lamp fixture is (probe 2026-12-27: input 3 components,
    0.1888 bulb + 0.001 bit + 4.172 shade; winner 3 components, 0.1827 + 0.0004 + 4.1604; reported kept_share
    0.9649, the file's ratio 0.9647)."""
    ip = doc.get("inner_parts") or {}
    if not (doc.get("winner") and ip.get("outcome") == "kept"):
        return  # no winner / parts dropped by design: nothing of this shape is claimed about the file
    import numpy as np

    w = doc["winner"]
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.load(str(w["mesh"]), force="mesh", process=False)
    i = trimesh.load(str(inp), force="mesh", process=False)

    def welded_component_volumes(mm):
        # weld by exact position (a GLB splits vertices at UV seams, the surface stays closed), then per component
        P = np.asarray(mm.vertices, dtype=np.float64)
        _, inv = np.unique(P, axis=0, return_inverse=True)
        w2 = trimesh.Trimesh(vertices=np.unique(P, axis=0), faces=inv[np.asarray(mm.faces, dtype=np.int64)],
                             process=False)
        return sorted((abs(float(p.volume)) for p in w2.split(only_watertight=False)
                       if len(p.faces) and abs(float(p.volume)) > 1e-12), reverse=True)

    assert len(m.faces) == int(w["tris_out"]), (w["mesh"], len(m.faces), w["tris_out"])
    iv, ov = welded_component_volumes(i), welded_component_volumes(m)
    eps = 0.005 * float(np.linalg.norm(i.bounds[1] - i.bounds[0]))
    assert np.all(m.bounds[0] >= i.bounds[0] - eps) and np.all(m.bounds[1] <= i.bounds[1] + eps), \
        (w["mesh"], np.round(m.bounds, 4).tolist(), np.round(i.bounds, 4).tolist())
    n_claimed = int(ip.get("output_inner_parts", ip.get("input_inner_parts", 0)) or 0)
    assert len(ov) >= 1 + n_claimed, (
        f"{w['mesh']}: the routed file has {len(ov)} component(s) but the report claims {n_claimed} inner parts "
        f"kept (input: {len(iv)} components)")
    inner_in, inner_out = iv[1:], ov[1:]
    used, kept = set(), 0.0
    for v in inner_in:
        cands = [j for j in range(len(inner_out)) if j not in used and abs(inner_out[j] - v) <= 0.35 * v]
        if cands:
            hit = min(cands, key=lambda j: abs(inner_out[j] - v))
            used.add(hit)
            kept += inner_out[hit]
    total = sum(inner_in)
    if total > 0:
        share = ip["checked"][-1]["kept_share"]
        assert kept / total >= share - tol_share, (
            f"{w['mesh']}: the inner components' kept volume is {kept:.4f}/{total:.4f} = {kept / total:.4f}, "
            f"below the reported kept_share {share}")


@needs_cli
def test_cli_end_to_end_and_deterministic(tmp_path):
    m = tmp_path / "s.obj"
    _sphere(m)
    outs = []
    for name in ("o1", "o2"):
        r = _cli(["--in", str(m), "--budget", "300", "--out", str(tmp_path / name)])
        assert r.returncode == 0, r.stderr
        doc = json.loads((tmp_path / name / "route.json").read_text())
        assert doc["schema"] == "fymesher.route/1" and doc["winner"] and doc["path"] and doc["candidates"]
        assert all(c["commands"] for c in doc["candidates"])
        assert doc["winner"]["tris_out"] <= int(route.BUDGET_TOL * 300)
        _assert_file_is_what_was_reported(tmp_path / name / Path(doc["winner"]["mesh"]).name, m, doc["winner"]["tris_out"])
        outs.append((doc["winner"]["arm"], (tmp_path / name / Path(doc["winner"]["mesh"]).name).read_bytes()))
    assert outs[0] == outs[1]


@needs_cli
def test_cli_budget_passed_per_cell(tmp_path):
    m = tmp_path / "s.obj"
    _sphere(m)
    tris_by_budget = {}
    for b in (500, 180):
        r = _cli(["--in", str(m), "--budget", str(b), "--out", str(tmp_path / f"b{b}")])
        assert r.returncode == 0, r.stderr
        doc = json.loads((tmp_path / f"b{b}" / "route.json").read_text())
        assert doc["winner"] is not None
        t = doc["winner"]["tris_out"]
        assert 0 < t <= int(route.BUDGET_TOL * b)
        _assert_file_is_what_was_reported(tmp_path / f"b{b}" / Path(doc["winner"]["mesh"]).name, m, t)
        tris_by_budget[b] = t
    assert tris_by_budget[180] < tris_by_budget[500]


@needs_cli
def test_cli_refuses_out_equals_in(tmp_path):
    m = tmp_path / "s.obj"
    _sphere(m)
    r = _cli(["--in", str(m), "--budget", "300", "--out", str(m)])
    assert r.returncode == 2 and "input" in r.stderr


@needs_cli
def test_cli_static_mode_runs_one_candidate(tmp_path):
    m = tmp_path / "s.obj"
    _sphere(m)
    r = _cli(["--in", str(m), "--budget", "300", "--out", str(tmp_path / "o"), "--no-arbiter"])
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "o" / "route.json").read_text())
    assert len(doc["candidates"]) == 1


@needs_cli
def test_cli_want_quads_exercises_flow_candidate(tmp_path):
    m = tmp_path / "s.obj"
    _sphere(m, n=32)
    r = _cli(["--in", str(m), "--budget", "400", "--out", str(tmp_path / "q"), "--want", "quads"])
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "q" / "route.json").read_text())
    assert doc["leaf"]["id"] == "rt.quads"
    arms = [c["arm"] for c in doc["candidates"]]
    assert "builtin:remesh-quad-dominant" in arms
    assert "builtin:remesh-quad" in arms
    assert "builtin:remesh-quad+flow" in arms
    assert doc["winner"] is not None
    _assert_file_is_what_was_reported(tmp_path / "q" / Path(doc["winner"]["mesh"]).name, m, doc["winner"]["tris_out"])


@needs_cli
def test_cli_measure_reports_crease_shares_from_features_and_info(tmp_path):
    m = tmp_path / "in" / "sphere.obj"
    m.parent.mkdir()
    _sphere(m)
    be = route.CliBackend(BIN, tmp_path / "work")
    props, _, cmds = be.measure(m, 100)
    assert 0.0 <= props["crease35_length"] < 0.5 and 0.0 <= props["crease15_share"] <= 1.0
    assert [c[1] for c in cmds] == ["info", "features", "features"]


def test_models_v2_manifest_matches_the_bench_manifest_and_is_open_licensed():
    man = json.loads((HERE / "data" / "models_v2.json").read_text())
    bench = {m["id"]: m for m in json.loads((REPO / "scripts" / "bench" / "models.json").read_text())["models"]}
    assert [m["id"] for m in man["models"]] == list(evaluate.MODELS_V2)
    for m in man["models"]:
        b = bench[m["id"]]
        assert (m["source"], m["licence"], m["url"]) == (b["source"], b["licence"], b["url"])
        assert b["licence_class"] == "open" and m["cache_path"].startswith("raw/")


def test_area_guard_uses_visible_area_helmet_case_and_exploit():
    # FYM-MP1: input has 30.7 % hidden interior area; an output that drops it has total ratio 0.571 but visible ratio ~0.82
    selfrow = dict(SELF, hidden_area_share=0.307)
    good = metrics(0.004, area_ratio=0.571, hidden_area_share=0.0)
    assert not any("area_ratio" in r for r in route.guard_reasons(good, selfrow, 1000, None))
    assert abs(route.bench_score_mod.area_ratio_visible(good, selfrow) - 0.571 / 0.693) < 1e-9
    # exploit 1: deleting a VISIBLE part (total 0.571 again, but the remaining hidden share is high: 0.307 of the old
    # area survives, so hidden share of the output rises) must still fail
    deleted = metrics(0.004, area_ratio=0.40, hidden_area_share=0.30)
    assert any("area_ratio_visible" in r for r in route.guard_reasons(deleted, selfrow, 1000, None))
    # exploit 1b (kills ignoring hidden_out): ar / (1 - hi) = 0.70 / 0.693 = 1.010 would pass, but
    # ar * (1 - ho) / (1 - hi) = 0.70 * 0.70 / 0.693 = 0.707 < 0.80 MUST fail on lower bound
    pushed = metrics(0.004, area_ratio=0.70, hidden_area_share=0.30)
    assert any("area_ratio_visible" in r and "< 0.8" in r for r in route.guard_reasons(pushed, selfrow, 1000, None))
    # plainly less visible area, no hidden change: fails on the visible ratio too
    assert any("area_ratio_visible" in r for r in route.guard_reasons(metrics(0.004, area_ratio=0.50), SELF, 1000, None))
    # missing visibility column -> falls back to the old total-area field (both lower and upper bounds)
    nohid = metrics(0.004, area_ratio=0.571)
    nohid["hidden_area_share"] = None
    assert route.bench_score_mod.area_ratio_visible(nohid, selfrow) is None
    assert any("area_ratio " in r for r in route.guard_reasons(nohid, selfrow, 1000, None))
    nohid_hi = metrics(0.004, area_ratio=1.40)
    nohid_hi["hidden_area_share"] = None
    assert any("area_ratio " in r for r in route.guard_reasons(nohid_hi, selfrow, 1000, None))


def test_visible_area_upper_bound_hidden_blob_and_collapsed_part_guards():
    # FYM-MP1v: (1) visible area bloat (corrugated / over-expanded outer shell within cage) fails upper bound
    selfrow = dict(SELF, hidden_area_share=0.307)
    bloated_vis = metrics(0.004, area_ratio=1.00, hidden_area_share=0.0)  # arv = 1.0 / 0.693 = 1.443 > 1.25
    assert any("area_ratio_visible" in r for r in route.guard_reasons(bloated_vis, selfrow, 1000, None))
    # (2) hidden blob added: arv stays 1.0, but hidden_area_share exceeds input + HIDDEN_DELTA (0.05)
    hidden_blob = metrics(0.004, area_ratio=1.30, hidden_area_share=0.467)  # arv ~ 1.00, hid +0.16
    gr_blob = route.guard_reasons(hidden_blob, selfrow, 1000, None)
    assert any("hidden_area_share" in r for r in gr_blob)
    # (3) hidden-mass bloat at extreme hidden_in (within +0.05 hidden_area_share, arv == 1.0, but total area_ratio 1.67 > 1.25)
    high_hid_in = dict(SELF, hidden_area_share=0.90)
    hid_bloat = metrics(0.004, area_ratio=1.67, hidden_area_share=0.94)  # arv = 1.67 * 0.06 / 0.10 = 1.002, hid +0.04
    assert any("area_ratio" in r for r in route.guard_reasons(hid_bloat, high_hid_in, 1000, None))
    # (4) visible faces shrunk + hidden faces grown to same total area (ar=1.0): fails both hidden_area_share & arv
    shrunk_vis_grown_hid = metrics(0.004, area_ratio=1.00, hidden_area_share=0.55)
    gr_sv = route.guard_reasons(shrunk_vis_grown_hid, selfrow, 1000, None)
    assert any("area_ratio_visible" in r for r in gr_sv) and any("hidden_area_share" in r for r in gr_sv)
    # (5) collapsed thin part with comparator=None (GLM-R8 F3): rejected by unified abs_shape_guard_reasons in score.py
    collapsed_hv = metrics(0.005, haus_vis=0.18, sil_iou_min=0.81, area_ratio=0.91)
    assert any("haus_vis" in r for r in route.guard_reasons(collapsed_hv, SELF, 1000, None))
    collapsed_sil = metrics(0.005, haus_vis=0.05, sil_iou_min=0.55, area_ratio=0.91)
    assert any("sil_iou_min" in r for r in route.guard_reasons(collapsed_sil, SELF, 1000, None))
    # single-metric blind-spot exploits (pure AND would miss both) + missing-metric fail-closed
    assert any("haus_vis" in r for r in route.guard_reasons(metrics(0.005, haus_vis=0.25, sil_iou_min=0.90), SELF, 1000, None))
    assert any("sil_iou_min" in r for r in route.guard_reasons(metrics(0.005, haus_vis=0.08, sil_iou_min=0.55), SELF, 1000, None))
    assert any("haus_vis missing" in r for r in route.guard_reasons(metrics(0.005, haus_vis=None, sil_iou_min=0.95), SELF, 1000, None))
    assert any("sil_iou_min missing" in r for r in route.guard_reasons(metrics(0.005, haus_vis=0.01, sil_iou_min=None), SELF, 1000, None))
    assert not hasattr(route, "SHAPE_FLOOR_SIL_IOU") and not hasattr(route, "SHAPE_FLOOR_HAUS_VIS")
    # legitimate low-budget LOD with comparator=None stays accepted
    legit_low = metrics(0.004, haus_vis=0.10, sil_iou_min=0.70, area_ratio=0.571, hidden_area_share=0.0)
    assert route.guard_reasons(legit_low, selfrow, 1000, None) == []


# ---- FYM-RT3 (review GLM-R8) fixes
class _StoredOnly:
    """Independent test backend: serves ONE stored cell's arm rows to route.route() (placeholder candidate files)."""

    def __init__(self, cell, d):
        self.cell, self.d, self.n, self.paths = cell, d, 0, {}

    def measure(self, mesh, budget):
        return dict(self.cell["props"]), dict(self.cell["input_metrics"]), [["info"]]

    def run(self, arm, mesh, budget, name, extra_set=()):
        self.n += 1
        r = self.cell["arms"].get(arm)
        if r is None or r.get("status") != "ok":
            return {"rc": 1, "status": (r or {}).get("status", "missing"), "candidate": None, "wall_s": 0.0,
                    "command": [arm]}
        p = self.d / f"c{self.n}.glb"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(arm, encoding="utf-8")
        self.paths[str(p)] = arm
        return {"rc": 0, "status": "ok", "candidate": str(p), "wall_s": 0.0, "command": [arm]}

    def score(self, ref, cand, name, samples=None):
        return {k: self.cell["arms"][self.paths[str(cand)]].get(k) for k in route.SCORE_COLS}, 0.0, ["bench-score"]


def test_f1_static_replay_is_route_no_arbiter_on_every_stored_cell(tmp_path):
    """GLM-R8 F1: the documented static row must be what `route.py --no-arbiter` does (no comparator is run there)."""
    cells = fit_tree.load_cells(CELLS)
    res = evaluate.static_replay(cells)
    by = {(r["model"], r["budget"]): r for r in res["cells"]}
    mismatches = []
    for m in sorted({c["model"] for c in cells}):
        tree = fit_tree.fit_holdout(cells, m)
        for cell in (c for c in cells if c["model"] == m):
            b = int(cell["budget"])
            d = tmp_path / f"{m}_{b}"
            inp = d / "in.obj"
            inp.parent.mkdir(parents=True)
            inp.write_text("v 0 0 0\n")
            doc = route.route(inp, b, d / "out", backend=_StoredOnly(cell, d / "c"), tree=tree, arbiter=False)
            bl = [r["mean_vis"] for a, r in cell["arms"].items() if a.startswith("bl_") and not route.usable_row(r, b)]
            v = evaluate.verdict(doc["winner"], min(bl) if bl else None, doc["winner"] is not None)
            mine = by[(m, b)]
            if (mine["guard_ok"], mine["vs_blender"]) != (doc["winner"] is not None, v):
                mismatches.append((m, b, mine["guard_ok"], mine["vs_blender"], doc["winner"] is not None, v))
    assert mismatches == []


def test_f1_evaluate_static_arm_follows_route_without_comparator(tmp_path, mesh):
    """Leaf rank-1 fails ONLY a comparator-relative guard (haus_vis vs decimate): route --no-arbiter writes it, so the
    evaluation's c_routed_static must count it as a passing pick (old code: guard FAIL / L)."""
    table = {
        "A": metrics(0.002, haus_vis=0.05),  # 5x decimate's haus: fails haus_vis <= 1.1x comparator, passes absolutes
        "B": metrics(0.003), "C": metrics(0.004), "D": metrics(0.004),
        "builtin:decimate": metrics(0.010),
    }
    be = Fake(tmp_path, table)
    static_doc = route.route(mesh, 1000, tmp_path / "static", backend=be, tree=tree3(), arbiter=False)
    assert static_doc["winner"]["arm"] == "A"
    cell = {"model": "m", "budget": 1000, "props": be.props, "input_metrics": dict(SELF),
            "arms": {"bl_collapse": metrics(0.005)}}
    live, dec, comp = evaluate._live_pool(be, mesh, 1000, ["A", "B", "C", "D", "builtin:decimate"], dict(SELF))
    row = evaluate._evaluate_cell_with_tree(cell, "m", 1000, mesh, tree3(global_fb=["B"]), Path("t"), be, live, comp, dec,
                                            be.measure(mesh, 1000)[0], dict(SELF), None, tmp_path / "ev", "heldout")
    st = row["arms"]["c_routed_static"]
    assert st["arm"] == "A" and st["guard_ok"] is True and st["vs_blender"] == "W"


def _router_outputs(out):
    return sorted(p.name for p in out.iterdir() if p.is_file())


def test_f4_rerun_into_same_out_never_leaves_a_stale_mesh(tmp_path, mesh):
    """GLM-R8 F4: run 1 ok (routed.glb), run 2 into the same --out ends rc 3 -> routed.glb must be gone; and the
    reverse (stale routed_best_failing after an ok run); and a run that fails after the argument checks (rc 2)."""
    table = {a: metrics(0.002) for a in ("A", "B", "C", "D", "builtin:decimate")}
    out = tmp_path / "o"
    d1 = route.route(mesh, 1000, out, backend=Fake(tmp_path / "f1", table), tree=tree3(), k=3)
    assert d1["status"] == "ok" and (out / "routed.glb").is_file()
    bad = {a: metrics(0.002, tris_out=5000) for a in table}  # over budget: nothing passes
    d2 = route.route(mesh, 1000, out, backend=Fake(tmp_path / "f2", bad), tree=tree3(), k=3)
    assert d2["status"] == "no_candidate_passed"
    assert _router_outputs(out) == ["route.json", "routed_best_failing.glb"]
    d3 = route.route(mesh, 1000, out, backend=Fake(tmp_path / "f3", table), tree=tree3(), k=3)
    assert d3["status"] == "ok" and _router_outputs(out) == ["route.json", "routed.glb"]

    class Broken(Fake):
        def measure(self, mesh, budget):
            raise RuntimeError("info failed")

    with pytest.raises(RuntimeError):
        route.route(mesh, 1000, out, backend=Broken(tmp_path / "f4", table), tree=tree3(), k=3)
    assert _router_outputs(out) == []  # no previous run's route.json / routed.glb survives a failed run


@needs_cli
def test_f4_cli_two_runs_same_out_rc3_leaves_no_routed_mesh(tmp_path):
    """The reviewer's scenario through the CLI: budget 100 -> rc 0, then budget 1 into the same --out -> rc 3."""
    m = tmp_path / "s.obj"
    _sphere(m, n=12)
    out = tmp_path / "out"
    r1 = _cli(["--in", str(m), "--budget", "100", "--out", str(out)])
    assert r1.returncode == 0, r1.stderr
    assert (out / "routed.glb").is_file()
    r2 = _cli(["--in", str(m), "--budget", "1", "--out", str(out)])
    assert r2.returncode == 3, r2.stderr
    assert json.loads((out / "route.json").read_text())["status"] == "no_candidate_passed"
    assert not (out / "routed.glb").exists()
    assert not [p for p in out.iterdir() if ".tmp" in p.name]


# GLM-R8 scenario C (crane-blub@710, top 15 % squashed flat; collapse_sweep.log squash 0.00, real bench-score numbers)
COLLAPSED = dict(mv=8.2848e-03, haus_vis=2.0150e-01, sil_iou_min=0.7491, area_ratio=0.894, component_coverage=1.0,
                 normal_dev_vis_deg=11.2, tris_out=710)


def test_f3_collapsed_part_is_rejected_when_the_comparator_is_dropped(tmp_path, mesh):
    assert route.guard_reasons(metrics(**COLLAPSED), SELF, 710, None)  # no comparator: input-anchored floor
    honest = metrics(7.3934e-04, haus_vis=5.2045e-03, sil_iou_min=0.9870, tris_out=710)
    assert route.guard_reasons(honest, SELF, 710, None) == []
    # end to end: the comparator fails its own absolute guards (over budget) -> dropped; the collapsed rank-1 must not win
    table = {"A": metrics(**COLLAPSED), "B": metrics(7.3934e-04 * 1.5, haus_vis=6e-3, sil_iou_min=0.98, tris_out=710),
             "C": metrics(0.004, tris_out=710), "builtin:decimate": metrics(7.39e-4, tris_out=5000)}
    doc = route.route(mesh, 710, tmp_path / "o", backend=Fake(tmp_path, table), tree=tree3(), k=3)
    assert doc["comparator_status"] == "dropped_failed_abs_guards"
    assert doc["winner"]["arm"] == "B"
    assert any("haus_vis" in g for g in doc["candidates"][0]["guard_reasons"])
    # static mode (no comparator ever): the collapsed rank-1 is refused, not written as routed.<ext>
    st = route.route(mesh, 710, tmp_path / "s", backend=Fake(tmp_path / "s", table), tree=tree3(), arbiter=False)
    assert st["status"] == "no_candidate_passed" and not (tmp_path / "s" / "routed.glb").exists()


def test_f3_shape_floor_flips_no_stored_verdict(tmp_path, monkeypatch):
    """The unified shape guard (scripts/bench/score.py) rejects none of the stored v1 arm rows that pass today,
    so no held-out static / arbiter verdict moves."""
    cells = fit_tree.load_cells(CELLS)

    def run_all(tag):
        res = []
        for m in sorted({c["model"] for c in cells}):
            tree = fit_tree.fit_holdout(cells, m)
            for cell in (c for c in cells if c["model"] == m):
                for arb in (False, True):
                    d = evaluate.route_on_stored_cell(cell, tree, tmp_path / tag / f"{m}_{cell['budget']}_{arb}", arbiter=arb)
                    res.append((m, cell["budget"], arb, d["winner"] and d["winner"]["arm"]))
        return res

    with_floor = run_all("on")
    monkeypatch.setattr(route.bench_score_mod, "ABS_HAUS_VIS_CAP", 1e9)
    monkeypatch.setattr(route.bench_score_mod, "ABS_SIL_IOU_MIN_FLOOR", -1.0)
    without = run_all("off")
    assert with_floor == without
    rows = [r for c in cells for a, r in c["arms"].items() if not a.startswith("bl_")]
    assert len(rows) == 1020  # 34 pool arms x 30 set-v1 cells


def test_f2_rescore_baseline_reports_old_vs_new_and_never_edits_the_cells(tmp_path):
    """GLM-R8 F2: re-scored Blender rows go to a NEW doc; unchanged models reproduce; a changed reference moves rows."""
    doc = json.loads(CELLS.read_text(encoding="utf-8"))
    before = json.dumps(doc, sort_keys=True)
    calls = []

    def mesh_for(model, arm, budget):
        if arm == "bl_quadriflow":
            return Path("ref"), None  # no candidate mesh -> copied verbatim, not re-scored
        return Path("ref"), Path(f"{model}|{arm}|{budget}")

    stored = {(c["model"], c["arms"][a] and a, int(c["budget"])): c["arms"][a] for c in doc["cells"] for a in c["arms"]}

    def score_fn(ref, cand, name):
        calls.append(name)
        m, a, b = str(cand).split("|")
        row = dict(stored[(m, a, int(b))])
        if row.get("area_ratio") is None:
            row["area_ratio"] = 1.0  # a column the stored row lacks: filled, still "identical"
        if m == "crane-sdcc-building" and row.get("mean_vis") is not None:
            row["mean_vis"] = row["mean_vis"] * 0.05  # new reference triangulation
        return row

    new, rep = evaluate.rescore_baseline(doc, score_fn, mesh_for, jobs=2, work=tmp_path)
    assert json.dumps(doc, sort_keys=True) == before  # history not edited
    assert new["schema"] == evaluate.BLENDER_ROWS_SCHEMA and len(new["rows"]) == 30
    resc = [r for r in rep["rows"] if r["rescored"]]
    assert len(calls) == len(resc) and resc
    assert all(r["identical"] for r in resc if r["model"] != "crane-sdcc-building")
    assert all(not r["identical"] and abs(r["ratio"] - 0.05) < 1e-12
               for r in resc if r["model"] == "crane-sdcc-building" and r["old_mean_vis"])
    assert not any(r["rescored"] for r in rep["rows"] if r["arm"] == "bl_quadriflow")
    assert any("area_ratio" in r["filled_columns"] for r in resc)
    sd = [e for e in rep["cells"] if e["model"] == "crane-sdcc-building"]
    assert len(sd) == 3 and all(e["new_best"][1] is None or e["new_best"][1] < e["old_best"][1] for e in sd)
    assert set(rep["summary_heldout_vs_blender"]) == {"old", "new"}
    # apply_blender_rows overlays re-scored bl_* rows on a copy without mutating history
    overlaid = evaluate.apply_blender_rows(doc["cells"], new)
    assert json.dumps(doc, sort_keys=True) == before
    sd9874_old = next(c for c in doc["cells"] if c["model"] == "crane-sdcc-building" and int(c["budget"]) == 9874)
    sd9874_new = next(c for c in overlaid if c["model"] == "crane-sdcc-building" and int(c["budget"]) == 9874)
    assert sd9874_new["arms"]["bl_collapse"]["mean_vis"] < sd9874_old["arms"]["bl_collapse"]["mean_vis"]


def test_f5_route_json_flags_a_comparator_win_and_evaluation_counts_them(tmp_path, mesh):
    """GLM-R8 F5: when every leaf candidate fails and plain decimation wins, route.json says so; evaluation counts it."""
    table = {a: metrics(0.002, haus_vis=0.5) for a in ("A", "B", "C", "D")}  # all fail haus_vis vs decimate
    table["builtin:decimate"] = metrics(0.004)
    doc = route.route(mesh, 1000, tmp_path / "o", backend=Fake(tmp_path, table), tree=tree3(), k=3, widen_m=0)
    assert doc["winner"]["arm"] == "builtin:decimate" and doc["winner_is_comparator"] is True
    ok = route.route(mesh, 1000, tmp_path / "p", backend=Fake(tmp_path / "p", {**table, "A": metrics(0.001)}),
                     tree=tree3(), k=3)
    assert ok["winner"]["arm"] == "A" and ok["winner_is_comparator"] is False
    none = route.route(mesh, 1000, tmp_path / "q", backend=Fake(tmp_path / "q", {a: metrics(0.1, tris_out=9999) for a in table}),
                       tree=tree3(), k=3)
    assert none["winner"] is None and none["winner_is_comparator"] is False
    res = [{"arms": {k: {"arm": "builtin:decimate" if i == 0 else "A", "vs_blender": "W", "vs_decimate": "T",
                         "guard_ok": True, "seconds": 0.0, "mean_vis": 0.001, "haus_vis": 0.01}
                for k in evaluate.ARM_KEYS}} for i in range(3)]
    st = evaluate.summary_stats(res)
    assert st["d_routed_arbiter_k3"]["comparator_wins"] == 1 and st["d_routed_arbiter_k3"]["vs_blender"]["W"] == 3
    assert "comparator wins" in evaluate.table([dict(r, model="m", budget=1, leaf_path=["root"]) for r in res])


def test_f6_cli_argument_refusals_create_no_out_and_time_cap_must_be_positive(tmp_path, mesh, capsys):
    """GLM-R8 F6: --time-cap-s <= 0 refused; a refused call leaves no --out directory behind (main, no CLI run)."""
    fake_bin = tmp_path / "fymesher"
    fake_bin.write_text("#!/bin/sh\nexit 1\n")
    cases = [["--budget", "0"], ["--budget", "10", "--k", "0"], ["--budget", "10", "--widen-m", "-1"],
             ["--budget", "10", "--time-cap-s", "0"], ["--budget", "10", "--time-cap-s", "-5"],
             ["--budget", "10", "--time-cap-s", "nan"]]
    for i, extra in enumerate(cases):
        out = tmp_path / f"o{i}"
        rc = route.main(["--in", str(mesh), "--out", str(out), "--fymesher", str(fake_bin), *extra])
        assert rc == route.EXIT_REFUSED, extra
        assert not out.exists(), f"{extra}: refused call created --out"
    with pytest.raises(route.Refused, match="time"):
        route.route(mesh, 10, tmp_path / "x", backend=Fake(tmp_path, {}), tree=tree3(), time_cap_s=0)


def test_f6_budget_at_or_above_input_faces_is_noted_not_refused(tmp_path, mesh):
    table = {a: metrics(0.002, tris_out=4900) for a in ("A", "B", "C", "builtin:decimate")}
    doc = route.route(mesh, 6000, tmp_path / "o", backend=Fake(tmp_path, table), tree=tree3(), k=3)
    assert doc["status"] == "ok"
    assert any("budget 6000 >= input faces 5000" in n for n in doc["notes"])
    doc2 = route.route(mesh, 1000, tmp_path / "p", backend=Fake(tmp_path / "p", table | {
        a: metrics(0.002) for a in table}), tree=tree3(), k=3)
    assert doc2["notes"] == []


# ---- FYM-RT4: recipe families, diverse pick, pre-filter, replay
G = "recipe:recipes/game/"
# FYM-RT5: committed verbatim copy of out/router_v3/cells_v2_34arms.json (958 KB, public models only, no paths)
V2_CELLS = Path(__file__).resolve().parent / "data" / "cells_v2_34arms.json"


def test_rt4_every_pool_arm_has_exactly_one_family_from_its_recipe_file():
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    pool = tree["fit"]["pool"]
    assert len(pool) == 34
    fams = {m_f[1] for m_f in route.FAMILY_BY_MODULE} | {v[0] for v in route.FAMILY_BY_COMMAND.values()}
    by = {}
    for a in pool:
        f = route.arm_family(a)  # strict: raises if the recipe file names no listed module
        assert f in fams, (a, f)
        by.setdefault(f, []).append(a)
    # every game recipe is in the pool (so in the table) and the families are the ones the brief names
    game = {f"{G}{p.name}" for p in (REPO / "recipes" / "game").glob("*.json") if p.name != "routing_v0.json"}
    assert game <= set(pool)
    assert set(by) == {"qem", "qem_vis", "multipart", "voxel", "work", "remesh"}
    assert route.arm_family(f"{G}voxel_hi_decimate.json") == "voxel"
    assert route.arm_family(f"{G}thin_shell_tight.json") == "multipart"  # name says nothing; its module does
    assert route.arm_family(f"{G}vis_drop_balanced.json") == "qem"  # first listed module = decimate.qem
    assert route.arm_family("builtin:decimate-vis") == "qem_vis" and route.arm_family("vc_ours") == "voxel"


def test_rt4_family_is_derived_from_the_module_not_the_name(tmp_path, monkeypatch):
    rdir = tmp_path / "recipes" / "game"
    rdir.mkdir(parents=True)
    (rdir / "qem_looks_like_qem.json").write_text(json.dumps({"recipe": 1, "steps": [
        {"do": "run", "module": "clean.t210"}, {"do": "run", "module": "voxel.remesh"},
        {"do": "run", "module": "decimate.qem"}]}), encoding="utf-8")
    (rdir / "nothing.json").write_text(json.dumps({"recipe": 1, "steps": [{"do": "run", "module": "clean.t210"}]}),
                                       encoding="utf-8")
    monkeypatch.setattr(route, "REPO", tmp_path)
    assert route.arm_family("recipe:recipes/game/qem_looks_like_qem.json") == "voxel"
    with pytest.raises(ValueError):
        route.arm_family("recipe:recipes/game/nothing.json")


def test_rt4_list_pool_prints_the_family_table_and_every_arm(capsys):
    assert route.main(["--list-pool"]) == 0
    out = capsys.readouterr().out
    for m, f, _ in route.FAMILY_BY_MODULE:
        assert f"{m}" in out and f" {f} " in out
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    lines = out.splitlines()
    for a in tree["fit"]["pool"]:
        hit = [ln for ln in lines if f" {a} " in f" {ln} " and not ln.startswith("#") and "->" not in ln]
        assert len(hit) == 1 and hit[0].split()[0] == route.arm_family(a), a
    for r in route.PREFILTER_RULES:
        assert any(ln.startswith(r["family"]) and "evidence" in ln and f"{r['prop']} {r['op']}" in ln for ln in lines)


def test_rt4_diverse_pick_is_round_robin_over_families_in_leaf_rank_order():
    ranked = [{"arm": a, "rank": i + 1} for i, a in enumerate([
        f"{G}qem_balanced.json", f"{G}qem_smooth.json", f"{G}vis_qem_mild.json", "builtin:decimate",
        f"{G}multipart_merge.json", f"{G}multipart_coverage.json", f"{G}voxel_hi_decimate.json"])]
    p3 = route.diverse_pick(ranked, 3, set())
    assert [c["arm"] for c in p3] == [f"{G}qem_balanced.json", f"{G}vis_qem_mild.json", f"{G}multipart_merge.json"]
    assert [c["family"] for c in p3] == ["qem", "qem_vis", "multipart"]
    assert all(c["why"].startswith("round 1: best of family") for c in p3)
    p6 = route.diverse_pick(ranked, 6, set())
    assert [c["arm"] for c in p6][3:] == [f"{G}voxel_hi_decimate.json", f"{G}qem_smooth.json",
                                         f"{G}multipart_coverage.json"]  # round 2 in family order
    assert "round 2" in p6[4]["why"]
    skipped = route.diverse_pick(ranked, 3, {"multipart"})
    assert [c["family"] for c in skipped] == ["qem", "qem_vis", "voxel"]
    # rank mode is untouched: the old top-k
    assert route.diverse_pick([{"arm": "A", "rank": 1}, {"arm": "B", "rank": 2}], 1, set())[0]["arm"] == "A"


def _rt4_tree(ranking, glob):
    leaf = {"id": "L", "candidates": [{"rank": i + 1, "arm": a} for i, a in enumerate(ranking[:5])],
            "ranking_all": list(ranking)}
    return {"schema": route.TREE_SCHEMA, "tree_version": "t", "fit": {"global_ranking": list(glob)},
            "root": {"id": "r", "branches": [{"when": {"always": True}, "node": leaf}]}}


RT4_RANK = [f"{G}qem_balanced.json", f"{G}qem_smooth.json", f"{G}qem_zero_crease.json", f"{G}vis_qem_mild.json",
            f"{G}multipart_merge.json", f"{G}voxel_hi_decimate.json", "builtin:work", "builtin:decimate"]
RT4_GLOB = [f"{G}qem_balanced.json", f"{G}qem_smooth.json", f"{G}vis_qem_mild.json", f"{G}qem_zero_crease.json",
            f"{G}qem_hard.json", f"{G}multipart_coverage.json", f"{G}voxel_nostall_decimate.json", "builtin:work",
            f"{G}clean_remesh_decimate.json", f"{G}voxel_hi_decimate.json"]


def test_rt4_route_json_records_pick_why_families_and_rank_mode_is_the_old_one(tmp_path, mesh):
    table = {a: metrics(0.002 + 0.0001 * i) for i, a in enumerate(RT4_RANK + RT4_GLOB)}
    props = {"tris": 5000, "components": 5, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
             "hidden_area_share": 0.0, "genus": 0, "nonmanifold_edges": 0}
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=3)
    assert d["pick"]["mode"] == "diverse"
    cands = [c for c in d["candidates"] if c["role"] == "candidate"]
    assert [c["arm"] for c in cands] == [RT4_RANK[0], RT4_RANK[3], RT4_RANK[4]]
    assert [c["family"] for c in cands] == ["qem", "qem_vis", "multipart"] and all(c["why"] for c in cands)
    assert d["families_tried"] == ["multipart", "qem", "qem_vis"]
    be = Fake(tmp_path / "r", table, props)
    r = route.route(mesh, 1000, tmp_path / "r", backend=be, tree=tr, k=3, pick="rank")
    assert r["pick"]["mode"] == "rank" and be.ran == RT4_RANK[:3] + ["builtin:decimate"]
    # static (no arbiter) stays the leaf's rank 1 whatever --pick says
    s = route.route(mesh, 1000, tmp_path / "s", backend=Fake(tmp_path / "s", table, props), tree=tr, k=3,
                    arbiter=False)
    assert [c["arm"] for c in s["candidates"]] == [RT4_RANK[0]] and s["pick"]["mode"] == "rank"


def test_rt4_diverse_widening_takes_untried_families_first_then_global_rank(tmp_path, mesh):
    bad = metrics(0.001, hidden_area_share=0.9)
    table = {a: bad for a in RT4_RANK + RT4_GLOB}
    table[f"{G}voxel_nostall_decimate.json"] = metrics(0.003)
    props = {"tris": 100000, "components": 5, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
             "hidden_area_share": 0.0, "genus": 0, "nonmanifold_edges": 0}
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=3)
    # leaf tried qem / qem_vis / multipart (+ the qem comparator): the wave = best untried of voxel, work, remesh
    assert d["widening"]["tried_arms"] == [f"{G}voxel_nostall_decimate.json", "builtin:work",
                                           f"{G}clean_remesh_decimate.json"]
    assert d["winner"]["arm"] == f"{G}voxel_nostall_decimate.json" and d["widening"]["rescued"]
    wv = [c for c in d["candidates"] if c["role"] == "widened_global"]
    assert all("untried family" in c["why"] for c in wv)
    # rank mode: the next 3 untried by global rank (all qem / qem_vis here) -> nothing passes
    r = route.route(mesh, 1000, tmp_path / "r", backend=Fake(tmp_path / "r", table, props), tree=tr, k=3,
                    pick="rank")
    assert r["widening"]["tried_arms"] == [f"{G}vis_qem_mild.json", f"{G}qem_hard.json", f"{G}multipart_coverage.json"]
    assert r["status"] == "no_candidate_passed"
    # m larger than the untried families: then by global rank, any family (qem_smooth = best untried arm)
    d6 = route.route(mesh, 1000, tmp_path / "d6", backend=Fake(tmp_path / "d6", table, props), tree=tr, k=3,
                     widen_m=4)
    assert d6["widening"]["tried_arms"][3] == f"{G}qem_smooth.json"


def test_rt4_prefilter_skips_multipart_on_one_component_and_keeps_voxel_at_high_budget(tmp_path, mesh):
    table = {a: metrics(0.002) for a in RT4_RANK + RT4_GLOB}
    props = {"tris": 4000, "components": 1, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
             "hidden_area_share": 0.0, "genus": 0, "nonmanifold_edges": 0}
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=5)
    # FYM-FIX299 (F3): no budget rule any more: voxel stays in at budget 1000 / 4000 = 25 % of the input faces
    assert d["pick"]["families_skipped"] == ["multipart"]  # 1 component
    assert {f["family"] for f in d["pick"]["prefilter_fired"]} == {"multipart"}
    assert all(f["measured"] is not None for f in d["pick"]["prefilter_fired"])
    assert "multipart" not in {c["family"] for c in d["candidates"]}
    assert "voxel" in {c["family"] for c in d["candidates"]}
    assert route.prefilter({"components": 2, "budget_ratio": 0.9}) == []  # the boundary does not fire


def test_rt4_prefilter_evidence_in_the_shipped_tree_is_the_fit_over_cells_v1():
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    cells = fit_tree.load_cells(CELLS)
    ev = fit_tree.prefilter_evidence(cells, tree["fit"]["pool"])
    assert tree["fit"]["prefilter"] == ev
    assert [e["family"] for e in ev] == [r["family"] for r in route.PREFILTER_RULES]
    by = {e["family"]: e for e in ev}
    # stated evidence (hand-back): multipart on 1-component inputs passes the guards but is best in 1 cell
    assert (by["multipart"]["cells_fired"], by["multipart"]["family_best_when_skipped"]) == (15, 1)
    assert set(by) == {"multipart"}  # FYM-FIX299: the voxel budget rule is gone
    for leaf in _leaves(tree["root"]):
        if leaf["id"] != "rt.quads":
            assert sorted(leaf["ranking_all"]) == sorted(tree["fit"]["pool"])
            assert [c["arm"] for c in leaf["candidates"]] == leaf["ranking_all"][:len(leaf["candidates"])]


def _leaves(node):
    if not node.get("branches"):
        return [node]
    return [lf for br in node["branches"] for lf in _leaves(br["node"])]


def _rt4_cells_v1():
    bl = json.loads((HERE / "data" / "blender_rows_rescored_v1.json").read_text(encoding="utf-8"))
    return evaluate.apply_blender_rows(fit_tree.load_cells(CELLS), bl)


def test_rt4_replay_v1_rank_reproduces_fym_i3_and_diverse_is_pinned(tmp_path):
    secs = json.loads(evaluate.DEFAULT_ARM_SECONDS.read_text(encoding="utf-8"))["seconds"]
    res = evaluate.replay_picks(_rt4_cells_v1(), None, secs, tmp_path, ks=(3,), second_try="off")  # RT4 = no second try
    s = {(x["pick"], x["k"]): x for x in res["summary"]}
    # FYM-I3 hand-back 4(a) said 21 / 2 / 7: that replay never applied the inner-parts guard. FYM-FIX299 (F2): with it,
    # flight-helmet and portable-generator lose one cell each, as live routing does: 19 / 2 / 9; oracle 25 / 2 / 3
    # FYM-FIX306: the refit on the crease LENGTH moves flight-helmet@4736 under --pick rank from L to W: 20 / 2 / 8
    assert (s[("rank", 3)]["W"], s[("rank", 3)]["T"], s[("rank", 3)]["L"], s[("rank", 3)]["pass"]) == (20, 2, 8, 24)
    assert (s[("oracle", "all")]["W"], s[("oracle", "all")]["T"], s[("oracle", "all")]["L"]) == (25, 2, 3)
    assert (s[("diverse", 3)]["W"], s[("diverse", 3)]["T"], s[("diverse", 3)]["L"], s[("diverse", 3)]["pass"]) == (
        19, 2, 9, 24)
    assert s[("diverse", 3)]["arm_runs"] <= 1.5 * s[("rank", 3)]["arm_runs"]
    assert all(not r.get("seconds_missing") for r in res["rows"])  # every arm run has a stored time


def test_rt4_replay_never_fits_on_the_held_out_model(tmp_path, monkeypatch):
    cells = _rt4_cells_v1()
    seen: list[set] = []
    real_fit = fit_tree.fit

    def spy(cs, **kw):
        seen.append({c["model"] for c in cs})
        return real_fit(cs, **kw)

    monkeypatch.setattr(fit_tree, "fit", spy)
    v2 = [dict(c, model="v2-" + c["model"]) for c in cells[:3]]  # any v2 model name: must not reach the fit
    res = evaluate.replay_picks(cells, v2, {}, tmp_path, picks=("diverse",), ks=(3,))
    models = sorted({c["model"] for c in cells})
    assert len(seen) == len(models) + 1
    assert seen[0] == set(models)  # v1 -> v2: fitted on v1 only (first call), never on a v2 model
    for m, s in zip(models, seen[1:]):
        assert m not in s and len(s) == len(models) - 1
    # the prefilter evidence of each held-out tree comes from its own fit cells only (it lives inside fit())
    t = fit_tree.fit_holdout(cells, models[0])
    assert t["fit"]["prefilter"] == fit_tree.prefilter_evidence([c for c in cells if c["model"] != models[0]],
                                                                t["fit"]["pool"])
    assert {r["set"] for r in res["rows"]} == {"v1", "v2"}


def test_rt4_replay_v2_transfer_rank_reproduces_fym_i3_and_diverse_gains(tmp_path):
    secs = json.loads(evaluate.DEFAULT_ARM_SECONDS.read_text(encoding="utf-8"))["seconds"]
    v2 = fit_tree.load_cells(V2_CELLS)
    res = evaluate.replay_picks(_rt4_cells_v1(), v2, secs, tmp_path, ks=(3,), second_try="off")
    s = {(x["pick"], x["k"]): x for x in res["summary"] if x["set"] == "v2"}
    assert (s[("rank", 3)]["W"], s[("rank", 3)]["T"], s[("rank", 3)]["L"], s[("rank", 3)]["pass"]) == (15, 1, 14, 17)
    assert (s[("oracle", "all")]["W"], s[("oracle", "all")]["L"]) == (21, 9)
    assert (s[("diverse", 3)]["W"], s[("diverse", 3)]["T"], s[("diverse", 3)]["L"], s[("diverse", 3)]["pass"]) == (
        18, 1, 11, 21)  # FYM-FIX299: 17/1/12 with the voxel budget rule (khr-chair-damask@2496)
    assert s[("diverse", 3)]["arm_runs"] <= 1.5 * s[("rank", 3)]["arm_runs"]


def test_rt4v_v2_leak_ranking_all_family_order_and_prefilter_fail_closed(tmp_path):
    """FYM-RT4v leak gate: no set-v2 model name in fit inputs / fit path / shipped tree, poisoning v2 cannot move
    ranking_all, family order, global_ranking or prefilter evidence, and ANY v2 model name in fit inputs fails closed
    even when evaluating a single v2 cell."""
    v1 = _rt4_cells_v1()
    v1_raw = fit_tree.load_cells(CELLS)
    shipped = json.loads(TREE.read_text(encoding="utf-8"))
    ref_tree = fit_tree.fit(v1_raw, forbid_models=tuple(evaluate.MODELS_V2))
    assert shipped == json.loads(json.dumps(ref_tree))

    # Grep check over fit_tree.py, route.py, cells_v1.json, and shipped router_v1.json: zero v2 model names
    checked_texts = [
        (HERE / "fit_tree.py").read_text(encoding="utf-8"),
        (HERE / "route.py").read_text(encoding="utf-8"),
        CELLS.read_text(encoding="utf-8"),
        TREE.read_text(encoding="utf-8"),
    ]
    for m in evaluate.MODELS_V2:
        assert all(m not in txt for txt in checked_texts), f"v2 model {m} found in fit/route/tree sources"

    # Poisoning v2 cells cannot alter ranking_all, family order, or prefilter evidence of the v1->v2 fitted tree
    v2_clean = [dict(v1[0], model=m) for m in sorted(evaluate.MODELS_V2)]
    v2_poison = copy.deepcopy(v2_clean)
    for c in v2_poison:
        c["props"]["components"] = 999
        c["props"]["budget_ratio"] = 0.99
        for a in c["arms"]:
            if c["arms"][a].get("mean_vis") is not None:
                c["arms"][a]["mean_vis"] = 1e-12
    # Spy on the tree fitted for v2 inside replay_picks
    fitted_trees = []
    orig_fit = fit_tree.fit

    def spy_fit(cs, **kw):
        t = orig_fit(cs, **kw)
        fitted_trees.append(t)
        return t

    fit_tree.fit = spy_fit
    try:
        evaluate.replay_picks(v1, v2_clean[:2], {}, tmp_path / "clean", picks=("diverse",), ks=(3,))
        t_clean = fitted_trees[0]
        fitted_trees.clear()
        evaluate.replay_picks(v1, v2_poison[:2], {}, tmp_path / "poison", picks=("diverse",), ks=(3,))
        t_poison = fitted_trees[0]
    finally:
        fit_tree.fit = orig_fit

    assert t_clean == t_poison
    assert t_clean["fit"]["prefilter"] == shipped["fit"]["prefilter"]
    for lf_a, lf_b in zip(_leaves(t_clean["root"]), _leaves(shipped["root"])):
        if lf_a["id"] != "rt.quads":
            assert lf_a["ranking_all"] == lf_b["ranking_all"]
            fams_a = list(dict.fromkeys(route.family_of(a) for a in lf_a["ranking_all"]))
            fams_b = list(dict.fromkeys(route.family_of(a) for a in lf_b["ranking_all"]))
            assert fams_a == fams_b

    # Fail-closed: if ANY v2 model name appears in fit inputs (even one not in the current v2 eval slice), fail!
    one_v2 = [dict(v1[0], model="ph-camera-01")]
    for m in sorted(evaluate.MODELS_V2):
        contaminated = list(v1) + [dict(v1[0], model=m)]
        with pytest.raises(ValueError, match=m):
            evaluate.replay_picks(contaminated, one_v2, {}, tmp_path / f"leak_{m}", picks=("diverse",), ks=(3,))



# ---- FYM-RT5: within-family second try, explained branches
def _rt5_setup(tmp_path, *, near_qem=False):
    stall = {"tris_out": 1300}
    table = {a: metrics(0.002, **stall) for a in RT4_RANK + RT4_GLOB + [f"{G}multipart_coverage.json"]}
    table[f"{G}multipart_merge.json"] = metrics(0.0015, component_coverage=0.5)  # usable on budget, quality fail
    table[f"{G}multipart_coverage.json"] = metrics(0.0018)  # the sibling passes
    table[f"{G}qem_zero_crease.json"] = metrics(0.0012)  # passes too (reached only by near_miss)
    if near_qem:
        table[f"{G}qem_balanced.json"] = metrics(0.002, tris_out=1100)  # 1100 > 1020 by 7.8 %: a near miss
    props = {"tris": 5000, "components": 5, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
             "hidden_area_share": 0.0, "genus": 0, "nonmanifold_edges": 0}
    return table, props


def test_rt5_second_try_closest_runs_next_arm_of_the_usable_failing_family(tmp_path, mesh):
    table, props = _rt5_setup(tmp_path)
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=3)
    assert d["widening"]["triggered"] and not d["widening"]["rescued"]
    st = d["second_try"]
    assert (st["mode"], st["triggered"], st["rescued"], st["max_runs"]) == ("closest", True, True, 2)
    assert [(t["family"], t["from_arm"], t["arm"], t["passed"]) for t in st["tries"]] == [
        ("multipart", f"{G}multipart_merge.json", f"{G}multipart_coverage.json", True)]
    assert "component_coverage" in st["tries"][0]["because"]
    assert d["winner"]["arm"] == f"{G}multipart_coverage.json" and d["winner"]["role"] == "second_try"
    rows = [c for c in d["candidates"] if c["role"] == "second_try"]
    assert len(rows) == 1 and rows[0]["why"].startswith("second try (closest): next arm of family multipart")
    # off = RT4 behaviour: nothing passes, no extra run
    d0 = route.route(mesh, 1000, tmp_path / "e", backend=Fake(tmp_path / "e", table, props), tree=tr, k=3,
                     second_try="off")
    assert d0["status"] == "no_candidate_passed" and not d0["second_try"]["triggered"]
    assert len(d0["candidates"]) == len(d["candidates"]) - 1
    # --pick rank: never a second try
    d1 = route.route(mesh, 1000, tmp_path / "f", backend=Fake(tmp_path / "f", table, props), tree=tr, k=3,
                     pick="rank")
    assert d1["second_try"]["mode"] == "off" and not d1["second_try"]["triggered"]
    with pytest.raises(route.Refused):
        route.route(mesh, 1000, tmp_path / "g", backend=Fake(tmp_path / "g", table, props), tree=tr, second_try="x")


def test_rt5_second_try_not_run_when_something_passed(tmp_path, mesh):
    table, props = _rt5_setup(tmp_path)
    table["builtin:work"] = metrics(0.003)  # the wave rescues
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=3)
    assert d["widening"]["rescued"] and not d["second_try"]["triggered"] and d["second_try"]["tries"] == []


def test_rt5_second_try_near_miss_takes_the_one_guard_near_miss_family(tmp_path, mesh):
    table, props = _rt5_setup(tmp_path, near_qem=True)
    # FYM-FIX299: voxel is in the widening wave now (no budget pre-filter), so the next untried qem arm is qem_smooth
    table[f"{G}qem_smooth.json"] = metrics(0.0012)
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)
    d = route.route(mesh, 1000, tmp_path / "d", backend=Fake(tmp_path / "d", table, props), tree=tr, k=3,
                    second_try="near_miss")
    t = d["second_try"]["tries"]
    assert [(x["family"], x["from_arm"], x["arm"], x["guard"]) for x in t] == [
        ("qem", f"{G}qem_balanced.json", f"{G}qem_smooth.json", "tris_out")]
    assert t[0]["margin"] == pytest.approx(1100 / 1020 - 1, abs=1e-4)
    assert d["winner"]["arm"] == f"{G}qem_smooth.json"
    # closest on the same cell: the over-budget qem row is not a usable mesh, multipart is
    d2 = route.route(mesh, 1000, tmp_path / "e", backend=Fake(tmp_path / "e", table, props), tree=tr, k=3)
    assert [x["family"] for x in d2["second_try"]["tries"]] == ["multipart"]


def test_rt5_second_try_at_most_two_runs_one_per_family():
    rows = [{"arm": a, "family": route.family_of(a), "status": "ok", "candidate_path": "x",
             "metrics": {"status": "ok", "mean_vis": 0.001 * (i + 1)}, "guard_reasons": ["sil_iou_min 0.5 < 0.65"]}
            for i, a in enumerate([f"{G}qem_balanced.json", f"{G}vis_qem_mild.json", f"{G}multipart_merge.json",
                                   f"{G}qem_smooth.json"])]
    rank = RT4_RANK + [a for a in RT4_GLOB if a not in RT4_RANK] + [f"{G}vis_qem_balanced.json"]
    q = route.second_try_queue(rows, "closest", rank, set())
    assert [x["family"] for x in q] == ["qem", "qem_vis"] and len(q) == route.SECOND_TRY_MAX
    assert q[0]["arm"] == f"{G}qem_zero_crease.json"  # next qem arm in rank order (qem_smooth already tried)
    assert route.second_try_queue(rows, "closest", rank, {"qem"})[0]["family"] == "qem_vis"  # pre-filtered: never
    assert route.second_try_queue(rows, "off", rank, set()) == []


def test_rt5_near_miss_margin_parses_every_v1_guard_reason():
    """Every guard reason the router produces on the 30 v1 cells is either parsed into a margin or is a stated
    'never' row of NEAR_MISS_TABLE (boolean, missing, status, topology count)."""
    never_prefix = ("manifold lost", "watertight lost", "status=", "run failed", "uniform error")
    seen = 0
    for cell in fit_tree.load_cells(CELLS):
        b, s, arms = int(cell["budget"]), cell["input_metrics"], cell["arms"]
        comp = route.comparator_for(arms.get(route.COMPARATOR_ARM), s, b)
        for a, row in arms.items():
            for c in (comp, None):
                for r in route.guard_reasons(row, s, b, c):
                    seen += 1
                    m = route.reason_margin(r)
                    if m is None:
                        assert (r.startswith(never_prefix) or r.endswith("missing")
                                or r.split()[0] in route.NEAR_MISS_NEVER), r
                    else:
                        assert m["margin"] >= 0 and r.startswith(m["guard"]), (r, m)
    assert seen > 1000
    assert route.reason_margin("tris_out 1100 > 1.02 * budget (1000)")["limit"] == pytest.approx(1020)
    assert route.reason_margin("boundary_edges 27 > 1.1 * input 0 + 8")["limit"] == pytest.approx(8)
    m = route.reason_margin("area_ratio_visible 0.743 < 0.8 (total-area ratio 0.513)")
    assert m["limit"] == 0.8 and m["margin"] == pytest.approx(0.057 / 0.8)
    assert route.reason_margin("pinch_vertices 31 > input 0") is None
    assert route.reason_margin("manifold lost") is None


RT5_PATH_CELLS = [("v1", "arena-trellis-sweatshirt", 508), ("v1", "crane-sdcc-building", 1975),
                  ("v1", "khr-flight-helmet", 947), ("v1", "ph-dead-tree-trunk", 5090), ("v1", "crane-blub", 710),
                  ("v1", "ph-portable-generator", 300), ("v2", "khr-sunglasses", 670), ("v2", "ph-camera-01", 300),
                  ("v2", "ph-wine-barrel-01", 541), ("v2", "crane-snakeboard", 300),
                  ("v2", "ph-metal-office-desk", 300), ("v2", "khr-chair-damask", 2496)]


def test_rt5_every_path_entry_of_12_routes_explains_its_branch_with_the_measured_value(tmp_path):
    """Audit D7 P3-6: no path entry with `tests: []`, no '(or not measured)' when the value is in `properties`; each
    test line names the measured number (the categorical `want` names its value)."""
    import re
    v1 = {(c["model"], int(c["budget"])): c for c in fit_tree.load_cells(CELLS)}
    v2 = {(c["model"], int(c["budget"])): c for c in fit_tree.load_cells(V2_CELLS)}
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    leaves = set()
    for i, (st, m, b) in enumerate(RT5_PATH_CELLS):
        cell = (v1 if st == "v1" else v2)[(m, b)]
        doc = evaluate.route_on_stored_cell(cell, tree, tmp_path / f"c{i}", arbiter=True, k=3, pick="diverse")
        leaves.add(doc["leaf"]["id"])
        assert doc["path"], m
        for e in doc["path"]:
            assert e["tests"], (m, e)
            assert "(or not measured)" not in e["when_text"], (m, e)
            for t in e["tests"]:
                assert t["text"], (m, t)
                if t["prop"] == "want":
                    assert t["text"] == "want = tris != quads"
                else:
                    assert re.search(r"= -?[0-9]", t["text"]) and re.search(r"[<>=] -?[0-9][0-9.e+-]*$", t["text"]), t
                    assert t["measured"] == doc["properties"][t["prop"]]
    assert len(leaves) >= 3, leaves


def test_rt5_else_branch_names_a_property_that_was_not_measured():
    path, leaf = route.walk_tree(tree3(), {"budget_ratio": None})
    assert leaf["id"] == "L"
    t = path[0]["tests"]
    assert t and t[0]["text"] == "budget_ratio not measured (test budget_ratio < 0.1 cannot hold)"
    path, _ = route.walk_tree(tree3(), {"budget_ratio": 0.25})
    assert path[0]["tests"][0]["text"] == "budget_ratio = 0.25 >= 0.1" and path[0]["tests"][0]["else_of"] == 0
    assert path[0]["when_text"] == "budget_ratio = 0.25 >= 0.1" and "tree_when_text" in path[0]
    path, _ = route.walk_tree(tree3(), {"budget_ratio": 0.05})
    assert path[0]["tests"][0]["text"] == "budget_ratio = 0.05 < 0.1"


def test_rt5_replay_pins_v1_lomo_and_v2_once(tmp_path):
    """FYM-RT5 stated rules (README 'FYM-RT5'): v1 leave-one-model-out and the ONE v2 run, k = 3, diverse."""
    secs = json.loads(evaluate.DEFAULT_ARM_SECONDS.read_text(encoding="utf-8"))["seconds"]
    v2 = fit_tree.load_cells(V2_CELLS)
    got = {}
    for mode in ("near_miss", "closest"):
        res = evaluate.replay_picks(_rt4_cells_v1(), v2, secs, tmp_path / mode, picks=("diverse",), ks=(3,),
                                    second_try=mode)
        for x in res["summary"]:
            if x["pick"] == "diverse":
                got[(mode, x["set"])] = (x["W"], x["T"], x["L"], x["pass"], x["arm_runs"])
    # near_miss arm runs were 143 / 176 at the v2 run (aeb1a90); the RT5 static self-checks add failing reasons on
    # dropped-comparator cells, so 2 / 1 rows no longer fail exactly ONE guard (W / T / L / pass unchanged)
    # FYM-FIX299: the replay applies the inner-parts guard (v1 -2 W) and voxel runs at 25 % budgets (v2 +1 W);
    # ("closest") now equals the live run of FYM-CHK283 (v1) and of this lane (v2)
    # FYM-INT301: the stored rows are today's CLI (refit on them): W / T / L / pass unchanged, a few arm runs fewer
    # FYM-FIX306: the tree splits on crease35_length: W / T / L / pass unchanged, a few arm runs more (+1 v1, +6 v2)
    assert got == {("near_miss", "v1"): (19, 2, 9, 24, 141), ("near_miss", "v2"): (19, 1, 10, 22, 179),
                   ("closest", "v1"): (21, 2, 7, 26, 150), ("closest", "v2"): (19, 1, 10, 22, 186)}
    assert route.DEFAULT_SECOND_TRY == "closest"


def test_rt5_static_guards_reject_all_7_broken_kinds_on_6_cells():
    """Audit D7 P3-5: with no comparator (--no-arbiter, quads, dropped comparator) every hand-broken kind is rejected on
    all 6 audit cells (2 %-of-bbox noise and 30 %-flipped used to pass); the unbroken routed meshes keep their verdict."""
    doc = json.loads((HERE / "data" / "d7_broken_rows.json").read_text(encoding="utf-8"))
    assert len(doc["cells"]) == 6
    kinds = set()
    for cell, d in doc["cells"].items():
        for kind, row in d["rows"].items():
            g = route.guard_reasons(row, d["input_self_score"], d["budget"], None)
            if kind == "0_unbroken":
                assert bool(g) == (cell == "kenney-firetruck@600"), (cell, g)  # firetruck: pinch_vertices, as before
            else:
                kinds.add(kind)
                assert g, (cell, kind)
    assert len(kinds) == 7
    sp, bb, la = (doc["cells"][c] for c in ("crane-spot@1000", "khr-boombox@1500", "khr-lantern@1300"))
    for d, kind, what in ((sp, "noise2pct", "uniform error"), (bb, "noise2pct", "uniform error"),
                          (la, "flip30pct", "back_facing_vis_share")):
        assert route.bench_score_mod.abs_selfcheck_guard_reasons(d["rows"][kind], d["input_self_score"])[0].startswith(what)


def test_rt5_static_selfchecks_reject_no_honest_v1_arm():
    """Derived from set v1 only: of the 543 v1 arm rows that pass the old comparator-absent guards, the new self-checks
    reject exactly 1, and it already fails the comparator guards (not an honest arm)."""
    S = route.bench_score_mod
    newly = []
    for cell in fit_tree.load_cells(CELLS):
        b, s, arms = int(cell["budget"]), cell["input_metrics"], cell["arms"]
        comp = route.comparator_for(arms.get(route.COMPARATOR_ARM), s, b)
        for a, r in arms.items():
            if a.startswith("bl_"):
                continue
            new = S.abs_selfcheck_guard_reasons(r, s)
            if new and not [x for x in route.guard_reasons(r, s, b, None) if x not in new]:
                honest = not route.guard_reasons(r, s, b, comp if a != route.COMPARATOR_ARM else None)
                newly.append((cell["model"], b, a, honest))
    assert newly == [("ph-dead-tree-trunk", 1018, f"{G}qem_cad_strict.json", False)]


# ---- FYM-FS1: opt-in `structure` family (the function search arm)
def test_structure_family_is_off_by_default_and_the_doc_is_unchanged(tmp_path, mesh):
    table = {"A": metrics(0.004), "B": metrics(0.003), "C": metrics(0.005), "builtin:decimate": metrics(0.006)}
    be = Fake(tmp_path / "d", table)
    doc = route.route(mesh, 1000, tmp_path / "d" / "out", backend=be, tree=tree3(), k=3)
    assert "structure" not in be.ran and "families_extra" not in doc
    be2 = Fake(tmp_path / "e", table)
    doc2 = route.route(mesh, 1000, tmp_path / "e" / "out", backend=be2, tree=tree3(), k=3, families_extra=())
    assert be2.ran == be.ran and "families_extra" not in doc2


def test_structure_family_opt_in_adds_one_candidate_that_can_win(tmp_path, mesh):
    table = {"A": metrics(0.004), "B": metrics(0.003), "C": metrics(0.005), "builtin:decimate": metrics(0.006),
             "structure": metrics(0.001)}
    be = Fake(tmp_path, table)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=tree3(), k=3, families_extra=["structure"])
    assert be.ran.count("structure") == 1 and doc["families_extra"] == ["structure"]
    row = next(c for c in doc["candidates"] if c["arm"] == "structure")
    assert row["family"] == "structure" and row["role"] == "candidate"
    assert doc["winner"]["arm"] == "structure"


def test_structure_family_flag_parsing_and_unknown_family_refused(tmp_path, mesh):
    assert route.parse_families("") == [] and route.parse_families("+structure,+structure") == ["structure"]
    with pytest.raises(route.Refused):
        route.parse_families("structure")
    # FYM-FSL: the CLI default pool does NOT include structure (opt-in); '-structure' stays accepted; unknown removals refused
    assert route.DEFAULT_FAMILIES == ()
    assert route.parse_families("", route.DEFAULT_FAMILIES) == []
    assert route.parse_families("+structure", route.DEFAULT_FAMILIES) == ["structure"]
    assert route.parse_families("-structure", route.DEFAULT_FAMILIES) == []
    assert route.parse_families("-structure,+structure", route.DEFAULT_FAMILIES) == ["structure"]
    with pytest.raises(route.Refused):
        route.parse_families("-nope", route.DEFAULT_FAMILIES)
    with pytest.raises(route.Refused):
        route.route(mesh, 1000, tmp_path / "out", backend=Fake(tmp_path, {}), tree=tree3(), k=3,
                    families_extra=["nope"])


def test_purpose_and_structure_family_work_together(tmp_path, mesh):
    # FYM-FS1b: --purpose (RT6) and --families +structure (FS1) in one call: the opt-in family obeys the purpose's
    # family list; both purposes on main allow it; a purpose that does not allow it skips it (no run)
    import purpose as P
    table = {"A": metrics(0.004), "B": metrics(0.003), "C": metrics(0.005), "builtin:decimate": metrics(0.006),
             "structure": metrics(0.001)}
    be = Fake(tmp_path / "sp", table)
    doc = route.route(mesh, 1000, tmp_path / "sp" / "out", backend=be, tree=tree3(), k=3,
                      families_extra=["structure"], purpose_plan=P.plan(["static_prop"]), m2=False)
    assert be.ran.count("structure") == 1 and doc["purpose"]["names"] == ["static_prop"]
    assert doc["winner"]["arm"] == "structure"
    assert "structure" in P.plan(["low_poly"])["families_allowed"]
    others = sorted({route.family_of(a) for a in ("A", "B", "C", "builtin:decimate")})
    pl = dict(P.plan(["static_prop"]), families_allowed=others)
    be = Fake(tmp_path / "no", table)
    doc = route.route(mesh, 1000, tmp_path / "no" / "out", backend=be, tree=tree3(), k=3,
                      families_extra=["structure"], purpose_plan=pl, m2=False)
    assert "structure" not in be.ran and doc["winner"]["arm"] != "structure"


def test_a_passing_opt_in_structure_row_does_not_stop_the_widening(tmp_path, mesh):
    # FYM-FS1b (found on a v2 held-out cell): every leaf pick fails, structure passes but is worse than
    # what the widening finds; the opt-in family is additive: the widening still runs and the better arm wins
    bad = metrics(0.001, normal_dev_vis_deg=70.0)
    table = {"A": bad, "B": bad, "C": bad, "D": bad, "builtin:decimate": bad, "P1": bad, "P2": metrics(0.004),
             "G1": metrics(0.003), "structure": metrics(0.006)}
    tr = tree3(global_fb=["A", "D", "P1", "P2", "G1"])
    doc0 = route.route(mesh, 1000, tmp_path / "o0", backend=Fake(tmp_path / "o0", table), tree=tr, k=3)
    be = Fake(tmp_path / "o1", table)
    doc = route.route(mesh, 1000, tmp_path / "o1" / "out", backend=be, tree=tr, k=3, families_extra=["structure"])
    assert "structure" in be.ran and doc["widening"]["triggered"]
    assert doc["winner"]["arm"] == doc0["winner"]["arm"] == "P2"


def test_structure_arm_command_declines_with_rc_10(tmp_path):
    import arms
    cmd = arms.structure_command(tmp_path / "m.obj", 300, tmp_path / "w", "/bin/fymesher")
    assert "--decline-exit" in cmd and cmd[cmd.index("--budget") + 1] == "300"
    assert cmd[cmd.index("--copy-to") + 1].endswith("candidate.glb")
    assert route.STRUCTURE_DECLINED_RC == arms.STRUCTURE_DECLINED_RC == 10


def test_fs1bv_structure_failure_containment_timeout_crash_and_second_try(tmp_path, mesh, capsys, monkeypatch):
    # FYM-FS1bv 2(c): when structure crashes, raises, or times out (eating > time_cap_s), the route still returns the
    # exact same winner bytes as without structure and emits one warning line on stderr; and a passing structure row
    # does not suppress second_try when all baseline leaf + widened arms fail.
    import hashlib
    from types import SimpleNamespace

    # FYM-FIX247: the 0.05 s cap is measured on a fake clock, so machine load cannot eat it. Only route's `time` name
    # is replaced; the clock moves 0.001 s per fake arm run and 0.12 s for the structure run, and not otherwise.
    now = [1000.0]
    monkeypatch.setattr(route, "time", SimpleNamespace(monotonic=lambda: now[0]))

    class ClockedFake(Fake):
        def run(self, arm, m, budget, name, extra_set=()):
            now[0] += 0.001
            return super().run(arm, m, budget, name)

    bad = metrics(0.001, hidden_area_share=0.9)
    table = {a: bad for a in RT4_RANK + RT4_GLOB + [f"{G}multipart_coverage.json"]}
    table[f"{G}multipart_merge.json"] = metrics(0.0015, component_coverage=0.5)  # usable on budget, quality fail
    table[f"{G}multipart_coverage.json"] = metrics(0.0018)  # rescued by second_try closest
    table["builtin:decimate"] = bad
    props = {"tris": 5000, "components": 5, "boundary_edges": 0, "closed_manifold": 1, "boundary_edge_share": 0.0,
             "hidden_area_share": 0.0, "genus": 0, "nonmanifold_edges": 0}
    tr = _rt4_tree(RT4_RANK, RT4_GLOB)

    base_out = tmp_path / "base"
    doc_base = route.route(mesh, 1000, base_out, backend=ClockedFake(base_out, table, props), tree=tr, k=3, time_cap_s=0.05)
    assert doc_base["winner"]["arm"] == f"{G}multipart_coverage.json"
    base_sha = hashlib.sha256(Path(doc_base["winner"]["mesh"]).read_bytes()).hexdigest()

    # (1) structure times out and takes 0.12s > time_cap_s=0.05s: must NOT starve comparator / widening / second_try
    class SlowTimeoutFake(ClockedFake):
        def run(self, arm, m, budget, name, extra_set=()):
            if arm == "structure":
                now[0] += 0.12
                return {"rc": 124, "status": "timeout", "candidate": None, "wall_s": 0.12,
                        "error": "structure: structure run exceeded --timeout 2s", "command": ["structure"]}
            return super().run(arm, m, budget, name)

    capsys.readouterr()
    to_out = tmp_path / "to"
    doc_to = route.route(mesh, 1000, to_out, backend=SlowTimeoutFake(to_out, table, props), tree=tr, k=3,
                         time_cap_s=0.05, families_extra=["structure"])
    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(err_lines) == 1 and "warning" in err_lines[0] and "structure" in err_lines[0] and "timeout" in err_lines[0]
    assert doc_to["seconds_total"] > 0.12  # the slow structure run really passed the cap on route's clock
    assert not [r["arm"] for r in doc_to["candidates"] if r["status"] == "skipped_time_cap"]  # no arm starved
    assert doc_to["winner"]["arm"] == doc_base["winner"]["arm"]
    assert hashlib.sha256(Path(doc_to["winner"]["mesh"]).read_bytes()).hexdigest() == base_sha

    # (2) structure backend raises RuntimeError (crash): contained with one warning line, same winner bytes
    class CrashFake(Fake):
        def run(self, arm, m, budget, name, extra_set=()):
            if arm == "structure":
                raise RuntimeError("simulated structure crash")
            return super().run(arm, m, budget, name)

    capsys.readouterr()
    cr_out = tmp_path / "cr"
    doc_cr = route.route(mesh, 1000, cr_out, backend=CrashFake(cr_out, table, props), tree=tr, k=3,
                         families_extra=["structure"])
    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(err_lines) == 1 and "warning" in err_lines[0] and "structure" in err_lines[0]
    assert doc_cr["winner"]["arm"] == doc_base["winner"]["arm"]
    assert hashlib.sha256(Path(doc_cr["winner"]["mesh"]).read_bytes()).hexdigest() == base_sha

    # (3) structure passes with worse mean_vis=0.009: must NOT suppress second_try (multipart_coverage 0.0018 still wins)
    table_st = {**table, "structure": metrics(0.009)}
    st_out = tmp_path / "st"
    doc_st = route.route(mesh, 1000, st_out, backend=Fake(st_out, table_st, props), tree=tr, k=3,
                         families_extra=["structure"])
    assert doc_st["second_try"]["triggered"] and doc_st["winner"]["arm"] == f"{G}multipart_coverage.json"


def test_fs1bv_cli_families_space_separated_minus_structure(tmp_path, mesh, monkeypatch, capsys):
    # FYM-FS1bv 2(a)/(c): `--families -structure` (space-separated, as documented in route.py --help and ROUTER_v03.md)
    # must NOT fail in argparse with "argument --families: expected one argument"; it must disable structure cleanly.
    table = {"A": metrics(0.004), "B": metrics(0.003), "C": metrics(0.005), "builtin:decimate": metrics(0.006),
             "structure": metrics(0.001)}
    created: list[Fake] = []

    def fake_cli_backend(fym_bin, work, **kw):
        be = Fake(work, table)
        created.append(be)
        return be

    monkeypatch.setattr(route, "CliBackend", fake_cli_backend)
    tree_p = tmp_path / "tree.json"
    tree_p.write_text(json.dumps(tree3()))
    out_off = tmp_path / "out_off"
    rc = route.main(["--in", str(mesh), "--budget", "1000", "--out", str(out_off),
                     "--tree", str(tree_p), "--fymesher", str(mesh), "--families", "-structure"])
    assert rc == route.EXIT_OK
    assert len(created) == 1 and "structure" not in created[0].ran
    doc_off = json.loads((out_off / "route.json").read_text())
    assert doc_off["winner"]["arm"] == "B" and "families_extra" not in doc_off

    # Unknown negative family via space-separated `--families -nope` must return EXIT_REFUSED (2) with Refused message
    capsys.readouterr()
    rc_bad = route.main(["--in", str(mesh), "--budget", "1000", "--out", str(tmp_path / "out_bad"),
                         "--tree", str(tree_p), "--fymesher", str(mesh), "--families", "-nope"])
    err = capsys.readouterr().err
    assert rc_bad == route.EXIT_REFUSED and "unknown family" in err


# ---------------------------------------------------------------- FYM-WT1: the `opened` hard guard
def test_wt1_opened_arm_fails_and_open_by_design_is_labelled(tmp_path):
    rj = tmp_path / "run.json"
    rj.write_text(json.dumps({"watertight_check": {"opened": True, "open_by_design": False, "watertight": False}}))
    assert route.read_watertight_check(rj)["opened"] is True
    assert route.read_watertight_check(tmp_path / "missing.json") is None
    assert route.read_watertight_check(None) is None

    class FakeBackend:
        def __init__(self, rc, run_json):
            self.rc, self.run_json = rc, run_json

        def run(self, arm, mesh, budget, name):
            return {"rc": self.rc, "status": "watertight_broken" if self.rc == 3 else "ok", "candidate": None,
                    "run_json": str(self.run_json), "wall_s": 0.1, "command": ["fymesher", "run", arm]}

    kw = dict(mesh_r=tmp_path / "in.obj", budget=100, t_start=0.0, time_cap_s=1e9, allow_skip=False)
    row = route._run_candidate({"arm": "builtin:x"}, "candidate", 0, backend=FakeBackend(3, rj), **kw)
    assert route.OPENED_REASON in row["guard_reasons"] and "candidate_path" not in row
    assert route.opened_unlabelled(row)
    rj2 = tmp_path / "run2.json"
    rj2.write_text(json.dumps({"watertight_check": {"opened": True, "open_by_design": True, "watertight": False}}))
    row2 = route._run_candidate({"arm": "builtin:y"}, "candidate", 1, backend=FakeBackend(0, rj2), **kw)
    assert row2["open_by_design"] is True and not route.opened_unlabelled(row2)


def test_wt1_best_failing_ranks_an_opened_row_last():
    def r(reasons, mv):
        return {"candidate_path": "x.glb", "guard_reasons": reasons, "metrics": {"status": "ok", "mean_vis": mv}}
    rows = [r(["watertight lost"], 0.001), r(["haus_vis 1 > 0.5", "area_ratio 0.5 < 0.9"], 0.01)]
    assert route.best_failing(rows) == 1
    rows = [r([route.OPENED_REASON], 0.001), r(["haus_vis 1 > 0.5"], 0.01)]
    assert route.best_failing(rows) == 1


def test_fsl_cli_default_pool_has_no_structure_arm_and_plus_structure_opts_in(tmp_path, mesh, monkeypatch):
    # FYM-FSL: without --families no structure process is spawned (counter: Fake.ran); '+structure' runs it once;
    # '-structure' stays accepted. Winner without the flag = the default pool's winner.
    table = {"A": metrics(0.004), "B": metrics(0.003), "C": metrics(0.005), "builtin:decimate": metrics(0.006),
             "structure": metrics(0.001)}
    created: list[Fake] = []

    def fake_cli_backend(fym_bin, work, **kw):
        be = Fake(work, table)
        created.append(be)
        return be

    monkeypatch.setattr(route, "CliBackend", fake_cli_backend)
    tree_p = tmp_path / "tree.json"
    tree_p.write_text(json.dumps(tree3()))

    def go(name, *flags):
        out = tmp_path / name
        rc = route.main(["--in", str(mesh), "--budget", "1000", "--out", str(out), "--tree", str(tree_p),
                         "--fymesher", str(mesh), *flags])
        assert rc == route.EXIT_OK
        return json.loads((out / "route.json").read_text()), created[-1]

    doc0, be0 = go("o_default")
    assert "structure" not in be0.ran and "families_extra" not in doc0 and doc0["winner"]["arm"] == "B"
    doc1, be1 = go("o_optin", "--families", "+structure")
    assert be1.ran.count("structure") == 1 and doc1["families_extra"] == ["structure"]
    assert doc1["winner"]["arm"] == "structure"
    doc2, be2 = go("o_minus", "--families", "-structure")
    assert "structure" not in be2.ran and "families_extra" not in doc2
