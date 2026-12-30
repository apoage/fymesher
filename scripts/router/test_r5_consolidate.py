"""FYM-R5: the signal-gated consolidation arm of the router (scripts/router/route.py, family `consolidate`).

Pure-python tests use a fake backend; the CLI tests measure the signal with the real `fymesher info` / `visibility` on
synthetic OBJ fixtures (two touching unwelded boxes, a double-walled shell, a clean single shell, a kit of parts) and
find the CLI like scripts/router/test_route.py (FYMESHER_BIN set but missing = fail; truly absent = skip)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route  # noqa: E402
from test_route import BIN, SELF, Fake, metrics, needs_cli  # noqa: E402

CONS = route.CONSOLIDATE_ARMS["tris"]


# ---------------------------------------------------------------- fixtures (synthetic OBJ)
def box(lo, hi, n=4, inward=False):
    """Closed box surface, every face an n x n grid of quads split into triangles, outward normals (or inward)."""
    V: list[tuple[float, float, float]] = []
    F: list[tuple[int, int, int]] = []
    idx: dict[tuple[float, float, float], int] = {}

    def vid(p):
        k = tuple(round(c, 12) for c in p)
        if k not in idx:
            idx[k] = len(V)
            V.append(k)
        return idx[k]

    for axis in range(3):
        for side in (0, 1):
            u, v = [a for a in range(3) if a != axis]
            for i in range(n):
                for j in range(n):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0.0, 0.0, 0.0]
                        p[axis] = hi[axis] if side else lo[axis]
                        p[u] = lo[u] + (hi[u] - lo[u]) * (i + di) / n
                        p[v] = lo[v] + (hi[v] - lo[v]) * (j + dj) / n
                        quad.append(vid(p))
                    # orientation: (u, v, axis) right-handed -> normal +axis for this winding
                    flip = (side == 0) != ((u, v) == ((axis + 2) % 3, (axis + 1) % 3)) != inward
                    a, b, c, d = quad
                    F += [(a, c, b), (a, d, c)] if flip else [(a, b, c), (a, c, d)]
    return V, F


def write_obj(path: Path, parts) -> Path:
    lines, off = [], 0
    for V, F in parts:
        lines += [f"v {x!r} {y!r} {z!r}" for x, y, z in V]
        lines += [f"f {a + 1 + off} {b + 1 + off} {c + 1 + off}" for a, b, c in F]
        off += len(V)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fixture(tmp_path: Path, name: str) -> Path:
    if name == "touching_unwelded_boxes":  # two boxes sharing the face x = 1, its vertices 1e-9 apart (not welded)
        a = box((0, 0, 0), (1, 1, 1))
        b = box((1 + 1e-9, 0, 0), (2, 1, 1))
        return write_obj(tmp_path / f"{name}.obj", [a, b])
    if name == "double_walled_shell":  # a closed outer skin with a second, inward-facing skin 1 % inside it
        return write_obj(tmp_path / f"{name}.obj", [box((0, 0, 0), (1, 1, 1)),
                                                     box((0.01, 0.01, 0.01), (0.99, 0.99, 0.99), inward=True)])
    if name == "clean_single_shell":
        return write_obj(tmp_path / f"{name}.obj", [box((0, 0, 0), (1, 1, 1), n=8)])
    if name == "kit_of_parts":  # two separate boxes apart: nothing buried, nothing to weld
        return write_obj(tmp_path / f"{name}.obj", [box((0, 0, 0), (1, 1, 1)), box((3, 0, 0), (4, 1, 1))])
    if name == "kit_with_hidden_piece":  # three equal boxes, a small one inside the first: buried, but no main body
        return write_obj(tmp_path / f"{name}.obj", [box((0, 0, 0), (1, 1, 1)), box((3, 0, 0), (4, 1, 1)),
                                                     box((6, 0, 0), (7, 1, 1)), box((0.4, 0.4, 0.4), (0.6, 0.6, 0.6))])
    raise KeyError(name)


# ---------------------------------------------------------------- signal function (pure)
def _vis(rows, fully_hidden):
    return {"hidden_share": {"total_area": sum(rows), "components_fully_hidden": fully_hidden,
                             "component_rows": [{"area": a} for a in rows]}}


def _info(comps, diag=1.0):
    return {"bbox_diag": diag, "topology": {"components": comps}}


def test_r5_single_component_never_fires_and_needs_no_extra_report():
    sig = route.consolidation_signals(_info(1), None, None)
    assert sig["components_fully_hidden"] == 0 and sig["largest_component_area_share"] == 1.0
    assert route.consolidation_fires(sig)[0] is False


def test_r5_buried_piece_under_main_body_fires_kit_of_parts_does_not():
    gen = route.consolidation_signals(_info(19), _info(19), _vis([7.1] + [0.001] * 18, 17))
    fired, trace = route.consolidation_fires(gen)
    assert fired and [r["rule"] for r in trace if r["holds"]] == ["buried_under_main_body"]
    kit = route.consolidation_signals(_info(4), _info(4), _vis([6, 6, 6, 0.24], 1))  # hidden piece, no main body
    assert route.consolidation_fires(kit)[0] is False
    visible = route.consolidation_signals(_info(2), _info(2), _vis([9, 1], 0))  # main body, nothing buried
    assert route.consolidation_fires(visible)[0] is False


def test_r5_pieces_that_weld_into_one_fire():
    sig = route.consolidation_signals(_info(2), _info(1), _vis([6, 6], 0))
    fired, trace = route.consolidation_fires(sig)
    assert fired and [r["rule"] for r in trace if r["holds"]] == ["split_patches_of_one_body"]
    part = route.consolidation_signals(_info(23), _info(9), _vis([7] + [1] * 22, 0))  # kitbash: welds into 9, not 1
    assert route.consolidation_fires(part)[0] is False


def test_r5_missing_value_never_fires():
    assert route.consolidation_fires({"components": 3, "components_welded": None,
                                      "components_fully_hidden": 2, "largest_component_area_share": None})[0] is False


def test_r5_consolidate_arm_family_is_its_own_and_recipes_exist():
    for want, arm in route.CONSOLIDATE_ARMS.items():
        assert route.arm_family(arm) == "consolidate", arm
        steps = json.loads(route.recipe_file(arm).read_text(encoding="utf-8"))["steps"]
        assert [s.get("module") for s in steps[:3]] == ["weld.components", "skin.outer", "clean.t210"]
    q = json.loads(route.recipe_file(route.CONSOLIDATE_ARMS["quads"]).read_text(encoding="utf-8"))
    quad = next(s for s in q["steps"] if s.get("module") == "quad.route_a")
    # GM1v: the forced closing (tris_per_handle 0) destroys real holes; the routed quad arm uses the Q4 size rule only
    assert quad["params"]["close"] == {"noise_quad_edges": 2.0}


# ---------------------------------------------------------------- route() with a fake backend
class FakeCons(Fake):
    def __init__(self, *a, sig=None, **kw):
        super().__init__(*a, **kw)
        self.sig = sig
        self.cons_calls = 0

    def measure_consolidation(self, mesh, props):
        self.cons_calls += 1
        return dict(self.sig), [["visibility", str(mesh)]]


GEN_SIG = {"components": 19, "components_welded": 19, "components_fully_hidden": 17,
           "largest_component_area_share": 0.9996}
CLEAN_SIG = {"components": 1, "components_welded": 1, "components_fully_hidden": 0, "largest_component_area_share": 1.0}


def _tree():
    leaf = {"id": "L", "candidates": [{"rank": 1, "arm": "A"}, {"rank": 2, "arm": "B"}, {"rank": 3, "arm": "C"},
                                      {"rank": 4, "arm": "D"}]}
    return {"schema": route.TREE_SCHEMA, "tree_version": "t",
            "root": {"id": "root", "branches": [{"when": {"always": True}, "node": leaf}]},
            "fit": {"global_ranking": ["A", "B", "C", "D", "E", route.COMPARATOR_ARM]}}


def _route(tmp_path, table, sig, **kw):
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    # an open generated input (GM1v: the harp has 4 boundary edges): the watertight-lost guard does not apply
    be = FakeCons(tmp_path, table, sig=sig, selfrow=dict(SELF, watertight=False, boundary_edges=4))
    kw.setdefault("consolidate", "auto")
    kw.setdefault("consolidate_rule", "r5")  # FYM-R6: these tests pin FYM-R5's rule (the default rule is now layers)
    kw.setdefault("wt_preference", "banded")  # FYM-R7v: these tests pin FYM-R5v's banded WT rule (default is now absolute)
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3, **kw)
    return doc, be


def _table(**over):
    t = {a: metrics(0.010 + 0.001 * i, watertight=False) for i, a in enumerate("ABCDE")}
    t[route.COMPARATOR_ARM] = metrics(0.02, watertight=False)
    t[CONS] = metrics(0.011, watertight=True)
    t.update(over)
    return t


def test_r5_signal_fires_adds_the_arm_as_an_extra_candidate(tmp_path):
    doc, be = _route(tmp_path, _table(), GEN_SIG)
    assert doc["consolidate"]["fired"] and doc["consolidate"]["arm"] == CONS
    assert be.ran[:3] == ["A", "B", "C"] and CONS in be.ran  # the leaf picks are untouched
    row = next(r for r in doc["candidates"] if r["arm"] == CONS)
    assert row["family"] == "consolidate" and "consolidation signal fired" in row["why"]


def test_r5_no_signal_routes_exactly_as_off(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    doc_auto, be_auto = _route(tmp_path / "a", _table(), CLEAN_SIG)
    doc_off, be_off = _route(tmp_path / "b", _table(), CLEAN_SIG, consolidate="off")
    assert be_auto.ran == be_off.ran and CONS not in be_auto.ran
    assert doc_auto["winner"]["arm"] == doc_off["winner"]["arm"] == "A"
    assert not doc_auto["consolidate"]["fired"] and be_off.cons_calls == 0


def test_r5_watertight_preference_on_fired_inputs_only(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    # A (mean_vis 0.010, open) beats the consolidation arm (0.011, watertight) by score; the fired input asks for one
    # closed skin: the watertight passing candidate wins, the open one carries the preference reason.
    doc, _ = _route(tmp_path / "a", _table(), GEN_SIG)
    assert doc["winner"]["arm"] == CONS
    a_row = next(r for r in doc["candidates"] if r["arm"] == "A")
    assert route.WT_PREFERENCE_REASON in a_row["guard_reasons"]
    # same rows, consolidate off: the old rule (lowest mean_vis) and no preference reason anywhere
    doc_off, _ = _route(tmp_path / "b", _table(), GEN_SIG, consolidate="off")
    assert doc_off["winner"]["arm"] == "A"
    assert all(route.WT_PREFERENCE_REASON not in r["guard_reasons"] for r in doc_off["candidates"])


def test_r5_no_watertight_candidate_leaves_the_choice_to_the_score(tmp_path):
    doc, _ = _route(tmp_path, _table(**{CONS: metrics(0.011, watertight=False)}), GEN_SIG)
    assert doc["winner"]["arm"] == "A" and doc["consolidate"]["watertight_preference"]["demoted_rows"] == []


def test_r5_passing_consolidation_arm_does_not_stop_the_widening_wave(tmp_path):
    bad = metrics(0.001, watertight=False, tris_out=99999)  # over budget: fails the guards
    doc, be = _route(tmp_path, _table(A=bad, B=bad, C=bad), GEN_SIG)
    assert doc["widening"]["triggered"], "an additive arm must not count as a leaf pick"
    assert "D" in be.ran


@needs_cli
@pytest.mark.parametrize("name,fires,rule", [
    ("touching_unwelded_boxes", True, "split_patches_of_one_body"),
    ("double_walled_shell", True, "buried_under_main_body"),
    ("clean_single_shell", False, None),
    ("kit_of_parts", False, None),
    ("kit_with_hidden_piece", False, None),
])
def test_r5_cli_signal_on_synthetic_fixtures(tmp_path, name, fires, rule):
    mesh = fixture(tmp_path, name)
    be = route.CliBackend(BIN, tmp_path / "work")
    info = be._run_json([BIN, "info", str(mesh)], "info")
    be._last_info, be._last_info_mesh = info, str(mesh)
    sig, cmds = be.measure_consolidation(mesh, {"components": info["topology"]["components"]})
    fired, trace = route.consolidation_fires(sig)
    assert fired is fires, (name, sig, trace)
    assert [r["rule"] for r in trace if r["holds"]] == ([rule] if rule else [])
    if name == "clean_single_shell":
        assert cmds == []  # one component: no extra CLI call (non-generated single shells pay nothing)


# ---------------------------------------------------------------- FYM-R5v red-first validation tests
def test_r5v_default_consolidate_is_off(tmp_path):
    assert route.DEFAULT_CONSOLIDATE == "off"
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeCons(tmp_path, _table(), sig=GEN_SIG, selfrow=dict(SELF, watertight=False, boundary_edges=4))
    doc = route.route(mesh, 1000, tmp_path / "out", backend=be, tree=_tree(), k=3)
    assert doc["consolidate"]["mode"] == "off" and not doc["consolidate"]["fired"]
    assert be.cons_calls == 0 and CONS not in be.ran and doc["winner"]["arm"] == "A"


def test_r5v_zero_components_info_does_not_claim_full_area_share():
    sig = route.consolidation_signals(_info(0), None, None)
    assert sig["components"] == 0 and sig["largest_component_area_share"] is None
    assert route.consolidation_fires(sig)[0] is False


@needs_cli
def test_r5v_cli_two_components_collapsing_to_zero_faces_on_tol_weld_does_not_crash(tmp_path):
    # Two valid open ribbons (2 components under exact weld, diag=1.0), each width 2e-6 < 1e-5 * diag,
    # so `fymesher info --weld 1e-5` exits rc=2 ("collapsed the mesh to 0 faces"). `--consolidate auto` must
    # degrade gracefully (not fire, route succeeds rc=0) instead of crashing the router with RuntimeError / rc=2.
    V, F = [], []
    for off_z in (0.0, 2e-6):
        base = len(V)
        for k in range(11):
            x = k / 10.0
            V += [(x, 0.0, off_z), (x, 2e-6, off_z)]
        for k in range(10):
            a, b, c, d = base + 2 * k, base + 2 * k + 1, base + 2 * (k + 1), base + 2 * (k + 1) + 1
            F += [(a, c, b), (b, c, d)]
    lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in V] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F]
    mesh = tmp_path / "two_micro_ribbons.obj"
    mesh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_dir = tmp_path / "routed_out"
    rc = route.main(["--in", str(mesh), "--budget", "10", "--out", str(out_dir), "--consolidate", "auto",
                     "--consolidate-rule", "r5", "--fymesher", BIN])
    assert rc == 0
    doc = json.loads((out_dir / "route.json").read_text(encoding="utf-8"))
    assert doc["status"] == "ok" and doc["consolidate"]["fired"] is False
    assert doc["consolidate"]["signals"]["components"] == 2
    assert doc["consolidate"]["signals"]["components_welded"] is None


def test_r5v_watertight_preference_bounded_by_1db_max_loss(tmp_path):
    (tmp_path / "near").mkdir()
    (tmp_path / "far").mkdir()
    # +0.83 dB (0.011 vs 0.010 <= +1.0 dB): watertight candidate still overrides open A
    doc_near, _ = _route(tmp_path / "near", _table(**{CONS: metrics(0.011, watertight=True)}), GEN_SIG)
    assert doc_near["winner"]["arm"] == CONS
    # +13.98 dB (0.050 vs 0.010 > +1.0 dB): wrong-shape watertight candidate must NOT override open A
    doc_far, _ = _route(tmp_path / "far", _table(**{CONS: metrics(0.050, watertight=True)}), GEN_SIG)
    assert doc_far["winner"]["arm"] == "A"
    assert doc_far["consolidate"]["watertight_preference"]["demoted_rows"] == []
    assert doc_far["consolidate"]["watertight_preference"]["skipped_loss_db"] > 1.0


def test_r5v_purpose_excluding_consolidate_skips_watertight_preference(tmp_path):
    # low_poly allows qem/qem_vis/voxel/multipart (excludes consolidate). When --purpose low_poly skips the
    # consolidate arm, it must NOT apply FYM-R5's watertight preference to demote an allowed open qem arm in favour of
    # a worse watertight voxel arm.
    qem_arm = "recipe:recipes/game/qem_open_boundary.json"
    vox_arm = "vc_ours"
    leaf = {"id": "L", "candidates": [{"rank": 1, "arm": qem_arm}, {"rank": 2, "arm": vox_arm}]}
    tree = {"schema": route.TREE_SCHEMA, "tree_version": "t",
            "root": {"id": "root", "branches": [{"when": {"always": True}, "node": leaf}]},
            "fit": {"global_ranking": [qem_arm, vox_arm, route.COMPARATOR_ARM]}}
    tbl = {
        qem_arm: metrics(0.010, watertight=False, tris_out=90, sil_iou_min=0.98, sil_contour_px_max=0.3),
        vox_arm: metrics(0.011, watertight=True, tris_out=90, sil_iou_min=0.95, sil_contour_px_max=0.9),
        route.COMPARATOR_ARM: metrics(0.020, watertight=False, tris_out=90, sil_iou_min=0.95, sil_contour_px_max=0.9),
        CONS: metrics(0.011, watertight=True, tris_out=90),
    }
    mesh = tmp_path / "in.glb"
    mesh.write_text("x", encoding="utf-8")
    be = FakeCons(tmp_path, tbl, sig=GEN_SIG, selfrow=dict(SELF, watertight=False, boundary_edges=4))
    pplan = route.purpose_mod.plan(["low_poly"], 256)
    doc = route.route(mesh, 100, tmp_path / "out", backend=be, tree=tree, k=2, purpose_plan=pplan, m2=False,
                      consolidate="auto", consolidate_rule="r5")
    assert "skipped" in doc["consolidate"] and CONS not in be.ran
    assert doc["winner"]["arm"] == qem_arm
    qem_row = next(r for r in doc["candidates"] if r["arm"] == qem_arm)
    assert route.WT_PREFERENCE_REASON not in qem_row["guard_reasons"]

