"""FYM-FS4: the template term family (terms/template.py) and the loop counter (terms/loops_measure.py).

Fast tests use the committed procedural `primitive_capsule` template (templates/, CC0-1.0, 194 KB) as the tiny
template; one test fits the committed ICT-FaceKit head (MIT) to a re-posed copy of itself (about 5-10 s)."""
import sys

import numpy as np
import pytest

import terms as T
import terms.loops_measure as LM
import terms.template as TT

FAM = TT.TemplateTerm()


def _cube_quads():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    return V, Q


def _rot(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])


def _template_copy(tid, scale=1.7, a=0.4, b=-0.3, shift=(0.3, -1.0, 2.0)):
    tpl = TT.load_template(tid)
    V = tpl.lods[2]["V"] @ _rot(a, b).T * scale + np.asarray(shift)
    return V, TT.quads_to_tris(tpl.lods[2]["Q"])


# ---------------------------------------------------------------- pure helpers

def test_spike_import_does_not_leak_module_names():
    TT._spike()
    m = sys.modules.get("common")
    assert m is None or "spikes" not in str(getattr(m, "__file__", ""))
    assert "library" not in sys.modules and "fitter" not in sys.modules


def test_catmull_clark_closed_cube():
    V, Q = _cube_quads()
    V1, Q1 = TT.catmull_clark(V, Q)
    assert len(Q1) == 24 and len(V1) == 8 + 12 + 6
    e = {tuple(sorted((int(q[i]), int(q[(i + 1) % 4])))) for q in Q1 for i in range(4)}
    assert len(V1) - len(e) + len(Q1) == 2                        # still a closed sphere
    assert np.allclose(V1.mean(0), 0.5)
    assert np.allclose(V1[:8], np.where(V == 0, 2 / 9, 7 / 9))     # CC corner rule on a cube (valence 3)


def test_catmull_clark_open_patch_keeps_boundary_on_the_boundary_curve():
    V = np.array([[x, y, 0.0] for y in range(3) for x in range(3)])
    Q = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    V1, Q1 = TT.catmull_clark(V, Q)
    assert len(Q1) == 16 and np.allclose(V1[:, 2], 0)
    assert np.allclose(V1[1], [1.0, 0.0, 0.0])                    # boundary vertex: (6 v + 2 neighbours) / 8
    assert V1[:, 0].min() >= 0 and V1[:, 0].max() <= 2


def test_loop_rank_order_follows_the_purpose_cards():
    r = TT.loop_rank
    assert r("eye_L") == r("mouth_outer") > r("l_elbow") > r("nose_base") > r("waist") > r("brow_L")


def test_plan_level_maps_levels_onto_the_ladder():
    p = {"lod_tris": [100, 400, 1600], "area": 1.0}
    res = lambda n: float(np.sqrt(4.0 / (np.sqrt(3.0) * n)))     # noqa: E731  (resolution of n uniform triangles)
    assert TT.plan_level(p, T.Level("a", 500, res(500)), "general")["lod"] == 1
    assert TT.plan_level(p, T.Level("b", 2000, res(2000)), "general")["lod"] == 2
    cc = TT.plan_level(p, T.Level("c", 7000, res(7000)), "general")
    assert cc["kind"] == "cc" and cc["steps"] == 1
    assert TT.plan_level(p, T.Level("d", 10 ** 6, res(10 ** 6)), "general")["steps"] == TT.CC_MAX_STEPS
    red = TT.plan_level(p, T.Level("e", 50, res(50)), "general")
    assert red["kind"] == "reduce" and red["target"] == 50
    assert TT.plan_level(p, T.Level("min", None, 10.0), "general") == {"kind": "lod", "lod": 0, "target": 100}
    for purpose in ("low_poly", "deforming"):
        m = TT.plan_level(p, T.Level("min", None, 10.0), purpose)
        assert m["kind"] == "reduce" and m["target"] == 12
    assert TT.plan_level(p, T.Level("fit", None, 1e-6), "general") == {"kind": "lod", "lod": 2, "target": 1600}


def test_reduction_controls_by_purpose():
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    loops = [{"name": "eye_L", "rank": 5, "ids": [0, 1, 2]}, {"name": "brow_L", "rank": 1, "ids": [4, 5, 6]}]
    d = {(a, b): m for a, b, m in TT.reduction_controls(F, loops, "deforming")["edge_cost"]}
    assert d[(0, 1)] == "inf" and d[(4, 5)] == TT.RANK_COST[1] and (0, 3) not in d
    g = {(a, b): m for a, b, m in TT.reduction_controls(F, loops, "general")["edge_cost"]}
    assert g[(0, 1)] == TT.RANK_COST[5] and "inf" not in g.values()
    assert TT.reduction_controls(F, loops, "low_poly")["edge_cost"] == []


def test_pack_roundtrip_is_exact():
    a = np.random.default_rng(0).normal(size=(17, 3))
    assert np.array_equal(TT.unpack(TT.pack(a)), a)


def test_loop_counter_on_a_quad_cylinder():
    n, m = 16, 6                                                  # 16 around, 6 rings: 5 bands, open tube
    V = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), z] for z in range(m) for i in range(n)])
    Q = [[z * n + i, z * n + (i + 1) % n, (z + 1) * n + (i + 1) % n, (z + 1) * n + i] for z in range(m - 1)
         for i in range(n)]
    loops = LM.closed_quad_loops(V, Q)
    assert len(loops) == m - 2                                    # interior rings only (boundary rings stop)
    feat = [{"name": "tube", "closed": True, "centre": [0, 0, 2.0], "radius": 1.0}]
    assert LM.count_feature_loops(V, Q, feat) == {"tube": 3}      # rings z = 1, 2, 3: within one radius of z = 2
    assert LM.count_feature_loops(V, Q, [{**feat[0], "radius": 10.0}]) == {"tube": 0}   # wrong scale: none
    assert LM.count_feature_loops(V, TT.quads_to_tris(np.asarray(Q)), feat) == {"tube": 0}  # triangles: 0


# ---------------------------------------------------------------- the family on the tiny template

@pytest.fixture(scope="module")
def capsule_fit():
    V, F = _template_copy("primitive_capsule")
    reg = T.Region(V, F, None, 0.0, {"template_ids": ["primitive_capsule"]})
    cands = FAM.propose(reg)
    assert [c.params["template"] for c in cands] == ["primitive_capsule"]
    return reg, FAM.fit(cands[0], reg)


def test_capsule_template_is_accepted_with_a_low_common_loss(capsule_fit):
    reg, ft = capsule_fit
    assert ft.family == "template" and ft.params["report"]["accepted"]
    assert ft.loss < T.ACCEPT_LOSS
    assert "template primitive_capsule" in FAM.describe(ft.params)
    assert FAM.complexity(ft.params) >= 7
    import json
    json.dumps({k: v for k, v in ft.params.items()})              # params are JSON-serialisable


def test_capsule_levels_emit_the_ladder_and_loops(capsule_fit):
    reg, ft = capsule_fit
    tris = ft.params["lod_tris"]
    assert tris == sorted(tris) and tris[0] == 320
    em0 = FAM.emit(ft.params, T.Level.for_budget(400, reg.area, reg.diag))
    assert em0.info["plan"] == {"kind": "lod", "lod": 0, "target": em0.info["plan"]["target"]}
    assert len(em0.F) == 320 and len(em0.quads) == 160
    assert {lp["id"] for lp in em0.loops} >= {"tpl_equator"}
    cnt = LM.count_feature_loops(em0.V, em0.quads, em0.features)
    assert cnt["equator"] >= 1
    emcc = FAM.emit(ft.params, T.Level.for_budget(5 * tris[-1], reg.area, reg.diag))
    assert emcc.info["plan"]["kind"] == "cc" and len(emcc.quads) == 4 * tris[-1] // 2
    assert "re-projected onto the input" in emcc.info["cc"]
    # determinism: the same params emit the same mesh
    em0b = FAM.emit(ft.params, T.Level.for_budget(400, reg.area, reg.diag))
    assert np.array_equal(em0.V, em0b.V) and np.array_equal(em0.F, em0b.F)


def test_capsule_wins_the_search_when_it_is_the_only_family(capsule_fit):
    reg, _ = capsule_fit
    prog = T.search(reg, only=("template",), max_terms=1)
    assert prog.accepted and prog.terms[0].family == "template"
    assert prog.explained.mean() > 0.95


def test_reduction_without_cli_is_stated(capsule_fit, monkeypatch):
    reg, ft = capsule_fit
    monkeypatch.setattr(TT, "find_cli", lambda: None)
    em = FAM.emit(ft.params, T.Level.for_budget(50, reg.area, reg.diag))
    assert em.info["plan"]["kind"] == "reduce" and any("no fymesher CLI" in d for d in em.dropped)


def test_unknown_purpose_is_refused(capsule_fit):
    reg, ft = capsule_fit
    with pytest.raises(ValueError):
        FAM.emit(ft.params, T.Level.for_budget(400, reg.area, reg.diag), purpose="cinematic")


# ---------------------------------------------------------------- negatives and the real head template

@pytest.mark.needs_template_cache
def test_a_box_is_never_explained_by_a_template():
    em = T.families()["box"].emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [1.0, 0.6, 0.3], "bevel": 0.0},
                                  T.Level("f", None, 0.02))
    V, F = T.subdivide_long(em.V, em.F, 0.08)
    reg = T.Region(V, F, None, 0.0, {})
    assert len(F) >= 200
    # the spike's cheap pre-filter lets a finely tessellated box through (low crease share); the gates decline it
    fits = [FAM.fit(c, reg) for c in FAM.propose(reg)]
    assert all(not np.isfinite(f.loss) and f.params["declined"] for f in fits)


@pytest.mark.needs_template_cache
def test_ict_head_template_fits_a_reposed_copy_with_eye_and_mouth_guides():
    V, F = _template_copy("human_head", scale=11.0, a=0.2, b=0.1)
    reg = T.Region(V, F, None, 0.0, {"template_ids": ["human_head"], "purpose": "deforming"})
    cands = FAM.propose(reg)
    assert [c.params["template"] for c in cands] == ["human_head"]
    ft = FAM.fit(cands[0], reg)
    assert np.isfinite(ft.loss) and ft.loss < T.ACCEPT_LOSS
    em = FAM.emit(ft.params, T.Level.for_budget(30000, reg.area, reg.diag))
    ids = {lp["id"]: lp for lp in em.loops}
    assert {"tpl_eye_L", "tpl_eye_R", "tpl_mouth_outer"} <= set(ids)
    assert ids["tpl_eye_L"]["keep"] == "exact" and ids["tpl_eye_L"]["priority"] == 500
    assert {s["id"] for s in em.strokes} >= {"tpl_nose_bridge", "tpl_jaw"}
    cnt = LM.count_feature_loops(em.V, em.quads, em.features)
    assert cnt["eye_L"] >= 1 and cnt["eye_R"] >= 1 and cnt["mouth_outer"] >= 1


def test_edge_ring_and_protected_curves():
    n, m = 12, 5
    V = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), z] for z in range(m) for i in range(n)])
    Q = np.array([[z * n + i, z * n + (i + 1) % n, (z + 1) * n + (i + 1) % n, (z + 1) * n + i] for z in range(m - 1)
                  for i in range(n)])
    ids = [2 * n + 0, 2 * n + 4, 2 * n + 8]                           # 3 landmarks on the middle ring
    ring = TT.edge_ring(V, Q, ids, True)
    assert ring == [2 * n + i for i in range(n)]                    # the whole middle ring, in order
    F = TT.quads_to_tris(Q)
    feat = [{"name": "eye_L", "rank": 5, "ids": ids, "ring": ring, "closed": True},
            {"name": "brow_L", "rank": 1, "ids": [0, 1, 2], "ring": [0, 1, 2], "closed": False}]
    d = TT.reduction_controls(F, feat, "deforming")
    assert d["protected_curves"] == [{"vertices": ring, "closed": True, "corners": []}] and d["curve_tol"] == 0.0
    assert {(a, b) for a, b, _ in d["edge_cost"]} == {(0, 1), (1, 2)}
    g = TT.reduction_controls(F, feat, "general")
    assert "protected_curves" not in g and len(g["edge_cost"]) == n + 2
    assert TT.ring_kept(V, F, V[ring], True) and not TT.ring_kept(V[:-1], F[:10], V[ring], True)
