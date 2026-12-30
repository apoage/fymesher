"""FYM-FS4: landmark rings as guide-only terms (terms/rings.py) and the numpy stand-in for libigl (terms/_igl_shim.py).

The spike's detection needs libigl / rtree / embreex (not in the repo venv; bench_rings.py runs it with them): here
detection is replaced by a fixed result in the spike's own output format, so the term logic is tested skip-free."""
import json

import numpy as np
import scipy.sparse as sp

import terms as T
import terms.rings as TR
from terms import _igl_shim as S


def _ring(c, r, n=24, z=0.0):
    return [[c[0] + r * np.cos(2 * np.pi * i / n), c[1] + r * np.sin(2 * np.pi * i / n), c[2] + z] for i in range(n)]


def _fake_detect(V, F, cli=None, **k):
    lms = [{"id": "L0", "kind": "socket", "pos_world": [0.0, 0.0, 1.0], "radius_norm": 0.03, "symmetry_role": "paired"},
           {"id": "L1", "kind": "protrusion", "pos_world": [0.5, 0.0, 1.0], "radius_norm": 0.05,
            "symmetry_role": "midline"}]
    loops, strokes = [], []
    for lm, tag in ((lms[0], "pair"), (lms[1], "mid")):
        for i, r in enumerate((0.05, 0.08, 0.2, 0.4)):
            loops.append({"id": f"{lm['id']}_{tag}_r{i}", "points": _ring(lm["pos_world"], r), "keep": "exact",
                          "extra_loops": 0, "source": "auto", "priority": 500 - 100 * i})
        strokes.append({"id": f"{lm['id']}_{tag}_sp0", "kind": "flow", "points": [lm["pos_world"], [9, 9, 9]],
                        "weight": 1.0, "source": "auto"})
    return {"accepted": True, "decline_reasons": [], "landmarks": lms, "work": "as is",
            "guides": {"version": 1, "loops": loops, "strokes": strokes}}


def _region():
    em = T.families()["sphere"].emit({"c": [0, 0, 0], "r": 1.0}, T.Level("f", None, 0.02))
    return T.Region(em.V, em.F, None, 0.0, {})


def test_shim_cotmatrix_and_massmatrix():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    L = S.cotmatrix(V, F)
    assert np.allclose(np.asarray(L.sum(axis=1)).ravel(), 0)
    assert np.isclose(L[1, 2], 0.0) and np.isclose(L[0, 1], 0.5) and np.isclose(L[0, 2], 0.5)  # right angles: cot 0 / 1
    assert np.allclose((L - L.T).toarray(), 0)
    M = S.massmatrix(V, F, S.MASSMATRIX_TYPE_BARYCENTRIC)
    assert sp.issparse(M) and np.isclose(M.diagonal().sum(), 1.0)
    import pytest
    with pytest.raises(RuntimeError):
        S.HeatGeodesicsData()


def test_propose_groups_rings_per_landmark(monkeypatch):
    monkeypatch.setattr(TR, "detect", _fake_detect)
    reg = _region()
    cands = TR.RingsTerm().propose(reg)
    assert [c.params["landmark"]["id"] for c in cands] == ["L0", "L1"]
    assert [r["index"] for r in cands[0].params["rings"]] == [0, 1, 2, 3] and len(cands[0].params["spokes"]) == 1


def test_guide_term_has_no_surface_and_reports_its_curve_residual(monkeypatch):
    monkeypatch.setattr(TR, "detect", _fake_detect)
    reg = _region()
    fam = TR.RingsTerm()
    ft = fam.fit(fam.propose(reg)[0], reg)
    assert ft.loss == float("inf") and ft.parts["guide_only"] == 1.0 and ft.parts["curve_dist_h"] >= 0
    em = fam.emit(ft.params, T.Level("x", 1000, 0.001))
    assert len(em.V) == 0 and len(em.F) == 0 and em.info["loops_suggested"] == 4
    assert "rings(socket, paired" in fam.describe(ft.params) and fam.complexity(ft.params) == 7


def test_loop_count_per_level_and_purpose(monkeypatch):
    monkeypatch.setattr(TR, "detect", _fake_detect)
    reg = _region()
    fam = TR.RingsTerm()
    p = fam.fit(fam.propose(reg)[0], reg).params
    per = [24 * 2 * r * np.sin(np.pi / 24) for r in (0.05, 0.08, 0.2, 0.4)]   # polygon perimeters
    res = per[2] / TR.RING_MIN_SEGMENTS * 0.99                      # rings 2 and 3 have >= 8 edges, 0 and 1 not
    em = fam.emit(p, T.Level("mid", 500, res), "general")
    assert em.info["loops_suggested"] == 2 and [lp["keep"] for lp in em.loops] == ["exact", "soft"]
    assert em.dropped
    emd = fam.emit(p, T.Level("mid", 500, res), "deforming")
    assert [lp["keep"] for lp in emd.loops] == ["exact", "exact"]
    eml = fam.emit(p, T.Level("mid", 500, res), "low_poly")
    assert eml.info["loops_suggested"] <= 1 and all(lp["keep"] == "soft" for lp in eml.loops) and not eml.strokes
    assert fam.emit(p, T.Level("min", None, 10.0), "general").info["loops_suggested"] == 0   # the min level: none
    # rings closer than one resolution merge: at res 0.035 every ring has >= 8 edges, ring 1 (r 0.08) is 0.03 from
    # ring 0 (r 0.05): dropped
    em2 = fam.emit(p, T.Level("fine", 10 ** 6, 0.035), "general")
    assert [lp["id"] for lp in em2.loops] == ["ring_L0_r0", "ring_L0_r2", "ring_L0_r3"]


def test_guides_for_writes_a_guides_v1_document(monkeypatch):
    monkeypatch.setattr(TR, "detect", _fake_detect)
    g = TR.guides_for(_region(), T.Level("x", 1000, 0.001), "deforming")
    assert g["version"] == 1 and len(g["loops"]) == 8 and g["meta"]["loops_suggested"] == {"L0": 4, "L1": 4}
    allowed = {"id", "points", "keep", "extra_loops", "source", "keep_at_lod", "priority"}
    assert all(set(lp) <= allowed for lp in g["loops"])            # guides.rs EdgeLoop: deny_unknown_fields
    json.dumps(g)


def test_declined_region_gives_no_candidate(monkeypatch):
    monkeypatch.setattr(TR, "detect", lambda V, F, cli=None, **k: {"accepted": False,
                                                                     "decline_reasons": ["flat_slab"]})
    reg = _region()
    assert TR.RingsTerm().propose(reg) == [] and reg._cache["rings_decline"] == ["flat_slab"]
