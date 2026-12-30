"""FYM-FS11: the patch family inside the priced search, its closed emission on t10k-cord-spool's failure modes,
the description ladder and separable parts.

Ground truth is built WITHOUT the family code (patch_bench/gt_shapes.py, numpy only). Mutants (env switches in
terms/patches.py, each must turn a test red): FYMESHER_PATCHES_MUTANT_KEEP_SLIVER (the collapsed sliver patch is kept),
FYMESHER_PATCHES_MUTANT_NO_POLE (no pole rows / caps on sphere patches), FYMESHER_PATCHES_MUTANT_MERGE_DISJOINT
(coincident chains with no common patch merged into one 4-patch curve, single-edge sampling)."""
import functools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patch_bench"))

import gt_shapes as G  # noqa: E402
import terms as T  # noqa: E402
from terms import Region  # noqa: E402
from terms import patches as PT  # noqa: E402


def _closed(em) -> bool:
    return bool(em.get("ok")) and PT.watertight(em["V"], em["faces"])["closed"] == 1


def _volume(em) -> float:
    X = np.asarray(em["V"])
    Tr = PT.triangulate_faces(em["faces"])
    return float(np.einsum("ij,ij->i", X[Tr[:, 0]], np.cross(X[Tr[:, 1]], X[Tr[:, 2]])).sum() / 6.0)


def sliver_step(eps=0.004):
    """A prism whose front face has a step of height eps (<< 0.1 h): the step face is a sliver patch between two
    coincident chains (t10k-cord-spool's 0.03-high steps)."""
    poly = np.array([[0, 0], [1, 0], [1, -eps], [2, -eps], [2, 1], [0, 1]], float)
    prof = G._densify(poly, 0.1)
    keep = [0]
    for i in range(1, len(prof)):
        if np.linalg.norm(prof[i] - prof[keep[-1]]) > 1e-9:
            keep.append(i)
    return G.extrude(prof[keep], 1.0, 10)


def cut_ball(R=1.0, cut=0.5, n=64):
    """A ball cut by one plane (a knob): its sphere patch reaches both poles of the chart axis (cord-spool's knob)."""
    a0 = -math.pi / 2 + cut
    rb = R * math.cos(a0)
    prof = [[0.0, R * math.sin(a0)]] + [[rb * k / 8, R * math.sin(a0)] for k in range(1, 9)]
    prof += [[R * math.cos(a), R * math.sin(a)] for a in np.linspace(a0, math.pi / 2, 48)[1:-1]] + [[0.0, R]]
    return G.revolve(np.array(prof), n)


@functools.lru_cache(maxsize=None)
def _desc(name):
    V, F = {"sliver": sliver_step, "ball": cut_ball}[name]()
    return PT.describe_mesh(V, F)


# ---------------------------------------------------------------- step 3: the cord-spool causes, synthetic

def test_sliver_patch_collapses_and_emission_is_closed():
    d = _desc("sliver")
    assert d["merged"]["collapsed_patches"], d["merged"]
    assert all(len(c["patches"]) <= 2 for c in d["curves"])
    assert all(len(p["curves"]) >= 2 for p in d["patches"])
    for b in (100, 400):
        assert _closed(PT.emit_level(d, b)), b


def test_sphere_patch_through_the_poles_is_closed():
    d = _desc("ball")
    assert d["summary"]["patches_by_type"]["sphere"] == 1
    for b in (400, 1600):
        em = PT.emit_level(d, b)
        assert _closed(em), (b, PT.watertight(em["V"], em["faces"]))


def test_disjoint_coincident_chains_stay_two_curves():
    P = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]])
    mk = lambda i, ps: {"id": i, "geom": {"type": "line"}, "closed": False, "a": 0, "b": 1, "length": 1.0,  # noqa: E731
                        "patches": ps, "sides": {str(ps[0]): 1, str(ps[1]): -1}, "_poly": P}
    corners = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    _, out, st = PT._merge_corners_and_curves(corners, [mk(0, [0, 1]), mk(1, [2, 3])], 0.01)
    assert len(out) == 2 and st["coincident_curves_merged"] == 0
    desc = {"corners": corners.tolist(), "curves": [{k: v for k, v in c.items() if k != "_poly"} for c in out]}
    _, cs = PT._sample_curves(desc, 10.0, 5.0, {})
    edges = [tuple(sorted(map(int, e))) for c in cs for e in c["seg"]]
    assert len(edges) == len(set(edges)), "two curves share their only edge (a non-manifold edge)"
    # a sliver between two chains (a common patch) still collapses
    _, out, st = PT._merge_corners_and_curves(corners, [mk(0, [0, 1]), mk(1, [1, 2])], 0.01)
    assert len(out) == 1 and out[0]["patches"] == [0, 2] and st["collapsed_patches"] == [1]


def test_zero_area_loop():
    assert PT._zero_area_loop(np.array([[1, 2], [2, 1]]))
    assert not PT._zero_area_loop(np.array([[1, 2], [2, 3], [3, 1]]))


# ---------------------------------------------------------------- step 1: one price for every program

def test_description_bits_one_currency():
    V, F, _ = G.box_fillet()
    reg = Region(V, F)
    exact = T.description_bits(reg, [(V, F, None)], 0)
    shifted = T.description_bits(reg, [(V + [0.0, 0.0, 0.2], F, None)], 0)
    null = T.description_bits(reg, [], 0)
    assert exact["bits"] < shifted["bits"] < null["bits"] + shifted["data_out_bits"]
    assert exact["covered_share"] > 0.99 and null["covered_share"] == 0.0
    k10 = T.description_bits(reg, [(V, F, None)], 10)
    assert abs((k10["bits"] - exact["bits"]) - 5 * math.log2(T.MDL_SAMPLES)) < 1e-6
    # faces marked residual are priced as uncovered (sent verbatim): the same surface costs more as residual
    res = T.description_bits(reg, [(V, F, np.ones(len(F), bool))], 0)
    assert res["bits"] > exact["bits"] and res["covered_share"] == 0.0


@pytest.mark.needs_template_cache
def test_search_unchanged_without_opt_in_and_patch_family_competes():
    V, F, _ = G.box_fillet()
    reg = Region(V, F)
    p0 = T.search(reg)
    assert p0.mdl is None and all(t.family != "brep_patches" for t in p0.terms)
    reg1 = Region(V, F, hints={"opt_in": ("brep_patches",), "patches_ladder": False})
    p1 = T.search(reg1)
    assert p1.mdl is not None
    rows = {r["program"]: r for r in p1.mdl["candidates"]}
    assert "brep_patches" in rows
    # the exact description of a filleted box is shorter than the greedy program: it wins
    assert p1.mdl["winner"] == "brep_patches" and p1.terms[0].family == "brep_patches"
    assert rows["brep_patches"]["bits"] < min(r["bits"] for k, r in rows.items() if k != "brep_patches")


# ---------------------------------------------------------------- step 4: description ladder

def test_description_ladder_coarsens_and_each_rung_is_closed():
    V, F, _ = G.plate_boss()
    lad = PT.description_ladder(V, F)
    n = [len(d["patches"]) for d in lad]
    assert len(lad) >= 2 and all(a > b for a, b in zip(n, n[1:])), n
    for d in lad[1:]:        # every kept rung emits closed at its own spacing
        assert _closed(PT.emit_at_spacing(d, math.sqrt(d["rung"]["min_area"]))), len(d["patches"])
    desc = PT.slim(lad[0])
    desc["ladder"] = [PT.slim(d) for d in lad[1:]]
    em = PT.emit_ladder(desc, 60)
    assert em["ok"] and em["triangles"] <= 60 and em["closed"]


# ---------------------------------------------------------------- step 5: separable parts

def test_separable_part_and_rest_each_closed_and_volumes_add_up():
    V, F, _ = G.plate_boss()
    d = PT.describe_mesh(V, F)
    parts = PT.separable_parts(d, V, F)
    assert len(parts) == 1 and len(parts[0]["patches"]) == 2       # the boss: its cylinder wall + top
    pd, rd = PT.split_description(d, parts[0])
    ep, er, ew = PT.emit_level(pd, 400), PT.emit_level(rd, 800), PT.emit_level(d, 1200)
    assert _closed(ep) and _closed(er)
    vp, vr, vw = _volume(ep), _volume(er), _volume(ew)
    assert vp > 0 and vr > 0 and abs(vp + vr - vw) <= 0.02 * vw
    # a pocket is not a part: the same plate with the boss pushed in
    V2 = V.copy()
    top = V2[:, 2] > 0.3 + 1e-9
    V2[top, 2] = 0.3 - (V2[top, 2] - 0.3) * 0.5
    d2 = PT.describe_mesh(V2, F)
    assert PT.separable_parts(d2, V2, F) == []
