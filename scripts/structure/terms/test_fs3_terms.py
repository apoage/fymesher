"""FYM-FS3 term-library tests: exact emission / sdf consistency, the level rules, recovery on clean ground truth and
a negative control per family (numpy + scipy + trimesh only; no CLI)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _fs3_core as core  # noqa: E402
import curves as CV  # noqa: E402
import deformed as D  # noqa: E402
import horn as H  # noqa: E402
import repeat as R  # noqa: E402


def _box(**kw):
    p = D._default(kw.pop("kind", "rbox"))
    p.update(kw)
    return p


def _blob(seed=3, n=48):
    """A noise-displaced sphere (a 'stone'): the organic negative control."""
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(6, 3)) * 2.5
    ph = rng.uniform(0, 2 * np.pi, 6)
    amp = rng.uniform(0.04, 0.09, 6)
    th, phi = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    d = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)], -1).reshape(-1, 3)
    rad = 0.5 + (amp * np.sin(d @ K.T + ph)).sum(1)
    V = d * rad[:, None] * np.array([1.0, 0.8, 0.7])
    rings = [V[i * 2 * n:(i + 1) * 2 * n] for i in range(n)]
    return core.ring_stack(rings[1:-1], cap_start=True, cap_end=True)


# ------------------------------------------------------------------ core

def test_ring_stack_box_is_closed_12_triangles():
    sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1.0]])
    rings = [np.c_[sq, np.full(4, z)] for z in (-1.0, 1.0)]
    V, F = core.ring_stack(rings)
    assert len(F) == 12 and len(V) == 8
    assert core.signed_volume(V, F) == pytest.approx(8.0)


def test_point_mesh_distance_exact_on_box():
    sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1.0]])
    V, F = core.ring_stack([np.c_[sq, np.full(4, z)] for z in (-1.0, 1.0)])
    Q = np.array([[2.0, 0, 0], [0, 0, 0], [2, 2, 2]])
    np.testing.assert_allclose(core.point_mesh_distance(Q, V, F), [1, 1, math.sqrt(3)], atol=1e-9)


# ------------------------------------------------------------------ family 1: deformed

@pytest.mark.parametrize("kw", [
    dict(half=[0.3, 0.2, 0.6], r=0.05),
    dict(half=[0.3, 0.2, 0.6], r=0.05, taper=[-0.3, 0.1], bend=0.6),
    dict(half=[0.25, 0.15, 0.6], r=0.0, twist=0.8),
    dict(kind="rcyl", half=[0.2, 0.2, 0.6], r=0.04, taper=[-0.4, -0.4]),
    dict(kind="rcyl", half=[0.15, 0.15, 0.7], r=0.01, bend=1.0),
])
def test_deformed_emit_lies_on_its_sdf(kw):
    p = _box(c=[0.1, -0.2, 0.3], rot=[0.4, -0.3, 0.2], **kw)
    (V, F), g = D.emit(p, 0)
    diag = D.term_diag(p)
    assert np.abs(D.sdf(V, p)).max() < 2e-3 * diag
    assert core.signed_volume(V, F) > 0
    assert g["version"] == 1 and len(g["strokes"]) in (2, 12)


def test_bevelled_box_becomes_a_box_at_low_levels():
    p = _box(half=[0.5, 0.4, 0.35], r=0.06)
    ks = [D.topology(p, L)["bevel_segments"] for L in range(core.N_LEVELS)]
    assert ks == sorted(ks, reverse=True) and ks[0] >= 2 and ks[-1] == 0
    (V, F), _ = D.emit(p, core.N_LEVELS - 1)
    assert len(F) == 12
    np.testing.assert_allclose(np.ptp(V, axis=0), [1.0, 0.8, 0.7], atol=1e-9)  # the OUTER extents


def test_cylinder_sides_multiple_of_four_and_monotone():
    p = _box(kind="rcyl", half=[0.3, 0.3, 0.4], r=0.0)
    s = [D.topology(p, L)["sides"] for L in range(core.N_LEVELS)]
    assert all(x % 4 == 0 for x in s) and s == sorted(s, reverse=True)


def test_deformed_recovers_tapered_bent_box():
    p = _box(c=[0.1, 0.2, 0.0], rot=[0.3, 0.2, 0.1], half=[0.3, 0.2, 0.6], r=0.05, taper=[-0.3, 0.1], bend=0.6)
    (V, F), _ = D.emit(p, 0, res=2e-4)
    q, loss = D.search(core.make_region(V, F, n=15000))
    assert loss["accepted"]
    e = D.param_errors(q, p)
    assert D.recovered(e), e
    assert q["fit"]["deforms"] == ["taper", "bend"]


def test_deformed_rejects_organic_blob():
    V, F = _blob()
    q, loss = D.search(core.make_region(V, F, n=4000))
    assert not loss["accepted"], loss


# ------------------------------------------------------------------ family 2: horn

HORN = {"family": "horn", "kind": "horn", "ctrl": [[0, 0, 0], [0.3, 0, 0.2], [0.6, 0.1, 0.6], [0.5, 0.3, 1.0],
                                                    [0.2, 0.5, 1.1]], "radius": [0.15, -0.1, -0.02], "caps": [True, True]}


def test_horn_emit_on_sdf_and_level_rules():
    (V, F), g = H.emit(HORN, 0)
    assert np.abs(H.sdf(V, HORN, ns=600)).max() < 4e-3 * H.term_diag(HORN)
    t = [H.topology(HORN, L) for L in range(core.N_LEVELS)]
    assert all(x["sides"] % 4 == 0 for x in t)
    assert [x["sides"] for x in t] == sorted([x["sides"] for x in t], reverse=True)
    assert t[0]["rings"] > t[2]["rings"]
    assert len(g["loops"]) == t[0]["rings"] and g["strokes"][0]["kind"] == "flow"


def test_horn_recovers_its_spine():
    (V, F), _ = H.emit(HORN, 0, res=3e-4)
    q, loss = H.search(core.make_region(V, F, n=15000))
    assert loss["accepted"]
    e = H.param_errors(q, HORN)
    assert H.recovered(e), e


def test_horn_rejects_organic_blob():
    V, F = _blob()
    q, loss = H.search(core.make_region(V, F, n=4000))
    assert not loss["accepted"], loss


# ------------------------------------------------------------------ family 3: curves

def test_curves_find_all_edges_of_a_bent_sharp_box():
    p = _box(rot=[0.3, 0.2, 0.1], half=[0.3, 0.2, 0.6], r=0.0, bend=0.5)
    (V, F), g = D.emit(p, 0, res=2e-4)
    reg = core.make_region(V, F, n=10000)
    q, loss = CV.search(reg)
    e = CV.param_errors(q, [s["points"] for s in g["strokes"]], reg["diag"])
    assert e["recall"] == 1.0 and e["false"] == 0, e
    n = [len(CV.emit(q, L)[1]["strokes"]) for L in range(core.N_LEVELS)]
    assert n == sorted(n, reverse=True) and n[0] == 12


def test_curves_none_on_organic_blob():
    V, F = _blob()
    q, loss = CV.search(core.make_region(V, F, n=10000))
    assert loss["n_accepted"] == 0, CV.describe(q)


# ------------------------------------------------------------------ family 4: repeat

def _rot(axis, ang, c=np.zeros(3)):
    M = np.eye(4)
    M[:3, :3] = core.rotvec_to_matrix(np.asarray(axis, float) * ang)
    M[:3, 3] = c - M[:3, :3] @ c
    return M


def test_classify_radial_linear_lattice():
    c = np.array([0.1, 0.2, 0.3])
    Ms = [_rot([0, 0, 1], 2 * math.pi * i / 8, c) for i in (0, 1, 2, 4, 5)]
    pat = R.classify(Ms, c + [0.4, 0, 0], 0.1)
    assert pat["type"] == "radial" and pat["n"] == 8 and pat["slots"] == [0, 1, 2, 4, 5]
    np.testing.assert_allclose(pat["centre"][:2], c[:2], atol=1e-9)
    T = [np.eye(4) for _ in range(5)]
    for i, M in enumerate(T):
        M[:3, 3] = [0.2 * i, 0, 0]
    assert R.classify(T, np.zeros(3), 0.1)["type"] == "linear"
    T = []
    for i in range(3):
        for j in range(2):
            M = np.eye(4)
            M[:3, 3] = [0.2 * i, 0.3 * j, 0]
            T.append(M)
    pat = R.classify(T, np.zeros(3), 0.1)
    assert pat["type"] == "lattice" and sorted(pat["n"]) == [2, 3]


def test_fractal_tiers_and_level_drop():
    fr = {"maps": [np.diag([0.5, 0.5, 0.5, 1.0]).tolist()] * 3, "depth": 2}
    assert [len(t) for t in R.fractal_transforms(fr)] == [1, 3, 9]


def test_repeat_finds_radial_studs_without_terms():
    stud = _box(kind="rcyl", c=[0.4, 0, 0.09], half=[0.06, 0.06, 0.04], r=0.0)
    meshes = []
    for i in range(8):
        V, F = D.emit(stud, 2)[0]
        meshes.append((V @ core.rotvec_to_matrix([0, 0, 2 * math.pi * i / 8]).T, F))
    V, F = core.concat(meshes)
    q, loss = R.search(core.make_region(V, F, n=10000), use_terms=False)
    pats = [t for t in q["terms"] if t["kind"] == "pattern"]
    assert len(pats) == 1 and pats[0]["pattern"]["type"] == "radial" and pats[0]["pattern"]["n"] == 8


def test_repeat_nothing_on_organic_blob():
    V, F = _blob()
    q, loss = R.search(core.make_region(V, F, n=10000), use_terms=False)
    assert loss["n_repeat_terms"] == 0, R.describe(q)


def test_guides_are_json_and_have_the_guide_file_shape():
    p = _box(half=[0.3, 0.2, 0.6], r=0.05)
    g = D.emit(p, 1)[1]
    s = json.dumps(g)
    j = json.loads(s)
    assert j["version"] == 1 and {"strokes", "loops"} <= set(j)
    assert all({"id", "kind", "points", "closed"} <= set(st) for st in j["strokes"])
