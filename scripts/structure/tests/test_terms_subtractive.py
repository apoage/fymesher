"""FYM-FS7: the subtractive term family `cut` (terms/subtractive.py).

Ground truth is independent of the term code: SDF of host minus cut solids, meshed by surface nets
(tests/fs1b_shapes.py) - rounded edges like a voxel remesh. numpy + scipy only: these tests run WITHOUT manifold3d
(the stitch path); the manifold3d path is covered by the `m3d` tests at the end (opt-in: -m m3d)."""
import math

import numpy as np
import pytest

import terms as T
import terms.subtractive as S
import fs1b_shapes as FS

FAM = T.families()


def sd_box(P, c, half):
    q = np.abs(P - np.asarray(c, float)) - np.asarray(half, float)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def sd_cyl_z(P, cx, cy, r, z0, z1):
    d = np.stack([np.hypot(P[..., 0] - cx, P[..., 1] - cy) - r, np.abs(P[..., 2] - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)], -1)
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)


def sd_sphere(P, c, r):
    return np.linalg.norm(P - np.asarray(c, float), axis=-1) - r


PLATE = ([0, 0, 0], [1.0, 0.5, 0.2])      # 2 x 1 x 0.4
HOLES4 = [(sx * 0.6, sy * 0.22) for sx in (-1, 1) for sy in (-1, 1)]


def plate_with_holes(holes=HOLES4, r=0.12, n=121):
    def sdf(P):
        d = sd_box(P, *PLATE)
        for x, y in holes:
            d = np.maximum(d, -sd_cyl_z(P, x, y, r, -1, 1))
        return d
    return FS.sdf_mesh(sdf, n=n)


def _region(V, F):
    return T.Region(V, F, None, min(float(np.median(np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2))),
                                    float(np.linalg.norm(V.max(0) - V.min(0))) / 256))


def _cut_fit(V, F):
    reg = _region(V, F)
    cands = FAM["cut"].propose(reg)
    return reg, cands


def _genus(V, F):
    from fym_io import exact_weld_vf
    Vw, Fw = exact_weld_vf(np.asarray(V, float), np.asarray(F, np.int64))
    E = np.unique(np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1), axis=0)
    chi = len(np.unique(Fw)) - len(E) + len(Fw)
    return (2 - chi) // 2


@pytest.fixture(autouse=True)
def _stitch_only(monkeypatch):
    # the default suite tests the no-manifold3d path even where manifold3d is installed
    monkeypatch.setattr(S, "USE_MANIFOLD", False)


@pytest.fixture(scope="module")
def plate4():
    return plate_with_holes()


@pytest.mark.needs_template_cache
def test_plate_with_four_holes_is_a_box_minus_four_through_holes(plate4):
    V, F = plate4
    prog = T.search(_region(V, F))
    assert prog.accepted
    assert [t.family for t in prog.terms][0] == "cut"
    p = prog.terms[0].params
    # the surface-nets plate has rounded edges: the box host fits a bevel, which the stitch path does not draw, so
    # without manifold3d the rounded-rectangle extrusion host may win; both are the plate
    assert p["host"]["family"] in ("box", "extrusion")
    cuts = p["cuts"]
    assert len(cuts) == 4 and all(c["kind"] == "hole" and c["through"] for c in cuts)
    for c in cuts:
        assert abs(c["sections"][0]["r"] - 0.12) / 0.12 < 0.05
        assert abs(abs(c["axis"][2]) - 1) < 1e-6
    centres = sorted((round(c["p0"][0], 2), round(c["p0"][1], 2)) for c in cuts)
    assert np.allclose(centres, sorted(HOLES4), atol=0.02)
    # the explained share: the hole walls are explained (the component can be replaced whole)
    assert prog.explained.mean() > 0.97


def test_describe_reads_like_a_drawing(plate4):
    V, F = plate4
    _, cands = _cut_fit(V, F)
    s = FAM["cut"].describe(cands[0].params)
    dims = [float(x) for x in s.split(" minus ")[0].split("box ")[1].split(" x ")]
    assert np.allclose(dims, [2, 1, 0.4], rtol=0.01)
    assert s.count(" minus through-hole d ") == 4 and " at (" in s


@pytest.mark.needs_template_cache
def test_boss_is_not_a_cut():
    # box with a cylindrical BOSS (additive): the off-host component is convex: its normals point out of the
    # cylinder, the sign test refuses it (mutant 'sign inverted' turns the boss into a hole)
    def sdf(P):
        return np.minimum(sd_box(P, [0, 0, -0.2], [0.8, 0.6, 0.3]), sd_cyl_z(P, 0.2, 0, 0.25, -0.2, 0.5))
    V, F = FS.sdf_mesh(sdf, n=101)
    reg = _region(V, F)
    for fam_name, hp, _ in S._hosts(reg):
        assert S.detect_cuts(reg, fam_name, hp) == [], fam_name
    assert not any(t.family == "cut" for t in T.search(reg, expensive=False).terms)   # (FS3 fits: slow, unrelated)


def test_convex_solids_propose_no_cut():
    for sdf in (lambda P: sd_box(P, [0, 0, 0], [0.7, 0.4, 0.3]),
                lambda P: sd_cyl_z(P, 0, 0, 0.6, -0.5, 0.5),
                lambda P: sd_sphere(P, [0, 0, 0], 0.8)):
        V, F = FS.sdf_mesh(sdf, n=81)
        assert FAM["cut"].propose(_region(V, F)) == []


def test_hole_below_the_level_resolution_is_dropped_and_the_ladder_is_monotone(plate4):
    V, F = plate4
    reg, cands = _cut_fit(V, F)
    p = cands[0].params
    tris, genus = [], []
    for b in (None, 100, 1000, 10000):
        em = FAM["cut"].emit(p, T.Level.for_budget(b, reg.area, reg.diag))
        assert FS.boundary_edges(em.F) == 0
        tris.append(len(em.F))
        genus.append(_genus(em.V, em.F))
    assert tris == sorted(tris)
    # coarse: the 0.24 holes fall into the texture (plain box); fine: the four holes are drawn (genus 4)
    assert genus[0] == 0 and tris[0] == 12
    assert genus[-1] == 4
    coarse = FAM["cut"].emit(p, T.Level.for_budget(100, reg.area, reg.diag))
    assert any("dropped" in d for d in coarse.dropped)


def test_circular_cuts_have_side_counts_in_multiples_of_four_and_rim_guides(plate4):
    V, F = plate4
    reg, cands = _cut_fit(V, F)
    for b in (1000, 3000, 10000):
        em = FAM["cut"].emit(cands[0].params, T.Level.for_budget(b, reg.area, reg.diag))
        rims = [lp for lp in em.loops if lp["id"].startswith("cut")]
        if not rims:
            continue
        assert all(len(lp["points"]) % 4 == 0 and lp["keep"] == "exact" for lp in rims)


def test_stitched_emission_is_closed_with_the_holes_open(plate4):
    # no manifold3d: the walls + rim loops are stitched into the host caps; closed by construction
    V, F = plate4
    reg, cands = _cut_fit(V, F)
    em = FAM["cut"].emit(cands[0].params, T.fit_level(reg))
    assert any("stitched" in d for d in em.dropped)
    assert FS.boundary_edges(em.F) == 0
    assert _genus(em.V, em.F) == 4
    vol = float(np.einsum("ij,ij->i", em.V[em.F[:, 0]], np.cross(em.V[em.F[:, 1]], em.V[em.F[:, 2]])).sum()) / 6
    assert abs(vol - (0.8 - 4 * math.pi * 0.12 ** 2 * 0.4)) / 0.8 < 0.03


def test_blind_pocket_counterbore_and_dimple_are_found():
    cases = {
        "pocket": (lambda P: np.maximum(sd_box(P, [0, 0, 0], [0.6, 0.4, 0.25]), -sd_box(P, [0, 0, 0.25], [0.3, 0.2, 0.15])),
                   {"kind": "pocket", "through": False}),
        "counterbore": (lambda P: np.maximum(np.maximum(sd_box(P, [0, 0, 0], [0.5, 0.5, 0.3]),
                                                        -sd_cyl_z(P, 0, 0, 0.14, -1, 1)),
                                             -sd_cyl_z(P, 0, 0, 0.3, 0.1, 1)),
                        {"kind": "counterbore", "through": True}),
        "dimple": (lambda P: np.maximum(sd_box(P, [0, 0, 0], [0.6, 0.6, 0.3]), -sd_sphere(P, [0, 0, 0.45], 0.35)),
                   {"kind": "dimple"}),
    }
    for name, (sdf, want) in cases.items():
        V, F = FS.sdf_mesh(sdf, n=101)
        reg, cands = _cut_fit(V, F)
        assert cands, name
        cuts = cands[0].params["cuts"]
        assert len(cuts) == 1, (name, cuts)
        for k, v in want.items():
            assert cuts[0][k] == v, (name, k, cuts[0][k])
        em = FAM["cut"].emit(cands[0].params, T.fit_level(reg))
        assert FS.boundary_edges(em.F) == 0, name
    # numbers of the blind pocket (0.6 x 0.4, depth 0.15) and the dimple (r 0.35, depth 0.2)
    V, F = FS.sdf_mesh(cases["pocket"][0], n=101)
    c = _cut_fit(V, F)[1][0].params["cuts"][0]
    s = c["sections"][0]
    assert np.allclose(sorted([2 * s["hx"], 2 * s["hy"]]), [0.4, 0.6], rtol=0.05)
    assert abs((c["host_t"][1] - s["t0"]) - 0.15) < 0.01
    V, F = FS.sdf_mesh(cases["dimple"][0], n=101)
    c = _cut_fit(V, F)[1][0].params["cuts"][0]
    assert abs(c["r"] - 0.35) / 0.35 < 0.05 and abs(c["depth"] - 0.2) / 0.2 < 0.08


def test_chamfer_cut_is_a_wedge_and_stitches_closed():
    def sdf(P):
        return np.maximum(sd_box(P, [0, 0, 0], [0.5, 0.4, 0.3]), (P[..., 0] + P[..., 2] - 0.6) / math.sqrt(2))
    V, F = FS.sdf_mesh(sdf, n=101)
    reg, cands = _cut_fit(V, F)
    assert cands
    cuts = cands[0].params["cuts"]
    assert [c["kind"] for c in cuts] == ["wedge"] and len(cuts[0]["planes"]) == 1
    assert abs(cuts[0]["depth"] - 0.2 / math.sqrt(2)) < 0.02
    em = FAM["cut"].emit(cands[0].params, T.fit_level(reg))
    assert any("stitched" in d for d in em.dropped) and FS.boundary_edges(em.F) == 0


def test_triangulate_with_holes_covers_exactly_the_cap():
    outer = np.array([[0, 0], [4, 0], [4, 2], [0, 2]], float)
    ph = np.arange(8) * 2 * math.pi / 8
    holes = [np.column_stack([x + 0.5 * np.cos(ph), 1 + 0.5 * np.sin(ph)]) for x in (1.0, 3.0)]
    tri = S.triangulate_with_holes(outer, holes)
    P = np.vstack([outer] + holes)
    a = 0.5 * ((P[tri[:, 1], 0] - P[tri[:, 0], 0]) * (P[tri[:, 2], 1] - P[tri[:, 0], 1])
               - (P[tri[:, 1], 1] - P[tri[:, 0], 1]) * (P[tri[:, 2], 0] - P[tri[:, 0], 0]))
    assert (a > 0).all()
    hole_area = 2 * 0.5 * 8 * 0.25 * math.sin(2 * math.pi / 8)
    assert abs(a.sum() - (8 - hole_area)) < 1e-9


def test_cut_search_is_deterministic(plate4):
    V, F = plate4
    a = _cut_fit(V, F)[1][0].params
    b = _cut_fit(V.copy(), F.copy())[1][0].params
    assert a == b
    # FYM-STR1: equal AND right (a search that lost a hole would still be deterministic): the four through holes
    assert len(a["cuts"]) == 4 and all(c["kind"] == "hole" and c["through"] for c in a["cuts"]), a["cuts"]


# ---------------------------------------------------------------- manifold3d path (opt-in: -m m3d)

@pytest.mark.m3d
def test_m3d_exact_difference_matches_the_stitch(plate4, monkeypatch):
    pytest.importorskip("manifold3d")
    V, F = plate4
    reg, cands = _cut_fit(V, F)
    lv = T.fit_level(reg)
    p = cands[0].params
    if p["host"]["family"] == "box":    # the stitch draws a plain box: compare both on the plain host
        p = {**p, "host": {**p["host"], "params": {**p["host"]["params"], "bevel": 0.0}}}
    st = FAM["cut"].emit(p, lv)
    monkeypatch.setattr(S, "USE_MANIFOLD", True)
    ex = FAM["cut"].emit(p, lv)
    assert any("manifold3d" in d for d in ex.dropped)
    vol = lambda e: float(np.einsum("ij,ij->i", e.V[e.F[:, 0]], np.cross(e.V[e.F[:, 1]], e.V[e.F[:, 2]])).sum()) / 6  # noqa: E731
    assert abs(vol(st) - vol(ex)) < 1e-6 * max(1.0, abs(vol(ex)))
    assert _genus(ex.V, ex.F) == 4


@pytest.mark.m3d
def test_m3d_holes_on_two_axes(monkeypatch):
    pytest.importorskip("manifold3d")
    monkeypatch.setattr(S, "USE_MANIFOLD", True)

    def sdf(P):
        d = sd_box(P, [0, 0, 0], [0.6, 0.3, 0.3])
        d = np.maximum(d, -sd_cyl_z(P, 0.3, 0, 0.1, -1, 1))
        side = np.stack([np.hypot(P[..., 1], P[..., 2]) - 0.12, np.abs(P[..., 0] + 0.6) - 0.5], -1)
        return np.maximum(d, -(np.linalg.norm(np.maximum(side, 0), axis=-1) + np.minimum(side.max(-1), 0)))
    V, F = FS.sdf_mesh(sdf, n=101)
    reg, cands = _cut_fit(V, F)
    kinds = sorted((c["kind"], c["through"]) for c in cands[0].params["cuts"])
    assert kinds == [("hole", False), ("hole", True)]
    em = FAM["cut"].emit(cands[0].params, T.fit_level(reg))
    assert FS.boundary_edges(em.F) == 0 and _genus(em.V, em.F) == 1
