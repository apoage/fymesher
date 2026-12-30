"""FYM-FS8: the owner scene's second pass (scene_face.py, terms/chord_lod.py, flat box faces, canister fit).

Ground truth is analytic and built here without term code: polar quad annuli (concentric edge loops around an
opening, like an eye), quad grids on a sphere, boxes cut by a cylinder.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ST = HERE.parent
sys.path.insert(0, str(ST))
from terms import chord_lod as CL  # noqa: E402
from terms.loops_measure import closed_quad_loops  # noqa: E402


def polar_annulus(rings: int = 8, spokes: int = 24, r0: float = 0.2, r1: float = 1.0, z=None):
    """Quad annulus: `rings` vertex rings from r0 to r1 (opening inside r0), `spokes` vertices per ring; ccw seen
    from +z. Interior rings (all but the first and the last) are closed quad loops around the centre."""
    V = []
    for i in range(rings):
        r = r0 + (r1 - r0) * i / (rings - 1)
        for j in range(spokes):
            a = 2 * math.pi * j / spokes
            V.append([r * math.cos(a), r * math.sin(a), 0.0 if z is None else z(r)])
    Q = []
    for i in range(rings - 1):
        for j in range(spokes):
            a, b = i * spokes + j, i * spokes + (j + 1) % spokes
            Q.append([a, b, b + spokes, a + spokes])
    return np.asarray(V, float), np.asarray(Q, np.int64)


def _manifold_quads(Q):
    E = np.sort(np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2), 1)
    _, c = np.unique(E, axis=0, return_counts=True)
    return int((c > 2).sum()) == 0 and all(len(set(q)) == 4 for q in Q.tolist())


def test_polychords_of_an_annulus():
    V, Q = polar_annulus(6, 16)
    ch = CL.polychords(Q)
    closed = [c for c in ch if c["closed"]]
    radial = [c for c in ch if not c["closed"]]
    assert len(closed) == 5 and all(len(c["quads"]) == 16 for c in closed)      # one closed chord per quad ring
    assert len(radial) == 16 and all(len(c["quads"]) == 5 for c in radial)      # one radial chord per spoke gap
    assert sum(len(c["quads"]) for c in ch) == 2 * len(Q)


def test_chord_collapse_keeps_quads_valence_and_loops():
    V, Q = polar_annulus(10, 32)
    prot = [{"name": "eye", "centre": np.zeros(3), "radius": 0.45}]
    assert CL._loop_counts(V, Q, prot)["eye"] >= 2
    V2, Q2, rep = CL.reduce_keep_loops(V, Q, 40, prot)
    assert len(Q2) < len(Q) / 3
    assert _manifold_quads(Q2)
    assert rep["loops_after"]["eye"] >= CL.LOOP_FLOOR
    # interior vertices stay regular (valence 4): a chord collapse keeps a regular grid regular
    E = np.sort(np.stack([Q2, np.roll(Q2, -1, 1)], 2).reshape(-1, 2), 1)
    ue, c = np.unique(E, axis=0, return_counts=True)
    bnd = set(ue[c == 1].reshape(-1).tolist())
    val = {}
    for a, b in ue.tolist():
        val[a] = val.get(a, 0) + 1
        val[b] = val.get(b, 0) + 1
    assert all(v == 4 for k, v in val.items() if k not in bnd)


def test_chord_collapse_without_protection_drops_loops():
    """The protection is what keeps the loops: unprotected, the same reduction merges the rings away."""
    V, Q = polar_annulus(10, 32)
    prot = [{"name": "eye", "centre": np.zeros(3), "radius": 0.45}]
    V2, Q2, _ = CL.reduce_keep_loops(V, Q, 40, [])
    assert CL._loop_counts(V2, Q2, prot)["eye"] < CL.LOOP_FLOOR


def test_pinned_feature_keeps_its_line():
    V, Q = polar_annulus(10, 32)
    ring = list(range(4 * 32, 5 * 32))          # ring 4 = a feature loop
    pin = np.full(len(V), -1)
    pin[ring] = 0
    V2, Q2, rep = CL.reduce_keep_loops(V, Q, 60, [], pinned=pin)
    assert len(Q2) < len(Q) / 2
    # on the ring's polyline: an edge along the feature collapses to its midpoint, an edge across it onto its end
    A, B = V[ring], V[np.roll(ring, -1)]

    def d_poly(p):
        ab = B - A
        t = np.clip(((p - A) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        return float(np.linalg.norm(A + t[:, None] * ab - p, axis=1).min())
    on = np.array([d_poly(p) < 1e-9 for p in V2])
    L = closed_quad_loops(V2, Q2)
    assert any(on[lp].all() for lp in L), "the pinned ring is still a closed quad loop on its line"


def test_fill_holes_quads_closes_openings_with_quads():
    import scene_face as SF
    V, Q = polar_annulus(5, 12)
    faces = [list(q) for q in Q.tolist()]
    F3 = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    V2, f2, n = SF.fill_holes_quads(V, faces, V, F3)
    assert n == 2                                 # the inner opening and the outer rim
    assert SF.oriented_ok(f2)
    from terms._spikes import load
    st = load("template", ("stitch",))["stitch"]
    assert st._directed_boundary_loops(f2) == []
    added = f2[len(faces):]
    assert all(len(f) == 4 for f in added)        # 12 edges: even -> quads only


def _uv_sphere(n_lat=24, n_lon=48, r=1.0):
    V = [[0, 0, r], [0, 0, -r]]
    for i in range(1, n_lat):
        th = math.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            V.append([r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), r * math.cos(th)])
    V = np.asarray(V, float)
    idx = lambda i, j: 2 + (i - 1) * n_lon + (j % n_lon)
    F = []
    for j in range(n_lon):
        F.append([0, idx(1, j), idx(1, j + 1)])
        F.append([1, idx(n_lat - 1, j + 1), idx(n_lat - 1, j)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            F += [[a, d, c], [a, c, b]]
    return V, np.asarray(F, np.int64)


def test_stitch_face_patch_into_a_closed_solid():
    """A quad 'face' (polar annulus with an opening, on the sphere) welded into a closed triangulated sphere: one
    watertight oriented mesh, every patch quad kept, the patch's loops still loops, the opening closed."""
    import scene_face as SF
    import scene_engine as SE
    Vs, Fs = _uv_sphere()
    # the patch: an annulus around +x, mapped onto the unit sphere
    Va, Qa = polar_annulus(7, 24, 0.08, 0.45)
    P = np.stack([np.ones(len(Va)), Va[:, 0], Va[:, 1]], 1)
    P /= np.linalg.norm(P, axis=1)[:, None]
    Qa = Qa[:, ::-1].copy()                       # outward (+x) facing
    prot = [{"name": "eye", "centre": np.array([1.0, 0, 0]), "radius": 0.2}]
    n_loops = CL._loop_counts(P, Qa, prot)["eye"]
    assert n_loops >= 2
    patch = {"V": P, "Q": Qa, "scale": 2.0, "features": [{"name": "eye", "closed": True, "points": P[48:72],
                                                         "centre": np.array([1.0, 0, 0]), "radius": 0.2}]}
    r = SF.stitch_face(Vs, Fs, np.arange(len(Fs)), patch, len(Fs))
    assert not isinstance(r, dict), r
    V, F, I, q, rep = r
    assert rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0 and rep["components"] == 1
    polys = SE.pair_quads(V, F, I, q, force_ids=q)
    assert sum(len(p) == 4 for p in polys) >= len(Qa)
    assert SF.face_loops(V, polys, patch)["loops"]["eye"] >= 2
    assert SF.oriented_ok(polys)


def test_planar_flips_fix_a_sliver_fan_without_moving_anything():
    """A square cut into a fan from one corner to many points on the opposite side (the exact union's sliver fan):
    flips give a better min angle, same vertices, same boundary edges, same area, still planar."""
    import scene_engine as SE
    n = 12
    V = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]] + [[1.0, i / n, 0.0] for i in range(1, n)] + [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    V = np.asarray(V)
    m = len(V)
    F = np.asarray([[0, i, i + 1] for i in range(1, m - 1)], np.int64)

    def min_angle(F):
        best = 180.0
        for t in F:
            P = V[t]
            for k in range(3):
                u, v = P[(k + 1) % 3] - P[k], P[(k + 2) % 3] - P[k]
                best = min(best, math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
        return best

    def bnd(F):
        E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        u, c = np.unique(E, axis=0, return_counts=True)
        return {tuple(x) for x in u[c == 1]}
    F2, nfl = SE.planar_delaunay_flips(V, F)
    assert nfl > 0
    # Lawson's flips reach the Delaunay triangulation: its min angle (the max-min over all triangulations)
    from scipy.spatial import Delaunay
    Fd = Delaunay(V[:, :2]).simplices
    assert min_angle(F2) >= min_angle(Fd) - 1e-9
    assert min_angle(F2) > min_angle(F)
    assert bnd(F2) == bnd(F)
    area = lambda F: 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    assert abs(area(F2) - area(F)) < 1e-12
    n2 = np.cross(V[F2[:, 1]] - V[F2[:, 0]], V[F2[:, 2]] - V[F2[:, 0]])
    assert (n2[:, 2] > 0).all()                      # orientation kept


def test_planar_flips_leave_a_fold_alone():
    import scene_engine as SE
    V = np.asarray([[0, 0, 0], [1, 0, 0], [0.5, 0.05, 0.0], [0.5, -0.05, 0.3]], float)
    F = np.asarray([[0, 1, 2], [1, 0, 3]], np.int64)
    F2, nfl = SE.planar_delaunay_flips(V, F)
    assert nfl == 0 and (F2 == F).all()


def test_grid_box_is_a_closed_all_quad_solid():
    import scene_boxgrid as BG
    import scene_engine as SE
    for rv, k in ((0.0, 0), (0.12, 3)):
        V, Q, info = BG.grid_box([0.1, 0.2, 0.3], np.eye(3), [0.5, 0.4, 0.3], 2, rv, 0.1, k)
        F = BG.quads_to_tris(Q)
        assert SE.mesh_facts(V, F) == {"components": 1, "boundary_edges": 0, "nonmanifold_edges": 0}
        assert info["bevel_strips"] == (4 if rv > 0 else 0)
        # outward and the right volume (signed volume of the closed mesh)
        vol = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)
        exact = 8 * 0.5 * 0.4 * 0.3 - (4 - math.pi) * rv * rv * 0.6
        assert abs(vol - exact) < 0.01 * exact
        # every quad planar and axis-aligned on the flat faces
        n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
        flat = np.abs(n).max(1) / np.linalg.norm(n, axis=1) > 1 - 1e-12
        assert flat.sum() >= 0.6 * len(Q)


# ---------------------------------------------------------------- step 3: canister (analytic GT: build_parts' own deformers)

def _canister_fit(bend: float, dent: float, robust: bool = True):
    sys.path.insert(0, str(ST / "owner_scene"))
    import build_parts as BP
    import terms as T
    import terms.primitives as PR
    V, Q = BP.canister(0.5, 1.0, seg=96, rings=48)
    p = {"squash_scale": [0.88, 0.51, 0.765], "bend_deg": bend,
         "dent": {"azimuth_deg": 200, "angular_sigma": 0.5, "z": 0.0, "z_sigma": 0.12, "depth": dent}}
    V = BP.deform_canister(V, p)
    F = np.asarray([t for f in Q for t in ([f] if len(f) == 3 else [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])], np.int64)
    old = PR.FS8_ROBUST_SECTION
    PR.FS8_ROBUST_SECTION = robust
    try:
        reg = T.Region(V, F, None, 0.0, {"extended": True})
        fam = T.families()["cylinder"]
        fits = [fam.fit(c, reg) for c in fam.propose(reg) if c.params.get("section") == "superellipse"]
    finally:
        PR.FS8_ROBUST_SECTION = old
    best = min((f for f in fits if f.params), key=lambda f: f.loss)
    q = best.params
    return np.asarray(q["semi_axes"]), q["h1"] - q["h0"], q.get("bend_deg", 0.0)


def test_canister_section_height_and_bend_within_brief_tolerances():
    # GT: semi-axes 0.5 x (0.88, 0.51) = (0.44, 0.255), height 0.765, bend 14 deg (Barr 1984 arc)
    for bend in (0.0, 14.0):
        semi, height, bdeg = _canister_fit(bend, 0.0)
        assert np.all(np.abs(semi / np.array([0.44, 0.255]) - 1) < 0.03), semi
        assert abs(height / 0.765 - 1) < 0.03, height
        assert abs(bdeg - bend) < 2.0, bdeg


def test_canister_dent_does_not_bias_the_section():
    semi, height, _ = _canister_fit(14.0, 0.08)
    assert np.all(np.abs(semi / np.array([0.44, 0.255]) - 1) < 0.03), semi
    assert abs(height / 0.765 - 1) < 0.03, height


# ---------------------------------------------------------------- step 5: bevel radius on the strips only

def _rounded_slab(half, rv, seg_arc=12, layers=20, noise=0.0, seed=0):
    """Box with the 4 edges along z rounded (radius rv), 8 others sharp: an extruded rounded rectangle, caps closed by
    a centre fan. Built here, no term code."""
    hx, hy, hz = half
    ring = []
    for cx, cy, a0 in ((hx - rv, hy - rv, 0.0), (-hx + rv, hy - rv, 90.0), (-hx + rv, -hy + rv, 180.0), (hx - rv, -hy + rv, 270.0)):
        for i in range(seg_arc + 1):
            a = math.radians(a0 + 90.0 * i / seg_arc)
            ring.append((cx + rv * math.cos(a), cy + rv * math.sin(a)))
    # extra points along the flat sides so the triangles are not slivers
    pts = []
    for k in range(len(ring)):
        p0, p1 = np.array(ring[k]), np.array(ring[(k + 1) % len(ring)])
        nseg = max(1, int(np.linalg.norm(p1 - p0) / 0.03))
        for s in range(nseg):
            pts.append(p0 + (p1 - p0) * s / nseg)
    pts = np.asarray(pts)
    m = len(pts)
    V = [np.c_[pts, np.full(m, -hz + 2 * hz * j / layers)] for j in range(layers + 1)]
    V = np.vstack(V + [np.array([[0, 0, -hz], [0, 0, hz]])])
    c0, c1 = len(V) - 2, len(V) - 1
    F = []
    for j in range(layers):
        for i in range(m):
            a, b = j * m + i, j * m + (i + 1) % m
            F += [[a, b, b + m], [a, b + m, a + m]]
    for i in range(m):
        F += [[c0, (i + 1) % m, i], [c1, layers * m + i, layers * m + (i + 1) % m]]
    F = np.asarray(F, np.int64)
    if noise > 0:
        rng = np.random.default_rng(seed)
        V = V + rng.normal(0.0, noise, V.shape)
    return V, F


def _bevel_fit(V, F, strips: bool) -> float:
    import terms as T
    import terms.primitives as PR
    old = PR.FS8_BEVEL_STRIPS
    PR.FS8_BEVEL_STRIPS = strips
    try:
        reg = T.Region(V, F, None, 0.0, {"extended": True})
        fam = T.families()["box"]
        best = min((fam.fit(c, reg) for c in fam.propose(reg)), key=lambda f: f.loss)
    finally:
        PR.FS8_BEVEL_STRIPS = old
    return float(best.params.get("bevel_v", 0.0))


def test_bevel_radius_fitted_on_the_strips_with_noise_and_junctions():
    # GT r = 0.12; vertex noise 0.003 (~h/10) and two half faces missing (where other parts weld on): the all-sample
    # fit (FS6) drops to ~0.112, the strip fit stays within 3 %
    V, F = _rounded_slab((0.42, 0.42, 0.42), 0.12, noise=0.003)
    C = V[F].mean(1)
    F = F[~(((C[:, 0] > 0.41) & (C[:, 2] > 0)) | ((C[:, 1] < -0.41) & (C[:, 2] < 0)))]
    r = _bevel_fit(V, F, True)
    assert abs(r / 0.12 - 1) < 0.03, r
    # clean noisy box: the strip fit is not worse than 3 % either
    V, F = _rounded_slab((0.42, 0.42, 0.41), 0.12, noise=0.004)
    r = _bevel_fit(V, F, True)
    assert abs(r / 0.12 - 1) < 0.03, r


# ---------------------------------------------------------------- step 6: low-coverage discriminator

def test_low_coverage_declines_part_like_pieces_on_an_organic_body():
    import scene_engine as SE
    a = np.ones(1000)
    own = np.full(1000, -1)
    own[:86] = 0                                     # two limbs as revolves: 8.6 % of the body (the armadillo)
    own[86:90] = 1
    assert SE.low_coverage(a, own, ["revolve", "revolve"]) is not None
    own2 = np.full(1000, -1)
    own2[:780] = 0                                   # the owner scene: terms explain 78 %
    assert SE.low_coverage(a, own2, ["box", "box", "sphere"]) is None
    assert SE.low_coverage(a, own, ["revolve", "template"]) is None      # a face is never declined by this rule
    assert SE.low_coverage(a, own, []) is None


def test_a_square_superellipse_is_left_to_the_box_family():
    import terms as T
    V, F = _rounded_slab((0.42, 0.42, 0.42), 0.12, noise=0.0)
    reg = T.Region(V, F, None, 0.0, {"extended": True})
    fam = T.families()["cylinder"]
    fits = [fam.fit(c, reg) for c in fam.propose(reg) if c.params.get("section") == "superellipse"]
    assert fits and all(f.params.get("exponent", 2.0) < 4.0 for f in fits if math.isfinite(f.loss))
    assert any(f.parts.get("boxlike_superellipse_n", 0) >= 4.0 for f in fits)
    box = min((T.families()["box"].fit(c, reg) for c in T.families()["box"].propose(reg)), key=lambda f: f.loss)
    assert box.loss < min(f.loss for f in fits)
    semi, _, _ = _canister_fit(0.0, 0.0)            # the squashed canister (n = 2) is still a cylinder
    assert np.all(np.abs(semi / np.array([0.44, 0.255]) - 1) < 0.03)


def test_a_negligible_all_edge_bevel_is_gridded_as_a_plain_box():
    import scene_boxgrid as BG
    p = {"c": [0, 0, 0.5], "R": np.eye(3).tolist(), "half": [0.5, 0.5, 0.5], "bevel": 0.0019}
    out = BG.emit_box_grid(p, 0.14, 0.05, 1500, 0.3)
    assert out is not None and out[4]["bevel_r_drawn"] == 0.0
    p["bevel"] = 0.2                                   # a real all-edge bevel is not gridded
    assert BG.emit_box_grid(p, 0.14, 0.05, 1500, 0.3) is None


def test_low_coverage_spares_a_small_piece_of_a_multi_part_asset():
    import scene_engine as SE
    a = np.ones(1000)
    own = np.full(1000, -1)
    own[:180] = 0                                    # a cylinder on 18 % of a helmet strap holding 3 % of the asset
    assert SE.low_coverage(a, own, ["cylinder"], scene_share=0.03) is None
    assert SE.low_coverage(a, own, ["cylinder"], scene_share=1.0) is not None
