"""Pytest suite for FYM-TQ3 topology quality score v1.2 (fixes B1-B6 of the GLM-R3 review).

Run: python -m pytest -q scripts/spikes/toposcore   (needs scikit-image, libigl, rtree, embreex, trimesh).
Every test here is red on v1.0 / v1.1 behaviour for the stated finding and green on v1.2.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rtree", reason="spike dependency `rtree` missing: see scripts/spikes/README.md")
pytest.importorskip("skimage", reason="spike dependency `scikit-image` missing: see scripts/spikes/README.md")

from toposcore import load_poly_mesh, make_poly_mesh
from toposcore import toposcore_v12 as v12
from toposcore.toposcore_v12 import analyze_input_v12, score_mesh_v12

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "templates"


# ---------------------------------------------------------------- helpers
def _rotmat(seed: int) -> np.ndarray:
    q = np.random.default_rng(seed).normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _tpl(name: str):
    return load_poly_mesh(TEMPLATES_DIR / name / "lod1.obj")


def _transformed(m, R=None, scale=1.0, shift=None):
    V = m.V.copy()
    if R is not None:
        V = V @ R.T
    V = V * scale
    if shift is not None:
        V = V + np.asarray(shift)
    return make_poly_mesh(V, m.faces, weld=False)


def _T(m) -> float:
    return score_mesh_v12(m, m)["topo_score"]


# ---------------------------------------------------------------- B3 curvature
def _sample_param(surface: str, R: float, n: int = 10000, seed: int = 3):
    rng = np.random.default_rng(seed)
    if surface == "sphere":
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return R * d, d
    if surface == "cylinder":  # axis z, length 1, outward normals
        th = rng.uniform(0, 2 * math.pi, n)
        z = rng.uniform(-0.5, 0.5, n)
        nrm = np.stack([np.cos(th), np.sin(th), np.zeros(n)], axis=1)
        return np.stack([R * np.cos(th), R * np.sin(th), z], axis=1), nrm
    # saddle z = 0.5*(a x^2 - a y^2), a = 1/R, sampled on |x|,|y| <= 0.4 (uniform in xy)
    a = 1.0 / R
    x = rng.uniform(-0.4, 0.4, n)
    y = rng.uniform(-0.4, 0.4, n)
    z = 0.5 * a * (x * x - y * y)
    g = np.stack([-a * x, a * y, np.ones(n)], axis=1)
    return np.stack([x, y, z], axis=1), g / np.linalg.norm(g, axis=1, keepdims=True)


@pytest.mark.parametrize("R", [0.03, 0.05, 0.1, 0.3, 1.0, 3.0])
def test_b3_cylinder_curvature_within_10pct(R: float) -> None:
    pts, nrm = _sample_param("cylinder", R)
    k1, k2, _, _, _, _ = v12._estimate_principal_curvatures_v12(pts, nrm, k_nbrs=36)
    med1, med2 = float(np.median(np.abs(k1))), float(np.median(np.abs(k2)))
    assert abs(med1 - 1.0 / R) <= 0.10 / R, (R, med1, 1.0 / R)
    assert med2 <= 0.10 / R + 0.5, (R, med2)


def test_b3_sphere_curvature_within_10pct() -> None:
    pts, nrm = _sample_param("sphere", 1.0)
    k1, k2, _, _, _, _ = v12._estimate_principal_curvatures_v12(pts, nrm, k_nbrs=36)
    assert abs(float(np.median(np.abs(k1))) - 1.0) <= 0.10
    assert abs(float(np.median(np.abs(k2))) - 1.0) <= 0.10


def test_b3_saddle_curvature_within_10pct() -> None:
    # z = 0.5*(x^2 - y^2): principal curvatures +-1 at the origin; inspect |x|,|y| <= 0.1 (error < 2 % of the shape)
    pts, nrm = _sample_param("saddle", 1.0)
    k1, k2, _, _, _, _ = v12._estimate_principal_curvatures_v12(pts, nrm, k_nbrs=36)
    inner = np.max(np.abs(pts[:, :2]), axis=1) <= 0.1
    assert inner.sum() > 100
    assert abs(float(np.median(np.abs(k1[inner]))) - 1.0) <= 0.10
    assert abs(float(np.median(np.abs(k2[inner]))) - 1.0) <= 0.10
    assert float(np.median(k1[inner] * k2[inner])) < 0.0


# ---------------------------------------------------------------- B5 clean errors on bad input
def _bad_vertex_mesh(value: float):
    m = _tpl("primitive_rounded_box")
    V = m.V.copy()
    V[7, 1] = value
    return make_poly_mesh(V, m.faces, weld=False)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_b5_non_finite_vertex_is_clean_error_candidate_and_input(value: float) -> None:
    good = _tpl("primitive_rounded_box")
    bad = _bad_vertex_mesh(value)
    with pytest.raises(v12.TopoScoreInputError, match="non-finite"):
        score_mesh_v12(bad, good)
    with pytest.raises(v12.TopoScoreInputError, match="non-finite"):
        score_mesh_v12(good, bad)
    with pytest.raises(v12.TopoScoreInputError, match="non-finite"):
        score_mesh_v12(bad)


def test_b5_face_index_out_of_range_is_clean_error() -> None:
    import dataclasses

    good = _tpl("primitive_rounded_box")
    faces = [list(f) for f in good.faces]
    faces[3][1] = len(good.V) + 5
    bad = dataclasses.replace(good, faces=faces)
    with pytest.raises(v12.TopoScoreInputError, match="out of range"):
        score_mesh_v12(bad, good)
    faces[3][1] = -2
    bad = dataclasses.replace(good, faces=faces)
    with pytest.raises(v12.TopoScoreInputError, match="out of range"):
        score_mesh_v12(good, bad)


def test_b5_empty_mesh_is_clean_error() -> None:
    good = _tpl("primitive_rounded_box")
    empty = make_poly_mesh(np.zeros((0, 3)), [], weld=False)
    with pytest.raises(v12.TopoScoreInputError, match="no faces"):
        score_mesh_v12(empty, good)


def test_b5_error_is_a_value_error() -> None:
    assert issubclass(v12.TopoScoreInputError, ValueError)


# ---------------------------------------------------------------- B1 feature-edge id space
def _permuted_twin(m, seed: int, shuffle_faces: bool = False):
    """Same surface; vertex ids relabelled (file order != first-use order); optionally faces shuffled."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(m.V))  # new id of old vertex i is perm[i]
    V2 = np.empty_like(m.V)
    V2[perm] = m.V
    faces = [[int(perm[i]) for i in f] for f in m.faces]
    if shuffle_faces:
        faces = [faces[i] for i in rng.permutation(len(faces))]
    return make_poly_mesh(V2, faces, weld=False)


def _edge_geom(m, edges):
    """Id-free view of an edge set: sorted rounded endpoint pairs."""
    out = set()
    for a, b in edges:
        pa, pb = tuple(np.round(m.V[a], 6)), tuple(np.round(m.V[b], 6))
        out.add((pa, pb) if pa <= pb else (pb, pa))
    return out


def test_b1_dump_ids_are_mapped_through_first_use_order() -> None:
    from toposcore.generators import make_quad_cube

    cube = make_quad_cube(3)
    twin = _permuted_twin(cube, 5)
    truth, _ = v12.v11.extract_feature_edges_smoothed_dihedral_v11(twin)
    assert truth
    # what `fymesher features --dump` writes: ids = order of first use in the faces of the written file
    first_use = {}
    for f in twin.faces:
        for vi in f:
            first_use.setdefault(int(vi), len(first_use))
    dump = [(first_use[a], first_use[b]) for a, b in truth]
    # reading the dump as file ids (the v1.0 bug) hits few real edges; the mapping gets all of them
    naive = {(min(a, b), max(a, b)) for a, b in dump}
    assert len(naive & set(truth)) < len(truth)
    mapped = v12.map_dump_edges_first_use(dump, twin.faces, len(twin.V))
    assert set(mapped) == {(min(a, b), max(a, b)) for a, b in truth}


def test_b1_features_via_fake_binary_match_dihedral_after_relabelling(tmp_path) -> None:
    import stat
    import sys

    from toposcore.generators import make_quad_cube

    twin = _permuted_twin(make_quad_cube(3), 9)
    stub = tmp_path / "fymesher_stub.py"
    stub.write_text(
        "#!%s\n" % sys.executable
        + "import json, sys\n"
        + "sys.path.insert(0, %r)\n" % str(Path(__file__).resolve().parents[1])
        + "from toposcore import load_poly_mesh\n"
        + "from toposcore.toposcore_v11 import extract_feature_edges_smoothed_dihedral_v11 as ex\n"
        + "a = sys.argv\n"
        + "pm = load_poly_mesh(a[2], weld=False)\n"
        + "edges, _ = ex(pm)\n"
        + "fu = {}\n"
        + "for f in pm.faces:\n"
        + "    for v in f:\n"
        + "        fu.setdefault(int(v), len(fu))\n"
        + "json.dump({'edges': [[fu[x], fu[y]] for x, y in edges]}, open(a[a.index('--dump') + 1], 'w'))\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    got = v12.extract_feature_edges_fymesher_v12(twin, stub)
    assert got is not None
    truth, _ = v12.v11.extract_feature_edges_smoothed_dihedral_v11(twin)
    assert _edge_geom(twin, got) == _edge_geom(twin, truth)


@pytest.mark.parametrize("shuffle_faces", [False, True])
def test_b1_c2_c6_do_not_depend_on_file_vertex_order(shuffle_faces: bool) -> None:
    from toposcore.generators import make_quad_cube

    base = make_quad_cube(6)
    twin = _permuted_twin(base, 21, shuffle_faces=shuffle_faces)
    a = score_mesh_v12(base, base, detect_landmarks=False)["components"]
    b = score_mesh_v12(twin, twin, detect_landmarks=False)["components"]
    assert a["feature_capture"]["applicable"] and b["feature_capture"]["applicable"]
    assert b["feature_capture"]["score"] == pytest.approx(a["feature_capture"]["score"], abs=0.02)
    assert b["poles"]["score"] == pytest.approx(a["poles"]["score"], abs=0.02)
    assert b["poles"]["mean_hazards"]["crease"] == pytest.approx(a["poles"]["mean_hazards"]["crease"], abs=0.02)


# ---------------------------------------------------------------- B6 USABLE cannot be gamed
def _flip(m):
    return make_poly_mesh(m.V, [list(reversed(f)) for f in m.faces], weld=False)


def _grid_sheet(n: int, fringe: bool = False):
    idx = lambda i, j: j * (n + 1) + i  # noqa: E731
    V = np.array([[i / n, j / n, 0.0] for j in range(n + 1) for i in range(n + 1)])
    faces: list[list[int]] = []
    for j in range(n):
        for i in range(n):
            q = [idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
            if fringe and j == 0:  # bottom row split into triangles: every rim vertex gains one edge
                faces.append([q[0], q[1], q[2]])
                faces.append([q[0], q[2], q[3]])
            else:
                faces.append(q)
    return make_poly_mesh(V, faces, weld=False)


def test_b6_inside_out_candidate_does_not_score_higher() -> None:
    ref = _tpl("primitive_rounded_box")
    inv = _flip(ref)
    a = score_mesh_v12(ref, ref, detect_landmarks=False)
    b = score_mesh_v12(inv, ref, detect_landmarks=False)
    assert b["components"]["poles"]["score"] <= a["components"]["poles"]["score"] + 1e-6
    assert b["usable"] < a["usable"] - 0.05
    assert b["topo_score"] < a["topo_score"] - 0.02


def test_b6_inside_out_input_is_oriented_outward_so_inverted_candidate_still_loses() -> None:
    ref = _tpl("primitive_rounded_box")
    inv = _flip(ref)
    a = score_mesh_v12(ref, ref, detect_landmarks=False)["topo_score"]
    # input given inside-out: the analysis orients closed inputs outward, candidate inside-out is penalised
    b = score_mesh_v12(inv, inv, detect_landmarks=False)["topo_score"]
    assert b < a - 0.02


def test_b6_irregular_rim_vertices_cost_in_poles() -> None:
    clean = _grid_sheet(24)
    fr = _grid_sheet(24, fringe=True)
    c_clean = score_mesh_v12(clean, clean, detect_landmarks=False)["components"]["poles"]
    c_fr = score_mesh_v12(fr, clean, detect_landmarks=False)["components"]["poles"]
    assert c_clean["score"] > 0.95
    assert c_fr["score"] < c_clean["score"] - 0.10, (c_clean["score"], c_fr["score"])
    assert c_fr["n_rim_irregular"] >= 20


def test_b6_closed_meshes_keep_v11_poles_value_on_the_same_analysis() -> None:
    from toposcore.generators import make_quadsphere

    m = make_quadsphere(8)
    inp = analyze_input_v12(m, detect_landmarks=False)
    Vn = (m.V - inp.center[None, :]) / inp.diag
    a = v12.v11._comp6_poles_v11(m, Vn, inp)
    inp.frame_axes = None  # world-frame silhouette rays as in v1.1 (v1.2 uses the input's PCA frame, B2)
    b = v12._comp6_poles_v12(m, Vn, inp)
    assert b["score"] == pytest.approx(a["score"], abs=1e-3)
    inp.frame_axes = v12._signed_principal_axes(inp.V_norm, inp.T)
    c = v12._comp6_poles_v12(m, Vn, inp)  # only the silhouette ray orientation may move it
    assert c["score"] == pytest.approx(a["score"], abs=0.03)


# ---------------------------------------------------------------- B2 pose / translation / scale invariance
@pytest.mark.parametrize("name", ["human_head", "quadruped_body", "primitive_rounded_box"])
def test_b2_twelve_random_rotations_change_T_by_less_than_0_01(name: str) -> None:
    m = _tpl(name)
    base = _T(m)
    ts = [_T(_transformed(m, R=_rotmat(s))) for s in range(1, 13)]
    assert max(abs(t - base) for t in ts) < 0.01, (name, base, ts)


def test_b2_symmetry_plane_found_at_any_yaw() -> None:
    """v1.0 / v1.1: C5 0.9999 at yaw 0 but 0.26 at yaw 5-85 deg (plane found 5.75 deg off)."""
    m = _tpl("human_head")
    for deg in (0, 1, 2, 5, 30, 45, 85, 90):
        t = math.radians(deg)
        Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        c5 = score_mesh_v12(_transformed(m, R=Rz), _transformed(m, R=Rz), detect_landmarks=False)["components"]["symmetry"]
        assert c5["applicable"] and c5["score"] > 0.95, (deg, c5)


def test_b2_translation_invariance() -> None:
    m = _tpl("human_head")
    base = _T(m)
    for shift in ([3.0, -2.0, 5.0], [100.0, 0.0, -40.0]):
        assert abs(_T(_transformed(m, shift=shift)) - base) < 0.01


def test_b2_uniform_scale_invariance() -> None:
    m = _tpl("human_head")
    base = _T(m)
    for scale in (0.01, 100.0):
        assert abs(_T(_transformed(m, scale=scale)) - base) < 0.01, scale


def test_b2_frame_is_rotation_invariant() -> None:
    m = _tpl("quadruped_body")
    a = v12._reframe_v12(m)
    b = v12._reframe_v12(_transformed(m, R=_rotmat(3)))
    assert b.diag == pytest.approx(a.diag, rel=1e-9)
    assert np.linalg.norm(b.center - _rotmat(3) @ a.center) < 1e-9


# ---------------------------------------------------------------- FYM-TQ3v validation patches (red-first)
def test_b5_file_path_bad_inputs_raise_cleanly_without_warnings(tmp_path: Path) -> None:
    """D3: file-path inputs with NaN, inf, out-of-range indices, or <3-vert faces must raise TopoScoreInputError."""
    import warnings

    p_nan = tmp_path / "nan.obj"
    p_nan.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv nan 1 0\nf 1 2 3 4\n", encoding="utf-8")
    p_inf = tmp_path / "inf.obj"
    p_inf.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv inf 1 0\nf 1 2 3 4\n", encoding="utf-8")
    p_oor = tmp_path / "oor.obj"
    p_oor.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf 1 2 99\n", encoding="utf-8")
    p_deg = tmp_path / "deg.obj"
    p_deg.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf 1 2\n", encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for weld in (True, False):
            with pytest.raises(v12.TopoScoreInputError, match="non-finite"):
                score_mesh_v12(p_nan, weld=weld)
            with pytest.raises(v12.TopoScoreInputError, match="non-finite"):
                score_mesh_v12(p_inf, weld=weld)
            with pytest.raises(v12.TopoScoreInputError, match="out of range"):
                score_mesh_v12(p_oor, weld=weld)
            with pytest.raises(v12.TopoScoreInputError, match="< 3"):
                score_mesh_v12(p_deg, weld=weld)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], [str(w.message) for w in caught]


def _checkerboard_warp(m, amp_rel: float = 0.35):
    from collections import deque

    col = [-1] * len(m.V)
    for s in range(len(m.V)):
        if col[s] != -1:
            continue
        col[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for nb in m.vert_adj[u]:
                if col[nb] == -1:
                    col[nb] = 1 - col[u]
                    q.append(nb)
    sign = np.array([1.0 if c == 0 else -1.0 for c in col])
    V2 = m.V + (amp_rel * m.median_edge_len * sign)[:, None] * m.vertex_normals
    return make_poly_mesh(V2, m.faces, weld=False)


def test_b6_folded_nonplanar_quads_penalised_in_c9_and_usable() -> None:
    """D4 (GLM-R3 G2): folding every quad of a torus ~89 deg must drop C9 and USABLE decisively."""
    from toposcore.generators import make_quad_torus

    tor = make_quad_torus(28, 14)
    waffle = _checkerboard_warp(tor, 0.35)
    inp = analyze_input_v12(tor, detect_landmarks=False)
    a = score_mesh_v12(tor, inp)
    b = score_mesh_v12(waffle, inp)
    assert b["components"]["element_quality"]["score"] < a["components"]["element_quality"]["score"] - 0.50
    assert b["usable"] < a["usable"] - 0.10
    assert b["topo_score"] < a["topo_score"] - 0.06


def test_b6_coincident_double_shell_penalised_in_c9_and_usable() -> None:
    """D4 (GLM-R3 G6): coincident double shell must drop C9 and USABLE decisively."""
    caps = _tpl("primitive_capsule")
    V2 = np.vstack([caps.V, caps.V])
    F2 = [list(f) for f in caps.faces] + [[i + len(caps.V) for i in f] for f in caps.faces]
    dbl = make_poly_mesh(V2, F2, weld=False)
    inp = analyze_input_v12(caps, detect_landmarks=False)
    a = score_mesh_v12(caps, inp)
    b = score_mesh_v12(dbl, inp)
    assert b["components"]["element_quality"]["score"] < a["components"]["element_quality"]["score"] - 0.50
    assert b["usable"] < a["usable"] - 0.10


def test_b2_canonical_frame_right_handed_and_pose_invariant() -> None:
    """D1: signed PCA frame is always right-handed (det=+1) and canonicalises bilaterally symmetric meshes identically."""
    head = _tpl("human_head")
    m0 = v12._reframe_v12(head)
    V0, T0 = v12._tri_arrays_v12(m0)
    Vn0 = (V0 - m0.center[None, :]) / m0.diag
    F0 = v12._signed_principal_axes(Vn0, T0)
    assert np.linalg.det(F0) == pytest.approx(1.0, abs=1e-9)
    for seed in range(1, 7):
        R = _rotmat(seed)
        ms = v12._reframe_v12(_transformed(head, R=R))
        Vs, Ts = v12._tri_arrays_v12(ms)
        Vns = (Vs - ms.center[None, :]) / ms.diag
        Fs = v12._signed_principal_axes(Vns, Ts)
        assert np.linalg.det(Fs) == pytest.approx(1.0, abs=1e-9)
        assert float(np.max(np.abs(Vns @ Fs.T - Vn0 @ F0.T))) < 1e-10


def test_b2_degenerate_torus_and_tube_stations_v12_rotation_invariant() -> None:
    """D2: _detect_tube_stations_v12 exists and axially symmetric torus stays pose-invariant across rotations."""
    from toposcore.generators import make_quad_torus

    assert hasattr(v12, "_detect_tube_stations_v12")
    tor = make_quad_torus(28, 14)
    ts, sts, c5s = [], [], []
    for seed in (0, 1, 2, 3, 4, 5):
        mm = tor if seed == 0 else _transformed(tor, R=_rotmat(seed))
        inp = analyze_input_v12(mm, detect_landmarks=False)
        r = score_mesh_v12(mm, inp)
        ts.append(r["topo_score"])
        sts.append(len(inp.tube_stations))
        c5s.append(r["components"]["symmetry"]["score"])
    assert max(ts) - min(ts) < 0.005, (ts, sts, c5s)
    assert len(set(sts)) == 1, sts
    assert min(c5s) > 0.99, c5s


def test_b2_exact_surface_orientation_on_thin_flat_slab() -> None:
    """D2: s_orient uses exact closest surface triangle, not sparse samples (thin slab with large quads stays s_orient=1)."""
    # Thin box 1.0 x 1.0 x 0.01 with only 6 large quads: centroids on top/bottom are closer to random samples on
    # the opposite wall when using sparse sample_tree, falsely flipping s_orient.
    V = np.array(
        [
            [-0.5, -0.5, -0.005], [0.5, -0.5, -0.005], [0.5, 0.5, -0.005], [-0.5, 0.5, -0.005],
            [-0.5, -0.5, 0.005], [0.5, -0.5, 0.005], [0.5, 0.5, 0.005], [-0.5, 0.5, 0.005],
        ],
        dtype=np.float64,
    )
    F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    slab = make_poly_mesh(V, F, weld=False)
    for seed in (0, 1, 2, 3):
        mm = slab if seed == 0 else _transformed(slab, R=_rotmat(seed))
        r = score_mesh_v12(mm, mm, detect_landmarks=False)
        assert r["components"]["element_quality"]["s_orient"] == pytest.approx(1.0, abs=1e-6)


def test_b2_consensus_landmarks_rotation_invariant_with_visibility_binary(tmp_path: Path) -> None:
    """D1: consensus landmark detection (with an active visibility binary) must be rotation invariant on synth_face."""
    import os
    import sys

    fym_env = os.environ.get("FYMESHER_BIN")
    if not (fym_env and Path(fym_env).is_file()):
        pytest.skip("FYMESHER_BIN not set: real fymesher CLI needed for visibility-binary consensus landmarks")
    fym = Path(fym_env)

    sys.path.insert(0, str(REPO_ROOT / "scripts/spikes/rings"))
    import synth_face  # type: ignore

    Vsf, Fsf, _ = synth_face.build_synthetic_face(4)
    msf = make_poly_mesh(Vsf, Fsf, weld=True)
    ts, lm_cnts = [], []
    for seed in (0, 1, 2, 3, 4, 5):
        mm = msf if seed == 0 else _transformed(msf, R=_rotmat(seed))
        inp = analyze_input_v12(mm, fymesher_bin=fym, detect_landmarks=True)
        r = score_mesh_v12(mm, inp)
        ts.append(r["topo_score"])
        lm_cnts.append(len(inp.landmarks))
    assert min(lm_cnts) >= 4, f"landmarks should be active, got {lm_cnts}"
    assert len(set(lm_cnts)) == 1, f"landmark count changed with rotation: {lm_cnts}"
    assert max(ts) - min(ts) < 0.005, f"T drifted with rotation (landmarks active): {ts}"


def test_b2_quadsphere_symmetry_and_pose_invariance() -> None:
    """D2: 3-way degenerate octahedral quadsphere finds exact mirror plane and stays rotation-invariant."""
    from toposcore.generators import make_quadsphere

    qs = make_quadsphere(10)
    ts, c5s = [], []
    for seed in (0, 1, 2, 3, 4, 5):
        mm = qs if seed == 0 else _transformed(qs, R=_rotmat(seed))
        inp = analyze_input_v12(mm, detect_landmarks=False)
        r = score_mesh_v12(mm, inp)
        ts.append(r["topo_score"])
        c5s.append(r["components"]["symmetry"]["score"])
    assert min(c5s) > 0.95, c5s
    assert max(ts) - min(ts) < 0.01, (ts, c5s)


def test_b2_loop_spiral_length_ratio_is_rotation_invariant() -> None:
    """Mutant killer (M13): loops_and_patches_v12 spiral winding length_ratio must not drift under 3D rotation."""
    from toposcore import loops_and_patches_v12 as lp12
    from toposcore.generators import make_quad_torus

    tor_sp = make_quad_torus(28, 14, dehn_twist=1, twist_axis="major")
    li = lp12.decompose_quad_edge_loops(tor_sp)
    sp_lp = max(li["loops"], key=lambda x: x["n_edges"])
    verts = sp_lp["verts"]
    is_cl = sp_lp["kind"] == "closed"
    lrs = [
        lp12._compute_loop_spiral_severity(_transformed(tor_sp, R=_rotmat(s)), verts, is_cl)["length_ratio"]
        for s in range(1, 7)
    ]
    assert max(lrs) - min(lrs) < 1e-6, lrs


def test_b2_radial_sdf_and_tube_tiebreak_are_pose_free() -> None:
    """Mutant killers (M11a/M11b): radial SDF tangent keeps capped-cylinder C10 invariant, and tube station tie-break is deterministic."""
    from toposcore.generators import make_capped_cylinder

    cyl = make_capped_cylinder(4, 8, inset_cap=True)
    c10s = [
        score_mesh_v12(_transformed(cyl, R=_rotmat(s)), _transformed(cyl, R=_rotmat(s)), detect_landmarks=False)[
            "components"
        ]["density_fit"]["score"]
        for s in range(1, 7)
    ]
    assert max(c10s) - min(c10s) < 1e-4, c10s

    # Direct tie-break test: tiny 1e-12 float noise on exact-tied cylindrical scores must not flip chosen tube stations
    inp = analyze_input_v12(cyl, detect_landmarks=False)
    valid = np.isfinite(inp.sdf) & (inp.sdf >= 0.02) & (inp.sdf <= 0.45)
    k1_a = np.where(valid, 2.2 / np.maximum(inp.sdf, 1e-6), 0.0)
    k2_z = np.zeros_like(inp.k2)
    k1_b = k1_a + np.linspace(-1e-11, 1e-11, len(k1_a))
    st_a = v12._detect_tube_stations_v12(
        inp.V_norm, inp.T, inp.sample_pts, inp.sample_normals, k1_a, k2_z, inp.d2, inp.sdf, inp.frame_axes
    )
    st_b = v12._detect_tube_stations_v12(
        inp.V_norm, inp.T, inp.sample_pts, inp.sample_normals, k1_b, k2_z, inp.d2, inp.sdf, inp.frame_axes
    )
    assert len(st_a) == len(st_b) >= 1
    for a, b in zip(st_a, st_b):
        assert np.linalg.norm(a["center"] - b["center"]) < 1e-6


def test_b2_torus_unique_equatorial_axis_picked_at_every_rotation() -> None:
    """Mutant killer (M10): on an axially symmetric torus (2-way degenerate), symmetry picks the unique equatorial axis."""
    from toposcore.generators import make_quad_torus

    tor = make_quad_torus(28, 14)
    for seed in (0, 1, 2, 3, 4, 5):
        R = np.eye(3) if seed == 0 else _rotmat(seed)
        mm = _transformed(tor, R=R)
        inp = analyze_input_v12(mm, detect_landmarks=False)
        n0 = R.T @ inp.symmetry["normal"]
        assert abs(float(n0[2])) > 0.999, (seed, n0)


