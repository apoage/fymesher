"""FYM-FS13 `--regions partial`: primitive regions inside ONE welded component, partial acceptance, the stitch.

Unit tests run without the CLI; the run.py tests need it (needs_cli, like test_run.py)."""
import json
import math

import numpy as np
import pytest

from test_run import _box, _run, _write, needs_cli

import region_partial as RP
import terms as T
import terms_engine as TE


def _post(n_th=40, n_z=60, r=0.1, L=1.0, n_dome=8, bump=0.35, dent=0.0):
    """One closed component: a cylinder post (flat bottom cap) whose top is a bumpy, non-revolved dome (free form).
    `dent` > 0 pushes a patch of the side outward (a feature the cylinder does not explain)."""
    th = 2 * math.pi * np.arange(n_th) / n_th
    V = [[0.0, 0.0, 0.0]]
    rings = []
    for j in range(n_z + 1):
        z = L * j / n_z
        rr = np.full(n_th, r)
        if dent and abs(z - 0.5 * L) < 0.08 * L:
            rr = rr + dent * (np.cos(th) > 0.8)
        rings.append(list(range(len(V), len(V) + n_th)))
        V += [[rr[k] * math.cos(t), rr[k] * math.sin(t), z] for k, t in enumerate(th)]
    for i in range(1, n_dome):
        ph = 0.5 * math.pi * i / n_dome
        rings.append(list(range(len(V), len(V) + n_th)))
        V += [[r * math.cos(ph) * math.cos(t), r * math.cos(ph) * math.sin(t),
               L + r * math.sin(ph) + bump * r * math.sin(ph) * math.cos(ph) * math.sin(3 * t)] for t in th]
    apex = len(V)
    V.append([0.0, 0.0, L + r])
    F = []
    for k in range(n_th):
        F.append([0, rings[0][(k + 1) % n_th], rings[0][k]])
    for a, b in zip(rings, rings[1:]):
        for k in range(n_th):
            k1 = (k + 1) % n_th
            F += [[a[k], a[k1], b[k1]], [a[k], b[k1], b[k]]]
    for k in range(n_th):
        F.append([rings[-1][k], rings[-1][(k + 1) % n_th], apex])
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if float((c * V[F[:, 0]]).sum()) < 0:
        F = F[:, ::-1].copy()
    return V, F


def _h(V, F):
    e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2)
    return min(float(np.median(e)), float(np.linalg.norm(V.max(0) - V.min(0))) / TE.H_DIAG_DIV)


def _propose(V, F):
    return RP.propose(V, F, _h(V, F), T.ACCEPT_LOSS, T.MDL_COVER_H, T.W_NRM)


def _edge_use(F):
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0, return_counts=True)[1]


def _apply(V, F, props, res=0.05):
    lab = np.full(len(F), -1)
    for k, p in enumerate(props):
        if p["accepted"] and p["kind"] in RP.EMIT_KINDS:
            lab[p["faces"]] = k
    return RP.apply_to_mesh(V, F, props, V[F].mean(1), lab, _h(V, F), res, True)


# ---------------------------------------------------------------- proposals + acceptance

def test_fs13_proposals_find_the_cylinder_inside_one_component():
    V, F = _post()
    props = _propose(V, F)
    cyl = [p for p in props if p["accepted"] and p["kind"] == "cylinder"]
    assert cyl, [(p["kind"], p["accepted"], p["why"]) for p in props]
    c = max(cyl, key=lambda p: len(p["faces"]))
    ax = np.asarray(c["params"]["axis"])
    assert math.degrees(math.acos(min(1.0, abs(ax[2])))) < 2.0
    assert abs(c["params"]["radius"] - 0.1) / 0.1 < 0.05
    side = (np.abs(V[F].mean(1)[:, 2] - 0.5) < 0.49)
    assert side[c["faces"]].mean() > 0.95 and len(c["faces"]) > 0.8 * side.sum()


def test_fs13_the_free_form_dome_is_not_accepted_as_a_drawn_term():
    V, F = _post()
    top = V[F].mean(1)[:, 2] > 1.0 + 0.01
    for p in _propose(V, F):
        if p["accepted"] and p["kind"] in RP.EMIT_KINDS:
            assert top[p["faces"]].mean() < 0.5, (p["kind"], p["why"])


def test_fs13_acceptance_uses_the_existing_bound_and_the_systematic_test():
    V, F = _post()
    for p in _propose(V, F):
        r = p["residual"]
        ok = r["loss_h"] <= T.ACCEPT_LOSS and r["p90_h"] <= T.MDL_COVER_H and r["bias_h"] <= RP.BIAS_H
        assert p["accepted"] == ok


# ---------------------------------------------------------------- triangulation pieces

def test_fs13_ear_clip_and_two_ring_strip_counts():
    L = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
    t = RP.ear_clip(L)
    assert t is not None and len(t) == len(L) - 2
    def cr(u, w):
        return u[0] * w[1] - u[1] * w[0]
    area = sum(0.5 * abs(cr(L[b] - L[a], L[c] - L[a])) for a, b, c in t)
    assert abs(area - 3.0) < 1e-12
    ta = np.linspace(0, 2 * math.pi, 5, endpoint=False)
    tb = np.linspace(0.1, 2 * math.pi + 0.1, 7, endpoint=False)
    z = RP.zip_rings(ta, tb)
    assert len(z) == 5 + 7
    used_a = sorted((t[1], t[3]) for t in z if t[0] == "a" and t[2] == "a")
    assert used_a == [(i, (i + 1) % 5) for i in range(5)]


def test_fs13_redraw_is_watertight_uses_only_old_vertices_and_saves_faces():
    V, F = _post()
    props = _propose(V, F)
    V2, F2, rows = _apply(V, F, props)
    assert any(r["emitted"] and r["kind"] == "cylinder" and r["how"] == "two-ring strip" for r in rows), rows
    assert len(F2) < len(F) - 1000
    assert (_edge_use(F2) == 2).all()                       # closed, no non-manifold edge: no gap, no T-junction
    old = {tuple(np.round(v, 12)) for v in V.tolist()}
    assert all(tuple(np.round(v, 12)) in old for v in V2.tolist())   # the stitch adds no vertex
    assert TE.boundary_edge_count(V2, F2) == 0


def test_fs13_a_piece_that_cannot_be_stitched_is_dropped_and_the_mesh_stays_closed():
    V, F = _post(dent=0.03)
    props = _propose(V, F)
    V2, F2, rows = _apply(V, F, props)
    cyl_rows = [r for r in rows if r["kind"] == "cylinder"]
    assert cyl_rows and not any(r["emitted"] for r in cyl_rows if r["faces_before"] > 100), rows
    assert any("unsupported boundary" in r.get("why", "") for r in cyl_rows), rows
    assert (_edge_use(F2) == 2).all()


def test_fs13_check_refuses_a_new_edge_that_exists_in_the_rest():
    # a quad (0,1,2,3) as two triangles; the rest already uses the diagonal 1-3 -> non-manifold if we add it
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1.0]], float)
    S = np.array([[0, 1, 2], [0, 2, 3]])
    Tn = np.array([[0, 1, 3], [1, 2, 3]])
    S3 = np.vstack([S, S[:1]])                              # 3 old faces so 2 new ones are a saving
    rest = np.array([[1, 3, 4]])
    p = {"point": np.zeros(3), "normal": np.array([0, 0, 1.0])}
    why = RP._check_patch("plane", p, V, S3, Tn, rest, 0.1, True)
    assert why is not None


def test_fs13_check_refuses_new_triangles_whose_boundary_differs():
    # a square fan around its centre; the "redraw" drops corner 3: a gap (T-junction) along 2-3-0
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]], float)
    S = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    Tn = np.array([[0, 1, 2]])
    p = {"point": np.zeros(3), "normal": np.array([0, 0, 1.0])}
    why = RP._check_patch("plane", p, V, S, Tn, S[:0], 0.1, True)
    assert why is not None and "boundary" in why, why


def _two_stacked_triangles():
    # two disjoint planar triangles (old: 5 faces each, 2 interior vertices); vertex 10 is a shared apex candidate
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.3, .2, 0], [.1, .4, 0]], float)
    def tri(o):
        A, B, C, p, q = [o + i for i in range(5)]
        return [[A, B, p], [B, C, p], [C, A, q], [A, p, q], [p, C, q]]
    V = np.vstack([P, P, [[.3, .3, 0]]])
    return V, np.array(tri(0) + tri(5)), {"point": np.zeros(3), "normal": np.array([0, 0, 1.0])}


def test_fs13_check_accepts_each_piece_redrawn_as_one_triangle():
    V, S, p = _two_stacked_triangles()
    assert RP._check_patch("plane", p, V, S, np.array([[0, 1, 2], [5, 6, 7]]), S[:0], 0.1, True) is None


def test_fs13_check_refuses_two_pieces_pinched_at_one_vertex():
    # same directed boundary loops, every edge used once (rim) or twice (spokes): only the link of vertex 10 (two
    # fans) and the Euler characteristic (2 -> 1) differ from the old faces
    V, S, p = _two_stacked_triangles()
    Tn = np.array([[0, 1, 10], [1, 2, 10], [2, 0, 10], [5, 6, 10], [6, 7, 10], [7, 5, 10]])
    why = RP._check_patch("plane", p, V, S, Tn, S[:0], 0.1, True)
    assert why is not None and "pinch" in why, why


# FYM-FS13guard-corpus fixture (review FYM-FS13guard-corpus): the one input found where ONLY the fan guard of
# _check_patch refuses. S = 13 faces, a one-holed torus (chi -1); T = 11 faces, a disk whose vertex 0 is merged into 3 fans
# (chi -1 again), so the boundary half-edges, the edge counts and the Euler characteristic all equal S's.
# Source S is geometrically FOLDED in the plane (only T is positively oriented; _check_patch never tests S geometry).
# This pins the predicate on a hand-built corpus input; it makes NO claim that the stitcher can produce this input.
_PINCH_V = np.array([[0.0, 0.0, 0.0], [0.206, -1.866, 0.0], [0.86, -0.188, 0.0], [-0.93, 1.457, 0.0],
                     [-1.027, -0.223, 0.0], [0.533, -0.518, 0.0], [-0.559, 0.737, 0.0], [-1.087, 0.92, 0.0],
                     [0.153, -0.32, 0.0], [0.3, 0.2, 0.0]])
_PINCH_S = np.array([[8, 2, 9], [2, 7, 9], [7, 8, 9], [1, 2, 8], [2, 3, 7], [7, 3, 6], [5, 6, 4], [4, 8, 0], [4, 0, 3],
                     [3, 0, 1], [3, 1, 6], [6, 1, 8], [6, 8, 4]])
_PINCH_T = np.array([[2, 3, 0], [3, 4, 0], [4, 2, 0], [5, 6, 0], [6, 7, 0], [7, 5, 0], [8, 0, 1], [1, 2, 5], [2, 4, 5],
                     [1, 5, 8], [5, 7, 8]])
_PLANE = {"point": np.zeros(3), "normal": np.array([0, 0, 1.0])}


def _pinch_pos_source():
    # T with face (8,0,1) split by the new vertex 9: same boundary, still 3 fans at 0
    k = _PINCH_T.tolist().index([8, 0, 1])
    a, b, c = _PINCH_T[k]
    return np.array([f for i, f in enumerate(_PINCH_T.tolist()) if i != k] + [[a, b, 9], [b, c, 9], [c, a, 9]])


def test_fs13_check_refuses_a_fan_only_pinch_that_keeps_the_euler_characteristic():
    fS, xS = RP._fans_and_euler(_PINCH_S)
    fT, xT = RP._fans_and_euler(_PINCH_T)
    assert xS == xT == -1  # Euler-only control: the Euler test alone cannot refuse this stitch
    assert fS[0] == 1 and fT[0] == 3
    why = RP._check_patch("plane", _PLANE, _PINCH_V, _PINCH_S, _PINCH_T, _PINCH_S[:0], 0.1, True)
    assert why is not None and "pinch a vertex" in why, why


def test_fs13_check_accepts_the_pinched_fixture_when_the_source_already_has_the_fans():
    Sp = _pinch_pos_source()
    assert RP._fans_and_euler(Sp)[0][0] == 3
    assert RP._check_patch("plane", _PLANE, _PINCH_V, Sp, _PINCH_T, Sp[:0], 0.1, True) is None


def test_fs13_check_refuses_a_redraw_that_leaves_the_surface():
    # a quarter + quarter of a unit cylinder (axis z) between z 0 and 1; the old faces follow it, the new ones cut across
    def at(deg, z):
        return [math.cos(math.radians(deg)), math.sin(math.radians(deg)), z]
    V = np.array([at(0, 0), at(90, 0), at(180, 0), at(180, 1), at(90, 1), at(0, 1), at(135, 0.5)], float)
    a, c, b, e, f, d, m = range(7)
    S = np.array([[a, c, f], [a, f, d], [c, b, m], [b, e, m], [e, f, m], [f, c, m]])
    Tn = np.array([[a, c, b], [a, b, e], [a, e, f], [a, f, d]])
    p = {"point": np.zeros(3), "axis": np.array([0, 0, 1.0]), "radius": 1.0}
    why = RP._check_patch("cylinder", p, V, S, Tn, S[:0], 0.01, True)
    assert why is not None and "leave the surface" in why, why


# ---------------------------------------------------------------- run.py

def test_fs13_regions_partial_needs_the_terms_engine(tmp_path):
    V, F = _box((0, 0, 0), (1, 1, 1))
    _write(tmp_path / "b.obj", [(V, F)])
    rc, _, err = _run("--in", tmp_path / "b.obj", "--out", tmp_path / "o", "--budget", "100", "--regions", "partial",
                      "--fymesher", __file__)
    assert rc == 2 and "--regions partial" in err
    rc, _, err = _run("--in", tmp_path / "b.obj", "--out", tmp_path / "o2", "--levels", "100", "--split", "parts",
                      "--regions", "partial", "--fymesher", __file__)
    assert rc == 2 and "--regions partial" in err


@needs_cli
def test_fs13_default_is_regions_whole_byte_identical(tmp_path):
    from test_run import BIN
    V, F = _post(n_th=24, n_z=20, n_dome=4)
    _write(tmp_path / "p.obj", [(V, F)])
    outs = []
    for k, extra in enumerate(([], ["--regions", "whole"])):
        o = tmp_path / f"o{k}"
        rc, _, err = _run("--in", tmp_path / "p.obj", "--out", o, "--levels", "200", "--fymesher", BIN, *extra)
        assert rc in (0, 10), err
        outs.append(o)
    names = sorted(p.name for p in outs[0].iterdir())
    assert names == sorted(p.name for p in outs[1].iterdir())
    for n in names:
        if (outs[0] / n).is_file():
            assert (outs[0] / n).read_bytes() == (outs[1] / n).read_bytes(), n
    doc = json.loads((outs[0] / "program.json").read_text())
    assert "regions_mode" not in doc and "regions_partial" not in doc


@needs_cli
def test_fs13_run_partial_redraws_the_post_and_stays_watertight_within_budget(tmp_path):
    from test_run import BIN
    V, F = _post()
    _write(tmp_path / "p.obj", [(V, F)])
    o = tmp_path / "o"
    # --timeout 540 (was 300; _run's subprocess cap is 600, so a timeout is still a clean rc 124, not a TimeoutExpired). This test asserts rc,
    # the tri budget and watertightness, not wall time; the 300 it used to pass was the FS13 PREREG bound for a 200k-face study input
    # (fs13/study.py measures that), while this input has ~5k faces. On a loaded box (load 40+, 3 of 3 gate runs on 2026-12-18) the 78 s
    # run took > 300 s and run.py exited 124 (FYM-STR4v); 540 s is 7x the quiet-box time.
    rc, out, err = _run("--in", tmp_path / "p.obj", "--out", o, "--levels", "300,1200", "--regions", "partial",
                        "--fymesher", BIN, "--timeout", "540")
    assert rc == 0, err
    doc = json.loads((o / "program.json").read_text())
    assert doc["regions_mode"] == "partial"
    assert any(r["term"] == "cylinder" and r["accepted"] for r in doc["regions_partial"])
    redrawn = 0
    for lv in doc["levels"]:
        assert lv["tris"] <= int(lv["level"]) and lv["watertight"]["output_boundary_edges"] == 0
        cooks = (lv["residual"].get("partial") or {}).get("cooks") or []
        redrawn += sum(1 for c in cooks[-1:] for x in c["pieces"] if x["emitted"])
        Vo, Fo = _load(o / lv["obj"])
        assert TE.boundary_edge_count(Vo, Fo) == 0
    assert redrawn >= 1                                      # the post is redrawn from its two rings at 1200


def _load(p):
    from fym_io import load_any_mesh
    return load_any_mesh(p, weld=False)


@needs_cli
def test_fs13_decline_exit_when_no_drawable_region_is_found(tmp_path):
    from test_run import BIN
    # a lumpy closed blob: nothing ruled inside it
    u, v = np.meshgrid(np.linspace(0, 2 * math.pi, 40, endpoint=False), np.linspace(0.05, math.pi - 0.05, 20))
    rr = 1 + 0.25 * np.sin(3 * u) * np.sin(2 * v) + 0.15 * np.cos(5 * v)
    P = np.c_[(rr * np.sin(v) * np.cos(u)).ravel(), (rr * np.sin(v) * np.sin(u)).ravel(), (rr * np.cos(v)).ravel()]
    n_u, n_v = 40, 20
    Fs = []
    for j in range(n_v - 1):
        for i in range(n_u):
            a, b = j * n_u + i, j * n_u + (i + 1) % n_u
            c, d = a + n_u, b + n_u
            Fs += [[a, c, b], [b, c, d]]
    top, bot = len(P), len(P) + 1
    P = np.vstack([P, [[0, 0, 1.0 + 0.15]], [[0, 0, -1.0 - 0.15 * math.cos(math.pi)]]])
    for i in range(n_u):
        Fs.append([top, i, (i + 1) % n_u])
        k = (n_v - 1) * n_u
        Fs.append([bot, k + (i + 1) % n_u, k + i])
    F = np.asarray(Fs, np.int64)
    c = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if float((c * P[F[:, 0]]).sum()) < 0:
        F = F[:, ::-1].copy()
    assert (_edge_use(F) == 2).all()
    _write(tmp_path / "blob.obj", [(P, F)])
    # --timeout 540: see the note in the redraw test above (was 300, the PREREG study bound; 79 s on a quiet box with the O2 CLI)
    rc, out, err = _run("--in", tmp_path / "blob.obj", "--out", tmp_path / "o", "--levels", "300",
                        "--regions", "partial", "--decline-exit", "--fymesher", BIN, "--timeout", "540")
    assert rc == 10, (out, err)
    doc = json.loads((tmp_path / "o" / "program.json").read_text())
    assert doc["status"] == "declined" and not any(r["accepted"] and r["drawn_if_accepted"]
                                                   for r in doc["regions_partial"])
    assert not (tmp_path / "o" / "level_300.obj").exists()


def test_fs13v_clean_keeps_keys_ending_in_input_or_path():
    import importlib.util
    from test_run import RUN
    spec = importlib.util.spec_from_file_location("fymesher_structure_run", RUN)
    assert spec is not None and spec.loader is not None
    RUN_MOD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RUN_MOD)
    raw = {
        "input": "part.obj",
        "mesh": "structure.obj",
        "report": {
            "visible_share_of_input": 0.1234567,
            "snapped_to_input": True,
            "mem_kb_saved_input": 42.5,
            "closed_path": True,
            "shortest_path": 1.25,
            "area_before_remesh": 9.5,
            "tris_in_output": 500,
            "double_wall": False,
            "seconds": 1.2,
            "analyse_seconds": 3.4,
            "times": {"a": 1.0},
            "search_times": [1.0],
            "describe_s": 0.5,
            "wall": 2.0,
            "welded_obj": "/abs/welded.obj",
            "input": "/abs/part.obj",
            "output": "/abs/out.obj",
            "path": "/abs/file.obj",
            "mesh": "/abs/work.obj",
            "face_vis": [1.0, 0.5],
            "fids": [0, 1],
        },
    }
    cleaned = json.loads(RUN_MOD._dump(raw))
    assert cleaned["input"] == "part.obj"
    assert cleaned["mesh"] == "structure.obj"
    assert cleaned["report"] == {
        "visible_share_of_input": 0.123457,
        "snapped_to_input": True,
        "mem_kb_saved_input": 42.5,
        "closed_path": True,
        "shortest_path": 1.25,
        "area_before_remesh": 9.5,
        "tris_in_output": 500,
        "double_wall": False,
    }


def test_fs13v_acceptance_rejects_symmetric_noise_above_accept_or_cover_bounds():
    V, F = _post()
    h = _h(V, F)
    # High-frequency alternating radial ripple on the cylinder wall: averages out per patch (bias_h <= 0.25),
    # while per-face |d|/h and p90_h exceed tight accept_h / cover_h bounds.
    Vn = V.copy()
    wall = (Vn[:, 2] > 0.02) & (Vn[:, 2] < 0.98)
    ang = np.arctan2(Vn[:, 1], Vn[:, 0])
    sgn = np.where(((np.round(Vn[:, 2] / h) + np.round(ang * 20 / math.pi)).astype(int) % 2) == 0, 1.0, -1.0)
    rad = np.linalg.norm(Vn[:, :2], axis=1)
    m = wall & (rad > 1e-9)
    Vn[m, 0] += 0.22 * h * sgn[m] * (Vn[m, 0] / rad[m])
    Vn[m, 1] += 0.22 * h * sgn[m] * (Vn[m, 1] / rad[m])

    props_loss = RP.propose(Vn, F, h, accept_h=0.05, cover_h=3.0, w_nrm=T.W_NRM)
    cyl_loss = [p for p in props_loss if p["kind"] == "cylinder"]
    assert cyl_loss and any(p["residual"]["bias_h"] <= RP.BIAS_H for p in cyl_loss)
    assert not any(p["accepted"] for p in cyl_loss if p["residual"]["loss_h"] > 0.05)

    props_p90 = RP.propose(Vn, F, h, accept_h=2.5, cover_h=0.05, w_nrm=T.W_NRM)
    cyl_p90 = [p for p in props_p90 if p["kind"] == "cylinder"]
    assert cyl_p90 and any(p["residual"]["bias_h"] <= RP.BIAS_H for p in cyl_p90)
    assert not any(p["accepted"] for p in cyl_p90 if p["residual"]["p90_h"] > 0.05)


def test_fs13v_check_refuses_a_planar_redraw_that_folds_against_the_normal():
    # Non-convex planar pentagon (0,1,2,3,4) with reflex notch at v2=(1,0,0):
    # outer diagonal (1,3) produces folded triangle (3,1,2) with -Z normal while keeping exact boundary half-edges
    # and zero distance to z=0.
    V = np.array([
        [0.0, 0.0, 0.0],
        [3.0, -2.0, 0.0],
        [1.0, 0.0, 0.0],
        [3.0, 2.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.4, 0.3, 0.0],
    ], float)
    S = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [4, 0, 5]], np.int64)
    Tn = np.array([[0, 1, 3], [3, 1, 2], [0, 3, 4]], np.int64)
    p = {"point": np.zeros(3), "normal": np.array([0.0, 0.0, 1.0])}
    why = RP._check_patch("plane", p, V, S, Tn, S[:0], 0.1, True)
    assert why is not None and "folds against the surface normal" in why, why


def test_fs13v_transfer_refuses_coarse_cooked_face_whose_vertex_leaves_3h():
    # Coarse level resolution=2.0 gives centroid tol = 0.25 * 2.0 = 0.50, while input h=0.02 gives vertex tol_v = 0.06.
    # A 4x4 planar grid on z=0 has a sharp interior tooth peak at vertex (2,2) with z=0.14 (> 3h=0.06),
    # while each incident triangle's centroid has z = 0.14/3 = 0.0467 (< tol=0.50) and gentle normal tilt (< 20 deg).
    xs = np.linspace(0.0, 4.0, 5)
    ys = np.linspace(0.0, 4.0, 5)
    Vg = np.array([[x, y, 0.14 if (i == 2 and j == 2) else 0.0] for j, y in enumerate(ys) for i, x in enumerate(xs)], float)
    Fg = []
    for j in range(4):
        for i in range(4):
            a, b = j * 5 + i, j * 5 + i + 1
            c, d = a + 5, b + 5
            Fg += [[a, b, d], [a, d, c]]
    Fg = np.asarray(Fg, np.int64)
    props = [{
        "kind": "plane",
        "params": {"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        "accepted": True,
        "emittable": True,
    }]
    in_C = Vg[Fg].mean(1).copy()
    in_C[:, 2] = 0.0
    in_lab = np.zeros(len(Fg), np.int64)
    V2, F2, _rows = RP.apply_to_mesh(Vg, Fg, props, in_C, in_lab, h=0.02, resolution=2.0, closed=False)
    # The tooth peak z=0.14 (> 3h=0.06) must survive; flattening the whole 4x4 grid to z=0 would drop it.
    assert float(V2[:, 2].max()) == pytest.approx(0.14)


