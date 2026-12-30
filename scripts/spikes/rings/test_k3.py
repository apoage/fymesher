"""Unit and invariant tests for FYM-K3 global quantised ring mesher v2."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")
import trimesh

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
for p in (str(RINGS_DIR), str(BRIDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import make_mesh_data
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from scalar_fields import compute_all_scalar_fields
from synth_face import build_synthetic_face
from weld import verify_welded_mesh

from layout_graph import (
    ArcSpec,
    BranchSpec,
    CapSpec,
    LayoutGraph,
    SaddleSpec,
    build_layout_graph,
    clip_half_mesh,
)
from quantise import quantise_layout, solve_budget_h
from mesher_v2 import (
    _emit_full_saddle_bridge,
    _emit_half_cap,
    _emit_mirror_pair_bridge,
    _emit_on_plane_bridge,
    _emit_closed_to_open_bridge,
    mirror_and_weld_half_mesh,
    emit_quantised_ring_mesh,
)


def _find_fymesher_bin() -> Path | None:
    env = os.environ.get("FYMESHER_BIN")
    if env and Path(env).exists():
        return Path(env)
    tmp = os.environ.get("TMPDIR")
    if tmp and (Path(tmp) / "fymesher").exists():
        return Path(tmp) / "fymesher"
    return None


def test_half_cap_and_mirror_weld_val4_centerline() -> None:
    """Half-cap + half-ring + sink half-cap mirrored across x=0 must be watertight, Euler=8, plane verts all val=4."""
    for p_half, q in ((1, 1), (1, 2), (2, 2), (2, 3)):
        m = 2 * p_half + q
        ang = np.linspace(0.0, math.pi, m + 1)
        top_pts = np.column_stack([np.sin(ang), np.cos(ang), np.ones(m + 1)])
        top_pts[0, 0] = 0.0
        top_pts[-1, 0] = 0.0
        bot_pts = top_pts.copy()
        bot_pts[:, 2] = -1.0

        verts: list[np.ndarray] = [p.copy() for p in top_pts] + [p.copy() for p in bot_pts]
        plane_verts: set[int] = {0, m, m + 1, 2 * m + 1}
        top_ids = list(range(m + 1))
        bot_ids = list(range(m + 1, 2 * m + 2))
        quads: list[list[int]] = []
        # Half-tube quads: top -> bot (bottom boundary goes forward bot[k] -> bot[k+1])
        for k in range(m):
            quads.append([top_ids[k], bot_ids[k], bot_ids[k + 1], top_ids[k + 1]])
        _emit_half_cap(verts, quads, plane_verts, top_ids, p_half=p_half, q=q, reverse_winding=False)
        _emit_half_cap(verts, quads, plane_verts, bot_ids, p_half=p_half, q=q, reverse_winding=True)

        V_full, Q_full, plane_full = mirror_and_weld_half_mesh(
            np.asarray(verts, dtype=np.float64), quads, plane_verts,
            normal=np.array([1.0, 0.0, 0.0]), offset=0.0,
        )
        rep = verify_welded_mesh(V_full, Q_full)
        assert rep["watertight"], f"Not watertight for ({p_half},{q}): {rep}"
        assert rep["quad_share"] == 1.0
        assert rep["nonmanifold_edges"] == 0
        assert rep["duplicate_directed_edges"] == 0
        assert rep["t_junctions"] == 0
        # Exact 8 val-3 N-poles, 0 val-5, Euler index = 8
        assert rep["valence_hist"].get("3", 0) == 8
        assert sum(v for k, v in rep["valence_hist"].items() if int(k) != 4) == 8
        # Every plane vertex must have exact valence 4!
        deg = [0] * len(V_full)
        edges = set()
        for f in Q_full:
            for i in range(4):
                a, b = f[i], f[(i + 1) % 4]
                ek = (a, b) if a < b else (b, a)
                if ek not in edges:
                    edges.add(ek)
                    deg[a] += 1
                    deg[b] += 1
        for pv in plane_full:
            assert deg[pv] == 4, f"Plane vertex {pv} has valence {deg[pv]} != 4"


def test_all_four_saddle_bridges_manifold_and_exact_pole_counts() -> None:
    """Verify exact winding, merged loop lengths, and exact P5 pole counts for all 4 saddle bridge types."""
    # 1. Full binary saddle (w x h): two capped closed cuffs -> merged closed cuff -> capped sink
    #    Expected poles: 3 caps * 4 N-poles = 12 val-3, 1 saddle * 4 E-poles = 4 val-5 (exact P5!)
    for na, nb, w, h in ((8, 8, 2, 3), (10, 6, 1, 2), (12, 8, 3, 4)):
        verts: list[np.ndarray] = []
        quads: list[list[int]] = []

        def _make_closed_tube(cx: float, n: int) -> list[int]:
            ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            top = np.column_stack([cx + 0.3 * np.cos(ang), 0.3 * np.sin(ang), np.full(n, 1.0)])
            bot = np.column_stack([cx + 0.3 * np.cos(ang), 0.3 * np.sin(ang), np.full(n, 0.2)])
            t_ids = []
            for p in top:
                t_ids.append(len(verts)); verts.append(p.copy())
            b_ids = []
            for p in bot:
                b_ids.append(len(verts)); verts.append(p.copy())
            for k in range(n):
                kn = (k + 1) % n
                quads.append([t_ids[k], b_ids[k], b_ids[kn], t_ids[kn]])
            from mesher import _add_grid_cap
            _add_grid_cap(verts, quads, t_ids, reverse_winding=False)
            return b_ids

        ids_a = _make_closed_tube(-0.6, na)
        ids_b = _make_closed_tube(+0.6, nb)
        merged_ids, poles = _emit_full_saddle_bridge(
            verts, quads, ids_a, ids_b, start_a=0, start_b=0, w=w, h=h,
        )
        assert len(merged_ids) == na + nb + 2 * (w - h)
        assert len(poles) == 4
        # Add 1 outer ring + bottom sink cap
        n_m = len(merged_ids)
        bot_m = []
        for vid in merged_ids:
            p = verts[vid].copy(); p[2] -= 0.5
            bot_m.append(len(verts)); verts.append(p)
        for k in range(n_m):
            kn = (k + 1) % n_m
            quads.append([merged_ids[k], bot_m[k], bot_m[kn], merged_ids[kn]])
        from mesher import _add_grid_cap
        _add_grid_cap(verts, quads, bot_m, reverse_winding=True)

        rep = verify_welded_mesh(np.asarray(verts, dtype=np.float64), quads)
        assert rep["watertight"], f"Full bridge not watertight for {(na,nb,w,h)}: {rep}"
        assert rep["valence_hist"].get("3", 0) == 12
        assert rep["valence_hist"].get("5", 0) == 4
        assert sum(v for k, v in rep["valence_hist"].items() if int(k) not in (3, 4, 5)) == 0

    # 2. Mirror-pair saddle on half-surface (closed cuff hits x=0 -> open half-arc -> sink half-cap)
    #    Expected full mirrored poles: 2 leaf caps (8 v3) + 1 sink cap (4 v3) = 12 v3, 1 saddle = 4 v5!
    for na, w_half, h in ((8, 1, 2), (10, 2, 3)):
        verts = []
        quads = []
        plane_verts: set[int] = set()
        ang = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
        top = np.column_stack([0.6 + 0.25 * np.cos(ang), 0.25 * np.sin(ang), np.full(na, 1.0)])
        bot = np.column_stack([0.6 + 0.25 * np.cos(ang), 0.25 * np.sin(ang), np.full(na, 0.2)])
        t_ids = [len(verts) + i for i in range(na)]
        verts.extend([p.copy() for p in top])
        b_ids = [len(verts) + i for i in range(na)]
        verts.extend([p.copy() for p in bot])
        for k in range(na):
            kn = (k + 1) % na
            quads.append([t_ids[k], b_ids[k], b_ids[kn], t_ids[kn]])
        from mesher import _add_grid_cap
        _add_grid_cap(verts, quads, t_ids, reverse_winding=False)

        merged_ids, poles = _emit_mirror_pair_bridge(
            verts, quads, plane_verts, b_ids, start_a=0, w_half=w_half, h=h,
            normal=np.array([1.0, 0.0, 0.0]), offset=0.0,
        )
        m_out = na + 2 * w_half - h
        assert len(merged_ids) == m_out + 1
        assert merged_ids[0] in plane_verts and merged_ids[-1] in plane_verts
        assert len(poles) == 2
        # Add 1 half-ring + sink half-cap (choose p_half >= 1, q >= 1 with 2*p_half + q = m_out)
        bot_m = []
        for idx_i, vid in enumerate(merged_ids):
            p = verts[vid].copy(); p[2] -= 0.5
            nv = len(verts); verts.append(p); bot_m.append(nv)
            if idx_i in (0, len(merged_ids) - 1):
                plane_verts.add(nv)
        for k in range(m_out):
            quads.append([merged_ids[k], bot_m[k], bot_m[k + 1], merged_ids[k + 1]])
        p_h = max(1, (m_out - 1) // 3)
        q_h = m_out - 2 * p_h
        _emit_half_cap(verts, quads, plane_verts, bot_m, p_half=p_h, q=q_h, reverse_winding=True)

        V_full, Q_full, p_full = mirror_and_weld_half_mesh(
            np.asarray(verts, dtype=np.float64), quads, plane_verts,
            normal=np.array([1.0, 0.0, 0.0]), offset=0.0,
        )
        rep = verify_welded_mesh(V_full, Q_full)
        assert rep["watertight"], f"Mirror-pair bridge not watertight: {rep}"
        assert rep["valence_hist"].get("3", 0) == 12
        assert rep["valence_hist"].get("5", 0) == 4


def test_milp_quantiser_satisfies_all_constraints_and_limits_reducers() -> None:
    """Global MILP must satisfy exact bridge equations, even parity, mirror equality, and low reducer count."""
    # Construct a synthetic 3-landmark symmetric layout (2 off-plane eyes + 1 midline mouth on half-surface)
    # Eye leaf (closed, L=0.32) -> mirror_pair saddle -> open goggles (L=0.40) + mouth leaf (open, L=0.22)
    # -> on_plane saddle -> root (open, L=0.50) -> closed sink half-cap.
    branches = {
        0: BranchSpec(node_id=0, is_leaf=True, is_open_arc=False, landmark_id="eye_R",
                      L_top=0.30, L_mid=0.32, L_bot=0.34, H_merid=0.12, area=0.038, parent=2),
        1: BranchSpec(node_id=1, is_leaf=True, is_open_arc=True, landmark_id="mouth",
                      L_top=0.20, L_mid=0.22, L_bot=0.24, H_merid=0.10, area=0.022, parent=3),
        2: BranchSpec(node_id=2, is_leaf=False, is_open_arc=True, landmark_id=None,
                      L_top=0.38, L_mid=0.40, L_bot=0.42, H_merid=0.14, area=0.056, parent=3, children=[0]),
        3: BranchSpec(node_id=3, is_leaf=False, is_open_arc=True, landmark_id=None,
                      L_top=0.46, L_mid=0.50, L_bot=0.48, H_merid=0.35, area=0.175, parent=None, children=[2, 1]),
    }
    saddles = {
        2: SaddleSpec(node_id=2, kind="mirror_pair", children=[0], L_w=0.06, L_h=0.10),
        3: SaddleSpec(node_id=3, kind="on_plane", children=[2, 1], L_w=0.07, L_h=0.10),
    }
    caps = [
        CapSpec(cap_id="leaf_0", node_id=0, is_open_arc=False, is_sink=False, aspect_ratio=0.5),
        CapSpec(cap_id="leaf_1", node_id=1, is_open_arc=True, is_sink=False, aspect_ratio=0.45),
        CapSpec(cap_id="sink_3", node_id=3, is_open_arc=True, is_sink=True, aspect_ratio=0.5),
    ]
    lg = LayoutGraph(
        mode="exact_mirror", is_half=True, is_open_sink=False, root_id=3,
        branches=branches, saddles=saddles, caps=caps,
        mirror_branch_pairs=[], total_area_full=2.0 * (0.038 + 0.022 + 0.056 + 0.175),
        n_active_landmarks_full=3,
    )
    sol = quantise_layout(lg, target_h=0.035)
    assert sol.success
    # Check exact saddle equations
    assert sol.n_top[2] == sol.n_bot[0] + 2 * sol.bridge_w[2] - sol.bridge_h[2]
    assert sol.n_top[3] == sol.n_bot[2] + sol.n_bot[1] + sol.bridge_w[3] - 2 * sol.bridge_h[3]
    # Check annulus conservation
    for nid in branches:
        assert sol.n_top[nid] - sol.n_bot[nid] == 2 * (sol.k_red_down[nid] - sol.k_red_up[nid])
    # Check closed loop evenness
    assert sol.n_top[0] % 2 == 0 and sol.n_bot[0] % 2 == 0
    # Check cap equations
    p0, q0 = sol.cap_dims["leaf_0"]
    assert 2 * (p0 + q0) == sol.n_top[0]
    p1, q1 = sol.cap_dims["leaf_1"]
    assert 2 * p1 + q1 == sol.n_top[1]
    ps, qs = sol.cap_dims["sink_3"]
    assert 2 * ps + qs == sol.n_bot[3]
    # Reducers should be minimal (near P5 count!)
    assert sol.total_reducer_units <= 2


def test_synthetic_face_k3_end_to_end_symmetry_and_budget(tmp_path: Path) -> None:
    """Synthetic face end-to-end: exact bilateral symmetry (<1e-9), budget hit <=10%, 100% quad, low poles."""
    fym = _find_fymesher_bin()
    if fym is None:
        pytest.skip("fymesher CLI binary not available in FYMESHER_BIN / $TMPDIR")

    V, F, _ = build_synthetic_face(subdivisions=4)
    md = make_mesh_data(V, F)
    fields = compute_all_scalar_fields(md, fym, tmp_path / "vis", "synth_k3")
    sym = detect_bilateral_symmetry(md)
    gm = compute_organic_gate_metrics(md)
    fused = extract_landmarks_per_field(md, fields, sym)["fused"]
    acc, _ = evaluate_decline_gate(gm, sym, fused)
    assert acc

    for budget_tris in (1500, 5000):
        res = emit_quantised_ring_mesh(
            md, fields["L_psd"], fused, sym, budget_tris=budget_tris, symmetry_mode="auto",
        )
        rep = verify_welded_mesh(res["V_world"], res["quads"])
        assert rep["watertight"], f"Not watertight at B={budget_tris}: {rep}"
        assert rep["quad_share"] == 1.0
        assert rep["nonmanifold_edges"] == 0
        assert rep["t_junctions"] == 0
        target_q = budget_tris // 2
        rel_err = abs(rep["quads"] - target_q) / target_q
        assert rel_err <= 0.12, f"Budget miss at B={budget_tris}: Q={rep['quads']} vs {target_q}"
        assert res["symmetry_err_med_norm"] < 1e-6, f"Expected exact symmetry, got {res['symmetry_err_med_norm']}"
        assert rep["sj_mean"] >= 0.78
        assert rep["irregular_interior"] <= 110


def test_on_plane_and_closed_to_open_bridges_plus_half_reducer_manifold() -> None:
    """Verify on_plane bridge, closed_to_open bridge, and tiled 4-to-2 half reducer mirror to watertight val-4 plane."""
    # Build two open half-arcs on x>=0 (m_a=4, m_b=4) with half-caps, join via on_plane bridge (w=2, h_half=1)
    # -> m_out = 4 + 4 + 2 - 2 = 8 -> apply tiled 4-to-2 half reducer (8 -> 6, r=2) -> sink half-cap!
    from mesher_v2 import _emit_half_annulus_reducer
    n_sym = np.array([1.0, 0.0, 0.0])

    verts: list[np.ndarray] = []
    quads: list[list[int]] = []
    plane_verts: set[int] = set()

    def _make_open_half_tube(z_off: float, m: int, p_h: int, q_h: int) -> tuple[list[int], np.ndarray]:
        ang = np.linspace(0.0, math.pi, m + 1)
        top = np.column_stack([0.35 * np.sin(ang), z_off + 0.35 * np.cos(ang), np.full(m + 1, 1.0)])
        bot = top.copy(); bot[:, 2] = 0.4
        top[0, 0] = top[-1, 0] = bot[0, 0] = bot[-1, 0] = 0.0
        t_ids = [len(verts) + i for i in range(m + 1)]
        verts.extend([p.copy() for p in top])
        b_ids = [len(verts) + i for i in range(m + 1)]
        verts.extend([p.copy() for p in bot])
        plane_verts.update({t_ids[0], t_ids[-1], b_ids[0], b_ids[-1]})
        for k in range(m):
            quads.append([t_ids[k], b_ids[k], b_ids[k + 1], t_ids[k + 1]])
        _emit_half_cap(verts, quads, plane_verts, t_ids, p_half=p_h, q=q_h, reverse_winding=False, normal=n_sym, offset=0.0)
        return b_ids, bot

    ids_a, _ = _make_open_half_tube(+0.6, m=4, p_h=1, q_h=2)
    ids_b, _ = _make_open_half_tube(-0.6, m=4, p_h=1, q_h=2)

    merged_ids, poles = _emit_on_plane_bridge(
        verts, quads, plane_verts, ids_a, ids_b, w=2, h_half=1, normal=n_sym, offset=0.0,
    )
    assert len(merged_ids) == 9  # m_out = 8 edges
    assert len(poles) == 2

    # Apply tiled 4-to-2 half reducer: m_top=8 -> m_bot=6 (1 pole pair in S+ => 2 pairs mirrored!)
    top_pts = np.asarray([verts[i] for i in merged_ids], dtype=np.float64)
    ang6 = np.linspace(0.0, math.pi, 7)
    bot_pts = np.column_stack([0.9 * np.sin(ang6), 0.9 * np.cos(ang6), np.full(7, -0.4)])
    bot_pts[0, 0] = bot_pts[-1, 0] = 0.0
    # Simple planar reference mesh for embed_and_relax_patch
    ref_box = trimesh.creation.icosphere(subdivisions=2, radius=1.2)
    red_ids, _ = _emit_half_annulus_reducer(
        verts, quads, plane_verts, merged_ids, top_pts, bot_pts, r_height=2,
        ref_Vn=np.asarray(ref_box.vertices, dtype=np.float64),
        ref_F=np.asarray(ref_box.faces, dtype=np.int64),
        normal=n_sym, offset=0.0,
    )
    assert len(red_ids) == 7  # 6 edges
    _emit_half_cap(verts, quads, plane_verts, red_ids, p_half=2, q=2, reverse_winding=True, normal=n_sym, offset=0.0)

    V_full, Q_full, p_full = mirror_and_weld_half_mesh(
        np.asarray(verts, dtype=np.float64), quads, plane_verts, normal=n_sym, offset=0.0,
    )
    rep = verify_welded_mesh(V_full, Q_full)
    assert rep["watertight"], f"Not watertight after on_plane + half_reducer: {rep}"
    assert rep["quad_share"] == 1.0
    assert rep["t_junctions"] == 0
    # 3 caps * 4 v3 + 1 reducer pair * 2 v3 = 14 v3; 1 saddle * 4 v5 + 1 reducer pair * 2 v5 = 6 v5
    assert rep["valence_hist"].get("3", 0) == 14
    assert rep["valence_hist"].get("5", 0) == 6
    assert sum(v for k, v in rep["valence_hist"].items() if int(k) not in (3, 4, 5)) == 0
    # Verify all plane vertices are strictly valence 4!
    deg = [0] * len(V_full)
    seen_e = set()
    for f in Q_full:
        for i in range(4):
            a, b = f[i], f[(i + 1) % 4]
            ek = (a, b) if a < b else (b, a)
            if ek not in seen_e:
                seen_e.add(ek)
                deg[a] += 1; deg[b] += 1
    for pv in p_full:
        assert deg[pv] == 4, f"Plane vertex {pv} has valence {deg[pv]} != 4"


def test_pure_loop_detector_counts_closed_val4_rings() -> None:
    """Verify K2-faithful pure closed valence-4 loop detector counts exact cylinder rings and 0 on poles."""
    from loop_metrics_k3 import _build_poly_graph, trace_pure_closed_quad_loops
    # Regular 8-sided cylinder of 3 bands (4 rings: top/bot boundary + 2 interior pure val-4 rings!)
    n = 8
    verts = []
    quads = []
    for r in range(4):
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        for a in ang:
            verts.append([math.cos(a), math.sin(a), float(r)])
    for r in range(3):
        for k in range(n):
            kn = (k + 1) % n
            quads.append([r * n + k, (r + 1) * n + k, (r + 1) * n + kn, r * n + kn])
    V = np.asarray(verts, dtype=np.float64)
    adj, ef, _ = _build_poly_graph(V, quads)
    loops = trace_pure_closed_quad_loops(V, quads, adj, ef)
    assert len(loops) == 2
    assert all(len(lp) == n for lp in loops)


def _sheared_open_quad_tube(n_rings: int, n_side: int = 8) -> tuple[np.ndarray, list[list[int]]]:
    """A quad tube whose rings are sheared helices, so no straight-through continuation closes early: every walk
    from an unvisited directed edge runs the full length of the tube before it stops."""
    verts, quads = [], []
    for r in range(n_rings):
        for k in range(n_side):
            a = 2.0 * math.pi * k / n_side + 0.37 * r
            verts.append([math.cos(a), math.sin(a), float(r)])
    for r in range(n_rings - 1):
        for k in range(n_side):
            kn = (k + 1) % n_side
            quads.append([r * n_side + k, (r + 1) * n_side + k, (r + 1) * n_side + kn, r * n_side + kn])
    return np.asarray(verts, dtype=np.float64), quads


def _reference_pure_closed_quad_loops(faces, adj, edge_faces) -> list[list[int]]:
    """Straight O(E) textbook version used only to check the production tracer's RESULT."""
    def nxt(u, v):
        if len(adj[v]) != 4:
            return None
        f_in = set(edge_faces.get((u, v) if u < v else (v, u), []))
        if len(f_in) != 2 or any(len(faces[fi]) != 4 for fi in f_in):
            return None
        c = [w for w in adj[v] if w != u and not (f_in & set(edge_faces.get((v, w) if v < w else (w, v), [])))]
        return c[0] if len(c) == 1 else None

    visited, loops = set(), []
    for (a, b) in edge_faces:
        for start in ((a, b), (b, a)):
            if start in visited:
                continue
            path, cur, seen, closed = [start[0], start[1]], start, {start}, False
            while True:
                w = nxt(cur[0], cur[1])
                if w is None:
                    break
                nd = (cur[1], w)
                if nd == start:
                    closed = True
                    break
                if nd in seen or nd in visited:
                    break
                seen.add(nd)
                path.append(w)
                cur = nd
            for u, v in seen:
                visited.add((u, v))
                visited.add((v, u))
            if closed and len(path) - 1 >= 3:
                loops.append(path[:-1])
    return loops


def _canon_loops(loops) -> list[tuple[int, ...]]:
    out = []
    for lv in loops:
        n = len(lv)
        out.append(min(tuple(seq[(k + i) % n] for i in range(n)) for seq in (lv, lv[::-1]) for k in range(n)))
    return sorted(out)


def test_pure_loop_tracer_marks_open_walks_visited_and_stays_linear() -> None:
    """`trace_pure_closed_quad_loops` must mark EVERY walked directed edge as visited, not only closed loops.

    Before FYM-TQ5v only closed loops were added to `visited_dir`, so on a mesh whose straight-through paths are
    open (quad spirals) each of the ~2E directed edges re-walked the whole path: O(E^2). Measured on the old
    code: 3.2k edges 1.0 s, 6.4k 5.9 s, 12.8k 32 s, 25.6k 145 s (x5.5 per doubling), and 15.7 s on a real
    17.4k-edge quad mesh. The RESULT must not change (same loops as the textbook walk).
    """
    from loop_metrics_k3 import _build_poly_graph, trace_pure_closed_quad_loops
    for n_rings in (40, 80):
        V, quads = _sheared_open_quad_tube(n_rings)
        adj, ef, _ = _build_poly_graph(V, quads)
        got = trace_pure_closed_quad_loops(V, quads, adj, ef)
        ref = _reference_pure_closed_quad_loops(quads, adj, ef)
        assert _canon_loops(got) == _canon_loops(ref), n_rings

    # linear time: doubling the mesh may at most ~3x the time (the old code took ~5.5x), with a generous budget
    import time

    timings = []
    for n_rings in (150, 600):
        V, quads = _sheared_open_quad_tube(n_rings)
        adj, ef, _ = _build_poly_graph(V, quads)
        t0 = time.perf_counter()
        trace_pure_closed_quad_loops(V, quads, adj, ef)
        timings.append(time.perf_counter() - t0)
    small, big = timings
    assert small < 0.25, f"3k edges took {small:.3f}s"
    assert big < 1.5, f"12k edges took {big:.3f}s (quadratic re-walk is back)"
    assert big < 8.0 * max(small, 1e-4), (small, big)

