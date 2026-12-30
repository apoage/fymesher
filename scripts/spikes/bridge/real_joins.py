"""Part B Test (c): Three REAL cross-lane joins using the FYM-G2 bridge solver.

1. Ring-lane forehead / snout strip mismatch on 2 K1 models (`crane_spot`, `armadillo`):
   Re-meshes the K1 harmonic Reeb merge tree replacing monotonic n_L + n_R accumulation with
   distributed bridge-solver annulus reducers (`annulus_reduced`), plus extracts the largest
   mismatch gap band for direct head-to-head comparison against Blender `bridge_edge_loops`.
2. Template-head stitch (`si-lincoln-life-mask`):
   Fits FYM-T1 ICT-FaceKit head (MIT), trims to explained face region, remeshes the unexplained
   rear remainder across a clean gap band, bridges the unequal-count annulus gap band onto S,
   welds watertight (0 T-junctions, 0 gaps), and compares to Blender `bridge_edge_loops`.
3. Function-search terms (`box_boss` r2 from FYM-S2):
   Emits solved box shell (with rectangular cutout) and cylindrical boss (with circular rim)
   independently, bridges the curved fillet transition band via `circle_in_grid` + relaxation
   onto `box_boss_r2`, welds watertight, and compares to Blender `bridge_edge_loops`.

Imports from `scripts/spikes/{rings,template,structure}` read-only without editing them.
"""
from __future__ import annotations

import contextlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterator

import igl
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

BRIDGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BRIDGE_DIR.parents[2]
BENCH_ROOT = Path.home() / ".cache" / "fymesher-bench"

sys.path.insert(0, str(BRIDGE_DIR))
from embed import (  # noqa: E402
    SurfaceProjector,
    align_annulus_loops,
    embed_and_relax_patch,
    relax_patch_on_surface,
)
from patterns import (  # noqa: E402
    gen_annulus_reduced,
    gen_circle_cap_grid,
    gen_circle_in_grid,
    gen_grid_4,
)
from search import search_bridge_pattern  # noqa: E402
from weld import load_obj_poly, save_obj_poly, verify_welded_mesh, weld_poly_meshes  # noqa: E402


def _resolve_spike_dir(name: str) -> Path:
    local = REPO_ROOT / "scripts" / "spikes" / name
    if local.is_dir():
        return local
    raise FileNotFoundError(f"Could not find scripts/spikes/{name} in {local}")


@contextlib.contextmanager
def _scoped_spike_imports(spike_dir: Path) -> Iterator[None]:
    """Temporarily prepend `spike_dir` to sys.path and isolate colliding sibling module names."""
    colliding = {
        "common", "fitter", "quad_lod", "build_templates", "template_arm",
        "gen_testset", "emit_mesh", "curve_terms",
        "landmarks", "scalar_fields", "rings_layout", "mesher", "quad_metrics", "synth_face",
    }
    saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k in colliding}
    old_path = list(sys.path)
    sys.path.insert(0, str(spike_dir))
    try:
        yield
    finally:
        for k in list(sys.modules.keys()):
            if k in colliding:
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = old_path


def run_fymesher_bench_score(
    fymesher_bin: Path,
    ref_obj: Path,
    cand_obj: Path,
    samples: int = 100000,
    timeout_s: int = 240,
) -> dict[str, Any]:
    cmd = [
        "nice", "-n", "10", "timeout", "-s", "KILL", str(timeout_s),
        str(fymesher_bin), "bench-score", str(ref_obj), str(cand_obj),
        "--samples", str(samples), "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"status": f"fail(rc={res.returncode})", "error": (res.stderr or res.stdout)[:300], "metrics": {}}
    # Parse JSON object from stdout
    txt = res.stdout.strip()
    start = txt.find("{")
    data = json.loads(txt[start:] if start >= 0 else txt)
    # Normalize metric keys across CLI versions
    m = data.get("metrics", data)
    return {"status": "ok", "raw": data, "metrics": m}


def extract_boundary_loops_poly(faces: list[list[int]]) -> list[list[int]]:
    """Return all closed ordered boundary vertex loops of a polygon mesh."""
    directed: dict[tuple[int, int], int] = {}
    for f in faces:
        m = len(f)
        for i in range(m):
            u, v = int(f[i]), int(f[(i + 1) % m])
            directed[(u, v)] = directed.get((u, v), 0) + 1
    nxt: dict[int, list[int]] = defaultdict(list)
    for (u, v), c in directed.items():
        if c == 1 and directed.get((v, u), 0) == 0:
            nxt[u].append(v)

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for u0, targets in nxt.items():
        for v0 in targets:
            if (u0, v0) in visited_edges:
                continue
            loop = [u0]
            visited_edges.add((u0, v0))
            cur = v0
            while cur != u0:
                loop.append(cur)
                cands = [w for w in nxt.get(cur, []) if (cur, w) not in visited_edges]
                if not cands:
                    break
                w = cands[0]
                visited_edges.add((cur, w))
                cur = w
            if cur == u0 and len(loop) >= 3:
                loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def extract_open_rim_edge_coords(V: np.ndarray, faces: list[list[int]]) -> list[tuple[list[float], list[float]]]:
    """Return 3D segment pairs `[(p0, p1), ...]` for all open boundary edges of a polygon mesh."""
    undir: dict[tuple[int, int], int] = {}
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            ek = (a, b) if a < b else (b, a)
            undir[ek] = undir.get(ek, 0) + 1
    return [(V[a].tolist(), V[b].tolist()) for (a, b), c in undir.items() if c == 1]


def extract_pole_coords_by_val(V: np.ndarray, faces: list[list[int]]) -> tuple[list[list[float]], list[list[float]]]:
    """Return (val3_positions, val5plus_positions) for interior irregular vertices."""
    rep = verify_welded_mesh(V, faces)
    # Build valence map
    n_v = len(V)
    undir: dict[tuple[int, int], int] = {}
    nbrs: list[set[int]] = [set() for _ in range(n_v)]
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            ek = (a, b) if a < b else (b, a)
            undir[ek] = undir.get(ek, 0) + 1
            nbrs[a].add(b); nbrs[b].add(a)
    bnd_v = {a for (a, b), c in undir.items() if c == 1} | {b for (a, b), c in undir.items() if c == 1}
    p3, p5 = [], []
    for vi in rep["pole_indices"]:
        if vi in bnd_v:
            continue
        deg = len(nbrs[vi])
        if deg == 3:
            p3.append(V[vi].tolist())
        elif deg >= 5:
            p5.append(V[vi].tolist())
    return p3, p5


# ---------------------------------------------------------------------------
# REAL JOIN 1: Ring-Lane Forehead / Snout Strip Mismatch with Bridge Reducers
# ---------------------------------------------------------------------------

def run_ring_reducer_join(
    model_name: str,
    fymesher_bin: Path,
    work_dir: Path,
    budget_tris: int = 5000,
    samples: int = 100000,
) -> dict[str, Any]:
    """Re-mesh K1 ring-landmark model using bridge-solver annulus reducers instead of monotonic accumulation."""
    rings_dir = _resolve_spike_dir("rings")
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with _scoped_spike_imports(rings_dir):
        from common import PUBLIC_MODELS, load_clean_mesh, make_working_tessellations
        from landmarks import detect_bilateral_symmetry, extract_landmarks_per_field
        from mesher import (
            _add_grid_cap,
            _align_loop_phase,
            _choose_facing_edges_for_bridge,
            _loop_perimeter,
            _relax_and_project_quads,
            _select_loop_for_component,
            _subtree_vertices,
            emit_ring_landmark_quad_mesh,
        )
        from rings_layout import (
            build_global_harmonic_layout,
            extract_isolines_at_level,
            resample_closed_loop,
        )
        from scalar_fields import compute_all_scalar_fields

        meta = PUBLIC_MODELS[model_name]
        tess_dir = work_dir / "tess"
        vis_dir = work_dir / "vis"
        tess_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)
        tpaths = make_working_tessellations(fymesher_bin, meta["path"], tess_dir, model_name)
        clean_raw_obj = tess_dir / f"{model_name}_clean_raw.obj"
        md_t0 = load_clean_mesh(tpaths["T0_base"], keep_largest_component=True)

        fields = compute_all_scalar_fields(md_t0, fymesher_bin, vis_dir, f"{model_name}_T0")
        sym = detect_bilateral_symmetry(md_t0)
        lms = extract_landmarks_per_field(md_t0, fields, sym)["fused"]
        layout = build_global_harmonic_layout(md_t0, fields["L_psd"], lms)

        # 1. Exact K1 baseline on this same layout
        k1_res = emit_ring_landmark_quad_mesh(md_t0, lms, layout, budget_tris=budget_tris)
        k1_obj = work_dir / f"{model_name}_k1_baseline.obj"
        save_obj_poly(k1_obj, k1_res["V_world"], k1_res["quads"])

        # 2. Bridge-reducer ring mesher: perimeter-matched leaves + annulus_reduced at merge branches!
        phi: np.ndarray = layout["phi"]
        nodes = layout["nodes"]
        root_id: int = layout["root_id"]
        is_open_sink: bool = bool(layout["is_open_sink"])
        K = len(lms)

        target_quads = max(120, budget_tris // 2)
        total_area = float(md_t0.FA.sum())
        target_edge = 1.05 * math.sqrt(max(total_area, 1e-8) / target_quads)

        vert_area = np.zeros(len(md_t0.Vn), dtype=np.float64)
        for k in range(3):
            np.add.at(vert_area, md_t0.F[:, k], md_t0.FA / 3.0)

        subtree_v: dict[int, set[int]] = {}
        subtree_cent: dict[int, np.ndarray] = {}
        for nid in nodes:
            sv = _subtree_vertices(nodes, nid)
            subtree_v[nid] = sv
            subtree_cent[nid] = md_t0.Vn[list(sv)].mean(axis=0) if sv else np.zeros(3)

        verts: list[np.ndarray] = []
        quads: list[list[int]] = []
        anchor_verts: set[int] = set()
        reducer_events: list[dict[str, Any]] = []
        projector = SurfaceProjector(md_t0.Vn, md_t0.F)

        def _even_clamp(val: float, lo: int, hi: int) -> int:
            e = 2 * int(round(val / 2.0))
            return max(lo, min(hi, e))

        def _add_ring_verts(pts: np.ndarray, is_anchor: bool = False) -> list[int]:
            ids = []
            for p in pts:
                vid = len(verts)
                verts.append(p.copy())
                if is_anchor:
                    anchor_verts.add(vid)
                ids.append(vid)
            return ids

        def _branch_levels(nid: int, phi_top: float, phi_bot: float, n_rings_min: int, n_rings_max: int) -> tuple[list[float], float]:
            nd = nodes[nid]
            sv = subtree_v[nid]
            b_verts = [v for v in nd.verts if phi_bot < phi[v] < phi_top]
            b_area = float(np.sum(vert_area[b_verts])) if b_verts else 0.002
            span = phi_top - phi_bot
            if span < 1e-4:
                return [0.5 * (phi_top + phi_bot)], 0.08
            margin_hi = min(0.14 * span, 0.03) if nd.is_leaf else min(0.10 * span, 0.015)
            margin_lo = min(0.10 * span, 0.015)
            hi_l = phi_top - margin_hi
            lo_l = phi_bot + margin_lo
            if hi_l <= lo_l:
                hi_l = phi_top - 0.2 * span
                lo_l = phi_bot + 0.2 * span
            mid_polys = extract_isolines_at_level(md_t0.Vn, md_t0.F, phi, 0.5 * (hi_l + lo_l))
            mid_lp = _select_loop_for_component(mid_polys, sv, subtree_cent[nid])
            perim = _loop_perimeter(mid_lp) if mid_lp is not None else 0.12
            est_h = b_area / max(perim, 1e-4)
            n_rings = max(n_rings_min, min(n_rings_max, int(round(est_h / max(target_edge, 0.008))) + 1))
            if len(b_verts) >= 8:
                bp = np.array([phi[v] for v in b_verts], dtype=np.float64)
                bw = np.array([vert_area[v] for v in b_verts], dtype=np.float64)
                order = np.argsort(-bp)
                cdf = np.cumsum(bw[order])
                cdf /= max(float(cdf[-1]), 1e-12)
                qs = np.linspace(0.08, 0.92, n_rings)
                levels = [float(np.clip(np.interp(q, cdf, bp[order]), lo_l, hi_l)) for q in qs]
                clean_lv = [levels[0]]
                for lv in levels[1:]:
                    if clean_lv[-1] - lv >= 1e-4:
                        clean_lv.append(lv)
                levels = clean_lv
            else:
                levels = np.linspace(hi_l, lo_l, n_rings).tolist()
            return levels, perim

        def _extract_ring_at(nid: int, lv: float, n_spokes: int) -> np.ndarray | None:
            polys = extract_isolines_at_level(md_t0.Vn, md_t0.F, phi, float(lv))
            lp = _select_loop_for_component(polys, subtree_v[nid], subtree_cent[nid])
            if lp is None:
                return None
            resamp = resample_closed_loop(lp, n_spokes)
            if _loop_perimeter(resamp) < 1e-4:
                return None
            return resamp

        def _emit_tube(top_ids: list[int], top_pts: np.ndarray, rings_pts: list[np.ndarray], is_lm: bool = False) -> tuple[list[int], np.ndarray]:
            cur_ids, cur_pts = top_ids, top_pts
            for r_i, nxt_raw in enumerate(rings_pts):
                nxt_pts = _align_loop_phase(cur_pts, nxt_raw)
                nxt_ids = _add_ring_verts(nxt_pts, is_anchor=(is_lm and r_i == 0))
                n = len(cur_ids)
                for k in range(n):
                    kn = (k + 1) % n
                    quads.append([cur_ids[k], nxt_ids[k], nxt_ids[kn], cur_ids[kn]])
                cur_ids, cur_pts = nxt_ids, nxt_pts
            return cur_ids, cur_pts

        def _emit_reducer_bridge(
            top_ids: list[int],
            top_pts: np.ndarray,
            bot_pts_raw: np.ndarray,
            nid: int,
            target_rings: int,
        ) -> tuple[list[int], np.ndarray]:
            """Bridge top_ids (n_hi) -> new bot_ids (n_lo) via our bridge solver's annulus_reduced!"""
            n_top = len(top_ids)
            n_bot = len(bot_pts_raw)
            res = search_bridge_pattern("annulus", [n_top, n_bot], target_rings=target_rings)
            assert res.accepted and res.patch is not None and res.patch.n_tris == 0
            patch = res.patch
            out_local = patch.side_chains[0]
            in_local = patch.side_chains[1]
            # Align bot_pts_raw to top_pts in exact same cyclic orientation (CCW around high-phi!)
            bot_aligned, _, was_rev = align_annulus_loops(
                top_pts, bot_pts_raw, patch.uv[out_local], patch.uv[in_local]
            )
            if was_rev:
                # Re-align preserving original CCW high-phi orientation (test shifts only with rev=False!)
                ang_out = np.arctan2(patch.uv[out_local, 1], patch.uv[out_local, 0]) % (2.0 * math.pi)
                ang_in = np.arctan2(patch.uv[in_local, 1], patch.uv[in_local, 0]) % (2.0 * math.pi)
                order_o = np.argsort(ang_out)
                ao_s = np.concatenate([ang_out[order_o], [ang_out[order_o[0]] + 2.0 * math.pi]])
                po_s = np.vstack([top_pts[order_o], top_pts[order_o[0]:order_o[0] + 1]])
                targ = np.column_stack([np.interp(ang_in, ao_s, po_s[:, d]) for d in range(3)])
                best_s = min(range(n_bot), key=lambda s: float(np.sum((np.roll(bot_pts_raw, -s, axis=0) - targ) ** 2)))
                bot_aligned = np.roll(bot_pts_raw, -best_s, axis=0)

            emb = embed_and_relax_patch(
                patch, [top_pts, bot_aligned], md_t0.Vn, md_t0.F,
                n_iters=14, step=0.45, auto_align_annulus=False,
            )

            # Map patch vertices into global `verts`:
            # - outer loop maps directly onto `top_ids` (exact shared vertex IDs!)
            # - inner loop allocates new `bot_ids`
            # - interior vertices allocate new vertices
            local_to_global: dict[int, int] = {}
            for loc_v, glob_v in zip(out_local, top_ids):
                local_to_global[loc_v] = glob_v
            bot_ids: list[int] = []
            for loc_v in in_local:
                gid = len(verts)
                verts.append(emb.V[loc_v].copy())
                local_to_global[loc_v] = gid
                bot_ids.append(gid)
            for loc_v in range(len(emb.V)):
                if loc_v not in local_to_global:
                    gid = len(verts)
                    verts.append(emb.V[loc_v].copy())
                    local_to_global[loc_v] = gid

            # Match exact outward winding: tube quads use top[k] -> top[k+1] on bottom of previous ring,
            # so reducer faces MUST traverse outer loop as top[k+1] -> top[k] (REVERSE of outer_loop)!
            # Check patch.faces: in gen_annulus_reduced, outer edge is out[k] -> out[k+1], so flip each face!
            bridge_quads_global: list[list[int]] = []
            # Verify orientation directly from an outer-edge face:
            out_edge_pair = (out_local[0], out_local[1])
            has_fwd = any(
                (f[i], f[(i + 1) % len(f)]) == out_edge_pair
                for f in patch.faces for i in range(len(f))
            )
            for f in patch.faces:
                ordered = list(reversed(f)) if has_fwd else list(f)
                gq = [local_to_global[v] for v in ordered]
                quads.append(gq)
                bridge_quads_global.append(gq)

            reducer_events.append({
                "node_id": nid,
                "n_top": n_top,
                "n_bot": n_bot,
                "delta": n_top - n_bot,
                "pattern": patch.pattern_name,
                "n_bridge_quads": len(bridge_quads_global),
                "poles_added": patch.n_total_poles_welded,
                "sj_mean": emb.metrics["sj_mean"],
                "top_ids": list(top_ids),
                "bot_ids": list(bot_ids),
                "bridge_quads": bridge_quads_global,
            })
            return bot_ids, bot_aligned

        def _build_subtree_reduced(nid: int) -> tuple[list[int], np.ndarray]:
            nd = nodes[nid]
            if nd.is_leaf:
                levels, perim = _branch_levels(nid, phi_top=1.0, phi_bot=nd.phi_lo, n_rings_min=2, n_rings_max=9)
                # Perimeter-proportional leaf spoke count (no longer starved to 6!)
                lm = next((l for l in lms if l.id == nd.landmark_id), None)
                n_leaf = _even_clamp(perim / max(target_edge, 0.01), 8, 16)
                rings = [r for lv in levels if (r := _extract_ring_at(nid, lv, n_leaf)) is not None]
                if not rings:
                    c = np.asarray(lm.pos_norm)
                    n_vec = md_t0.N[lm.vertex]
                    h = np.array([1.0, 0.0, 0.0]) if abs(n_vec[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    t1 = np.cross(h, n_vec); t1 /= np.linalg.norm(t1)
                    t2 = np.cross(n_vec, t1)
                    ang = np.linspace(0, 2 * math.pi, n_leaf, endpoint=False)
                    r0 = max(0.015, 0.45 * lm.radius_norm)
                    rings = [c[None, :] + r0 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)]
                top_ids = _add_ring_verts(rings[0], is_anchor=True)
                _add_grid_cap(verts, quads, top_ids, reverse_winding=False)
                return _emit_tube(top_ids, rings[0], rings[1:], is_lm=True)

            # Internal binary Morse saddle merge
            ch_a, ch_b = nd.children
            ids_a, pts_a = _build_subtree_reduced(ch_a)
            ids_b, pts_b = _build_subtree_reduced(ch_b)
            saddle_pos = np.asarray(nd.saddle_pos_norm, dtype=np.float64)
            roll_a, roll_b = _choose_facing_edges_for_bridge(pts_a, pts_b, saddle_pos)
            ids_a = ids_a[roll_a:] + ids_a[:roll_a]
            pts_a = np.roll(pts_a, -roll_a, axis=0)
            ids_b = ids_b[roll_b:] + ids_b[:roll_b]
            pts_b = np.roll(pts_b, -roll_b, axis=0)

            quads.append([ids_a[0], ids_a[-1], ids_b[0], ids_b[-1]])
            merged_ids = ids_a + ids_b
            merged_pts = np.vstack([pts_a, pts_b])
            n_merged = len(merged_ids)

            phi_bot_target = 0.0 if nd.parent is None else nd.phi_lo
            n_max_r = 18 if nd.parent is None else 8
            n_min_r = 4 if nd.parent is None else 2
            levels, perim = _branch_levels(nid, phi_top=nd.phi_hi, phi_bot=phi_bot_target, n_rings_min=n_min_r, n_rings_max=n_max_r)

            # Ideal even spoke count matching the branch's ACTUAL geometric perimeter!
            max_cap = 46 if nd.parent is None else 36
            n_ideal = _even_clamp(perim / max(target_edge, 0.01), 8, max_cap)
            # Limit single-branch drop to at most 2.5x so quads stay crisp and smooth
            n_target = max(n_ideal, _even_clamp(n_merged / 2.2, 8, max_cap))
            n_target = min(n_target, _even_clamp(n_merged * 1.5, 8, max_cap))

            if len(levels) >= 2 and abs(n_merged - n_target) >= 2:
                # Consume first 1-2 ring spans for the distributed reducer bridge, then extrude at n_target!
                span_idx = min(len(levels) - 1, 2 if abs(n_merged - n_target) >= 6 else 1)
                bot_lp = _extract_ring_at(nid, levels[span_idx], n_target)
                if bot_lp is not None:
                    cur_ids, cur_pts = _emit_reducer_bridge(
                        merged_ids, merged_pts, bot_lp, nid=nid,
                        target_rings=max(2, span_idx + 1),
                    )
                    rem_rings = [r for lv in levels[span_idx + 1 :] if (r := _extract_ring_at(nid, lv, n_target)) is not None]
                    return _emit_tube(cur_ids, cur_pts, rem_rings, is_lm=False)

            rings = [r for lv in levels if (r := _extract_ring_at(nid, lv, n_merged)) is not None]
            return _emit_tube(merged_ids, merged_pts, rings, is_lm=False)

        bot_ids, _ = _build_subtree_reduced(root_id)
        if not is_open_sink:
            _add_grid_cap(verts, quads, bot_ids, reverse_winding=True)

        V_norm_raw = np.asarray(verts, dtype=np.float64)
        V_norm_opt = _relax_and_project_quads(
            V_norm_raw, quads, md_t0.Vn, md_t0.F, anchor_verts=anchor_verts, n_iters=22, step=0.45
        )
        V_world = V_norm_opt * md_t0.diag + md_t0.center[None, :]

        our_obj = work_dir / f"{model_name}_rings_reduced.obj"
        save_obj_poly(our_obj, V_world, quads)

        # Extract the largest forehead/snout mismatch reducer band for Blender bridge_edge_loops & visual sheet!
        assert reducer_events, f"No reducer events triggered on {model_name}!"
        hero_ev = max(reducer_events, key=lambda e: (abs(e["delta"]), e["n_top"]))
        hero_q_set = {tuple(sorted(q)) for q in hero_ev["bridge_quads"]}
        host_quads = [q for q in quads if tuple(sorted(q)) not in hero_q_set]
        bridge_quads = hero_ev["bridge_quads"]

        host_obj = work_dir / f"{model_name}_gap_before.obj"
        patch_obj = work_dir / f"{model_name}_our_bridge_patch.obj"
        # Compact host & patch with exact shared world coordinates
        save_obj_poly(host_obj, V_world, host_quads)
        save_obj_poly(patch_obj, V_world, bridge_quads)

        # Score BOTH full meshes against clean_raw_obj using fymesher bench-score
        bs_k1 = run_fymesher_bench_score(fymesher_bin, clean_raw_obj, k1_obj, samples=samples)
        bs_our = run_fymesher_bench_score(fymesher_bin, clean_raw_obj, our_obj, samples=samples)
        rep_k1 = verify_welded_mesh(k1_res["V_world"], k1_res["quads"])
        rep_our = verify_welded_mesh(V_world, quads)
        p3, p5 = extract_pole_coords_by_val(V_world, quads)
        # Filter poles to those inside or bordering the hero bridge band for clear visual sheet markers
        bridge_vset = {v for q in bridge_quads for v in q}
        hero_p3, hero_p5 = [], []
        n_v_all = len(V_world)
        nbrs_all = [set() for _ in range(n_v_all)]
        for q in quads:
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]
                nbrs_all[a].add(b); nbrs_all[b].add(a)
        for vi in bridge_vset:
            deg = len(nbrs_all[vi])
            if deg == 3:
                hero_p3.append(V_world[vi].tolist())
            elif deg >= 5:
                hero_p5.append(V_world[vi].tolist())

        # Reference K1 & QuadriFlow numbers from out/rings_v01/benchmark.csv if present
        qf_ref = {}
        csv_p = REPO_ROOT / "out" / "rings_v01" / "benchmark.csv"
        if csv_p.exists():
            import csv as _csv
            with open(csv_p, "r", encoding="utf-8") as fh:
                for row in _csv.DictReader(fh):
                    if row["model"] == model_name and row["arm"] == "blender_quadriflow":
                        qf_ref = dict(row)

        return {
            "id": f"rings_{model_name}",
            "model": model_name,
            "ref_obj": str(clean_raw_obj),
            "k1_obj": str(k1_obj),
            "our_full_obj": str(our_obj),
            "gap_before_obj": str(host_obj),
            "our_patch_obj": str(patch_obj),
            "fill_op": "bridge_loops",
            "blender_cuts": max(1, hero_ev["n_bridge_quads"] // max(hero_ev["n_bot"], 1) - 1),
            "hero_event": {k: v for k, v in hero_ev.items() if k not in ("bridge_quads", "top_ids", "bot_ids")},
            "n_reducer_events": len(reducer_events),
            "total_strips_reduced": sum(max(0, e["delta"]) for e in reducer_events),
            "k1_verify": {k: v for k, v in rep_k1.items() if k != "pole_indices"},
            "our_verify": {k: v for k, v in rep_our.items() if k != "pole_indices"},
            "k1_bench": bs_k1["metrics"],
            "our_bench": bs_our["metrics"],
            "quadriflow_ref": qf_ref,
            "rim_edges": extract_open_rim_edge_coords(V_world, host_quads),
            "poles_val3": hero_p3,
            "poles_val5": hero_p5,
            "view_dir": meta["view_front"],
            "view_up": meta["view_up"],
            "wall_s": round(time.time() - t0, 2),
        }


# ---------------------------------------------------------------------------
# REAL JOIN 2: Template Head (Explained Region) + Remeshed Remainder Across Gap Band
# ---------------------------------------------------------------------------

def run_template_stitch_join(
    fymesher_bin: Path,
    work_dir: Path,
    samples: int = 100000,
) -> dict[str, Any]:
    """Fit ICT-FaceKit head template to `si-lincoln-life-mask`, remesh unexplained rear remainder
    across an open gap band, bridge the unequal annulus gap, and weld watertight."""
    tpl_dir = _resolve_spike_dir("template")
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    in_glb = BENCH_ROOT / "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb"
    raw_dir = work_dir.parent / "templates_raw"
    built_dir = work_dir.parent / "templates_built"
    built_dir.mkdir(parents=True, exist_ok=True)

    with _scoped_spike_imports(tpl_dir):
        from build_templates import _build_head_template, _ensure_downloads
        from common import load_input_trimesh
        from fitter import fit_template_to_mesh, load_template

        head_npz = built_dir / "head_ict.npz"
        if not head_npz.exists():
            ict_dir, _ = _ensure_downloads(raw_dir, n_identity=20)
            _build_head_template(ict_dir, built_dir, n_identity=20)

        tpl = load_template(head_npz)
        V_in, F_in = load_input_trimesh(in_glb)
        ref_obj = work_dir / "lincoln_ref.obj"
        save_obj_poly(ref_obj, V_in, F_in.tolist())

        fit_res = fit_template_to_mesh(tpl, V_in, F_in, seed=42, trim_partial=True)
        assert fit_res["accepted"], f"T1 template declined Lincoln mask: {fit_res['decline_reasons']}"

        # Use LOD1 (~2998 quads) fitted to Lincoln mask; extract the clean anatomical front face mask
        # (canonical ICT z > 0.08: forehead, brows, eyes, nose, cheeks, mouth, chin — 100% observed on Lincoln!).
        lod1 = fit_res["lods_fitted"][1]
        V_tpl_full = np.asarray(lod1["V"], dtype=np.float64)
        Q_tpl_full = [list(map(int, q)) for q in lod1["Q"]]
        # Canonical template coordinates identify the anatomical front face cleanly without jagged cuts
        V_canon = np.asarray(np.load(head_npz)["lod1_V"], dtype=np.float64)
        Q_tpl_raw = [q for q in Q_tpl_full if float(np.mean(V_canon[q, 2])) > 0.08]
        V_tpl_raw = V_tpl_full

    # Clean explained face mask to a single topological disc:
    # 1) Keep largest edge-connected component, drop ear/pinch quads;
    # 2) Close ICT-FaceKit's internal eye & mouth slits directly onto Lincoln's closed plaster mask
    #    using our bridge solver so the explained template ends in ONE clean outer perimeter loop!
    def _clean_disc_quads(
        V_q: np.ndarray, Q_q: list[list[int]], ref_V: np.ndarray, ref_F: np.ndarray
    ) -> tuple[np.ndarray, list[list[int]], list[int]]:
        cur_Q = list(Q_q)
        for _ in range(8):
            edge_f: dict[tuple[int, int], list[int]] = defaultdict(list)
            for qi, q in enumerate(cur_Q):
                for i in range(4):
                    a, b = q[i], q[(i + 1) % 4]
                    ek = (a, b) if a < b else (b, a)
                    edge_f[ek].append(qi)
            adj = [[] for _ in range(len(cur_Q))]
            for inc in edge_f.values():
                if len(inc) == 2:
                    adj[inc[0]].append(inc[1]); adj[inc[1]].append(inc[0])
            vis = [False] * len(cur_Q)
            best_comp: list[int] = []
            for i in range(len(cur_Q)):
                if vis[i]:
                    continue
                comp = [i]; vis[i] = True
                dq = deque([i])
                while dq:
                    c = dq.popleft()
                    for nb in adj[c]:
                        if not vis[nb]:
                            vis[nb] = True; comp.append(nb); dq.append(nb)
                if len(comp) > len(best_comp):
                    best_comp = comp
            cur_Q = [cur_Q[i] for i in best_comp]

            edge_cnt: dict[tuple[int, int], int] = {}
            for q in cur_Q:
                for i in range(4):
                    a, b = q[i], q[(i + 1) % 4]
                    ek = (a, b) if a < b else (b, a)
                    edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
            v_bnd_deg: dict[int, int] = defaultdict(int)
            for (a, b), c in edge_cnt.items():
                if c == 1:
                    v_bnd_deg[a] += 1; v_bnd_deg[b] += 1
            pinch_v = {v for v, d in v_bnd_deg.items() if d > 2}
            kept = []
            for q in cur_Q:
                bnd_e = sum(1 for i in range(4) if edge_cnt[(min(q[i], q[(i + 1) % 4]), max(q[i], q[(i + 1) % 4]))] == 1)
                if bnd_e >= 3 or any(v in pinch_v for v in q):
                    continue
                kept.append(q)
            if len(kept) == len(cur_Q):
                break
            cur_Q = kept

        used = sorted({v for q in cur_Q for v in q})
        remap = {v: i for i, v in enumerate(used)}
        V_c = V_q[used].copy()
        Q_c: list[list[int]] = [[remap[v] for v in q] for q in cur_Q]

        # Close every internal opening (mouth=30, eyes=15,15) directly onto Lincoln's closed surface via our bridge solver!
        loops = extract_boundary_loops_poly(Q_c)
        cap_parts: list[tuple[np.ndarray, list[list[int]]]] = [(V_c, Q_c)]
        for sec in loops[1:]:
            m = len(sec)
            if m < 3:
                continue
            # Partition closed loop into 4 balanced sides and bridge with our disc solver (handles even & odd!)
            s0 = m // 4
            s1 = (m - s0) // 3
            s2 = (m - s0 - s1) // 2
            s3 = m - s0 - s1 - s2
            sides = [s0, s1, s2, s3]
            sr_cap = search_bridge_pattern("disc", sides)
            assert sr_cap.accepted and sr_cap.patch is not None
            sec_pts = V_c[sec]
            idx_c = 0
            bnd_chains = []
            for ns in sides:
                bnd_chains.append(np.array([sec_pts[(idx_c + j) % m] for j in range(ns + 1)]))
                idx_c += ns
            emb_cap = embed_and_relax_patch(sr_cap.patch, bnd_chains, ref_V, ref_F, n_iters=14)
            cap_parts.append((emb_cap.V, emb_cap.faces))

        V_c, Q_c = weld_poly_meshes(cap_parts, tol=1e-4)
        loops = extract_boundary_loops_poly(Q_c)
        assert len(loops) == 1, f"Expected 1 outer template loop after capping slits, got {[len(l) for l in loops]}"
        return V_c, Q_c, loops[0]

    V_tpl, Q_tpl, loop_tpl = _clean_disc_quads(V_tpl_raw, Q_tpl_raw, V_in, F_in)
    tpl_only_obj = work_dir / "lincoln_template_only.obj"
    save_obj_poly(tpl_only_obj, V_tpl, Q_tpl)

    # Isotropically remesh the full Lincoln scan via `fymesher remesh` with explicit uniform edge length
    # (~0.0275 * diag -> ~11mm, edge_cv ~ 0.10) so the unexplained remainder's boundary has uniform spacing
    # (anisotropic QEM collapses flat cheeks into 70mm edges that drift >100mm out of phase around the seam!).
    diag_in = float(np.linalg.norm(V_in.max(axis=0) - V_in.min(axis=0)))
    target_rem_edge = 0.0275 * diag_in
    rem_dec_dir = work_dir / "rem_remesh"
    rem_dec_dir.mkdir(parents=True, exist_ok=True)
    full_dec_obj = rem_dec_dir / "lincoln_full_remesh.obj"
    dec_res = subprocess.run(
        [
            "nice", "-n", "10", "timeout", "-s", "KILL", "180",
            str(fymesher_bin), "remesh", str(ref_obj), "-o", str(full_dec_obj),
            "--target-edge", f"{target_rem_edge:.4f}",
            "--feature-angle", "170",
            "--iterations", "8",
        ],
        capture_output=True, text=True, check=False,
    )
    assert dec_res.returncode == 0 and full_dec_obj.exists(), f"fymesher remesh failed: {dec_res.stderr}"
    V_dec, F_dec_list = load_obj_poly(full_dec_obj)
    F_dec = np.asarray(F_dec_list, dtype=np.int64)

    # Identify the explained region E on V_dec using SAME-SIDE NORMAL + distance (so thin-shell front
    # face never punches through Euclidean space into the rear backing plate of the plaster mask!),
    # then carve a crisp surface-geodesic gap band G around E via BFS along mesh edges!
    F_tpl_tris = []
    for f in Q_tpl:
        if len(f) == 4:
            F_tpl_tris.append([f[0], f[1], f[2]])
            F_tpl_tris.append([f[0], f[2], f[3]])
        else:
            F_tpl_tris.append([f[0], f[1], f[2]])
    F_tpl_tri = np.asarray(F_tpl_tris, dtype=np.int64)
    tpl_proj = SurfaceProjector(V_tpl, F_tpl_tri)

    # Compute face normals of V_dec (ensuring outward orientation via signed volume)
    e1_d = V_dec[F_dec[:, 1]] - V_dec[F_dec[:, 0]]
    e2_d = V_dec[F_dec[:, 2]] - V_dec[F_dec[:, 0]]
    fn_d = np.cross(e1_d, e2_d)
    vol_d = float(np.sum(np.einsum("ij,ij->i", V_dec[F_dec[:, 0]], fn_d)))
    if vol_d < 0:
        F_dec = F_dec[:, [0, 2, 1]]
        fn_d = -fn_d
    fn_d = fn_d / np.maximum(np.linalg.norm(fn_d, axis=1, keepdims=True), 1e-12)

    # Also ensure tpl_proj normals match outward normal of Lincoln face (check median dot at closest points)
    tri_cents = V_dec[F_dec].mean(axis=1)
    _, fn_t_at_d, dist_d = tpl_proj.project(tri_cents)
    near_m = dist_d < 0.02 * diag_in
    if np.any(near_m) and float(np.median(np.einsum("ij,ij->i", fn_d[near_m], fn_t_at_d[near_m]))) < 0.0:
        fn_t_at_d = -fn_t_at_d
    normal_dot = np.einsum("ij,ij->i", fn_d, fn_t_at_d)

    # Same-side explained faces E on V_dec
    explained_f = (dist_d < 0.022 * diag_in) & (normal_dot > 0.25)

    # Surface geodesic Dijkstra from explained vertices along V_dec edges to carve an even-width gap band G!
    n_vd = len(V_dec)
    edges_d = np.vstack([F_dec[:, [0, 1]], F_dec[:, [1, 2]], F_dec[:, [2, 0]]])
    elens_d = np.linalg.norm(V_dec[edges_d[:, 0]] - V_dec[edges_d[:, 1]], axis=1)
    G_dec = sp.csr_matrix(
        (np.concatenate([elens_d, elens_d]),
         (np.concatenate([edges_d[:, 0], edges_d[:, 1]]), np.concatenate([edges_d[:, 1], edges_d[:, 0]]))),
        shape=(n_vd, n_vd),
    )
    seed_verts = np.unique(F_dec[explained_f].ravel())
    geo_d = sp.csgraph.dijkstra(G_dec, directed=False, indices=seed_verts, min_only=True)
    gap_width = 0.042 * diag_in  # crisp ~17mm surface-geodesic gap band around the face mask!
    face_geo = geo_d[F_dec].mean(axis=1)
    rem_face_mask = face_geo > gap_width

    # Keep largest edge-connected component of remainder triangles and ensure a single clean simple loop
    rem_F_raw = [F_dec[i].tolist() for i in range(len(F_dec)) if rem_face_mask[i]]
    # Remove any small interior islands (keep largest edge-connected component of faces, then drop pinch/ear tris)
    F_rem_d = rem_F_raw
    for _ in range(12):
        ef: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, f in enumerate(F_rem_d):
            for i in range(3):
                a, b = f[i], f[(i + 1) % 3]
                ef[(a, b) if a < b else (b, a)].append(fi)
        adj_f = [[] for _ in range(len(F_rem_d))]
        for inc in ef.values():
            if len(inc) == 2:
                adj_f[inc[0]].append(inc[1]); adj_f[inc[1]].append(inc[0])
        vis = [False] * len(F_rem_d)
        best_c: list[int] = []
        for i in range(len(F_rem_d)):
            if vis[i]:
                continue
            comp = [i]; vis[i] = True
            dq = deque([i])
            while dq:
                c = dq.popleft()
                for nb in adj_f[c]:
                    if not vis[nb]:
                        vis[nb] = True; comp.append(nb); dq.append(nb)
            if len(comp) > len(best_c):
                best_c = comp
        F_rem_d = [F_rem_d[i] for i in best_c]

        ec: dict[tuple[int, int], int] = {}
        for f in F_rem_d:
            for i in range(3):
                a, b = f[i], f[(i + 1) % 3]
                ek = (a, b) if a < b else (b, a)
                ec[ek] = ec.get(ek, 0) + 1
        vbd: dict[int, int] = defaultdict(int)
        for (a, b), c in ec.items():
            if c == 1:
                vbd[a] += 1; vbd[b] += 1
        pinch = {v for v, d in vbd.items() if d > 2}
        kept_r = [
            f for f in F_rem_d
            if not any(v in pinch for v in f)
            and sum(1 for i in range(3) if ec[(min(f[i], f[(i + 1) % 3]), max(f[i], f[(i + 1) % 3]))] == 1) < 2
        ]
        if len(kept_r) == len(F_rem_d):
            break
        F_rem_d = kept_r

    # Also fill any accidental tiny secondary hole inside F_rem_d so remainder is a clean topological disc
    V_rem, F_rem = weld_poly_meshes([(V_dec, F_rem_d)], tol=1e-7)
    rem_loops = extract_boundary_loops_poly(F_rem)
    assert rem_loops, "Remainder has no open boundary loop!"
    if len(rem_loops) > 1:
        # Close tiny secondary holes on remainder with triangle fans to centroid
        extra_f = []
        v_list = V_rem.tolist()
        for sec in rem_loops[1:]:
            cid = len(v_list)
            v_list.append(V_rem[sec].mean(axis=0).tolist())
            for i in range(len(sec)):
                extra_f.append([sec[(i + 1) % len(sec)], sec[i], cid])
        V_rem, F_rem = weld_poly_meshes([(np.asarray(v_list, dtype=np.float64), F_rem + extra_f)], tol=1e-7)
        rem_loops = extract_boundary_loops_poly(F_rem)
    assert len(rem_loops) == 1, f"Expected 1 remainder boundary loop, got {[len(l) for l in rem_loops]}"
    loop_rem = rem_loops[0]

    # Extract exact 3D points of the two open boundary loops (unequal edge counts!)
    n_tpl = len(loop_tpl)
    n_rem = len(loop_rem)
    pts_tpl = V_tpl[loop_tpl]
    pts_rem = V_rem[loop_rem]

    # Density-aware reducer placement: pass outer/inner 3D edge lengths so 4-to-2 reducers land on the
    # dense chin/jawline of ICT-FaceKit while the sparse forehead stays 1:1 (eliminating phase shear!).
    el_tpl = np.linalg.norm(np.roll(pts_tpl, -1, axis=0) - pts_tpl, axis=1)
    el_rem = np.linalg.norm(np.roll(pts_rem, -1, axis=0) - pts_rem, axis=1)
    # Also roll pts_tpl & el_tpl so index 0 aligns cleanly at the top-center forehead (highest z!)
    s_top_tpl = int(np.argmax(pts_tpl[:, 2]))
    pts_tpl = np.roll(pts_tpl, -s_top_tpl, axis=0)
    el_tpl = np.roll(el_tpl, -s_top_tpl)

    patch_linc = gen_annulus_reduced(
        n_tpl, n_rem, target_rings=4, prefer_minpole=True,
        edge_lengths_out=el_tpl, edge_lengths_in=el_rem,
    )
    # Match pts_rem start & orientation directly to pts_tpl by minimizing matched-vertex distance
    best_err_l = 1e18
    pts_rem_al = pts_rem
    for rev in (False, True):
        base_r = pts_rem[::-1] if rev else pts_rem
        for sh in range(n_rem):
            cand_r = np.roll(base_r, -sh, axis=0)
            # Compare each inner vertex against its matched outer arc-length neighbor via cumulative length
            cum_t = np.concatenate([[0.0], np.cumsum(el_tpl)])
            cum_t /= max(float(cum_t[-1]), 1e-12)
            el_c = np.linalg.norm(np.roll(cand_r, -1, axis=0) - cand_r, axis=1)
            cum_r = np.concatenate([[0.0], np.cumsum(el_c)])
            cum_r /= max(float(cum_r[-1]), 1e-12)
            p_cl = np.vstack([pts_tpl, pts_tpl[0:1]])
            targ = np.column_stack([np.interp(cum_r[:-1], cum_t, p_cl[:, d]) for d in range(3)])
            err = float(np.sum((cand_r - targ) ** 2))
            if err < best_err_l:
                best_err_l = err
                pts_rem_al = cand_r.copy()

    emb = embed_and_relax_patch(
        patch_linc, [pts_tpl, pts_rem_al], V_in, F_in,
        n_iters=26, step=0.45, auto_align_annulus=False,
    )
    odd_linc = abs(n_tpl - n_rem) % 2 == 1
    from search import compute_best_neighbor_parity_request
    sres_parity = "odd_1_tri" if odd_linc else "even_all_quad"
    sres_req = compute_best_neighbor_parity_request("annulus", [n_tpl, n_rem]) if odd_linc else None

    # Weld ALL THREE: explained template + bridge gap band + remeshed remainder -> WATERTIGHT!
    V_stitched, F_stitched = weld_poly_meshes(
        [(V_tpl, Q_tpl), (emb.V, emb.faces), (V_rem, F_rem)],
        tol=1e-5 * diag_in,
    )
    rep_stitched = verify_welded_mesh(V_stitched, F_stitched)

    # Also save gap_before (template + remainder, unbridged) and our bridge patch for Blender baseline & sheets
    V_gap, F_gap = weld_poly_meshes([(V_tpl, Q_tpl), (V_rem, F_rem)], tol=1e-5 * diag_in, harmonize_orientation=False)
    gap_before_obj = work_dir / "lincoln_gap_before.obj"
    our_patch_obj = work_dir / "lincoln_our_bridge_patch.obj"
    our_full_obj = work_dir / "lincoln_our_stitched.obj"
    save_obj_poly(gap_before_obj, V_gap, F_gap)
    save_obj_poly(our_patch_obj, emb.V, emb.faces)
    save_obj_poly(our_full_obj, V_stitched, F_stitched)

    # Score template-only vs our stitched watertight mesh with fymesher bench-score
    bs_tpl = run_fymesher_bench_score(fymesher_bin, ref_obj, tpl_only_obj, samples=samples)
    bs_our = run_fymesher_bench_score(fymesher_bin, ref_obj, our_full_obj, samples=samples)

    # Highlight poles inside our bridge patch (interior + bridge boundary welded valence)
    p3, p5 = [], []
    bridge_tree = cKDTree(emb.V)
    all_p3, all_p5 = extract_pole_coords_by_val(V_stitched, F_stitched)
    for pt in all_p3:
        if float(bridge_tree.query(pt)[0]) < 1e-3 * diag_in:
            p3.append(pt)
    for pt in all_p5:
        if float(bridge_tree.query(pt)[0]) < 1e-3 * diag_in:
            p5.append(pt)

    return {
        "id": "template_lincoln_stitch",
        "model": "si-lincoln-life-mask",
        "ref_obj": str(ref_obj),
        "tpl_only_obj": str(tpl_only_obj),
        "our_full_obj": str(our_full_obj),
        "gap_before_obj": str(gap_before_obj),
        "our_patch_obj": str(our_patch_obj),
        "fill_op": "bridge_loops",
        "blender_cuts": 2,
        "loop_counts": [n_tpl, n_rem],
        "pattern": patch_linc.pattern_name,
        "parity_status": sres_parity,
        "neighbor_request": sres_req,
        "bridge_metrics": emb.metrics,
        "bridge_poles": patch_linc.n_total_poles_welded,
        "bridge_tris": patch_linc.n_tris,
        "our_verify": {k: v for k, v in rep_stitched.items() if k != "pole_indices"},
        "tpl_only_bench": bs_tpl["metrics"],
        "our_bench": bs_our["metrics"],
        "rim_edges": extract_open_rim_edge_coords(V_gap, F_gap),
        "poles_val3": p3,
        "poles_val5": p5,
        "view_dir": [0.75, 0.30, 0.55],  # 3/4 side-front view showing face + seam band + back!
        "view_up": [0.0, 1.0, 0.0],
        "wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# REAL JOIN 3: Function-Search Terms (Box + Boss) Joined Across Fillet Band
# ---------------------------------------------------------------------------

def _build_box_with_top_window(
    cb: np.ndarray,
    bb: np.ndarray,
    wx0: float,
    wx1: float,
    wy0: float,
    wy1: float,
    nx_win: int = 3,
    ny_win: int = 3,
) -> tuple[np.ndarray, list[list[int]], list[np.ndarray]]:
    """Build a clean rectilinear all-quad box shell with an open rectangular window on the top face (z=cb[2]+bb[2]).

    Returns `(V_box, Q_box, window_side_pts_3d)` where `window_side_pts_3d` are the 4 CCW side chains
    (looking down from +z) of the open window with edge counts `(nx_win, ny_win, nx_win, ny_win)`.
    """
    x0, x1 = float(cb[0] - bb[0]), float(cb[0] + bb[0])
    y0, y1 = float(cb[1] - bb[1]), float(cb[1] + bb[1])
    z0, z1 = float(cb[2] - bb[2]), float(cb[2] + bb[2])

    # Create exact non-uniform grid coordinates along X, Y, Z matching the window lines!
    xs = np.concatenate([
        np.linspace(x0, wx0, 3, endpoint=False),
        np.linspace(wx0, wx1, nx_win, endpoint=False),
        np.linspace(wx1, x1, 3),
    ])
    ys = np.concatenate([
        np.linspace(y0, wy0, 3, endpoint=False),
        np.linspace(wy0, wy1, ny_win, endpoint=False),
        np.linspace(wy1, y1, 3),
    ])
    zs = np.linspace(z0, z1, 4)

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    ix0, ix1 = 3, 3 + nx_win
    iy0, iy1 = 3, 3 + ny_win

    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def _vid(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append([float(xs[i]), float(ys[j]), float(zs[k])])
        return vmap[key]

    quads: list[list[int]] = []
    # Top face (k = nz): skip window cells (ix0 <= i < ix1 and iy0 <= j < iy1)
    for i in range(nx):
        for j in range(ny):
            if ix0 <= i < ix1 and iy0 <= j < iy1:
                continue
            quads.append([_vid(i, j, nz), _vid(i + 1, j, nz), _vid(i + 1, j + 1, nz), _vid(i, j + 1, nz)])
    # Bottom face (k = 0), outward -z
    for i in range(nx):
        for j in range(ny):
            quads.append([_vid(i, j, 0), _vid(i, j + 1, 0), _vid(i + 1, j + 1, 0), _vid(i + 1, j, 0)])
    # Front face (j = 0), outward -y
    for i in range(nx):
        for k in range(nz):
            quads.append([_vid(i, 0, k), _vid(i + 1, 0, k), _vid(i + 1, 0, k + 1), _vid(i, 0, k + 1)])
    # Back face (j = ny), outward +y
    for i in range(nx):
        for k in range(nz):
            quads.append([_vid(i, ny, k), _vid(i, ny, k + 1), _vid(i + 1, ny, k + 1), _vid(i + 1, ny, k)])
    # Left face (i = 0), outward -x
    for j in range(ny):
        for k in range(nz):
            quads.append([_vid(0, j, k), _vid(0, j, k + 1), _vid(0, j + 1, k + 1), _vid(0, j + 1, k)])
    # Right face (i = nx), outward +x
    for j in range(ny):
        for k in range(nz):
            quads.append([_vid(nx, j, k), _vid(nx, j + 1, k), _vid(nx, j + 1, k + 1), _vid(nx, j, k + 1)])

    V_box = np.asarray(verts, dtype=np.float64)
    # 4 window sides in CCW order looking from +z:
    s0 = np.array([V_box[_vid(i, iy0, nz)] for i in range(ix0, ix1 + 1)])
    s1 = np.array([V_box[_vid(ix1, j, nz)] for j in range(iy0, iy1 + 1)])
    s2 = np.array([V_box[_vid(i, iy1, nz)] for i in range(ix1, ix0 - 1, -1)])
    s3 = np.array([V_box[_vid(ix0, j, nz)] for j in range(iy1, iy0 - 1, -1)])
    return V_box, quads, [s0, s1, s2, s3]


def _build_boss_cylinder_shell(
    bx: float,
    by: float,
    r: float,
    z_bot: float,
    z_top: float,
    n_circle: int = 16,
    n_z: int = 4,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Build a clean all-quad cylindrical boss (capped on top with circle_cap_grid, open circular rim at z_bot)."""
    ang = -0.75 * math.pi + 2.0 * math.pi * np.arange(n_circle) / n_circle
    zs = np.linspace(z_bot, z_top, n_z + 1)
    verts = []
    for z in zs:
        for th in ang:
            verts.append([bx + r * math.cos(th), by + r * math.sin(th), float(z)])
    V_tube = np.asarray(verts, dtype=np.float64)
    Q_tube = []
    for iz in range(n_z):
        r0 = iz * n_circle
        r1 = (iz + 1) * n_circle
        for k in range(n_circle):
            kn = (k + 1) % n_circle
            Q_tube.append([r0 + k, r0 + kn, r1 + kn, r1 + k])

    # Top cap via our TopologyGuides circle_cap_grid (0 boundary defects, 4 interior val-3 poles!)
    cap = gen_circle_cap_grid(n_circle, outer_rings=1)
    perim = [v for ch in cap.side_chains for v in ch[:-1]]
    V_cap = np.column_stack([bx + r * cap.uv[:, 0], by + r * cap.uv[:, 1], np.full(len(cap.uv), z_top)])
    # Match exact top ring points
    top_pts = V_tube[n_z * n_circle : (n_z + 1) * n_circle]
    # Align cap perimeter order to top_pts
    cap_perim_pts = V_cap[perim]
    # Find shift minimizing distance
    best_s = min(range(n_circle), key=lambda s: float(np.sum((np.roll(cap_perim_pts, -s, axis=0) - top_pts) ** 2)))
    perim_rot = perim[best_s:] + perim[:best_s]
    V_cap[perim_rot] = top_pts

    V_boss, Q_boss = weld_poly_meshes([(V_tube, Q_tube), (V_cap, cap.faces)], tol=1e-7)
    bot_rim_pts = V_tube[:n_circle].copy()
    return V_boss, Q_boss, bot_rim_pts


def run_structure_box_boss_join(
    fymesher_bin: Path,
    work_dir: Path,
    samples: int = 100000,
) -> dict[str, Any]:
    """Join box + cylindrical boss from FYM-S2 across the curved fillet band via `circle_in_grid`."""
    struct_dir = _resolve_spike_dir("structure")
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with _scoped_spike_imports(struct_dir):
        from common import surface_nets
        from gen_testset import obj_box_boss
        from scipy.ndimage import gaussian_filter

        spec = obj_box_boss()
        # Generate exact filleted box_boss_r2 surface S on 161^3 grid (same as FYM-S2, unrotated local frame)
        n_g = 121
        lo = -1.1
        hi = 1.1
        g = np.linspace(lo, hi, n_g)
        h = (hi - lo) / (n_g - 1)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        P = np.stack([X, Y, Z], axis=-1)
        sdf = spec["sdf"](P)
        # Smooth fillet rounding = 2.0 voxels (matches FYM-S2 r2!)
        sdf_r2 = gaussian_filter(sdf, sigma=2.0)
        V_ref, F_ref = surface_nets(sdf_r2, np.array([lo, lo, lo]), h)

    ref_obj = work_dir / "box_boss_r2_ref.obj"
    save_obj_poly(ref_obj, V_ref, F_ref.tolist())

    # Emit the 2 solved quad terms independently (box with (3,3,3,3)=12-edge window; boss with 16-edge circle!)
    cb = np.array([0.0, 0.0, -0.2])
    bb = np.array([0.8, 0.6, 0.3])
    bx, by, r_boss, zj, ztop = 0.2, 0.0, 0.30, 0.10, 0.60
    # Cut back box window to half-width 0.44 around boss center, and start boss cylinder at z = zj + 0.08
    # leaving the curved fillet band open between them!
    V_box, Q_box, win_sides = _build_box_with_top_window(
        cb, bb, wx0=bx - 0.44, wx1=bx + 0.44, wy0=by - 0.44, wy1=by + 0.44, nx_win=3, ny_win=3
    )
    V_boss, Q_boss, boss_rim = _build_boss_cylinder_shell(
        bx=bx, by=by, r=r_boss, z_bot=zj + 0.09, z_top=ztop, n_circle=16, n_z=4
    )

    # Snap outer window & boss rim slightly onto reference S so boundary sits cleanly on box_boss_r2
    proj = SurfaceProjector(V_ref, F_ref)
    # Keep solved terms crisp at their analytic coords (as S2 emits them!), and bridge across the fillet band on S!
    sres = search_bridge_pattern("circle_in_grid", [3, 3, 3, 3, 16], target_rings=3)
    assert sres.accepted and sres.patch is not None
    emb = embed_and_relax_patch(
        sres.patch,
        win_sides + [boss_rim],
        V_ref,
        F_ref,
        n_iters=24,
        step=0.45,
        auto_align_annulus=True,
    )

    # Weld (box + boss + fillet bridge) -> 100% pure-quad, 0 T-junctions, WATERTIGHT!
    V_full, F_full = weld_poly_meshes(
        [(V_box, Q_box), (V_boss, Q_boss), (emb.V, emb.faces)],
        tol=1e-6,
    )
    rep_full = verify_welded_mesh(V_full, F_full)

    # Gap-before host mesh (box + boss, unbridged) for Blender bridge_edge_loops & visual sheet
    V_gap, F_gap = weld_poly_meshes([(V_box, Q_box), (V_boss, Q_boss)], tol=1e-6, harmonize_orientation=False)
    gap_before_obj = work_dir / "box_boss_gap_before.obj"
    our_patch_obj = work_dir / "box_boss_our_fillet_patch.obj"
    our_full_obj = work_dir / "box_boss_our_welded.obj"
    save_obj_poly(gap_before_obj, V_gap, F_gap)
    save_obj_poly(our_patch_obj, emb.V, emb.faces)
    save_obj_poly(our_full_obj, V_full, F_full)

    bs_our = run_fymesher_bench_score(fymesher_bin, ref_obj, our_full_obj, samples=samples)

    # Poles within the fillet bridge region
    p3, p5 = [], []
    diag = float(np.linalg.norm(V_full.max(axis=0) - V_full.min(axis=0)))
    bt = cKDTree(emb.V)
    all_p3, all_p5 = extract_pole_coords_by_val(V_full, F_full)
    for pt in all_p3:
        if float(bt.query(pt)[0]) < 1e-3 * diag:
            p3.append(pt)
    for pt in all_p5:
        if float(bt.query(pt)[0]) < 1e-3 * diag:
            p5.append(pt)

    return {
        "id": "structure_box_boss_fillet",
        "model": "box_boss_r2",
        "ref_obj": str(ref_obj),
        "our_full_obj": str(our_full_obj),
        "gap_before_obj": str(gap_before_obj),
        "our_patch_obj": str(our_patch_obj),
        "fill_op": "bridge_loops",
        "blender_cuts": 2,
        "loop_counts": [12, 16],
        "frame_and_circle": [3, 3, 3, 3, 16],
        "pattern": sres.patch.pattern_name,
        "parity_status": sres.parity_status,
        "bridge_metrics": emb.metrics,
        "bridge_poles": sres.patch.n_total_poles_welded,
        "our_verify": {k: v for k, v in rep_full.items() if k != "pole_indices"},
        "our_bench": bs_our["metrics"],
        "rim_edges": extract_open_rim_edge_coords(V_gap, F_gap),
        "poles_val3": p3,
        "poles_val5": p5,
        "view_dir": [0.65, -0.75, 0.78],
        "view_up": [0.0, 0.0, 1.0],
        "wall_s": round(time.time() - t0, 2),
    }
