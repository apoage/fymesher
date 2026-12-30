#!/usr/bin/env python3
"""Family C long-shot prototypes:
- L10: Variational Shape Approximation (Cohen-Steiner L2,1 Lloyd planar proxy clustering + planar-proxy decimation)
- L11: Union of convex hulls as last mesh LOD (CoACD convex hulls)
- L12: Box abstraction (CoACD apx_mode='box')

Re-runnable standalone CLI; writes only under --out.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import coacd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    decimate_with_weights,
    face_normals_and_areas,
    load_welded_mesh,
    mesh_bbox_diag,
    run_fymesher,
    weld_exact_ordered,
    write_obj,
)


def _vsa_l21_partition(V: np.ndarray, F: np.ndarray, n_proxies: int, iters: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cohen-Steiner, Alliez, Desbrun (SIGGRAPH 2004) L2,1 Variational Shape Approximation.

    Returns (region_id (nf,), proxy_normals (K,3), proxy_centroids (K,3)).
    """
    nf = len(F)
    K = max(4, min(int(n_proxies), nf))
    fn, fa = face_normals_and_areas(V, F)
    fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0

    # Face adjacency graph
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (v0, v1, v2) in enumerate(F):
        for a, b in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            key = (a, b) if a < b else (b, a)
            edge_faces.setdefault(key, []).append(fi)
    adj: list[list[int]] = [[] for _ in range(nf)]
    for flist in edge_faces.values():
        if len(flist) == 2:
            a, b = flist
            adj[a].append(b)
            adj[b].append(a)

    # Farthest-area-weighted deterministic initial seeds (spread across surface + normals)
    rng = np.random.default_rng(42)
    # Start with K deterministic stride seeds sorted by Morton/area order for speed on large meshes
    order = np.argsort(-(fa + 1e-18))
    seeds = []
    # Pick initial seeds by farthest-point in normal+position space on a subsample of up to 4000 faces
    sub = order[: min(nf, 4000)]
    diag = max(mesh_bbox_diag(V), 1e-12)
    feat = np.concatenate([fc[sub] / diag, 0.5 * fn[sub]], axis=1)
    chosen = [0]
    min_d2 = np.sum((feat - feat[0]) ** 2, axis=1)
    for _ in range(1, K):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((feat - feat[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    seeds = [int(sub[i]) for i in chosen]

    p_norm = fn[seeds].copy()
    p_cent = fc[seeds].copy()
    reg = np.full(nf, -1, dtype=np.int32)

    for _it in range(iters):
        reg.fill(-1)
        heap: list[tuple[float, int, int]] = []
        for k, s in enumerate(seeds):
            if 0 <= s < nf:
                heapq.heappush(heap, (0.0, s, k))
        while heap:
            err, fi, k = heapq.heappop(heap)
            if reg[fi] != -1:
                continue
            reg[fi] = k
            pn = p_norm[k]
            for nb in adj[fi]:
                if reg[nb] == -1:
                    dn = fn[nb] - pn
                    # L2,1 normal deviation weighted by face area
                    e_nb = float((dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2]) * fa[nb])
                    heapq.heappush(heap, (e_nb, nb, k))
        # Assign any disconnected unreached faces to nearest proxy by normal+position
        unreached = np.flatnonzero(reg < 0)
        if len(unreached) > 0:
            # Batch dot with proxy normals
            dots = fn[unreached] @ p_norm.T
            reg[unreached] = np.argmax(dots, axis=1).astype(np.int32)

        # Refit proxies (area-weighted average normal and centroid) & pick most central seed per region
        new_seeds = []
        for k in range(K):
            members = np.flatnonzero(reg == k)
            if len(members) == 0:
                new_seeds.append(seeds[k])
                continue
            w = fa[members]
            wsum = float(np.sum(w))
            if wsum <= 1e-24:
                new_seeds.append(int(members[0]))
                continue
            n_avg = np.sum(fn[members] * w[:, None], axis=0)
            nlen = float(np.linalg.norm(n_avg))
            if nlen > 1e-18:
                p_norm[k] = n_avg / nlen
            p_cent[k] = np.sum(fc[members] * w[:, None], axis=0) / wsum
            # New seed = member with smallest L2,1 error to refit proxy
            dn = fn[members] - p_norm[k][None, :]
            errs = np.sum(dn * dn, axis=1)
            new_seeds.append(int(members[int(np.argmin(errs))]))
        seeds = new_seeds

    return reg, p_norm, p_cent


def run_l10(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, max_proxies: int | None = None) -> dict[str, Any]:
    """L10: Variational Shape Approximation (L2,1 planar proxies) -> planar projection + boundary-crease QEM."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    # Match proxy count to budget (~budget / 6, clamped to [40, 250] in line with L10's 50/100/200 sweep)
    K = max_proxies if max_proxies is not None else max(40, min(250, budget // 5))
    reg, p_norm, p_cent = _vsa_l21_partition(V, F, n_proxies=K, iters=10)

    # Identify proxy boundary edges and proxy-interior vertices
    v_regions: list[set[int]] = [set() for _ in range(len(V))]
    for fi, (v0, v1, v2) in enumerate(F):
        rk = int(reg[fi])
        v_regions[v0].add(rk)
        v_regions[v1].add(rk)
        v_regions[v2].add(rk)

    # Project interior proxy vertices partially onto their proxy plane (global planar dissolve flattening!)
    V_flat = V.copy()
    diag = max(mesh_bbox_diag(V), 1e-12)
    max_flat_move = 0.01 * diag
    for vi, rset in enumerate(v_regions):
        if len(rset) == 1:
            rk = next(iter(rset))
            pn = p_norm[rk]
            pc = p_cent[rk]
            dist_plane = float(np.dot(V[vi] - pc, pn))
            if abs(dist_plane) <= max_flat_move:
                V_flat[vi] = V[vi] - 0.85 * dist_plane * pn

    # Collect proxy-boundary edges as creases (global planar partition borders preserved by QEM!)
    edge_regs: dict[tuple[int, int], set[int]] = {}
    for fi, (v0, v1, v2) in enumerate(F):
        rk = int(reg[fi])
        for a, b in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            key = (a, b) if a < b else (b, a)
            edge_regs.setdefault(key, set()).add(rk)
    crease_edges = [[a, b] for (a, b), rset in edge_regs.items() if len(rset) > 1]

    # Weight planar interior faces slightly lower than proxy borders so interior triangles dissolve first
    fw = np.ones(len(F), dtype=np.float64)
    for fi, (v0, v1, v2) in enumerate(F):
        if len(v_regions[v0]) == 1 and len(v_regions[v1]) == 1 and len(v_regions[v2]) == 1:
            fw[fi] = 0.25

    cand = out_dir / "candidate.glb"
    res_q = decimate_with_weights(
        fymesher_bin,
        V_flat,
        F,
        budget,
        cand,
        out_dir / "work",
        face_weights=fw,
        crease_edges=crease_edges,
        crease_weight=40.0,
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l10_vsa_proxies",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "proxies": int(K),
        "proxy_border_edges": int(len(crease_edges)),
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    off = 0
    for pv, pf in parts:
        pv = np.asarray(pv, dtype=np.float64)
        pf = np.asarray(pf, dtype=np.int32)
        if len(pv) == 0 or len(pf) == 0:
            continue
        vs.append(pv)
        fs.append(pf + off)
        off += len(pv)
    if not vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(vs, axis=0), np.concatenate(fs, axis=0)


def run_l11(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, threshold: float = 0.08) -> dict[str, Any]:
    """L11: Union of convex hulls (CoACD) as far mesh LOD (+ QEM trim if hulls exceed budget)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        coacd.set_log_level("error")
    except Exception:
        pass
    V, F = load_welded_mesh(mesh_path)
    # CoACD works best on moderately sized input; pre-decimate inputs > 6k for speed
    if len(F) > 6_000:
        pre = out_dir / "pre6k.obj"
        rpre = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(pre), "--target-faces", "6000"])
        if rpre["rc"] == 0 and pre.is_file():
            V, F = load_welded_mesh(pre)
    # Cap hulls and vertices per hull proportionally to budget
    max_hulls = max(4, min(32, budget // 24))
    max_ch_v = max(12, min(48, int(budget / max(max_hulls, 1) / 1.5)))
    cm = coacd.Mesh(V, F)
    parts = coacd.run_coacd(
        cm,
        threshold=float(threshold),
        max_convex_hull=int(max_hulls),
        max_ch_vertex=int(max_ch_v),
        preprocess_mode="auto",
        preprocess_resolution=28,
        mcts_max_depth=2,
        mcts_nodes=12,
        mcts_iterations=40,
        apx_mode="ch",
        seed=0,
    )
    Vh, Fh = _merge_parts(parts)
    if len(Fh) == 0:
        return {"arm": "l11_coacd_hulls", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "CoACD returned 0 faces"}
    raw_obj = write_obj(out_dir / "coacd_hulls_raw.obj", Vh, Fh)
    cand = out_dir / "candidate.obj"
    if len(Fh) > int(budget * 1.05):
        cand_glb = out_dir / "candidate.glb"
        rq = run_fymesher(fymesher_bin, ["decimate", str(raw_obj), "-o", str(cand_glb), "--target-faces", str(int(budget))])
        if rq["rc"] == 0 and cand_glb.is_file():
            cand = cand_glb
        else:
            cand = raw_obj
    else:
        cand = raw_obj
    return {
        "arm": "l11_coacd_hulls",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": None,
        "n_hulls": len(parts),
        "raw_tris": int(len(Fh)),
        "error": "",
    }


def run_l12(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, threshold: float = 0.16) -> dict[str, Any]:
    """L12: Box abstraction (CoACD apx_mode='box', ~12-300 tris)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        coacd.set_log_level("error")
    except Exception:
        pass
    V, F = load_welded_mesh(mesh_path)
    if len(F) > 4_000:
        pre = out_dir / "pre4k.obj"
        rpre = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(pre), "--target-faces", "4000"])
        if rpre["rc"] == 0 and pre.is_file():
            V, F = load_welded_mesh(pre)
    # Each box has 12 triangles -> cap boxes to fit budget
    max_boxes = max(1, min(24, budget // 12))
    cm = coacd.Mesh(V, F)
    parts = coacd.run_coacd(
        cm,
        threshold=float(threshold),
        max_convex_hull=int(max_boxes),
        preprocess_mode="auto",
        preprocess_resolution=28,
        mcts_max_depth=2,
        mcts_nodes=12,
        mcts_iterations=40,
        apx_mode="box",
        seed=0,
    )
    Vb, Fb = _merge_parts(parts)
    if len(Fb) == 0:
        return {"arm": "l12_coacd_boxes", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "CoACD box returned 0 faces"}
    cand = write_obj(out_dir / "candidate.obj", Vb, Fb)
    return {
        "arm": "l12_coacd_boxes",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": None,
        "n_boxes": len(parts),
        "tris": int(len(Fb)),
        "error": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=["l10", "l11", "l12"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    inp = Path(args.input)
    if args.recipe == "l10":
        r = run_l10(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l11":
        r = run_l11(args.fymesher, inp, args.budget, out)
    else:
        r = run_l12(args.fymesher, inp, args.budget, out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
