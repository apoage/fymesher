"""Steps 2 & 3: Structure-to-collapse policy engine (a)–(g), budget equalisation, and primitive post-snapping."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from detect import detect_structure, summary_json_safe
from mesh_io import (
    REPO_ROOT,
    bbox_diag,
    build_edge_adjacency,
    clip_mesh_halfspace,
    face_normals_areas,
    guarded_vertex_snap,
    median_edge_len,
    mirror_and_weld_half,
    run_fymesher_decimate,
    run_fymesher_recipe,
    total_mean_curvature_integral,
    vertex_face_lists,
    weld_exact_ordered,
    write_obj_fast,
)
import widened as W

QEM_ZERO_CREASE_RECIPE = REPO_ROOT / "recipes/game/qem_zero_crease.json"


@dataclass
class PolicyConfig:
    """Switchboard for policies (a)–(g) so every ablation runs through the exact same code path."""
    use_planar: bool = True         # (a) planar interior collapse + boundary curve/corner protection + snap
    use_cyl_revolve: bool = True    # (b) cylinder/cone/revolve axial collapse + N-gon rings + snap
    use_rims_fillets: bool = True   # (c) rim circle chord-error anchors + fillet weight protection + snap
    use_symmetry: bool = True       # (d) collapse one half + exact mirror
    use_repeat: bool = True         # (e) decimate one prototype + re-instance
    use_budget_split: bool = True   # (g) error-equalised budget split (1D bisection on eps*)
    crease_weight: float = 0.8
    crease_deg: float = 60.0
    max_lock_ratio: float = 0.08    # conservative lock cap so locks never stall QEM or starve curved regions
    use_cli_plain: bool = False     # if True, plain/fallback paths use `fymesher decimate` CLI at (crease_deg, crease_weight, turn=60) for equal-parameter comparisons

    @classmethod
    def from_name(cls, name: str) -> "PolicyConfig":
        k = name.strip().lower()
        if k in ("plain", "none", "qem"):
            return cls(False, False, False, False, False, False)
        if k == "a":
            return cls(True, False, False, False, False, True)
        if k == "b":
            return cls(False, True, False, False, False, True)
        if k == "c":
            return cls(False, False, True, False, False, True)
        if k == "d":
            return cls(False, False, False, True, False, False)
        if k == "e":
            return cls(False, False, False, False, True, True)
        if k in ("all", "full", "protected", "abcde"):
            return cls(True, True, True, True, True, True)
        if k == "abc":
            return cls(True, True, True, False, False, True)
        # Support arbitrary subset letters like "ac", "abd", "ace"
        if set(k).issubset({"a", "b", "c", "d", "e"}):
            return cls(
                use_planar=("a" in k),
                use_cyl_revolve=("b" in k),
                use_rims_fillets=("c" in k),
                use_symmetry=("d" in k),
                use_repeat=("e" in k),
                use_budget_split=True,
            )
        raise ValueError(f"Unknown policy preset: {name!r}")


# ---------------------------------------------------------------- (g) Budget split by error equalisation

def _segments_for_chord_err(radius: float, span_rad: float, eps: float, n_min: int, n_max: int, even: bool = False) -> int:
    if radius <= 1e-12 or eps <= 0.0:
        return n_max
    ratio = eps / radius
    if ratio >= 1.5:
        n = n_min
    else:
        cos_half = max(-1.0, min(1.0, 1.0 - ratio))
        half_ang = math.acos(cos_half)
        n = n_max if half_ang <= 1e-9 else int(math.ceil(span_rad / (2.0 * half_ang)))
    n = max(n_min, min(n_max, n))
    if even and (n % 2 == 1):
        n = min(n_max, n + 1)
    return n


def compute_budget_split(
    V: np.ndarray,
    F: np.ndarray,
    det: dict[str, Any],
    budget: int,
    cfg: PolicyConfig,
    vis_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Policy (g): Equalise geometric error `eps*` across planar boundaries, curved primitives,
    rim circles, repeated prototype groups, and unexplained remainder via 1D bisection."""
    nf = len(F)
    diag = max(float(det["diag"]), 1e-9)
    budget = max(4, min(int(budget), nf))
    _, area = face_normals_areas(V, F)
    if vis_scores is None or len(vis_scores) != nf:
        vis_scores = np.ones(nf, dtype=np.float32)

    planes = det["planes"] if cfg.use_planar else []
    cyls = det["cylinders"] if cfg.use_cyl_revolve else []
    cones = det["cones"] if cfg.use_cyl_revolve else []
    revolves = det["revolves"] if cfg.use_cyl_revolve else []
    rims = det["curves"]["rim_circles"] if cfg.use_rims_fillets else []
    fillets = det["fillets"] if cfg.use_rims_fillets else []
    reps = det["repetitions"] if cfg.use_repeat else []

    # Curvature integral for unexplained remainder (drives O(1/n) QEM error scaling)
    face_kind = det["face_kind"]
    rep_mask = np.zeros(nf, dtype=bool)
    comp_labels = det["comp_labels"]
    for g in reps:
        for inst in g["instances"]:
            rep_mask |= (comp_labels == int(inst["comp"]))

    unexp_mask = (face_kind == 0) & (~rep_mask)
    unexp_faces = int(unexp_mask.sum())
    # Weight unexplained curvature integral by visible area factor so hidden interiors don't inflate eps
    curv_unexp = total_mean_curvature_integral(V, F, unexp_mask) if unexp_faces > 0 else 0.0
    if curv_unexp <= 1e-12 and unexp_faces > 0:
        curv_unexp = float(area[unexp_mask].sum()) / diag

    # Per-group curvature integral for repeated parts (weighted by visibility!)
    rep_items = []
    for g in reps:
        proto_cid = int(g["proto_comp"])
        pm = comp_labels == proto_cid
        f_proto = int(pm.sum())
        k_copies = int(g["count"])
        curv_p = total_mean_curvature_integral(V, F, pm)
        if curv_p <= 1e-12:
            curv_p = float(area[pm].sum()) / diag
        vis_ratio = min(1.0, float(g.get("group_vis_area", 0.0)) / max(float(area[pm].sum()) * k_copies, 1e-12))
        rep_items.append({
            "group_id": g["group_id"],
            "proto_comp": proto_cid,
            "count": k_copies,
            "f_in": f_proto,
            "curv_eff": curv_p * max(0.15, vis_ratio),
        })

    # Constant relating 2D QEM error to curvature integral: e_U(n) = c2 * I_U / n
    c2 = 0.08 * diag

    def eval_total(eps: float) -> tuple[int, dict[str, Any]]:
        t_planes = 0
        for pl in planes:
            t_planes += min(pl["n_faces"], max(2, pl["min_tris_est"]))

        cyl_segs: dict[int, int] = {}
        t_cyl = 0
        for cy in cyls:
            span = math.radians(float(cy["span_deg"]))
            n_min = 8 if cy["full"] else 4
            n_max = min(48, max(n_min, cy["n_faces"] // 2))
            nc = _segments_for_chord_err(float(cy["r"]), span, eps, n_min, n_max, even=bool(cy["full"]))
            cyl_segs[cy["id"]] = nc
            t_cyl += min(cy["n_faces"], 2 * nc)

        cone_segs: dict[int, int] = {}
        for co in cones:
            span = math.radians(float(co["span_deg"]))
            n_min = 8 if co["full"] else 4
            n_max = min(48, max(n_min, co["n_faces"] // 2))
            nc = _segments_for_chord_err(float(co["r"]), span, eps, n_min, n_max, even=bool(co["full"]))
            cone_segs[co["id"]] = nc
            t_cyl += min(co["n_faces"], 2 * nc)

        rev_segs: dict[int, int] = {}
        for rv in revolves:
            k_rings = max(2, len(rv["profile_zr"]))
            n_max = min(48, max(8, rv["n_faces"] // max(2, 2 * (k_rings - 1))))
            nc = _segments_for_chord_err(float(rv["r"]), 2.0 * math.pi, eps, 8, n_max, even=True)
            rev_segs[rv["id"]] = nc
            t_cyl += min(rv["n_faces"], 2 * (k_rings - 1) * nc)

        rim_segs: dict[int, int] = {}
        for rm in rims:
            span = math.radians(float(rm["span_deg"]))
            n_min = 8 if rm["closed"] else 4
            n_max = min(48, max(n_min, len(rm["vids"])))
            nc = _segments_for_chord_err(float(rm["r"]), span, eps, n_min, n_max, even=bool(rm["closed"]))
            rim_segs[rm["id"]] = nc

        t_fillets = 0
        for fl in fillets:
            span = math.radians(float(fl["span_deg"]))
            nc = _segments_for_chord_err(float(fl["r"]), span, eps, 2, min(12, max(2, fl["n_faces"] // 4)), even=False)
            t_fillets += min(fl["n_faces"], 2 * nc)

        rep_alloc: dict[int, int] = {}
        t_rep = 0
        for ri in rep_items:
            n_p = int(round(c2 * ri["curv_eff"] / max(eps, 1e-12)))
            n_p = max(4, min(ri["f_in"], n_p))
            rep_alloc[ri["group_id"]] = n_p
            t_rep += ri["count"] * n_p

        t_unexp = 0
        if unexp_faces > 0:
            t_unexp = int(round(c2 * curv_unexp / max(eps, 1e-12)))
            t_unexp = max(min(4, unexp_faces), min(unexp_faces, t_unexp))

        tot = t_planes + t_cyl + t_fillets + t_rep + t_unexp
        return tot, {
            "eps": eps,
            "t_planes": t_planes,
            "t_cyl": t_cyl,
            "t_fillets": t_fillets,
            "t_rep": t_rep,
            "t_unexp": t_unexp,
            "cyl_segs": cyl_segs,
            "cone_segs": cone_segs,
            "rev_segs": rev_segs,
            "rim_segs": rim_segs,
            "rep_proto_budgets": rep_alloc,
        }

    # 1D bisection on eps in [1e-6 * diag, 0.5 * diag]
    lo_eps = 1e-6 * diag
    hi_eps = 0.5 * diag
    for _ in range(32):
        mid = math.sqrt(lo_eps * hi_eps)
        tot_mid, _ = eval_total(mid)
        if tot_mid > budget:
            lo_eps = mid
        else:
            hi_eps = mid
    tot_final, alloc = eval_total(hi_eps)
    alloc["eps_rel_diag"] = round(hi_eps / diag, 6)
    alloc["estimated_total"] = tot_final
    alloc["budget"] = budget
    return alloc


# ---------------------------------------------------------------- Anchor selection on loops/rings

def _pick_even_ring_anchors(
    V: np.ndarray,
    vids: list[int],
    center: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    n_anchors: int,
    *,
    closed: bool = True,
    phase0: float = 0.0,
) -> list[int]:
    """Select `n_anchors` evenly-spaced vertices in azimuth around a circle or arc."""
    if len(vids) <= n_anchors:
        return list(vids)
    P = V[vids]
    th = np.arctan2((P - center) @ v, (P - center) @ u)
    if closed:
        targets = (phase0 + np.linspace(0.0, 2.0 * math.pi, n_anchors, endpoint=False))
        chosen: list[int] = []
        used: set[int] = set()
        for t in targets:
            # Angular distance on S^1
            diff = np.abs(np.arctan2(np.sin(th - t), np.cos(th - t)))
            order = np.argsort(diff)
            for idx in order:
                vi = int(vids[int(idx)])
                if vi not in used:
                    used.add(vi)
                    chosen.append(vi)
                    break
        return chosen
    else:
        # Open arc: always keep both endpoints + evenly spaced interior vertices by cumulative arc length
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 1e-12:
            return [int(vids[0]), int(vids[-1])]
        targets = np.linspace(0.0, s[-1], max(2, n_anchors))
        chosen = []
        used = set()
        for ts in targets:
            idx = int(np.argmin(np.abs(s - ts)))
            vi = int(vids[idx])
            if vi not in used:
                used.add(vi)
                chosen.append(vi)
        return chosen


# ---------------------------------------------------------------- Core unified-mesh protected decimation (a, b, c)

def _decimate_single_mesh_protected(
    cli: Path,
    V: np.ndarray,
    F: np.ndarray,
    det: dict[str, Any],
    budget: int,
    cfg: PolicyConfig,
    work_dir: Path,
    vis_scores: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run policies (a) planar, (b) cyl/revolve, (c) rims/fillets + (g) budget split on one mesh (V, F)."""
    nv, nf = len(V), len(F)
    diag = max(float(det["diag"]), 1e-9)
    h = float(det["h"])
    is_noisy = bool(det["is_noisy"])
    budget = max(4, int(budget))
    if nf <= budget:
        return V.copy(), F.copy(), {"mode": "already_under_budget", "faces_in": nf, "faces_out": nf}

    # Determine which local geometric policies actually have significant detected elements
    cov = det["coverage"]
    has_a = cfg.use_planar and len(det["planes"]) > 0 and float(cov["planar_area_share"]) >= 0.03
    has_b = cfg.use_cyl_revolve and (len(det["cylinders"]) + len(det["cones"]) + len(det["revolves"]) > 0)
    has_c = cfg.use_rims_fillets and (len(det["curves"]["rim_circles"]) + len(det["fillets"]) > 0)

    if not (has_a or has_b or has_c):
        # Clean fallback to plain QEM (0 regression on unstructured/organic parts!)
        if cfg.use_cli_plain:
            out_obj = work_dir / "plain_out.obj"
            Vo, Fo, meta = run_fymesher_decimate(
                cli, V, F, budget, out_obj, work_dir / "plain_cli",
                crease_deg=cfg.crease_deg, crease_weight=cfg.crease_weight,
            )
            return Vo, Fo, {"mode": "plain_qem_cli_fallback", "faces_in": nf, "faces_out": len(Fo), "meta": meta}
        in_obj = work_dir / "plain_in.obj"
        out_obj = work_dir / "plain_out.obj"
        write_obj_fast(in_obj, V, F)
        Vo, Fo, meta = run_fymesher_recipe(cli, QEM_ZERO_CREASE_RECIPE, in_obj, budget, out_obj, work_dir / "plain_rec")
        return Vo, Fo, {"mode": "plain_qem_fallback", "faces_in": nf, "faces_out": len(Fo), "meta": meta}

    alloc = compute_budget_split(V, F, det, budget, cfg, vis_scores)
    vf = vertex_face_lists(nv, F)

    # ---- Step 2.1: Guarded Pre-Snap (budget-aware: never inject artificial snap floor on high-budget 25% runs!)
    budget_ratio = float(budget) / max(float(nf), 1.0)
    do_pre_snap = (budget_ratio <= 0.08) or (not is_noisy and float(cov["planar_area_share"]) >= 0.30 and float(det["flat_dihedral_share"]) >= 0.50)
    pre_targets: dict[int, np.ndarray] = {}
    pre_max_shift = ((0.0045 * diag) if is_noisy else (0.0028 * diag)) if do_pre_snap else 0.0

    # Track vertex primitive ownership for post-snap & weights
    v_plane_set: dict[int, set[int]] = {}
    if has_a and do_pre_snap:
        for pl in det["planes"]:
            pid = pl["id"]
            c_p = np.asarray(pl["c"], dtype=np.float64)
            n_p = np.asarray(pl["n"], dtype=np.float64)
            for vi in pl["interior_vids"]:
                p = V[vi]
                pre_targets[vi] = p - float((p - c_p) @ n_p) * n_p
                v_plane_set.setdefault(vi, set()).add(pid)
            for vi in pl["boundary_vids"]:
                v_plane_set.setdefault(vi, set()).add(pid)
        # Snap plane-plane crease vertices onto exact intersection line (only when already close to sharp crease!)
        for ln in det["curves"]["plane_plane_lines"]:
            lp0 = np.asarray(ln["p0"], dtype=np.float64)
            ldir = np.asarray(ln["dir"], dtype=np.float64)
            for vi in ln["vids"]:
                p = V[vi]
                proj = lp0 + float((p - lp0) @ ldir) * ldir
                if float(np.linalg.norm(proj - p)) <= pre_max_shift:
                    pre_targets[vi] = proj
        # Snap 3-plane corners onto exact triple intersection
        for cn in det["curves"]["corners_3plane"]:
            vi = int(cn["vid"])
            pt = np.asarray(cn["pos"], dtype=np.float64)
            if float(np.linalg.norm(pt - V[vi])) <= 1.2 * pre_max_shift:
                pre_targets[vi] = pt

    if has_b and do_pre_snap:
        for cy in det["cylinders"]:
            c_0 = np.asarray(cy["c"], dtype=np.float64)
            ax = np.asarray(cy["axis"], dtype=np.float64)
            r = float(cy["r"])
            uv = np.unique(F[cy["fids"]])
            for vi in uv:
                vi = int(vi)
                if vi in pre_targets:
                    continue
                d = V[vi] - c_0
                hh = float(d @ ax)
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9:
                    tgt = c_0 + hh * ax + (r / rl) * rad
                    if float(np.linalg.norm(tgt - V[vi])) <= pre_max_shift:
                        pre_targets[vi] = tgt
        for co in det["cones"]:
            c_0 = np.asarray(co["c"], dtype=np.float64)
            ax = np.asarray(co["axis"], dtype=np.float64)
            al, be = float(co["alpha"]), float(co["beta"])
            uv = np.unique(F[co["fids"]])
            for vi in uv:
                vi = int(vi)
                if vi in pre_targets:
                    continue
                d = V[vi] - c_0
                hh = float(d @ ax)
                r_tgt = al * hh + be
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9 and r_tgt > 1e-6:
                    tgt = c_0 + hh * ax + (r_tgt / rl) * rad
                    if float(np.linalg.norm(tgt - V[vi])) <= pre_max_shift:
                        pre_targets[vi] = tgt

    if has_c and do_pre_snap:
        for fl in det["fillets"]:
            c_0 = np.asarray(fl["c"], dtype=np.float64)
            ax = np.asarray(fl["axis"], dtype=np.float64)
            r = float(fl["r"])
            uv = np.unique(F[fl["fids"]])
            for vi in uv:
                vi = int(vi)
                if vi in pre_targets:
                    continue
                d = V[vi] - c_0
                hh = float(d @ ax)
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9:
                    tgt = c_0 + hh * ax + (r / rl) * rad
                    if float(np.linalg.norm(tgt - V[vi])) <= pre_max_shift:
                        pre_targets[vi] = tgt
        for rm in det["curves"]["rim_circles"]:
            cen_c = np.asarray(rm["c"], dtype=np.float64)
            nc = np.asarray(rm["n"], dtype=np.float64)
            r_c = float(rm["r"])
            for vi in rm["vids"]:
                d = V[vi] - cen_c
                d_pl = d - float(d @ nc) * nc
                rl = float(np.linalg.norm(d_pl))
                if rl > 1e-9:
                    tgt = cen_c + (r_c / rl) * d_pl
                    if float(np.linalg.norm(tgt - V[vi])) <= pre_max_shift:
                        pre_targets[vi] = tgt

    V_pre, n_pre_acc, n_pre_rej = guarded_vertex_snap(V, F, pre_targets, max_shift=pre_max_shift, vf=vf)

    # ---- Step 2.2: Assemble face_weights, crease_edges, and prioritized vertex locks
    fw = np.ones(nf, dtype=np.float32)
    crease_edges: set[tuple[int, int]] = set()
    # Prioritized lock candidates: list of (priority_score, vid)
    lock_candidates: list[tuple[float, int]] = []

    if has_a:
        for pl in det["planes"]:
            # Interior faces (all 3 verts strictly interior to plane) collapse FIRST (low weight);
            # rim faces keep full weight 1.0 so corners and crease constraint planes are NEVER weakened!
            if len(pl["interior_fids"]) > 0:
                fw[pl["interior_fids"]] = 0.05
            # Protect boundary curves as crease_edges ONLY on clean meshes (on noisy voxelized meshes,
            # jagged boundary edges of a flat face are smooth bevel transitions, NOT sharp creases!)
            if not is_noisy:
                for li in pl["loops"]:
                    vs = li["vids"]
                    for i in range(len(vs)):
                        u, v = vs[i], vs[(i + 1) % len(vs)]
                        if u != v:
                            crease_edges.add((u, v) if u < v else (v, u))
                    if li["circle"] is None and len(li["corner_vids"]) <= 12:
                        for cv in li["corner_vids"]:
                            lock_candidates.append((5.0 + 10.0 * pl["area_share"], int(cv)))
        for ln in det["curves"]["plane_plane_lines"]:
            for u, v in ln["edges"]:
                crease_edges.add((u, v) if u < v else (v, u))
        for cn in det["curves"]["corners_3plane"]:
            lock_candidates.append((100.0, int(cn["vid"])))

    if has_b and do_pre_snap:
        from pipeline import directed_boundary_loops
        for cy in det["cylinders"]:
            fids = cy["fids"]
            c_0 = np.asarray(cy["c"], dtype=np.float64)
            ax = np.asarray(cy["axis"], dtype=np.float64)
            u_c = np.asarray(cy["u"], dtype=np.float64)
            v_c = np.asarray(cy["v"], dtype=np.float64)
            h0, h1 = float(cy["h0"]), float(cy["h1"])
            length = max(h1 - h0, 1e-9)
            # Encourage axial collapses on middle of cylinder while protecting end rings
            fc_z = (V_pre[F[fids]].mean(axis=1) - c_0) @ ax
            near_end = (np.abs(fc_z - h0) < 0.12 * length) | (np.abs(fc_z - h1) < 0.12 * length)
            fw[fids[~near_end]] = np.minimum(fw[fids[~near_end]], 0.35)
            fw[fids[near_end]] = np.maximum(fw[fids[near_end]], 2.0)

            n_circ = int(alloc["cyl_segs"].get(cy["id"], 12))
            rlab = np.zeros(nf, dtype=np.int8)
            rlab[fids] = 1
            for cyc, closed in directed_boundary_loops(F, rlab, 1):
                if len(cyc) < 6:
                    continue
                for i in range(len(cyc) if closed else len(cyc) - 1):
                    a_i, b_i = int(cyc[i]), int(cyc[(i + 1) % len(cyc)])
                    if a_i != b_i:
                        crease_edges.add((a_i, b_i) if a_i < b_i else (b_i, a_i))
                # If this boundary loop is a near-planar ring at constant z, place evenly-spaced aligned anchors
                P_ring = V_pre[cyc]
                z_ring = (P_ring - c_0) @ ax
                if float(np.std(z_ring)) < 0.03 * diag:
                    anchors = _pick_even_ring_anchors(V_pre, cyc, c_0 + float(np.median(z_ring)) * ax, u_c, v_c, n_circ, closed=closed, phase0=0.0)
                    for av in anchors:
                        lock_candidates.append((25.0 + 10.0 * cy["area_share"], av))

        for co in det["cones"]:
            fids = co["fids"]
            fw[fids] = np.maximum(fw[fids], 1.2)
            c_0 = np.asarray(co["c"], dtype=np.float64)
            ax = np.asarray(co["axis"], dtype=np.float64)
            u_c = np.asarray(co["u"], dtype=np.float64)
            v_c = np.asarray(co["v"], dtype=np.float64)
            n_circ = int(alloc["cone_segs"].get(co["id"], 12))
            rlab = np.zeros(nf, dtype=np.int8)
            rlab[fids] = 1
            for cyc, closed in directed_boundary_loops(F, rlab, 1):
                if closed and len(cyc) >= 6:
                    for i in range(len(cyc)):
                        a_i, b_i = int(cyc[i]), int(cyc[(i + 1) % len(cyc)])
                        crease_edges.add((a_i, b_i) if a_i < b_i else (b_i, a_i))
                    z_ring = (V_pre[cyc] - c_0) @ ax
                    if float(np.std(z_ring)) < 0.03 * diag:
                        anchors = _pick_even_ring_anchors(V_pre, cyc, c_0 + float(np.median(z_ring)) * ax, u_c, v_c, n_circ, closed=True)
                        for av in anchors:
                            lock_candidates.append((20.0 + 10.0 * co["area_share"], av))

        for rv in det["revolves"]:
            fids = rv["fids"]
            c_0 = np.asarray(rv["c"], dtype=np.float64)
            ax = np.asarray(rv["axis"], dtype=np.float64)
            u_c = np.asarray(rv["u"], dtype=np.float64)
            v_c = np.asarray(rv["v"], dtype=np.float64)
            n_circ = int(alloc["rev_segs"].get(rv["id"], 16))
            # Protect outer/inner revolved rim rings and boost revolved profile stations
            fw[fids] = np.maximum(fw[fids], 1.5)
            rlab = np.zeros(nf, dtype=np.int8)
            rlab[fids] = 1
            for cyc, closed in directed_boundary_loops(F, rlab, 1):
                if closed and len(cyc) >= 8:
                    for i in range(len(cyc)):
                        a_i, b_i = int(cyc[i]), int(cyc[(i + 1) % len(cyc)])
                        crease_edges.add((a_i, b_i) if a_i < b_i else (b_i, a_i))
                    z_ring = (V_pre[cyc] - c_0) @ ax
                    if float(np.std(z_ring)) < 0.04 * diag:
                        anchors = _pick_even_ring_anchors(V_pre, cyc, c_0 + float(np.median(z_ring)) * ax, u_c, v_c, n_circ, closed=True)
                        for av in anchors:
                            lock_candidates.append((30.0 + 15.0 * rv["area_share"], av))

    if has_c and do_pre_snap:
        for fl in det["fillets"]:
            fids = fl["fids"]
            fw[fids] = np.maximum(fw[fids], 2.5)
        for u, v in det["curves"]["edges_by_class"].get("fillet-seam", []):
            crease_edges.add((u, v) if u < v else (v, u))
        for rm in det["curves"]["rim_circles"]:
            n_seg = int(alloc["rim_segs"].get(rm["id"], 12))
            cen_c = np.asarray(rm["c"], dtype=np.float64)
            uc = np.asarray(rm["u"], dtype=np.float64)
            vc = np.asarray(rm["v"], dtype=np.float64)
            for u, v in rm["edges"]:
                crease_edges.add((u, v) if u < v else (v, u))
            # Boost 1-ring faces adjacent to rim circle moderately so rim stays intact without starving body
            for vi in rm["vids"]:
                for fi in vf[vi]:
                    fw[fi] = max(float(fw[fi]), 1.8)
            anchors = _pick_even_ring_anchors(V_pre, rm["vids"], cen_c, uc, vc, n_seg, closed=bool(rm["closed"]))
            for av in anchors:
                lock_candidates.append((40.0 + 20.0 * (float(rm["r"]) / diag), av))

    # Deduplicate & budget-cap locked vertices (avoid over-constraining tight budgets!)
    lock_cap = max(0, int(round(cfg.max_lock_ratio * budget)))
    locked = np.zeros(nv, dtype=bool)
    n_locked = 0
    if lock_cap > 0 and lock_candidates:
        # Sort highest priority first, deduplicating by vertex and spatial proximity
        lock_candidates.sort(key=lambda x: (-x[0], x[1]))
        chosen_pts: list[np.ndarray] = []
        min_sep = 0.008 * diag
        for _, vi in lock_candidates:
            if n_locked >= lock_cap:
                break
            if locked[vi]:
                continue
            p = V_pre[vi]
            if chosen_pts and min(float(np.linalg.norm(p - q)) for q in chosen_pts) < min_sep:
                continue
            locked[vi] = True
            chosen_pts.append(p)
            n_locked += 1

    # ---- Step 2.3: Invoke `fymesher decimate --weights` (with stall guard on locks!)
    ce_list = [[u, v] for u, v in sorted(crease_edges)]
    dec_out_path = work_dir / "protected_dec.obj"
    V_out, F_out, dec_meta = run_fymesher_decimate(
        cli, V_pre, F, budget, dec_out_path, work_dir / "qem_pass1",
        face_weights=fw,
        locked=locked if n_locked > 0 else None,
        crease_edges=ce_list if ce_list else None,
        crease_deg=cfg.crease_deg,
        crease_weight=cfg.crease_weight,
    )
    lock_relaxed = False
    # If locks caused a stall > 5% over budget, relax locks while keeping weights + crease_edges + snaps!
    if len(F_out) > int(1.05 * budget) and n_locked > 0:
        V_out2, F_out2, dec_meta2 = run_fymesher_decimate(
            cli, V_pre, F, budget, dec_out_path, work_dir / "qem_pass2_nolock",
            face_weights=fw,
            locked=None,
            crease_edges=ce_list if ce_list else None,
            crease_deg=cfg.crease_deg,
            crease_weight=min(cfg.crease_weight, 1.0),
        )
        if len(F_out2) < len(F_out):
            V_out, F_out, dec_meta = V_out2, F_out2, dec_meta2
            lock_relaxed = True

    # ---- Step 3: Guarded Post-Snap back onto primitives (budget-scaled so high-budget meshes never regress!)
    post_max_shift = ((0.0045 * diag) if is_noisy else (0.0018 * diag)) if (budget_ratio <= 0.08) else (0.0004 * diag)
    post_targets = _compute_post_snap_targets(V_pre, F, V_out, F_out, det, has_a, has_b, has_c)
    V_snapped, n_post_acc, n_post_rej = guarded_vertex_snap(V_out, F_out, post_targets, max_shift=post_max_shift)

    return V_snapped, F_out, {
        "mode": "structure_protected",
        "faces_in": nf,
        "faces_out": len(F_out),
        "active": {"a": has_a, "b": has_b, "c": has_c},
        "eps_rel_diag": alloc["eps_rel_diag"],
        "n_crease_edges": len(ce_list),
        "n_locked": n_locked,
        "lock_relaxed": lock_relaxed,
        "pre_snap": {"accepted": n_pre_acc, "rejected": n_pre_rej},
        "post_snap": {"accepted": n_post_acc, "rejected": n_post_rej},
        "dec_meta": dec_meta.get("stats", {}),
    }


def _compute_post_snap_targets(
    V_in: np.ndarray,
    F_in: np.ndarray,
    V_out: np.ndarray,
    F_out: np.ndarray,
    det: dict[str, Any],
    has_a: bool,
    has_b: bool,
    has_c: bool,
) -> dict[int, np.ndarray]:
    """Match surviving output vertices to detected primitives and compute exact analytic snap positions."""
    if len(V_out) == 0 or len(F_out) == 0:
        return {}
    diag = max(float(det["diag"]), 1e-9)
    h = float(det["h"])
    is_noisy = bool(det["is_noisy"])
    snap_tol = (0.006 * diag) if is_noisy else (0.0025 * diag)

    # Build fast KDTree of input face centroids (with primitive kind & id)
    cen_in = V_in[F_in].mean(axis=1)
    tree_f = cKDTree(cen_in)
    face_kind = det["face_kind"]
    face_pid = det["face_prim_id"]

    # Map each output vertex to its nearest input face + incident output face normals
    fn_out, _ = face_normals_areas(V_out, F_out)
    vf_out = vertex_face_lists(len(V_out), F_out)
    d_near, f_near = tree_f.query(V_out)

    targets: dict[int, np.ndarray] = {}

    # Priority 1: 3-plane corners (highest geometric specificity)
    if has_a and det["curves"]["corners_3plane"]:
        c_pts = np.asarray([c["pos"] for c in det["curves"]["corners_3plane"]], dtype=np.float64)
        c_tree = cKDTree(V_out)
        dc, jc = c_tree.query(c_pts)
        for ci, (dist_c, vo) in enumerate(zip(dc, jc)):
            if float(dist_c) <= snap_tol:
                targets[int(vo)] = c_pts[ci]

    # Priority 2: Rim circles (snap axial + radial onto exact 3D circle, plus gentle angular regularization)
    if has_c and det["curves"]["rim_circles"]:
        for rm in det["curves"]["rim_circles"]:
            cen_c = np.asarray(rm["c"], dtype=np.float64)
            nc = np.asarray(rm["n"], dtype=np.float64)
            uc = np.asarray(rm["u"], dtype=np.float64)
            vc = np.asarray(rm["v"], dtype=np.float64)
            r_c = float(rm["r"])
            ref_pts = V_in[rm["vids"]]
            ref_tree = cKDTree(ref_pts)
            dr, _ = ref_tree.query(V_out)
            cand_vs = np.nonzero(dr <= max(snap_tol, 1.5 * h))[0]
            if len(cand_vs) == 0:
                continue
            # Filter to vertices actually close to the circle curve
            D = V_out[cand_vs] - cen_c
            z_off = D @ nc
            D_pl = D - np.outer(z_off, nc)
            rho = np.linalg.norm(D_pl, axis=1)
            circ_err = np.hypot(rho - r_c, z_off)
            good = cand_vs[circ_err <= snap_tol]
            if len(good) == 0:
                continue
            # Snap radially & axially onto exact circle
            for vo in good:
                vo = int(vo)
                if vo in targets:
                    continue
                d = V_out[vo] - cen_c
                d_pl = d - float(d @ nc) * nc
                rl = float(np.linalg.norm(d_pl))
                if rl > 1e-9:
                    targets[vo] = cen_c + (r_c / rl) * d_pl
            # Gentle angular regularization on closed rims with >= 6 vertices (improves segment regularity!)
            if rm["closed"] and len(good) >= 6:
                P_g = np.asarray([targets.get(int(vo), V_out[int(vo)]) for vo in good], dtype=np.float64)
                th = np.arctan2((P_g - cen_c) @ vc, (P_g - cen_c) @ uc)
                order = np.argsort(th)
                th_s = th[order]
                k = len(order)
                # Shift each vertex 40% toward midpoint of its two circular neighbors (keeps seam connectivity intact!)
                for idx in range(k):
                    vo = int(good[int(order[idx])])
                    th_prev = float(th_s[(idx - 1) % k])
                    th_cur = float(th_s[idx])
                    th_next = float(th_s[(idx + 1) % k])
                    # Unwrap neighbors relative to th_cur
                    dp = math.atan2(math.sin(th_prev - th_cur), math.cos(th_prev - th_cur))
                    dn = math.atan2(math.sin(th_next - th_cur), math.cos(th_next - th_cur))
                    d_mid = 0.5 * (dp + dn)
                    # Only regularize small shifts (<= 0.18 of local angular step)
                    step_ang = 0.5 * (abs(dp) + abs(dn))
                    shift_ang = max(-0.22 * step_ang, min(0.22 * step_ang, 0.45 * d_mid))
                    th_new = th_cur + shift_ang
                    cand_pt = cen_c + r_c * (math.cos(th_new) * uc + math.sin(th_new) * vc)
                    if float(np.linalg.norm(cand_pt - V_out[vo])) <= snap_tol:
                        targets[vo] = cand_pt

    # Priority 3: Plane-plane crease lines
    if has_a and det["curves"]["plane_plane_lines"]:
        for ln in det["curves"]["plane_plane_lines"]:
            lp0 = np.asarray(ln["p0"], dtype=np.float64)
            ldir = np.asarray(ln["dir"], dtype=np.float64)
            pa = np.asarray(ln["a"], dtype=np.float64)
            pb = np.asarray(ln["b"], dtype=np.float64)
            ta = float((pa - lp0) @ ldir)
            tb = float((pb - lp0) @ ldir)
            tmin, tmax = min(ta, tb), max(ta, tb)
            ref_tree = cKDTree(V_in[ln["vids"]])
            dl, _ = ref_tree.query(V_out)
            cand_vs = np.nonzero(dl <= max(snap_tol, 1.5 * h))[0]
            for vo in cand_vs:
                vo = int(vo)
                if vo in targets:
                    continue
                p = V_out[vo]
                t = float((p - lp0) @ ldir)
                if t < tmin - 0.01 * diag or t > tmax + 0.01 * diag:
                    continue
                proj = lp0 + t * ldir
                if float(np.linalg.norm(proj - p)) <= snap_tol:
                    targets[vo] = proj

    # Priority 4: Planar regions (make flat regions mathematically flat!)
    if has_a and det["planes"]:
        planes_by_id = {pl["id"]: pl for pl in det["planes"]}
        for vo in range(len(V_out)):
            if vo in targets:
                continue
            fi_in = int(f_near[vo])
            if face_kind[fi_in] != 1 or float(d_near[vo]) > max(0.025 * diag, 4.0 * h):
                continue
            pl = planes_by_id[int(face_pid[fi_in])]
            c_p = np.asarray(pl["c"], dtype=np.float64)
            n_p = np.asarray(pl["n"], dtype=np.float64)
            dist_p = float((V_out[vo] - c_p) @ n_p)
            if abs(dist_p) > snap_tol:
                continue
            fids_v = vf_out[vo]
            if not fids_v:
                continue
            aligned = sum(1 for fi in fids_v if abs(float(fn_out[fi] @ n_p)) >= 0.94)
            if aligned == len(fids_v):
                targets[vo] = V_out[vo] - dist_p * n_p
            elif aligned >= 1:
                # Check if vertex sits on the intersection of 2 or 3 planar regions in the output mesh!
                adj_pids = set()
                for fi in fids_v:
                    f_cen = V_out[F_out[fi]].mean(axis=0)
                    _, jf = tree_f.query(f_cen)
                    if face_kind[int(jf)] == 1:
                        adj_pids.add(int(face_pid[int(jf)]))
                if len(adj_pids) == 2:
                    p1, p2 = sorted(adj_pids)
                    from detect import _plane_plane_line
                    ln = _plane_plane_line(
                        np.asarray(planes_by_id[p1]["c"]), np.asarray(planes_by_id[p1]["n"]),
                        np.asarray(planes_by_id[p2]["c"]), np.asarray(planes_by_id[p2]["n"]),
                    )
                    if ln is not None:
                        lp0, ldir = ln
                        proj = lp0 + float((V_out[vo] - lp0) @ ldir) * ldir
                        if float(np.linalg.norm(proj - V_out[vo])) <= snap_tol:
                            targets[vo] = proj
                elif len(adj_pids) >= 3:
                    plist = sorted(adj_pids)[:3]
                    from detect import _three_plane_corner
                    pt = _three_plane_corner(
                        np.asarray(planes_by_id[plist[0]]["c"]), np.asarray(planes_by_id[plist[0]]["n"]),
                        np.asarray(planes_by_id[plist[1]]["c"]), np.asarray(planes_by_id[plist[1]]["n"]),
                        np.asarray(planes_by_id[plist[2]]["c"]), np.asarray(planes_by_id[plist[2]]["n"]),
                    )
                    if pt is not None and float(np.linalg.norm(pt - V_out[vo])) <= 1.2 * snap_tol:
                        targets[vo] = pt

    # Priority 5: Cylinders, cones, revolves, fillets (radial snap + planar end-ring axial snap!)
    if has_b or has_c:
        cyl_map = {c["id"]: c for c in det["cylinders"]} if has_b else {}
        fil_map = {c["id"]: c for c in det["fillets"]} if has_c else {}
        cone_map = {c["id"]: c for c in det["cones"]} if has_b else {}
        rev_map = {r["id"]: r for r in det["revolves"]} if has_b else {}

        for vo in range(len(V_out)):
            if vo in targets:
                continue
            fi_in = int(f_near[vo])
            fk = int(face_kind[fi_in])
            pid = int(face_pid[fi_in])
            if float(d_near[vo]) > max(0.025 * diag, 4.0 * h):
                continue
            if fk == 2 and pid in cyl_map:
                cy = cyl_map[pid]
                c_0, ax, r = np.asarray(cy["c"]), np.asarray(cy["axis"]), float(cy["r"])
                d = V_out[vo] - c_0
                hh = float(d @ ax)
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9 and abs(rl - r) <= snap_tol:
                    # Also snap ring plane if vertex sits near end z = h0 or h1
                    h0, h1 = float(cy["h0"]), float(cy["h1"])
                    if abs(hh - h0) <= snap_tol:
                        hh = h0
                    elif abs(hh - h1) <= snap_tol:
                        hh = h1
                    targets[vo] = c_0 + hh * ax + (r / rl) * rad
            elif fk == 6 and pid in fil_map:
                fl = fil_map[pid]
                c_0, ax, r = np.asarray(fl["c"]), np.asarray(fl["axis"]), float(fl["r"])
                d = V_out[vo] - c_0
                hh = float(d @ ax)
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9 and abs(rl - r) <= snap_tol:
                    targets[vo] = c_0 + hh * ax + (r / rl) * rad
            elif fk == 3 and pid in cone_map:
                co = cone_map[pid]
                c_0, ax = np.asarray(co["c"]), np.asarray(co["axis"])
                d = V_out[vo] - c_0
                hh = float(d @ ax)
                r_tgt = float(co["alpha"]) * hh + float(co["beta"])
                rad = d - hh * ax
                rl = float(np.linalg.norm(rad))
                if rl > 1e-9 and r_tgt > 1e-6 and abs(rl - r_tgt) <= snap_tol:
                    targets[vo] = c_0 + hh * ax + (r_tgt / rl) * rad
            elif fk == 5 and pid in rev_map:
                rv = rev_map[pid]
                c_0, ax = np.asarray(rv["c"]), np.asarray(rv["axis"])
                prof = np.asarray(rv["profile_zr"], dtype=np.float64)
                d = V_out[vo] - c_0
                hh = float(d @ ax)
                if prof[0, 0] - snap_tol <= hh <= prof[-1, 0] + snap_tol:
                    r_tgt = float(np.interp(hh, prof[:, 0], prof[:, 1]))
                    rad = d - hh * ax
                    rl = float(np.linalg.norm(rad))
                    if rl > 1e-9 and r_tgt > 1e-6 and abs(rl - r_tgt) <= snap_tol:
                        # Snap z to nearest profile breakpoint ring if within snap_tol
                        dz = np.abs(prof[:, 0] - hh)
                        bi = int(np.argmin(dz))
                        if float(dz[bi]) <= 0.6 * snap_tol:
                            hh = float(prof[bi, 0])
                            r_tgt = float(prof[bi, 1])
                        targets[vo] = c_0 + hh * ax + (r_tgt / rl) * rad

    return targets


# ---------------------------------------------------------------- Master policy runner (handles d -> e -> a,b,c,f,g)

def run_protected_decimation(
    cli: Path,
    V: np.ndarray,
    F: np.ndarray,
    budget: int,
    cfg: PolicyConfig,
    work_dir: Path,
    *,
    vis_scores: np.ndarray | None = None,
    det: dict[str, Any] | None = None,
    enable_rings: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Execute full structure-protected decimation pipeline `(a)–(g)` and return `(V_out, F_out, report)`."""
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    nf = len(F)
    budget = max(4, int(budget))

    if nf <= budget:
        return V.copy(), F.copy(), {"mode": "under_budget", "faces_in": nf, "faces_out": nf, "wall_s": 0.0}

    # Plain baseline preset (no policies enabled)
    if not (cfg.use_planar or cfg.use_cyl_revolve or cfg.use_rims_fillets or cfg.use_symmetry or cfg.use_repeat):
        if cfg.use_cli_plain:
            out_obj = work_dir / "plain_out.obj"
            Vo, Fo, meta = run_fymesher_decimate(
                cli, V, F, budget, out_obj, work_dir / "plain_cli",
                crease_deg=cfg.crease_deg, crease_weight=cfg.crease_weight,
            )
            return Vo, Fo, {
                "mode": "plain_qem_cli",
                "policies": asdict(cfg),
                "faces_in": nf,
                "faces_out": len(Fo),
                "wall_s": round(time.monotonic() - t0, 3),
                "meta": meta,
            }
        in_obj = work_dir / "plain_in.obj"
        out_obj = work_dir / "plain_out.obj"
        write_obj_fast(in_obj, V, F)
        Vo, Fo, meta = run_fymesher_recipe(cli, QEM_ZERO_CREASE_RECIPE, in_obj, budget, out_obj, work_dir / "plain_rec")
        return Vo, Fo, {
            "mode": "plain_qem_zero_crease",
            "policies": asdict(cfg),
            "faces_in": nf,
            "faces_out": len(Fo),
            "wall_s": round(time.monotonic() - t0, 3),
            "meta": meta,
        }

    # Step 1: Detect partial structure if not precomputed
    if det is None:
        det = detect_structure(
            V, F, vis_scores=vis_scores,
            enable_symmetry=cfg.use_symmetry,
            enable_repeat=cfg.use_repeat,
            enable_rings=enable_rings,
        )

    # ---- Policy (d): Global Symmetry — clip one half, recurse on half at budget // 2, exact mirror!
    if cfg.use_symmetry and det["symmetry_planes"]:
        sym = det["symmetry_planes"][0]
        p0 = np.asarray(sym["point"], dtype=np.float64)
        n_s = np.asarray(sym["normal"], dtype=np.float64)
        V_half, F_half, _ = clip_mesh_halfspace(V, F, p0, n_s)
        if len(F_half) >= 4:
            half_budget = max(4, budget // 2)
            # Run remaining policies (a, b, c, e, f, g) on the half-mesh
            sub_cfg = PolicyConfig(
                use_planar=cfg.use_planar,
                use_cyl_revolve=cfg.use_cyl_revolve,
                use_rims_fillets=cfg.use_rims_fillets,
                use_symmetry=False,
                use_repeat=cfg.use_repeat,
                use_budget_split=cfg.use_budget_split,
                crease_weight=cfg.crease_weight,
                crease_deg=cfg.crease_deg,
                max_lock_ratio=cfg.max_lock_ratio,
                use_cli_plain=cfg.use_cli_plain,
            )
            if sub_cfg.use_planar or sub_cfg.use_cyl_revolve or sub_cfg.use_rims_fillets or sub_cfg.use_repeat:
                det_h = detect_structure(
                    V_half, F_half, vis_scores=None,
                    enable_symmetry=False,
                    enable_repeat=sub_cfg.use_repeat,
                    enable_rings=False,
                )
            else:
                det_h = None
            Vh_out, Fh_out, sub_rep = run_protected_decimation(
                cli, V_half, F_half, half_budget, sub_cfg, work_dir / "sym_half",
                vis_scores=None, det=det_h,
            )
            V_mir, F_mir = mirror_and_weld_half(Vh_out, Fh_out, p0, n_s)
            return V_mir, F_mir, {
                "mode": "symmetry_half_mirror",
                "policies": asdict(cfg),
                "symmetry_plane": sym,
                "half_faces_in": len(F_half),
                "half_faces_out": len(Fh_out),
                "faces_in": nf,
                "faces_out": len(F_mir),
                "sub_report": sub_rep,
                "structure": summary_json_safe(det),
                "wall_s": round(time.monotonic() - t0, 3),
            }

    # ---- Policy (e): Congruent Repeated Parts — decimate 1 prototype per group, re-instance, decimate remainder!
    if cfg.use_repeat and det["repetitions"]:
        comp_labels = det["comp_labels"]
        alloc = compute_budget_split(V, F, det, budget, cfg, vis_scores)
        rep_groups = det["repetitions"]

        # Map repeated faces & compute remainder faces
        rep_mask = np.zeros(nf, dtype=bool)
        for g in rep_groups:
            for inst in g["instances"]:
                rep_mask |= (comp_labels == int(inst["comp"]))
        rem_mask = ~rep_mask
        has_rem = bool(rem_mask.any())

        # Compute clean prototype budgets ensuring remainder isn't starved
        _, area = face_normals_areas(V, F)
        vis_arr = vis_scores if (vis_scores is not None and len(vis_scores) == nf) else np.ones(nf, dtype=np.float32)
        rem_vis_area = float(area[rem_mask][vis_arr[rem_mask] >= 0.05].sum()) if has_rem else 0.0
        tot_vis_area = float(area[vis_arr >= 0.05].sum())
        rem_vis_share = rem_vis_area / max(tot_vis_area, 1e-12)
        # Guarantee remainder keeps at least 80% of its visible-area share of budget
        max_rep_budget = int(round(budget * (1.0 - 0.80 * rem_vis_share))) if has_rem else budget
        max_rep_budget = max(0, min(budget - (4 if has_rem else 0), max_rep_budget))

        # Select groups that fit cleanly inside max_rep_budget (largest visible area first)
        proto_budgets: dict[int, int] = {}
        active_groups = []
        used_rep_tris = 0
        for g in sorted(rep_groups, key=lambda x: -float(x.get("group_vis_area", 0.0))):
            k_c = int(g["count"])
            b_p = int(alloc["rep_proto_budgets"].get(g["group_id"], max(4, g["input_tris_per_copy"] // 10)))
            if used_rep_tris + k_c * 4 > max_rep_budget:
                continue
            b_p = min(b_p, max(4, (max_rep_budget - used_rep_tris) // k_c))
            proto_budgets[g["group_id"]] = b_p
            active_groups.append(g)
            used_rep_tris += k_c * b_p

        if active_groups:
            # Update actual rep_mask to only active_groups so un-instanced groups stay in remainder
            active_rep_mask = np.zeros(nf, dtype=bool)
            for g in active_groups:
                for inst in g["instances"]:
                    active_rep_mask |= (comp_labels == int(inst["comp"]))
            rem_mask = ~active_rep_mask

            out_V_parts: list[np.ndarray] = []
            out_F_parts: list[np.ndarray] = []
            v_off = 0
            inst_tris_actual = 0
            group_reports = []

            sub_cfg = PolicyConfig(
                use_planar=cfg.use_planar,
                use_cyl_revolve=cfg.use_cyl_revolve,
                use_rims_fillets=cfg.use_rims_fillets,
                use_symmetry=False,
                use_repeat=False,
                use_budget_split=cfg.use_budget_split,
                crease_weight=cfg.crease_weight,
                crease_deg=cfg.crease_deg,
                max_lock_ratio=cfg.max_lock_ratio,
                use_cli_plain=cfg.use_cli_plain,
            )

            for g in active_groups:
                gid = int(g["group_id"])
                proto_cid = int(g["proto_comp"])
                Vp, Fp = W.extract_submesh(V, F, comp_labels == proto_cid)
                Vp, Fp, _ = weld_exact_ordered(Vp, Fp)
                b_p = proto_budgets[gid]
                if len(Fp) <= b_p:
                    Vp_dec, Fp_dec = Vp, Fp
                elif sub_cfg.use_planar or sub_cfg.use_cyl_revolve or sub_cfg.use_rims_fillets:
                    det_p = detect_structure(Vp, Fp, enable_symmetry=False, enable_repeat=False)
                    Vp_dec, Fp_dec, _ = _decimate_single_mesh_protected(
                        cli, Vp, Fp, det_p, b_p, sub_cfg, work_dir / f"rep_g{gid}",
                    )
                else:
                    p_out = work_dir / f"rep_g{gid}_out.obj"
                    if cfg.use_cli_plain:
                        Vp_dec, Fp_dec, _ = run_fymesher_decimate(
                            cli, Vp, Fp, b_p, p_out, work_dir / f"rep_g{gid}_cli",
                            crease_deg=cfg.crease_deg, crease_weight=cfg.crease_weight,
                        )
                    else:
                        p_in = work_dir / f"rep_g{gid}_in.obj"
                        write_obj_fast(p_in, Vp, Fp)
                        Vp_dec, Fp_dec, _ = run_fymesher_recipe(
                            cli, QEM_ZERO_CREASE_RECIPE, p_in, b_p, p_out, work_dir / f"rep_g{gid}_rec",
                        )

                # Re-instance exact prototype topology across all copies
                for inst in g["instances"]:
                    T = np.asarray(inst["T"], dtype=np.float64)
                    Vt = Vp_dec @ T[:3, :3].T + T[:3, 3]
                    Ft = Fp_dec[:, [0, 2, 1]] if float(inst["det"]) < 0 else Fp_dec
                    out_V_parts.append(Vt)
                    out_F_parts.append(Ft + v_off)
                    v_off += len(Vt)
                    inst_tris_actual += len(Ft)

                group_reports.append({
                    "group_id": gid,
                    "count": g["count"],
                    "proto_in": len(Fp),
                    "proto_budget": b_p,
                    "proto_out": len(Fp_dec),
                })

            # Decimate remainder with remaining budget
            rem_rep: dict[str, Any] = {}
            if np.any(rem_mask):
                Vr, Fr = W.extract_submesh(V, F, rem_mask)
                vis_r = vis_arr[rem_mask]
                Vr, Fr, vis_r = weld_exact_ordered(Vr, Fr, vis_r)
                b_rem = max(4, budget - inst_tris_actual)
                if len(Fr) <= b_rem:
                    Vr_dec, Fr_dec = Vr, Fr
                    rem_rep = {"mode": "under_budget", "faces_out": len(Fr)}
                elif sub_cfg.use_planar or sub_cfg.use_cyl_revolve or sub_cfg.use_rims_fillets:
                    det_r = detect_structure(Vr, Fr, vis_scores=vis_r, enable_symmetry=False, enable_repeat=False)
                    Vr_dec, Fr_dec, rem_rep = _decimate_single_mesh_protected(
                        cli, Vr, Fr, det_r, b_rem, sub_cfg, work_dir / "rep_rem", vis_scores=vis_r,
                    )
                else:
                    r_out = work_dir / "rep_rem_out.obj"
                    if cfg.use_cli_plain:
                        Vr_dec, Fr_dec, rem_rep = run_fymesher_decimate(
                            cli, Vr, Fr, b_rem, r_out, work_dir / "rep_rem_cli",
                            crease_deg=cfg.crease_deg, crease_weight=cfg.crease_weight,
                        )
                    else:
                        r_in = work_dir / "rep_rem_in.obj"
                        write_obj_fast(r_in, Vr, Fr)
                        Vr_dec, Fr_dec, rem_rep = run_fymesher_recipe(
                            cli, QEM_ZERO_CREASE_RECIPE, r_in, b_rem, r_out, work_dir / "rep_rem_rec",
                        )
                out_V_parts.append(Vr_dec)
                out_F_parts.append(Fr_dec + v_off)

            V_comb = np.vstack(out_V_parts)
            F_comb = np.vstack(out_F_parts)
            V_out, F_out, _ = weld_exact_ordered(V_comb, F_comb)
            return V_out, F_out, {
                "mode": "repeat_instanced_plus_remainder",
                "policies": asdict(cfg),
                "faces_in": nf,
                "faces_out": len(F_out),
                "instanced_groups": group_reports,
                "instanced_tris": inst_tris_actual,
                "remainder_report": rem_rep,
                "structure": summary_json_safe(det),
                "wall_s": round(time.monotonic() - t0, 3),
            }

    # ---- Direct single-mesh protected decimation (a, b, c, f, g)
    V_out, F_out, sub_rep = _decimate_single_mesh_protected(
        cli, V, F, det, budget, cfg, work_dir / "direct", vis_scores=vis_scores,
    )
    sub_rep["policies"] = asdict(cfg)
    sub_rep["structure"] = summary_json_safe(det)
    sub_rep["wall_s"] = round(time.monotonic() - t0, 3)
    return V_out, F_out, sub_rep
