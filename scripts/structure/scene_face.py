"""FYM-FS8 step 1: the recognised face DRAWN with its own topology in the scene union (run.py --split parts; opt-in).

FS6 recognised the head (template term accepted) but cooked its open surface with the residual: no loops. Here, per
level, after the exact union of the terms + the voxel residual:

1. patch: the template's finest LOD (the artist's quads with its loops), cut to the inner face (the 'mask': convex
   hull of the eye / mouth / nose (+ jaw at the top level) feature points in their plane, grown by MASK_MARGIN x the
   mean eye / mouth radius), then reduced to the level's face share by POLY-CHORD COLLAPSE (terms/chord_lod.py;
   Daniels et al. 2008) keeping >= 2 closed quad loops around each eye and the mouth (TOPOLOGY_BY_PURPOSE
   JOINT_ORBITAL_CONCENTRIC_LOOPS) and, at the top level, the nose / jaw strokes on edges;
2. cut + join: the union's surface under the patch is cut out and the patch is welded to the cut by FS4's conformal
   seam join (scripts/spikes/template/stitch.py `stitch_partial_template`: explained-region cut along the patch
   boundary with a corridor, cyclic minimum-perimeter DP zipper between the patch loop and the cut loop; seam
   triangles paired into quads). The zipper IS the loop-reduction transition between two loops of different edge
   counts: where the cut loop has k edges for one patch edge it emits a fan of k triangles (the 1-to-k / 'k-to-1'
   transition of docs/research/TOPOLOGY_RULES_v01.md), paired into quads where convex;
3. the patch's own openings (eye sockets, mouth slit: the template is an open mask) are closed by a centre fan whose
   triangles are paired into quads (the 'grid fill' of a hole: one pole of valence n/2), the centre projected onto the
   union surface it replaces;
4. checks: watertight (0 boundary, 0 non-manifold edges after the exact weld), consistently oriented; any failure ->
   the level keeps the plain union (stated in the level report).

Level rule (FYM-FS8 brief): budget >= FULL_MIN_BUDGET: eyes, mouth, nose AND jaw in the mask, strokes protected;
budget >= FACE_MIN_BUDGET: eyes + mouth (+ nose) loops; below: no face patch (the head stays planes / voxel).
"""
from __future__ import annotations

from typing import Any

import numpy as np

FACE_MIN_BUDGET = 1000        # below: the face is planes (no patch)
FULL_MIN_BUDGET = 4000        # from here the jaw joins the mask and the nose / jaw strokes are protected
FACE_DENSITY = 4.0            # the face gets this x its area share of the budget (a face carries more detail)
FACE_MAX_SHARE = 0.30         # ... but at most this share of the level budget
MASK_MARGIN = 1.0             # mask hull grown by this x the mean eye / mouth radius
MASK_MARGIN_FULL = 1.0
BURIED_H = 2.0                # patch quads inside (or within 2 h of) a solid term's surface are hidden: dropped
FOLD_MIN_DOT = 0.5            # quad rings at an opening whose mean normal is off the input's by more than acos(0.5)
                              # are folds (inner eyelids / lips): dropped ring by ring
OPENING_MAX_LAYERS = 12
SNAP_TO_INPUT = False         # the reduced patch's vertices are moved to the closest input point
FOLD_QUAD_DOT = 0.3           # elsewhere: quads off the input normal by more than acos(0.3) ...
FOLD_MIN_QUADS = 6            # ... in runs of >= 6 quads are folds (nostril pockets, ear backs): dropped
SPARE_EYE_K = 2.0             # ... except within 2 radii of an eye centre ...
SPARE_MOUTH_K = 1.3           # ... or 1.3 radii of the mouth centre (their loop rings)
STITCH_SUPPORT_ALL = 10.0     # the patch is already the supported face: the stitch keeps every patch quad (its support
                              # test uses the nearest input VERTEX, which a coarse union level has far apart)
REFINE_ITERS = 8              # union triangles near the patch are split (bounded rounds) ...
REFINE_EDGE_K = 2.0           # ... until their edges are <= this x the patch's median edge
REFINE_RADIUS_K = 1.5         # ... within this x that edge of the patch


def _features(em) -> list[dict[str, Any]]:
    return [dict(f) for f in em.features]


def face_patch(t: dict[str, Any], budget: int | None, share: float, log=None, ref=None, buried=None
               ) -> dict[str, Any] | None:
    """The reduced face patch for one level: {'V', 'Q', 'report'}; None below FACE_MIN_BUDGET or when the loops
    cannot be kept inside FACE_MAX_SHARE of the budget (reported through the 'why' key of an empty dict)."""
    import terms as T
    from terms import chord_lod as CL
    from terms.template import TemplateTerm, compact, project_onto, quads_to_tris
    if budget is None or budget < FACE_MIN_BUDGET:
        return {"why": f"level {budget}: under {FACE_MIN_BUDGET} the face is planes (no patch)"}
    full = budget >= FULL_MIN_BUDGET
    fam = TemplateTerm()
    fine = len(t["params"]["lod_tris"]) - 1
    em = fam.emit(t["params"], T.Level("face", None, 1.0), force_lod=fine)
    feats = _features(em)
    names = [f["name"] for f in feats]
    use = [f for f in feats if f["closed"] or f["name"].startswith("nose") or (full and f["name"] == "jaw")]
    km = CL.feature_mask_quads(em.V, em.quads, use, MASK_MARGIN_FULL if full else MASK_MARGIN)
    n_mask = int(km.sum())
    if ref is not None:      # folds turned away from the input (inner lids / lips, ear backs): double walls once closed
        km, layers = CL.trim_opening_layers(em.V, em.quads, km, ref[0], ref[1], FOLD_MIN_DOT, OPENING_MAX_LAYERS)
    else:
        layers = []
    n_open = int(km.sum())
    if ref is not None:      # other folds (nostril pockets, ear backs) in runs of >= FOLD_MIN_QUADS quads, sparing
        # the loop rings around the eyes / mouth (whole rings were trimmed above)
        Pc = em.V[em.quads].mean(1)
        spare = np.zeros(len(em.quads), bool)
        for f in feats:
            if f["closed"]:
                P = np.asarray(f["points"], float)
                c = P.mean(0)
                r = float(np.linalg.norm(P - c, axis=1).mean())
                k = SPARE_EYE_K if f["name"].startswith("eye") else SPARE_MOUTH_K
                spare |= np.linalg.norm(Pc - c, axis=1) <= k * r
        km = CL.trim_folds(em.V, em.quads, km, ref[0], ref[1], FOLD_QUAD_DOT, FOLD_MIN_QUADS, spare)
    n_fold = int(km.sum())
    if buried is not None:   # template quads under another term's surface (where the head enters the cube): hidden
        Pc = em.V[em.quads].mean(1)
        km = km & ~buried(Pc)
        from terms.template import _largest_quad_component
        km = _largest_quad_component(em.quads, km)
    Vq, Qq, remap = compact(em.V, em.quads[km])
    pin = np.full(len(Vq), -1, np.int64)
    prot, strokes = [], []
    for i, f in enumerate(feats):
        ids = np.asarray(f["ring"] if f.get("ring") else f["ids"], np.int64)
        ids = remap[ids] if len(ids) else ids
        ids = ids[ids >= 0]
        pin[ids] = i
        P = np.asarray(f["points"], float)
        if f["closed"]:
            c = P.mean(0)
            prot.append({"name": f["name"], "centre": c, "radius": float(np.linalg.norm(P - c, axis=1).mean())})
        elif full and f in use and len(ids) >= 2:
            strokes.append({"name": f["name"], "points": Vq[ids]})
    Vr, Fr = em.V.copy(), quads_to_tris(em.quads)
    target_tris = int(min(FACE_MAX_SHARE * budget, FACE_DENSITY * share * budget))
    V, Q, rep = CL.reduce_keep_loops(Vq, Qq, max(8, target_tris // 2), prot,
                                     lambda P: project_onto(P, Vr, Fr, np.inf), pinned=pin, strokes=strokes)
    rep.update(mask_quads=n_mask, after_opening_trim=n_open, opening_layers_dropped=layers,
               after_fold_trim=n_fold, after_buried_trim=int(km.sum()), fine_quads=int(len(em.quads)), features=names, full=full,
               target_tris=target_tris, mask_features=[f["name"] for f in use])
    if ref is not None and SNAP_TO_INPUT:
        # the reduced patch snapped onto the input skin (closest point): the template's sockets are deeper than the
        # input's (its eyes / mouth are skinned over), which leaves the rims folding inwards back to back
        V = project_onto(V, np.asarray(ref[0], float), np.asarray(ref[1], np.int64), np.inf)
        rep["snapped_to_input"] = True
    if 2 * len(Q) > FACE_MAX_SHARE * budget:
        return {"why": f"face patch floor {2 * len(Q)} tris > {FACE_MAX_SHARE} x budget {budget}", "report": rep}
    if log:
        log(f"face patch {budget}: {len(Q)} quads (mask {int(km.sum())} of {len(em.quads)}), loops {rep['loops_after']}")
    feat_out = []
    for f in feats:
        P = np.asarray(f["points"], float)
        feat_out.append({"name": f["name"], "closed": bool(f["closed"]), "points": P,
                         "centre": P.mean(0), "radius": float(np.linalg.norm(P - P.mean(0), axis=1).mean())})
    scale = float(t["params"].get("report", {}).get("metrics", {}).get("scale_tpl", 1.0))
    return {"V": V, "Q": Q, "report": rep, "features": feat_out, "scale": scale}


def refine_near(V: np.ndarray, F: np.ndarray, I: np.ndarray, P: np.ndarray, radius: float, lmax: float,
                iters: int = REFINE_ITERS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conforming edge-split refinement (red-green templates: 1 / 2 / 3 split edges -> 2 / 3 / 4 triangles; no
    T-junctions because a split edge is split in both its triangles) of the triangles near the points P (within
    `radius`) until their edges are <= lmax: a coarse union level has triangles larger than the patch, which the
    stitch's cut test (triangle centroid near the patch) cannot cut cleanly. Geometry is unchanged (midpoints on the
    flat triangles). Bounded by `iters` rounds. Triangles keep their face id."""
    from scipy.spatial import cKDTree
    tr = cKDTree(np.asarray(P, float))
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    I = np.asarray(I, np.int64)
    for _ in range(iters):
        E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        ue, inv = np.unique(E, axis=0, return_inverse=True)
        inv = inv.reshape(3, -1).T                       # per triangle: edge ids of (a,b), (b,c), (c,a)
        ln = np.linalg.norm(V[ue[:, 0]] - V[ue[:, 1]], axis=1)
        mid = 0.5 * (V[ue[:, 0]] + V[ue[:, 1]])
        d = tr.query(mid)[0]
        mark = (ln > lmax) & (d <= radius + 0.5 * ln)
        if not mark.any():
            break
        mid_id = np.full(len(ue), -1, np.int64)
        mid_id[mark] = len(V) + np.arange(int(mark.sum()))
        V = np.vstack([V, mid[mark]])
        nF, nI = [], []
        for t in range(len(F)):
            a, b, c = F[t].tolist()
            m = [int(mid_id[inv[t, 0]]), int(mid_id[inv[t, 1]]), int(mid_id[inv[t, 2]])]
            k = sum(x >= 0 for x in m)
            if k == 0:
                tris = [[a, b, c]]
            elif k == 3:
                m0, m1, m2 = m
                tris = [[a, m0, m2], [m0, b, m1], [m2, m1, c], [m0, m1, m2]]
            else:
                vs = [a, b, c]
                if k == 1:
                    r = [i for i in range(3) if m[i] >= 0][0]          # rotate: split edge = e0
                    a_, b_, c_ = vs[r], vs[(r + 1) % 3], vs[(r + 2) % 3]
                    m0 = m[r]
                    tris = [[a_, m0, c_], [m0, b_, c_]]
                else:
                    u = [i for i in range(3) if m[i] < 0][0]           # rotate: unsplit edge = e2
                    r = (u + 1) % 3
                    a_, b_, c_ = vs[r], vs[(r + 1) % 3], vs[(r + 2) % 3]
                    m0, m1 = m[r], m[(r + 1) % 3]
                    tris = [[m0, b_, m1], [a_, m0, m1], [a_, m1, c_]]
            nF += tris
            nI += [int(I[t])] * len(tris)
        F = np.asarray(nF, np.int64)
        I = np.asarray(nI, np.int64)
    return V, F, I


def _ekey(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _key(P: np.ndarray, step: float) -> list[bytes]:
    q = np.round(np.asarray(P, float) / step).astype(np.int64)
    return [r.tobytes() for r in q]


def fill_holes_quads(V: np.ndarray, faces: list[list[int]], ref_V: np.ndarray, ref_F: np.ndarray,
                     max_loop: int = 400, project: bool = False) -> tuple[np.ndarray, list[list[int]], int]:
    """Close every boundary loop by a centre fan paired into quads (grid fill with one pole); the centre is the loop's
    mean (a flat cap: the rim of an eye / mouth opening folds inwards, a centre projected onto the skin behind it
    would fold the cap back onto the rim); `project`: the centre projected onto the reference surface instead."""
    from terms._spikes import load
    from terms.template import project_onto
    st = load("template", ("stitch",))["stitch"]
    loops = st._directed_boundary_loops(faces)
    V = np.asarray(V, float)
    newV = []
    out = list(faces)
    n = 0
    for lp in loops:
        if len(lp) < 3 or len(lp) > max_loop:
            continue
        c = V[lp].mean(0)
        if project:
            c = project_onto(c[None], ref_V, ref_F, np.inf)[0]
        ci = len(V) + len(newV)
        newV.append(c)
        m = len(lp)
        # boundary half-edge a -> b has the mesh on its left: the fill uses b -> a; consecutive fan triangles
        # (lp[i+1], lp[i], c) + (lp[i+2], lp[i+1], c) pair into the quad (lp[i+2], lp[i+1], lp[i], c)
        for i in range(0, m - 1 if m % 2 else m, 2):
            out.append([ci, lp[(i + 2) % m], lp[i + 1], lp[i]])   # centre first: its diagonal is new
        if m % 2:
            out.append([ci, lp[0], lp[m - 1]])
        n += 1
    if newV:
        V = np.vstack([V, np.asarray(newV)])
    return V, out, n


def oriented_ok(faces: list[list[int]]) -> bool:
    """Every directed edge used at most once (a consistently oriented 2-manifold)."""
    seen = set()
    for f in faces:
        m = len(f)
        for k in range(m):
            e = (int(f[k]), int(f[(k + 1) % m]))
            if e in seen:
                return False
            seen.add(e)
    return True


def stitch_face(Vu: np.ndarray, Fu: np.ndarray, Iu: np.ndarray, patch: dict[str, Any], next_id: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], dict[str, Any]] | dict[str, Any]:
    """Replace the union's surface under the face patch by the patch (cut + conformal seam join + hole fill).
    Returns V, F (triangles), face id per triangle, the ids that are quads, report; a report dict with 'fail' when the
    result is not a watertight, consistently oriented mesh (the caller keeps the plain union)."""
    from terms._spikes import load
    import scene_engine as SE
    st = load("template", ("stitch",))["stitch"]
    Vu = np.asarray(Vu, float)
    Fu = np.asarray(Fu, np.int64)
    Iu = np.asarray(Iu, np.int64)
    Qp = np.asarray(patch["Q"], np.int64)
    Vp = np.asarray(patch["V"], float)
    hp = float(np.median(np.linalg.norm(Vp[Qp[:, 1]] - Vp[Qp[:, 0]], axis=1)))
    n0 = len(Fu)
    Vu, Fu, Iu = refine_near(Vu, Fu, Iu, Vp, REFINE_RADIUS_K * hp, REFINE_EDGE_K * hp)
    res = st.stitch_partial_template(Vu, Fu, patch["V"], patch["Q"], patch["scale"], 10 ** 9, fymesher_bin=None,
                                     vert_dist_tol=STITCH_SUPPORT_ALL, outer_first=True,
                                     keep_all=True)
    rep: dict[str, Any] = {"stitched": bool(res.get("stitched")), "reason": res.get("reason"),
                           "refined_tris": int(len(Fu) - n0),
                           "weld": {k: v for k, v in (res.get("weld_quality") or {}).items()
                                    if isinstance(v, (int, float, bool, str))}}
    if not res.get("stitched"):
        rep["fail"] = f"stitch: {res.get('reason')}"
        return rep
    V = np.asarray(res["V"], float)
    faces = [list(map(int, f)) for f in res["faces"]]
    V, faces, nf = fill_holes_quads(V, faces, Vu, Fu)
    rep["holes_filled"] = nf
    if not oriented_ok(faces):
        rep["fail"] = "not consistently oriented after the join"
        return rep
    # triangles + ids: remainder triangles keep the union's face id (looked up by position), every polygon of the
    # patch / seam / fill gets a new id (quads: one id for both triangles)
    diag = float(np.linalg.norm(Vu.max(0) - Vu.min(0)))
    step = max(diag * 1e-7, 1e-12)
    kv = _key(Vu, step)
    tri_id: dict[tuple, int] = {}
    for f, i in zip(Fu.tolist(), Iu.tolist()):
        tri_id[tuple(sorted(kv[x] for x in f))] = int(i)
    kn = _key(V, step)
    edges = {_ekey(f[k], f[(k + 1) % len(f)]) for f in faces for k in range(len(f))}
    F, I, qids = [], [], []
    nid = next_id
    for f in faces:
        if len(f) == 3:
            k = tuple(sorted(kn[x] for x in f))
            if k in tri_id:
                F.append(f)
                I.append(tri_id[k])
                continue
            F.append(f)
            I.append(nid)
            nid += 1
        else:
            if len(f) == 4 and _ekey(f[0], f[2]) in edges:     # that diagonal is an edge elsewhere: use the other
                f = f[1:] + f[:1]
            for j in range(1, len(f) - 1):
                F.append([f[0], f[j], f[j + 1]])
                I.append(nid)
            if len(f) == 4:
                qids.append(nid)
            nid += 1
    F = np.asarray(F, np.int64)
    facts = SE.mesh_facts(V, F)
    rep.update(facts)
    if facts["boundary_edges"] or facts["nonmanifold_edges"]:
        rep["fail"] = "not watertight after the join"
        return rep
    rep["patch_quads"] = int(len(patch["Q"]))
    return V, F, np.asarray(I, np.int64), qids, rep


def face_loops(V: np.ndarray, polys: list[list[int]], patch: dict[str, Any]) -> dict[str, Any]:
    """Loops at the output: closed quad loops around each eye / mouth (FS4's counter) and the share of each open
    stroke (nose, jaw, brows) on output edges."""
    from terms.loops_measure import count_feature_loops
    from terms.chord_lod import feature_edge_share
    feats = patch["features"]
    out = {"loops": count_feature_loops(V, polys, [f for f in feats if f["closed"]])}
    q = [p for p in polys if len(p) == 4]
    if q:
        Qa = np.asarray(q)
        h = float(np.median(np.linalg.norm(V[Qa[:, 1]] - V[Qa[:, 0]], axis=1)))
        out["strokes_on_edges"] = {f["name"]: round(feature_edge_share(V, polys, f["points"], 0.25 * h), 3)
                                   for f in feats if not f["closed"]}
    return out
