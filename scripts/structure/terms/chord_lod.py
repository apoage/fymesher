"""Loop-keeping quad reduction of a template patch by POLY-CHORD COLLAPSE (FYM-FS8 step 1).

Method: Daniels, Silva, Shepherd, Cohen, "Quadrilateral mesh simplification", ACM TOG 27(5) (SIGGRAPH Asia 2008),
the poly-chord collapse (also Borden, Benzley, Shepherd 2002 "chord dissolve" for hex/quad meshes): a poly-chord is a
strip of quads joined through opposite edges (the dual chord); collapsing it merges the two end vertices of every
edge the chord crosses, the strip's quads vanish, and the mesh stays ALL QUADS with the valence of every regular
vertex kept (a regular grid stays regular). An edge loop that the chord crosses keeps being a loop (one vertex
fewer); an edge loop that runs along the chord merges with its neighbour loop.

Why this and not the template's own LODs: FS4's coarse LODs (quad decimation of the artist mesh) keep the loops'
vertices but not the loops as pure valence-4 edge loops (FS4's strict counter finds 0 at LOD0 / LOD1); FYM-G1q showed a
general quad solver cannot recreate them at game budgets. Collapsing chords of the finest LOD keeps the artist's loop
structure by construction; chords near the protected features (eyes, mouth: TOPOLOGY_BY_PURPOSE
JOINT_ORBITAL_CONCENTRIC_LOOPS, >= 2 concentric loops) are collapsed last and only when the loop count around every
protected feature stays at its floor (checked with FS4's counter, terms/loops_measure.py).

Merged vertices move to the midpoint of the collapsed edge and are projected back onto the reference surface (the
finest LOD as fitted to the input).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from terms.loops_measure import closed_quad_loops, loops_around

LOOP_FLOOR = 2                # JOINT_ORBITAL_CONCENTRIC_LOOPS: >= 2 closed loops around each eye / mouth
NEAR_FEATURE_K = 2.5          # chords passing within this many feature radii of a protected centre are checked
NEAR_FEATURE_COST = 6.0       # ... and cost this much more (collapsed last)
MAX_ROUNDS = 400              # hard bound on collapse rounds
MAX_REJECTS = 400             # hard bound on rejected chords
STROKE_FLOOR = 0.8            # open features (nose, jaw, brows): >= 80 % of the stroke stays on mesh edges
STROKE_TOL = 0.25             # ... within this x the median edge
WINDOW_K = 3.5                # loops are counted on the quads within this many feature radii of a protected centre


def _edge_map(Q: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """undirected edge -> [(quad, local edge index)] (local edge k = (Q[k], Q[k+1]))."""
    em: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for qi, q in enumerate(Q.tolist()):
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            em.setdefault((a, b) if a < b else (b, a), []).append((qi, k))
    return em


def polychords(Q: np.ndarray) -> list[dict[str, Any]]:
    """Every poly-chord of an all-quad mesh: {'quads': [...], 'edges': [crossed undirected edges], 'closed': bool,
    'simple': bool (no quad visited twice)}. Each (quad, direction) belongs to exactly one chord."""
    Q = np.asarray(Q, np.int64)
    QL = Q.tolist()
    em = _edge_map(Q)
    seen = np.zeros((len(Q), 2), bool)          # direction 0 crosses local edges 0/2, direction 1 crosses 1/3
    out = []

    def key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    for q0 in range(len(Q)):
        for d in (0, 1):
            if seen[q0, d]:
                continue
            closed = False
            halves = []
            for start_k in (d, d + 2):
                q, k = q0, start_k
                seq_q, seq_e = [], []
                for _ in range(len(Q) + 1):          # bounded
                    a, b = QL[q][k], QL[q][(k + 1) % 4]
                    e = key(a, b)
                    seq_e.append(e)
                    lst = em[e]
                    if len(lst) != 2:
                        break                         # boundary (or non-manifold) edge: the chord ends
                    q2, k2 = lst[0] if lst[0][0] != q else lst[1]
                    if q2 == q:
                        break
                    if q2 == q0 and (k2 % 2) == d:
                        closed = True
                        break
                    seq_q.append((q2, k2 % 2))
                    q, k = q2, (k2 + 2) % 4
                halves.append((seq_q, seq_e))
                if closed:
                    break
            if closed:
                qd = [(q0, d)] + halves[0][0]
                edges = halves[0][1]
            else:
                qd = halves[1][0][::-1] + [(q0, d)] + halves[0][0]
                edges = halves[1][1][::-1] + halves[0][1]
            quads = [x[0] for x in qd]
            for q, dd in qd:
                seen[q, dd] = True
            out.append({"quads": quads, "edges": list(dict.fromkeys(edges)), "closed": closed,
                        "simple": len(set(quads)) == len(quads)})
    return out


def collapse_chords(V: np.ndarray, Q: np.ndarray, chords: list[dict[str, Any]], pinned: np.ndarray | None = None):
    """Collapse vertex-disjoint simple chords at once: merge the ends of every crossed edge (midpoint), drop the
    chords' quads. None when the result is not a valid all-quad 2-manifold (a pole on a chord: two crossed edges share
    a vertex; a quad with a repeated vertex; an edge with > 2 quads). Returns V', Q', used (old ids of the new
    vertices), moved (bool per new vertex). `pinned`: a feature label per vertex (-1 none; feature loops /
    strokes): an edge with one pinned end collapses onto it (the feature keeps its line); an edge along one feature
    collapses to its midpoint (still on the feature's line); a chord crossing an edge whose ends lie on two DIFFERENT
    features is refused."""
    parent = np.arange(len(V))
    seen_v: set[int] = set()
    drop = []
    pairs = []
    for c in chords:
        if not c["simple"]:
            return None
        for a, b in c["edges"]:
            if a in seen_v or b in seen_v:
                return None
            seen_v.add(a)
            seen_v.add(b)
            if pinned is not None and pinned[b] >= 0:
                if pinned[a] >= 0:
                    if pinned[a] != pinned[b]:
                        return None
                else:
                    a, b = b, a
            parent[b] = a
            pairs.append((a, b))
        drop += c["quads"]
    Vn = V.copy()
    moved = np.zeros(len(V), bool)
    for a, b in pairs:
        if pinned is not None and pinned[a] >= 0 and pinned[b] < 0:
            continue
        Vn[a] = 0.5 * (V[a] + V[b])
        moved[a] = True
    keep = np.ones(len(Q), bool)
    keep[drop] = False
    Qn = parent[Q[keep]]
    if len(Qn) == 0:
        return None
    s = np.sort(Qn, 1)
    if (s[:, 1:] == s[:, :-1]).any():
        return None
    E = np.sort(np.stack([Qn, np.roll(Qn, -1, 1)], 2).reshape(-1, 2), 1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    if (cnt > 2).any():
        return None
    # no doublet (an interior vertex in only two quads: two quads sharing two edges; Daniels et al. remove them, we
    # refuse to make them)
    ue, inv_e = np.unique(E, axis=0, return_inverse=True)
    bnd_v = np.unique(ue[np.bincount(inv_e.reshape(-1), minlength=len(ue)) == 1])
    nq = np.bincount(Qn.reshape(-1), minlength=len(V))
    nq[bnd_v] = 99
    if ((nq == 2)).any():
        return None
    used, inv = np.unique(Qn, return_inverse=True)
    return Vn[used], inv.reshape(Qn.shape).astype(np.int64), used, moved[used]


def collapse_chord(V: np.ndarray, Q: np.ndarray, chord: dict[str, Any], pinned: np.ndarray | None = None):
    return collapse_chords(V, Q, [chord], pinned)


def _loop_counts(V: np.ndarray, Q: np.ndarray, prot: list[dict[str, Any]]) -> dict[str, int]:
    """Closed quad loops around each protected feature, counted on the quads near the features only (a loop around
    a feature has radius <= R_MAX x its radius, so it lies inside that window)."""
    if not prot:
        return {}
    cen = np.array([p["centre"] for p in prot])
    rad = np.array([p["radius"] for p in prot])
    d = np.linalg.norm(V[:, None, :] - cen[None], axis=2) / rad[None]
    near_v = (d <= WINDOW_K).any(1)
    Qs = Q[near_v[Q].all(1)]
    L = closed_quad_loops(V, Qs)
    return {p["name"]: loops_around(V, L, p["centre"], p["radius"]) for p in prot}


def _stroke_shares(V: np.ndarray, Q: np.ndarray, strokes: list[dict[str, Any]]) -> dict[str, float]:
    if not strokes:
        return {}
    h = float(np.median(np.linalg.norm(V[Q[:, 1]] - V[Q[:, 0]], axis=1)))
    return {s["name"]: round(feature_edge_share(V, Q, s["points"], STROKE_TOL * h), 3) for s in strokes}


def reduce_keep_loops(V: np.ndarray, Q: np.ndarray, target_quads: int, prot: list[dict[str, Any]],
                      project=None, floor: int = LOOP_FLOOR, strokes: list[dict[str, Any]] | None = None,
                      pinned: np.ndarray | None = None, return_pin: bool = False
                      ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Greedy poly-chord collapse of (V, Q) towards `target_quads`, cheapest chords first (mean crossed-edge length,
    x NEAR_FEATURE_COST near a protected feature), a vertex-disjoint batch per round (at most a third of the excess
    quads per round). A round is accepted only when the closed quad loops around every protected feature stay
    >= min(floor, their count before); a failed round retries its chords one by one (near ones are then dropped from
    the candidates). `prot`: [{name, centre, radius}]. `project(P) -> P'` moves merged vertices back onto the
    reference surface. Bounded by MAX_ROUNDS / MAX_REJECTS. Returns V, Q and a report."""
    V = np.asarray(V, float).copy()
    Q = np.asarray(Q, np.int64).copy()
    base = _loop_counts(V, Q, prot)
    need = {k: min(floor, v) for k, v in base.items()}
    strokes = strokes or []
    s_base = _stroke_shares(V, Q, strokes)
    s_need = {k: min(STROKE_FLOOR, v) for k, v in s_base.items()}
    cen = np.array([p["centre"] for p in prot]) if prot else np.zeros((0, 3))
    rad = np.array([p["radius"] for p in prot]) if prot else np.zeros(0)
    if strokes:     # stroke samples join the 'near' test with the stroke's own extent as radius
        sp = [np.asarray(s_["points"], float) for s_ in strokes]
        cen = np.vstack([cen] + sp)
        rad = np.concatenate([rad] + [np.full(len(p_), max(1e-9, 0.15 * float(np.linalg.norm(np.ptp(p_, 0)))))
                                      for p_ in sp])
    collapses = rejects = rounds = 0
    banned: list[np.ndarray] = []      # positions of crossed-edge midpoints of rejected chords (ids change)

    def ok(Vn, Qn) -> bool:
        cnt = _loop_counts(Vn, Qn, prot)
        if not all(cnt[k] >= need[k] for k in need):
            return False
        sh = _stroke_shares(Vn, Qn, strokes)
        return all(sh[k] >= s_need[k] for k in s_need)

    pin = np.full(len(V), -1, np.int64) if pinned is None else np.asarray(pinned, np.int64).copy()

    def apply(chs):
        r = collapse_chords(V, Q, chs, pin)
        if r is None:
            return None
        Vn, Qn, used, mv = r
        if project is not None and mv.any():
            Vn[mv] = project(Vn[mv])
        return Vn, Qn, pin[used]

    while len(Q) > target_quads and rounds < MAX_ROUNDS and rejects < MAX_REJECTS:   # bounded
        rounds += 1
        cands = []
        ban = np.vstack(banned) if banned else None
        from scipy.spatial import cKDTree
        bt = cKDTree(ban) if ban is not None else None
        for c in polychords(Q):
            if not c["simple"] or len(c["quads"]) >= len(Q) - 4:
                continue
            E = np.array(c["edges"])
            mid = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
            ln = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
            if bt is not None and (bt.query(mid)[0] < 0.25 * ln).mean() > 0.5:
                continue
            near = False
            if len(cen):
                d = np.linalg.norm(mid[:, None, :] - cen[None], axis=2) / rad[None]
                near = bool((d <= NEAR_FEATURE_K).any())
            cands.append((float(ln.mean()) * (NEAR_FEATURE_COST if near else 1.0), near, c, mid))
        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        excess = len(Q) - target_quads
        batch, used_v, removed = [], set(), 0
        for cost, near, c, mid in cands:
            vs = {v for e in c["edges"] for v in e}
            # vertex-disjoint and not adjacent through a quad (parallel neighbours would merge a whole strip twice)
            ring = set(Q[c["quads"]].reshape(-1).tolist()) | vs
            if ring & used_v:
                continue
            batch.append((c, near, mid))
            used_v |= ring
            removed += len(c["quads"])
            if removed >= max(1, excess // 3) or len(batch) >= 64:
                break
        r = apply([b[0] for b in batch])
        if r is not None and ok(r[0], r[1]):
            V, Q, pin = r
            collapses += len(batch)
            continue
        # one by one
        progressed = False
        for c, near, mid in batch:
            r = apply([c])
            if r is not None and ok(r[0], r[1]):
                V, Q, pin = r
                collapses += 1
                progressed = True
                break
            rejects += 1
            banned.append(mid)
        if not progressed and len(batch) == len(cands):
            break
    rep = {"method": "poly-chord collapse (Daniels et al. 2008)", "collapses": collapses, "rejected": rejects,
           "rounds": rounds, "quads": int(len(Q)), "target_quads": int(target_quads), "loops_before": base,
           "loops_after": _loop_counts(V, Q, prot), "floor": need, "stroke_share_before": s_base,
           "stroke_share_after": _stroke_shares(V, Q, strokes), "stroke_floor": s_need}
    rep["pinned_left"] = int((pin >= 0).sum())
    if return_pin:       # FYM-FS9: the pin labels follow the reduction (the cage ladder reduces in several calls)
        rep["pin"] = pin
    return V, Q, rep


def feature_edge_share(V: np.ndarray, faces, pts: np.ndarray, tol: float) -> float:
    """Share of a feature polyline (dense samples) lying on edges of the mesh (within `tol`): the open features
    (nose, jaw) as edge chains (G1q's 'on-curve' share, simplified: point-to-edge distance)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return 0.0
    S = []
    for i in range(len(pts) - 1):
        for t in np.linspace(0, 1, 6, endpoint=False):
            S.append(pts[i] * (1 - t) + pts[i + 1] * t)
    S.append(pts[-1])
    S = np.asarray(S)
    E = set()
    for f in faces:
        m = len(f)
        for k in range(m):
            a, b = int(f[k]), int(f[(k + 1) % m])
            E.add((a, b) if a < b else (b, a))
    E = np.array(sorted(E))
    A, B = V[E[:, 0]], V[E[:, 1]]
    from scipy.spatial import cKDTree
    mid = 0.5 * (A + B)
    half = 0.5 * np.linalg.norm(B - A, axis=1).max()
    tr = cKDTree(mid)
    ok = 0
    for s in S:
        idx = tr.query_ball_point(s, half + tol)
        if not idx:
            continue
        a, b = A[idx], B[idx]
        ab = b - a
        t = np.clip(((s - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
        d = np.linalg.norm(a + t[:, None] * ab - s, axis=1).min()
        ok += d <= tol
    return float(ok / len(S))


__all__ = ["polychords", "collapse_chord", "collapse_chords", "reduce_keep_loops", "feature_edge_share", "LOOP_FLOOR"]


def feature_mask_quads(V: np.ndarray, Q: np.ndarray, features: list[dict[str, Any]], margin_k: float = 1.5) -> np.ndarray:
    """Quads of the inner face (the 'mask'): centroid inside the 2-D convex hull of every feature point (eyes, mouth,
    nose, brows) in the features' best-fit plane, grown by `margin_k` x the mean protected-feature radius; largest
    edge-connected piece. Used when the whole patch cannot meet a low level's budget with its loops kept."""
    from scipy.spatial import ConvexHull
    P = np.vstack([np.asarray(f["points"], float) for f in features if len(f["points"])])
    m = P.mean(0)
    _, _, Vt = np.linalg.svd(P - m, full_matrices=False)
    B = Vt[:2]
    P2 = (P - m) @ B.T
    rad = [float(np.linalg.norm(np.asarray(f["points"]) - np.mean(f["points"], 0), axis=1).mean())
           for f in features if f.get("closed")]
    mg = margin_k * (float(np.mean(rad)) if rad else 0.1 * float(np.ptp(P2, 0).max()))
    hull = ConvexHull(P2)
    eq = hull.equations                                   # a x + b y + c <= 0 inside
    C2 = (V[Q].mean(1) - m) @ B.T
    inside = (C2 @ eq[:, :2].T + eq[:, 2][None] <= mg).all(1)
    from terms.template import _largest_quad_component
    return _largest_quad_component(Q, inside)



def trim_folds(V: np.ndarray, Q: np.ndarray, keep: np.ndarray, ref_V: np.ndarray, ref_F: np.ndarray,
               min_dot: float = 0.3, min_fold: int = 6, spare: np.ndarray | None = None) -> np.ndarray:
    """Drop the template quads that turn away from the surface they stand for: a quad whose normal has a dot product
    < `min_dot` with the normal of the nearest reference (input) face. On a face these are the inner eyelids and lips
    and the backs of ear folds: open folds that lie back to back with the facing skin (double walls once the openings
    are closed); the input itself (a closed solid) has none there. Largest edge-connected piece of the rest."""
    from scipy.spatial import cKDTree
    from terms.template import _largest_quad_component
    Q = np.asarray(Q, np.int64)
    c = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    n = c / np.maximum(np.linalg.norm(c, axis=1), 1e-30)[:, None]
    rV, rF = np.asarray(ref_V, float), np.asarray(ref_F, np.int64)
    rn = np.cross(rV[rF[:, 1]] - rV[rF[:, 0]], rV[rF[:, 2]] - rV[rF[:, 0]])
    rn /= np.maximum(np.linalg.norm(rn, axis=1), 1e-30)[:, None]
    _, j = cKDTree(rV[rF].mean(1)).query(V[Q].mean(1))
    bad = keep & ((n * rn[j]).sum(1) < min_dot)
    if spare is not None:          # quads the caller keeps whatever their normal (the loop rings around eyes / mouth)
        bad &= ~spare
    # a fold is a connected run of such quads; isolated ones (< min_fold) are noise of the fit and stay
    idx = np.flatnonzero(bad)
    if len(idx):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        Qb = Q[idx]
        e = np.sort(np.stack([Qb, np.roll(Qb, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
        _, inv = np.unique(e, axis=0, return_inverse=True)
        A = coo_matrix((np.ones(4 * len(idx)), (np.repeat(np.arange(len(idx)), 4), inv.reshape(-1))),
                       shape=(len(idx), int(inv.max()) + 1)).tocsr()
        _, lab = connected_components(A @ A.T, directed=False)
        size = np.bincount(lab)
        bad[idx[size[lab] < min_fold]] = False
    return _largest_quad_component(Q, keep & ~bad)


def trim_opening_layers(V: np.ndarray, Q: np.ndarray, keep: np.ndarray, ref_V: np.ndarray, ref_F: np.ndarray,
                        min_dot: float = 0.5, max_layers: int = 8) -> tuple[np.ndarray, list[int]]:
    """Open folds at the patch's openings (inner eyelids, inner lips) removed WHOLE RINGS at a time, so the next ring
    (an edge loop around the eye / mouth) stays intact: for each inner boundary loop of the kept quads (every loop but
    the longest = the cut), the quad layers around it (layer k+1 = kept quads sharing a vertex with layer k) are
    dropped while a layer's area-weighted mean normal dot product with the nearest input face normal is < min_dot
    (the input is a closed solid: there the socket is skinned over). Bounded by max_layers per opening. Returns (keep
    mask, layers dropped per opening)."""
    from scipy.spatial import cKDTree
    Q = np.asarray(Q, np.int64)
    keep = keep.copy()
    c = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    ar = np.linalg.norm(c, axis=1)
    n = c / np.maximum(ar, 1e-30)[:, None]
    rV, rF = np.asarray(ref_V, float), np.asarray(ref_F, np.int64)
    rn = np.cross(rV[rF[:, 1]] - rV[rF[:, 0]], rV[rF[:, 2]] - rV[rF[:, 0]])
    rn /= np.maximum(np.linalg.norm(rn, axis=1), 1e-30)[:, None]
    _, j = cKDTree(rV[rF].mean(1)).query(V[Q].mean(1))
    dot = (n * rn[j]).sum(1)
    from terms._spikes import load
    st = load("template", ("stitch",))["stitch"]
    loops = st._directed_boundary_loops(Q[keep])
    if len(loops) < 2:
        return keep, []
    loops = sorted(loops, key=len, reverse=True)[1:]
    vq: dict[int, list[int]] = {}
    for i in np.flatnonzero(keep):
        for v in Q[i].tolist():
            vq.setdefault(v, []).append(int(i))
    dropped = []
    for lp in loops:
        front = set(int(v) for v in lp)
        k = 0
        for _ in range(max_layers):          # bounded
            layer = sorted({q for v in front for q in vq.get(v, []) if keep[q]})
            if not layer:
                break
            L = np.asarray(layer)
            if float((dot[L] * ar[L]).sum() / max(ar[L].sum(), 1e-30)) >= min_dot:
                break
            keep[L] = False
            front = set(Q[L].reshape(-1).tolist()) - front
            k += 1
        dropped.append(k)
    from terms.template import _largest_quad_component
    return _largest_quad_component(Q, keep), dropped
