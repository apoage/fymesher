"""FYM-FS9b: the LOW head cages (about 60 / 250 quads) by a GLOBAL re-layout instead of local collapses.

Why: FS9 reduced the closed fine head to 60 / 250 quads by poly-chord + diagonal collapses; the local operations ran
out at 325 / 635 quads (loop floors, flips) and the cages caved (39 % / 54 % of the fine volume). A modeller does not
build a 60-quad game head by collapsing a 10k one; the low head is LAID OUT again: a few quad strips around the skull
with the eyes / mouth as sockets. That is what this module does, offline, once (head_cages.build_ladder calls it).

Method (each piece a published or standard technique; no new theory):

1. Base layout: the BOUNDARY OF A BOX GRID (the box [-1, 1]^3 cut by planes x = X_i, y = Y_j, z = Z_k: an all-quad,
   genus-0 surface with 8 valence-3 corners, the polycube with one cube; Tarini, Hormann, Cignoni & Montani 2004,
   "PolyCube-Maps") with NON-UNIFORM cuts: on the front face, cut lines go through the eyes, the mouth, the brow and
   the nose base (they become edge rows of the head: the stroke constraints of a box-modelled head).
2. Sockets: the grid cell around each eye / the mouth is replaced by concentric quad rings + a centre quad (the
   standard "edge loops around the eye / mouth" layout of box modelling): ring k's vertices have valence 4 (two ring
   neighbours, one out, one in), so each ring is a closed straight-through edge loop around the feature (FS4's strict
   counter, terms/loops_measure.py); the centre quad's 4 valence-3 corners carry the disc's curvature, and the cell's 4
   corners become valence-5 poles outside the loops.
3. Mapping onto the head: each layout point (face coordinates of the box) is put on the closed fine head along the ray
   from the head's centre of mass through the ellipsoid direction (box point x the head's semi-axes); the FIRST hit
   from the centre is taken, so the ears (behind which the ray has already hit the skull) are trimmed away: no double
   walls from folded ears at low resolution.
4. Fit: the positions are refit to the fine head with fixed connectivity by the distance + spring energy of Hoppe,
   DeRose, Duchamp, McDonald & Stuetzle 1993 ("Mesh optimization", SIGGRAPH 93): samples of the fine head (its
   vertices and face centroids that the centre sees directly, i.e. no ears / no folds), each tied to its closest point
   on the cage, a sparse least-squares solve per round. The cage vertices leave the surface (an inscribed coarse
   polyhedron loses volume; the fitted one does not).
5. Data: every cage vertex is an AFFINE combination of nearby closed-fine-head vertices (the least-norm weights that
   reproduce the point exactly with weights summing to 1), composed with the fine head's own weights over the ICT LOD2
   vertices: V = W @ V_lod2 exactly in template space, and the cage follows any similarity transform of the fit
   exactly (affine weights), a non-rigid fit locally.

6. The 1,000 rung (FYM-FS9b): cage_250 SPLIT once (every quad into 4 through its edge midpoints and centre: the
   topology of one Catmull-Clark step, positions linear) and refit as in 4 with the socket rings pinned. Exactly
   nested (every cage_250 vertex is a cage_1000 vertex: the same index), its loops are cage_250's plus the ring
   midlines. It replaces FS9's collapsed cage_1000, which was a worse surface than the new cage_250 (mean distance to
   the fine head 0.0079 vs 0.0033 x template units) and so was never chosen by the budget.

Deterministic: no random numbers (samples are the fine head's vertices and face centroids).
"""
from __future__ import annotations

from typing import Any

import numpy as np

# The two low rungs. Cuts are in box face coordinates [-1, 1]; `feat_x` / `feat_y` name the feature lines that a cut
# is moved onto (eye centre column, mouth row, ...), the rest are fixed fractions. `sockets`: features drawn as loops
# and how many loops each gets.
LOW_RUNGS: list[dict[str, Any]] = [
    {"name": "cage_60", "quads": 60, "nz": [-1.0, 0.33, 1.0],
     "x": ["-1", "-eye_mid", "eye_mid", "1"], "y": ["-1", "nose", "1"],
     "sockets": {"eye_R": 1, "eye_L": 1, "mouth": 1}, "refit_rounds": 12, "spring": 0.01},
    {"name": "cage_250", "quads": 250, "nz": [-1.0, -0.5, 0.0, 0.5, 1.0],
     "x": ["-1", "-0.7", "-eye_out", "-eye_in", "eye_in", "eye_out", "0.7", "1"],
     "y": ["-1", "-0.55", "mouth_lo", "nose", "eye_lo", "brow", "0.75", "1"],
     "sockets": {"eye_R": 2, "eye_L": 2, "mouth": 2}, "refit_rounds": 12, "spring": 0.005},
]
SPLIT_RUNG: dict[str, Any] = {"name": "cage_1000", "quads": 1000, "from": "cage_250", "refit_rounds": 8,
                              "spring": 0.005, "pin_w": 4.0}
EYE_LOOP_R = (1.9, 1.4)       # loop radii x the eye feature radius (strict counter window: 0.25 .. 2.5)
MOUTH_LOOP_R = (1.5, 1.1)     # ... x the mouth feature radius
INSET_R = 0.5                 # the centre quad's radius x the innermost loop's radius
RAY_CHUNK = 256               # rays per batch of the ray engine
WEIGHT_K = 24                 # affine weights: the off-surface correction over this many vertices ...
WEIGHT_SPACING_REL = 0.05     # ... of a subset one per grid cell of this x the head diagonal (weights stay O(1))
CELL_PAD = 1.25               # an eye / mouth cell reaches this x the outer loop radius beyond the loop


def box_surface(X, Y, Z) -> tuple[np.ndarray, np.ndarray, dict]:
    """All-quad boundary of the box cut by the planes x = X, y = Y, z = Z (ascending, from -1 to 1), outward
    orientation. Returns (P (n, 3) box points, Q (m, 4), cells {(axis, side, i, j): quad index})."""
    idx: dict[tuple, int] = {}
    P: list[np.ndarray] = []
    Q: list[list[int]] = []
    cells: dict[tuple, int] = {}

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in idx:
            idx[k] = len(P)
            P.append(np.asarray(p, float))
        return idx[k]

    A = [np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)]
    for ax in range(3):
        a1, a2 = [(1, 2), (2, 0), (0, 1)][ax]
        for side in (-1, 1):
            for i in range(len(A[a1]) - 1):
                for j in range(len(A[a2]) - 1):
                    cs = []
                    for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = np.zeros(3)
                        p[ax], p[a1], p[a2] = side, A[a1][ii], A[a2][jj]
                        cs.append(vid(p))
                    if side < 0:
                        cs = cs[::-1]
                    cells[(ax, side, i, j)] = len(Q)
                    Q.append(cs)
    return np.asarray(P), np.asarray(Q, np.int64), cells


class HeadFrame:
    """Centre, semi-axes and the ray map of the closed fine head (template space)."""

    def __init__(self, Vf: np.ndarray, Ff: np.ndarray):
        import trimesh
        self.V, self.F = np.asarray(Vf, float), np.asarray(Ff, np.int64)
        self.tm = trimesh.Trimesh(self.V, self.F, process=False)
        self.c = np.asarray(self.tm.center_mass, float)
        self.s = (self.V.max(0) - self.V.min(0)) / 2.0

    def to_box_front(self, p: np.ndarray) -> np.ndarray:
        """A head point -> (u, v) on the box's front face (z = +1) along the same ray as `project`."""
        d = (np.asarray(p, float) - self.c) / self.s
        return d[..., :2] / d[..., 2:3]

    def hits(self, O: np.ndarray, D: np.ndarray, first: bool = True) -> tuple[np.ndarray, np.ndarray]:
        best = np.full(len(O), np.inf if first else -np.inf)
        out = np.full((len(O), 3), np.nan)
        for a in range(0, len(O), RAY_CHUNK):         # bounded memory: the ray engine tests every triangle per ray
            loc, ri, _ = self.tm.ray.intersects_location(O[a:a + RAY_CHUNK], D[a:a + RAY_CHUNK], multiple_hits=True)
            ri = ri + a
            t = np.einsum("ij,ij->i", loc - O[ri], D[ri])
            order = np.lexsort((t, ri))           # deterministic regardless of the ray engine's output order
            for k in order:
                r = ri[k]
                if t[k] <= 1e-12:
                    continue
                if (t[k] < best[r]) if first else (t[k] > best[r]):
                    best[r], out[r] = t[k], loc[k]
        return out, best

    def project(self, P_box: np.ndarray) -> np.ndarray:
        D = np.asarray(P_box, float) * self.s
        D /= np.linalg.norm(D, axis=1)[:, None]
        O = np.repeat(self.c[None], len(D), 0)
        out, best = self.hits(O, D, first=True)
        if not np.isfinite(best).all():
            raise ValueError(f"{int((~np.isfinite(best)).sum())} layout rays missed the head")
        return out

    def star_samples(self) -> np.ndarray:
        """Fine-head points the centre sees directly (first hit of their own ray): vertices + face centroids."""
        S = np.concatenate([self.V, self.V[self.F].mean(1)])
        D = S - self.c
        L = np.linalg.norm(D, axis=1)
        D = D / L[:, None]
        _, best = self.hits(np.repeat(self.c[None], len(S), 0), D, first=True)
        return S[best >= L - 1e-6 * float(self.s.max())]


def _resolve(names: list[str], feat_uv: dict[str, float]) -> np.ndarray:
    out = []
    for n in names:
        neg = n.startswith("-")
        k = n[1:] if neg else n
        x = feat_uv[k] if k in feat_uv else float(k)
        out.append(-x if neg else x)
    a = np.asarray(out, float)
    if np.any(np.diff(a) <= 0):
        raise ValueError(f"cuts not ascending: {names} -> {np.round(a, 3).tolist()}")
    return a


def feature_cuts(fr: HeadFrame, feats: dict[str, Any], strokes: dict[str, np.ndarray] | None = None
                 ) -> tuple[dict[str, float], dict[str, Any]]:
    """Front-face coordinates of the eye / mouth sockets and the cut values named in LOW_RUNGS (`nose` / `brow`:
    the mean row of the nose-base / brow strokes, when their points are given)."""
    ring: dict[str, Any] = {}
    for k, rr in (("eye_L", EYE_LOOP_R), ("eye_R", EYE_LOOP_R), ("mouth", MOUTH_LOOP_R)):
        f = feats[k]
        cen = np.asarray(f["centre"], float)
        r_out = rr[0] * float(f["radius"]) * CELL_PAD
        uv = fr.to_box_front(cen)
        # the cell half-size in face units: the ring's world radius through the local scale of the map
        du = fr.to_box_front(cen + np.array([r_out, 0, 0])) - uv
        dv = fr.to_box_front(cen + np.array([0, r_out, 0])) - uv
        ring[k] = {"uv": uv, "half": np.array([abs(du[0]), abs(dv[1])]), "centre": cen, "radius": float(f["radius"])}
    eu = 0.5 * (ring["eye_L"]["uv"][0] - ring["eye_R"]["uv"][0])
    ev = 0.5 * (ring["eye_L"]["uv"][1] + ring["eye_R"]["uv"][1])
    eh = float(max(ring["eye_L"]["half"].max(), ring["eye_R"]["half"].max()))
    mv = float(ring["mouth"]["uv"][1])
    mh = ring["mouth"]["half"]
    cuts = {"eye_mid": 0.5 * eu, "eye_out": eu + eh, "eye_in": eu - eh, "eye_lo": ev - eh, "eye_hi": ev + eh,
            "mouth_mid": 0.5 * (mv + ev), "mouth_lo": mv - mh[1], "mouth_hi": mv + mh[1]}
    for name, keys in (("nose", ("nose_base",)), ("brow", ("brow_L", "brow_R"))):
        pts = [strokes[k] for k in keys if strokes and k in strokes]
        if pts:
            cuts[name] = float(fr.to_box_front(np.concatenate(pts))[:, 1].mean())
    return cuts, ring


def add_socket(P: np.ndarray, Q: np.ndarray, qi: int, centre_uv: np.ndarray, radii_uv: list[float],
               face_z: float = 1.0) -> tuple[np.ndarray, np.ndarray, list[list[int]], list[int], list[int]]:
    """Replace quad `qi` (on the front face z = face_z, box coordinates) by concentric rings around centre_uv:
    rings at radii_uv (outer -> inner, the loops) + an inset ring at INSET_R x the last radius closed by one quad.
    Returns (P, Q, loops as vertex-id lists, the inset ring's ids, the cell corners)."""
    cq = Q[qi]
    corners = P[cq][:, :2]
    c = np.asarray(centre_uv, float)
    dirs = corners - c
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    rings: list[list[int]] = [list(map(int, cq))]
    Pn = list(P)
    for r in list(radii_uv) + [INSET_R * radii_uv[-1]]:
        ids = []
        for d in dirs:
            Pn.append(np.array([c[0] + r * d[0], c[1] + r * d[1], face_z]))
            ids.append(len(Pn) - 1)
        rings.append(ids)
    newQ = []
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(4):
            j = (i + 1) % 4
            newQ.append([a[i], a[j], b[j], b[i]])
    newQ.append(rings[-1])
    Qn = np.concatenate([np.delete(Q, qi, 0), np.asarray(newQ, np.int64)])
    return np.asarray(Pn), Qn, rings[1:-1], rings[-1], rings[0]


def build_layout(spec: dict[str, Any], fr: HeadFrame, feats: dict[str, Any],
                 strokes: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """The rung's quads in box coordinates (P, Q) + its loops by feature."""
    cuts, ring = feature_cuts(fr, feats, strokes)
    X = _resolve(spec["x"], cuts)
    Y = _resolve(spec["y"], cuts)
    Z = np.asarray(spec["nz"], float)
    P, Q, cells = box_surface(X, Y, Z)
    loops: dict[str, list[list[int]]] = {}
    insets: dict[str, list[int]] = {}
    corners: dict[str, list[int]] = {}
    radii_f: dict[str, list[float]] = {}
    # sockets: the front-face cell containing each feature centre; replace from the highest quad index down
    todo = []
    for k, nl in spec["sockets"].items():
        uv = ring[k]["uv"]
        i = int(np.searchsorted(X, uv[0]) - 1)
        j = int(np.searchsorted(Y, uv[1]) - 1)
        qi = cells[(2, 1, i, j)]   # front face: axis z, side +1, (a1, a2) = (x, y)
        cell_lo = np.array([X[i], Y[j]])
        cell_hi = np.array([X[i + 1], Y[j + 1]])
        room = float(np.min(np.concatenate([uv - cell_lo, cell_hi - uv])))
        rr = EYE_LOOP_R if k.startswith("eye") else MOUTH_LOOP_R
        unit = float(ring[k]["half"].mean()) / (rr[0] * CELL_PAD)        # face units per feature radius
        radii = [min(x * unit, 0.8 * room * x / rr[0]) for x in rr[:nl]]
        todo.append((qi, k, uv, radii))
    if len({t[0] for t in todo}) != len(todo):
        raise ValueError("two sockets in one cell")
    for qi, k, uv, radii in sorted(todo, key=lambda t: -t[0]):
        P, Q, lps, ins, cor = add_socket(P, Q, qi, uv, radii)
        loops[k] = lps
        insets[k] = ins
        corners[k] = cor
        radii_f[k] = [r / unit for r in radii]        # in feature radii
    return {"P": P, "Q": Q, "loops": loops, "insets": insets, "corners": corners, "radii_f": radii_f, "cuts": {k: round(float(v), 4) for k, v in cuts.items()},
            "X": X.tolist(), "Y": Y.tolist(), "Z": Z.tolist()}


def _closest(P, V, F):
    from terms.head_cages import _closest_tri_bary
    return _closest_tri_bary(P, V, F)


def refit(V: np.ndarray, Q: np.ndarray, samples: np.ndarray, rounds: int = 8, spring: float = 0.02,
          pin: np.ndarray | None = None, pin_w: float = 4.0) -> tuple[np.ndarray, list[float]]:
    """Hoppe et al. 1993 with fixed connectivity: min sum_s |B_s V - s|^2 + spring sum_edges |V_a - V_b|^2
    (+ pin_w |V_p - V0_p|^2 for pinned rows: the loop vertices keep their place on the feature). Returns V, mean
    sample distance per round."""
    from scipy.sparse import coo_matrix, vstack
    from scipy.sparse.linalg import lsqr
    from terms.template import quads_to_tris
    F = quads_to_tris(Q)
    n = len(V)
    E = np.unique(np.sort(np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    h = float(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).mean())
    V = V.copy()
    V0 = V.copy()
    hist = []
    m = len(samples)
    ks = np.sqrt(spring * m / max(len(E), 1))
    for _ in range(rounds):
        tri, B, d = _closest(samples, V, F)
        hist.append(float(d.mean()))
        rows = np.repeat(np.arange(m), 3)
        A1 = coo_matrix((B.reshape(-1), (rows, F[tri].reshape(-1))), shape=(m, n))
        er = np.repeat(np.arange(len(E)), 2)
        A2 = coo_matrix((np.tile([ks, -ks], len(E)), (er, E.reshape(-1))), shape=(len(E), n))
        blocks, rhs = [A1, A2], [samples, np.zeros((len(E), 3))]
        if pin is not None and len(pin):
            kp = np.sqrt(pin_w * m / max(len(pin), 1))
            A3 = coo_matrix((np.full(len(pin), kp), (np.arange(len(pin)), pin)), shape=(len(pin), n))
            blocks.append(A3)
            rhs.append(kp * V0[pin])
        A = vstack(blocks).tocsr()
        b = np.concatenate(rhs)
        for c in range(3):
            V[:, c] = lsqr(A, b[:, c], x0=V[:, c], atol=1e-12, btol=1e-12, iter_lim=2000)[0]
    tri, B, d = _closest(samples, V, F)
    hist.append(float(d.mean()))
    _ = h
    return V, hist


def affine_weights(P: np.ndarray, Vf: np.ndarray, k: int = 48, Ff: np.ndarray | None = None, spacing: float = 0.0):
    """Affine weights of each point over the closed fine head's vertices (rows sum to 1 and reproduce the point
    exactly): with Ff, the barycentric weights of the point's closest point on the fine head (convex) plus the
    least-norm correction over its k nearest vertices that carries the (small) offset off the surface; without Ff,
    the least-norm affine weights over the k nearest vertices. Rows of a sparse (len(P), len(Vf)) matrix."""
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    pool = np.arange(len(Vf))
    if spacing > 0:            # the correction over a spread-out subset (one vertex per grid cell): weights stay O(1)
        cell = np.floor((Vf - Vf.min(0)) / spacing).astype(np.int64)
        _, first = np.unique(cell, axis=0, return_index=True)
        pool = np.sort(first)
    tr = cKDTree(Vf[pool])
    _, nb = tr.query(P, k=min(k, len(pool)))
    nb = pool[nb]
    if Ff is not None:
        tri, B, _ = _closest(P, Vf, Ff)
    rows, cols, vals = [], [], []
    for i, (p, ids) in enumerate(zip(P, nb)):
        if Ff is not None:
            ids = np.unique(np.concatenate([ids, Ff[tri[i]]]))
            w0 = np.zeros(len(ids))
            for v, b in zip(Ff[tri[i]], B[i]):
                w0[np.searchsorted(ids, v)] += b
        else:
            ids = np.sort(ids)
            w0 = np.zeros(len(ids))
        A = np.vstack([Vf[ids].T, np.ones(len(ids))])         # 4 x k
        r = np.append(p, 1.0) - A @ w0
        w = w0 + A.T @ np.linalg.solve(A @ A.T, r)
        rows += [i] * len(ids)
        cols += ids.tolist()
        vals += w.tolist()
    return csr_matrix((vals, (rows, cols)), shape=(len(P), len(Vf)))


def place_sockets(V: np.ndarray, lay: dict[str, Any], feats: dict[str, Any], fr: HeadFrame, Vf: np.ndarray,
                  fine_ids: dict[str, list[int]] | None) -> float:
    """In place: each socket's rings (its loops + the inset ring) as CONCENTRIC PLANAR rings on the feature's own
    plane (best fit through the feature ring of the closed fine head, normal away from the head centre), at the loop
    radii (x the feature radius), each ring vertex in the direction of its cell corner as seen in that plane. The ray
    map is not used inside a socket: near the closed fine head's lid overhang it folds small quads (double walls),
    and a low game head's eye / mouth is a flat inset anyway. Returns the largest move."""
    mv = 0.0
    for k, lps in lay["loops"].items():
        f = feats[k]
        cen = np.asarray(f["centre"], float)
        R = np.asarray(Vf[np.asarray(fine_ids[k], np.int64)], float) if fine_ids else None
        if R is None or len(R) < 3:
            continue
        m = R.mean(0)
        n = np.linalg.svd(R - m, full_matrices=False)[2][2]
        if float(n @ (m - fr.c)) < 0:
            n = -n
        c = cen - float((cen - m) @ n) * n
        rr = lay["radii_f"][k] + [INSET_R * lay["radii_f"][k][-1]]
        rings = lps + [lay["insets"][k]]
        for i, cid in enumerate(lay["corners"][k]):
            d = V[cid] - c
            d -= float(d @ n) * n
            d /= max(float(np.linalg.norm(d)), 1e-30)
            for r, ring in zip(rr, rings):
                p = c + r * float(f["radius"]) * d
                mv = max(mv, float(np.linalg.norm(V[ring[i]] - p)))
                V[ring[i]] = p
    return mv


def build_low_rung(spec: dict[str, Any], Vf: np.ndarray, Qf: np.ndarray, Wf, feats: dict[str, Any],
                   fr: HeadFrame | None = None, samples: np.ndarray | None = None, log=None,
                   fine_ids: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """One low cage: layout -> rays -> refit -> weights. Returns {V, Q, W (csr over LOD2), loops, report}."""
    from terms.template import quads_to_tris
    from terms.head_cages import signed_volume
    if fr is None:
        fr = HeadFrame(Vf, quads_to_tris(Qf))
    if samples is None:
        samples = fr.star_samples()
    strokes = ({k: Vf[np.asarray(v, np.int64)] for k, v in fine_ids.items() if not feats.get(k, {}).get("closed")}
               if fine_ids else None)
    lay = build_layout(spec, fr, feats, strokes)
    V0 = fr.project(lay["P"])
    pin = np.unique(np.concatenate([np.asarray(l, np.int64).reshape(-1) for ls in lay["loops"].values() for l in ls]
                                   + [np.zeros(0, np.int64)]))
    V, hist = refit(V0, lay["Q"], samples, spec["refit_rounds"], spec["spring"], pin)
    flat = place_sockets(V, lay, feats, fr, Vf, fine_ids)
    Q = lay["Q"]
    if signed_volume(V, Q) < 0:
        Q = Q[:, ::-1].copy()
    diag = float(np.linalg.norm(Vf.max(0) - Vf.min(0)))
    Wl = affine_weights(V, Vf, WEIGHT_K, quads_to_tris(Qf), WEIGHT_SPACING_REL * diag)
    W = (Wl @ Wf).tocsr()
    W.eliminate_zeros()
    rep = {"method": "global re-layout: box-grid (polycube) layout with feature cuts + eye / mouth sockets, "
                     "ray-mapped to the closed fine head, refit (Hoppe et al. 1993)",
           "quads": int(len(Q)), "target_quads": int(spec["quads"]), "cuts": lay["cuts"],
           "X": lay["X"], "Y": lay["Y"], "Z": lay["Z"], "refit_mean_dist": [round(x, 6) for x in hist],
           "volume": round(signed_volume(V, Q), 6), "volume_on_surface": round(signed_volume(V0, Q), 6),
           "samples": int(len(samples)), "socket_flatten_max_move": round(flat, 6)}
    if log:
        log(f"{spec['name']}: {len(Q)} quads, volume {rep['volume']:.5f} (on-surface {rep['volume_on_surface']:.5f})")
    return {"V": V, "Q": Q, "W": W, "loops": lay["loops"], "report": rep}


def split_quads(V: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every quad into 4 through its edge midpoints and its centre (one Catmull-Clark step's topology, linear
    positions). The input vertices keep their indices (0 .. len(V) - 1)."""
    P = list(np.asarray(V, float))
    em: dict[tuple[int, int], int] = {}
    Qn = []

    def mid(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in em:
            em[k] = len(P)
            P.append(0.5 * (P[a] + P[b]))
        return em[k]

    for q in np.asarray(Q, np.int64).tolist():
        c = len(P)
        P.append(np.mean([P[i] for i in q], 0))
        m = [mid(q[i], q[(i + 1) % 4]) for i in range(4)]
        for i in range(4):
            Qn.append([q[i], m[i], c, m[i - 1]])
    return np.asarray(P), np.asarray(Qn, np.int64)


def build_split_rung(V_coarse: np.ndarray, Q_coarse: np.ndarray, Vf: np.ndarray, Qf: np.ndarray, Wf,
                     feats: dict[str, Any], spec: dict[str, Any] = SPLIT_RUNG, fr: HeadFrame | None = None,
                     samples: np.ndarray | None = None, log=None) -> dict[str, Any]:
    """The 1,000 rung: split the re-laid cage_250 once and refit (Hoppe et al. 1993) with the socket region pinned
    (vertices within the outer loop radius of an eye / the mouth keep their planar rings)."""
    from terms.template import quads_to_tris
    from terms.head_cages import signed_volume
    if fr is None:
        fr = HeadFrame(Vf, quads_to_tris(Qf))
    if samples is None:
        samples = fr.star_samples()
    P, Q = split_quads(V_coarse, Q_coarse)
    pins = []
    for k in ("eye_R", "eye_L", "mouth"):
        rr = EYE_LOOP_R if k.startswith("eye") else MOUTH_LOOP_R
        r = 1.05 * rr[0] * float(feats[k]["radius"])
        pins.append(np.nonzero(np.linalg.norm(P - np.asarray(feats[k]["centre"], float), axis=1) <= r)[0])
    pin = np.unique(np.concatenate(pins))
    V, hist = refit(P, Q, samples, spec["refit_rounds"], spec["spring"], pin, spec["pin_w"])
    if signed_volume(V, Q) < 0:
        Q = Q[:, ::-1].copy()
    diag = float(np.linalg.norm(Vf.max(0) - Vf.min(0)))
    W = (affine_weights(V, Vf, WEIGHT_K, quads_to_tris(Qf), WEIGHT_SPACING_REL * diag) @ Wf).tocsr()
    W.eliminate_zeros()
    rep = {"method": f"split of {spec['from']} (one Catmull-Clark step's topology) + refit (Hoppe et al. 1993)",
           "quads": int(len(Q)), "target_quads": int(spec["quads"]), "pinned": int(len(pin)),
           "refit_mean_dist": [round(x, 6) for x in hist], "volume": round(signed_volume(V, Q), 6),
           "samples": int(len(samples))}
    if log:
        log(f"{spec['name']}: {len(Q)} quads (split of {spec['from']}), volume {rep['volume']:.5f}")
    return {"V": V, "Q": Q, "W": W, "report": rep, "parent_of_coarse": np.arange(len(V_coarse), dtype=np.int64)}
