"""FYM-FS9 step 1: the human-head CAGE LADDER - authored low-resolution heads as their own LODs, saved as data.

Why: FS8 drew the face by reducing the finest template LOD at run time to a masked patch (poly-chord collapse to the
level's face share) and stitched it into the voxel residual; the rest of the head was cooked. A game-head LOD ladder
is the other way round: a small set of AUTHORED cages, each a clean all-quad head keeping the loops a modeller keeps at
that resolution, every level a subset of the same loop structure (levels morph into each other: LOD pops stay small).

What is built here (offline; `python head_cages.py build` writes templates/human_head/cages/, committed data):

1. the CLOSED FINE HEAD from ICT-FaceKit's topology (templates/human_head/lod2.obj, 11,144 quads, MIT): the template
   is an open mask with 4 openings (mouth, two eyes, neck). The quad rings at the mouth and eye openings that turn
   INTO the head (inner lips, inner lids: mean quad normal . opening normal < TRIM_DOT, measured ring by ring) are
   removed; the mouth slit is ZIPPED shut along the lip line (upper and lower lip vertices merged pairwise between
   the two corners: the closed-mouth line of a game head, no new faces); each eye opening (the inner lid ring) is
   closed by a flat CAP (an inset ring at half the radius + a centre fan paired into quads, i.e. one pole): the lid
   ring stays a loop and the eyeball ring is the second loop, and no opening ring exists (watertight, no double walls);
   the neck ring is capped the same way: one closed all-quad solid (genus 0);
2. the LADDER by loop-preserving decimation with scripted chord sets: poly-chord collapse (Daniels, Silva, Shepherd &
   Cohen 2008, terms/chord_lod.py) of the closed fine head to 3,000, then of that to 1,000, of that to 250 and of that
   to 60 quads, each step protecting the loops kept at that resolution (LADDER below; loops counted by FS4's strict
   counter, terms/loops_measure.py). Each cage is a collapse of the previous one, so every level is a subset of the
   same loop structure (a coarse vertex has a parent vertex in the next finer cage: `parent`).
3. every cage vertex is stored as LINEAR WEIGHTS over the ICT LOD2 vertices (its closest point on the closed fine head:
   a triangle + barycentric coordinates, through the zip / cap rules which are linear too), so the cage follows any fit
   of the template exactly: V_cage = W @ V_lod2_fitted (place_cage).

Data: templates/human_head/cages/{cage_<n>.obj (template space), cages.npz (weights CSR, parents, role loops),
cages.json (manifest + licence note)}. Licence: MIT, derived from USC-ICT ICT-FaceKit (Copyright 2020 USC Institute
for Creative Technologies); see templates/human_head/LICENSE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

REPO = HERE.parents[2]
TID = "human_head"
CAGE_DIR = REPO / "templates" / TID / "cages"
TRIM_DOT = 0.5            # an opening ring whose area-weighted mean normal . opening normal is below this turns inwards
TRIM_DOT_EYE = 0.0        # eyes: only the fold behind the lid margin goes; the inner lid ring (the margin, about
                          # perpendicular to the opening) is KEPT, so with the cap it is the second loop around the eye
TRIM_MAX = 10             # bounded rings per opening
CAP_INSET = 0.5           # the cap's inner ring at this fraction of the way to the centre
CLOSED_FEATURES = ("eye_R", "eye_L", "mouth")
# the ladder (coarse -> fine): quads target, loop floor around eyes / mouth, open strokes kept on edges
LADDER: tuple[dict[str, Any], ...] = (
    # FYM-FS9b: the two low rungs are LAID OUT again (terms/head_relayout.py), not collapsed: the collapses ran out at
    # 325 / 635 quads and caved (39 % / 54 % of the fine volume)
    {"name": "cage_60", "quads": 60, "eye": 1, "mouth": 1, "strokes": (), "method": "relayout"},
    {"name": "cage_250", "quads": 250, "eye": 2, "mouth": 2, "strokes": ("jaw", "nasolabial_R", "nasolabial_L"),
     "method": "relayout"},
    {"name": "cage_1000", "quads": 1000, "eye": 2, "mouth": 2,
     "strokes": ("jaw", "nasolabial_R", "nasolabial_L", "nose_bridge", "nose_base", "brow_R", "brow_L"),
     "method": "split"},      # FYM-FS9b: cage_250 split once + refit (the collapsed one was a worse surface than it)
    {"name": "cage_3000", "quads": 3000, "eye": 2, "mouth": 2,
     "strokes": ("jaw", "nasolabial_R", "nasolabial_L", "nose_bridge", "nose_base", "brow_R", "brow_L")},
)
ROLES = ("eye", "mouth", "nose", "jaw", "brow", "nasolabial")
LADDER_METHOD = ("poly-chord collapse (Daniels et al. 2008) of the closed ICT head for cage_3000; global re-layout "
                 "(box-grid layout + eye / mouth sockets, refit after Hoppe et al. 1993; terms/head_relayout.py) for "
                 "cage_60 / cage_250; cage_250 split once + refit for cage_1000; nested; vertex = W @ LOD2 vertices")
LICENCE_NOTE = ("MIT. Derived data: the cages are generated by scripts/structure/terms/head_cages.py from USC-ICT "
                "ICT-FaceKit's generic neutral mesh (templates/human_head/lod2.obj), Copyright (c) 2020 USC Institute "
                "for Creative Technologies, MIT License (templates/human_head/LICENSE).")


# ---------------------------------------------------------------- small helpers

def read_quads_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    V, Q = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            Q.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.asarray(V, float), np.asarray(Q, np.int64)


def quad_normals(V: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-30)[:, None], 0.5 * a


def boundary_loops(Q: np.ndarray) -> list[list[int]]:
    from terms._spikes import load
    st = load("template", ("stitch",))["stitch"]
    return [list(map(int, lp)) for lp in st._directed_boundary_loops(np.asarray(Q, np.int64))]


def edge_count_ok(Q: np.ndarray) -> dict[str, int]:
    """Closed 2-manifold check: every undirected edge in exactly 2 quads, every directed edge once."""
    Q = np.asarray(Q, np.int64)
    d = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    _, uc = np.unique(np.sort(d, 1), axis=0, return_counts=True)
    return {"boundary_edges": int((uc == 1).sum()), "nonmanifold_edges": int((uc > 2).sum()),
            "repeated_directed": int((dc > 1).sum())}


def signed_volume(V: np.ndarray, Q: np.ndarray) -> float:
    from terms.template import quads_to_tris
    F = quads_to_tris(Q)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


# ---------------------------------------------------------------- 1. the closed fine head

class Lin:
    """Vertices as linear combinations of the base (LOD2) vertices: rows of a sparse matrix kept as dicts."""

    def __init__(self, n: int):
        self.rows: list[dict[int, float]] = [{i: 1.0} for i in range(n)]

    def add(self, row: dict[int, float]) -> int:
        self.rows.append({k: v for k, v in row.items() if v != 0.0})
        return len(self.rows) - 1

    @staticmethod
    def mix(rows: list[dict[int, float]], w: list[float]) -> dict[int, float]:
        out: dict[int, float] = {}
        for r, x in zip(rows, w):
            for k, v in r.items():
                out[k] = out.get(k, 0.0) + x * v
        return out

    def matrix(self, n_base: int):
        from scipy.sparse import csr_matrix
        ind, val, ptr = [], [], [0]
        for r in self.rows:
            ks = sorted(r)
            ind += ks
            val += [r[k] for k in ks]
            ptr.append(len(ind))
        return csr_matrix((np.asarray(val, float), np.asarray(ind, np.int64), np.asarray(ptr, np.int64)),
                          shape=(len(self.rows), n_base))


def _ring_layers_trim(V, Q, keep, loop, centre_ref, vq, min_dot: float = TRIM_DOT) -> int:
    """Drop the rings around one opening while they turn inwards (see the module doc); returns rings dropped."""
    n, a = quad_normals(V, Q)
    P = V[loop]
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    pn = Vt[2] if float(Vt[2] @ (c - centre_ref)) > 0 else -Vt[2]      # opening normal, out of the head
    front = set(loop)
    k = 0
    for _ in range(TRIM_MAX):     # bounded
        layer = sorted({q for v in front for q in vq.get(v, []) if keep[q]})
        if not layer:
            break
        L = np.asarray(layer)
        if float(((n[L] @ pn) * a[L]).sum() / max(a[L].sum(), 1e-30)) >= min_dot:
            break
        keep[L] = False
        front = set(Q[L].reshape(-1).tolist()) - front
        k += 1
    return k


def closed_fine_head(root: Path | None = None) -> dict[str, Any]:
    """The closed fine head (see the module doc, step 1): {'V', 'Q', 'W' (sparse rows over LOD2 vertices), 'features',
    'report'}."""
    from terms.template import load_template, compact
    tpl = load_template(TID, root)
    lod = tpl.lods[-1]
    V0 = np.asarray(lod["V"], float)
    Q0 = np.asarray(lod["Q"], np.int64)
    named = {k: np.asarray(v, np.int64) for k, v in lod["loops"].items()}
    centre_ref = V0.mean(0)
    vq: dict[int, list[int]] = {}
    for i, q in enumerate(Q0.tolist()):
        for v in q:
            vq.setdefault(v, []).append(i)
    loops = boundary_loops(Q0)
    cen = {"eye_R": named["eye_R"], "eye_L": named["eye_L"], "mouth": named["mouth_outer"]}
    cen = {k: (V0[ids].mean(0), float(np.linalg.norm(V0[ids] - V0[ids].mean(0), axis=1).mean()))
           for k, ids in cen.items()}

    def which(lp):
        """eye_R / eye_L / mouth when the loop's centre lies within 2 radii of that landmark ring, else neck."""
        c = V0[lp].mean(0)
        d = {k: float(np.linalg.norm(c - x[0])) / x[1] for k, x in cen.items()}
        k = min(d, key=d.get)
        return k if d[k] < 2.0 else "neck"

    keep = np.ones(len(Q0), bool)
    trimmed = {}
    for lp in loops:
        w = which(lp)
        if w != "neck":
            trimmed[w] = _ring_layers_trim(V0, Q0, keep, lp, centre_ref, vq,
                                           TRIM_DOT_EYE if w.startswith("eye") else TRIM_DOT)
    from terms.template import _largest_quad_component
    keep = _largest_quad_component(Q0, keep)
    Q = Q0[keep].copy()
    lin = Lin(len(V0))
    V = V0.copy()
    # mouth zip
    loops = boundary_loops(Q)
    kinds = {}
    for lp in loops:
        kinds.setdefault(which(lp), []).append(lp)
    rep: dict[str, Any] = {"source_quads": int(len(Q0)), "rings_trimmed": trimmed,
                           "openings": {k: [len(x) for x in v] for k, v in kinds.items()}}
    eye_rings = {}
    caps = []
    for k in ("eye_R", "eye_L", "neck", "mouth"):
        for lp in kinds.get(k, []):
            if k == "mouth":
                z = _zip_slit(V, Q, lp, lin)
                if z is not None:
                    V, Q = z
                    rep["mouth_closed"] = "zipped (lip line)"
                    continue
                rep["mouth_closed"] = "cap (zip refused)"
            if k.startswith("eye"):
                eye_rings[k] = list(lp)
                V = _flatten_margin(V, Q, lp, lin)
            V, Q, cap = _cap_ring(V, Q, lp, lin)
            caps.append({"opening": k, **cap})
    rep["caps"] = [{k2: v for k2, v in c.items() if k2 != "verts"} for c in caps]
    # drop vertices nothing uses (zip merges)
    used = np.unique(Q)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    Q = remap[Q]
    V = V[used]
    rows = [lin.rows[i] for i in used.tolist()]
    lin.rows = rows
    chk = edge_count_ok(Q)
    vol = signed_volume(V, Q)
    if vol < 0:
        Q = Q[:, ::-1].copy()
        vol = -vol
    rep.update(quads=int(len(Q)), verts=int(len(V)), **chk, volume=round(vol, 6))
    # features in this numbering
    feats = {}
    for k in ("eye_R", "eye_L"):
        ring = remap[np.asarray(eye_rings[k], np.int64)]
        P = V[ring]
        c = P.mean(0)
        feats[k] = {"name": k, "closed": True, "centre": c, "radius": float(np.linalg.norm(P - c, axis=1).mean()),
                    "ids": ring.tolist()}
    m = remap[named["mouth_outer"]]
    m = m[m >= 0]
    P = V[m]
    feats["mouth"] = {"name": "mouth", "closed": True, "centre": P.mean(0),
                      "radius": float(np.linalg.norm(P - P.mean(0), axis=1).mean()), "ids": m.tolist()}
    for k in ("nose_bridge", "nose_base", "brow_R", "brow_L", "jaw"):
        ids = remap[named[k]]
        feats[k] = {"name": k, "closed": False, "ids": ids[ids >= 0].tolist()}
    # nasolabial folds: nose wing (the ends of nose_base) -> mouth corner (extreme x of mouth_outer)
    mo = remap[named["mouth_outer"]]
    mo = mo[mo >= 0]
    nb = feats["nose_base"]["ids"]
    wings = sorted([nb[0], nb[-1]], key=lambda i: V[i, 0])
    corners = [int(mo[np.argmin(V[mo, 0])]), int(mo[np.argmax(V[mo, 0])])]
    for side, w_, c_ in (("R", wings[0], corners[0]), ("L", wings[1], corners[1])):
        feats[f"nasolabial_{side}"] = {"name": f"nasolabial_{side}", "closed": False, "ids": [int(w_), int(c_)]}
    if np.mean(V[feats["eye_R"]["ids"], 0]) > 0 > np.mean(V[feats["eye_L"]["ids"], 0]):
        pass   # naming follows the template manifest (subject's right / left)
    return {"V": V, "Q": Q, "W": lin, "features": feats, "report": rep, "n_base": int(len(V0))}


def _zip_slit(V, Q, lp, lin):
    """Close a slit opening by merging its two sides pairwise between the extreme-x corners (no new faces). None when
    the sides differ in length or the result is not a closed-manifold patch there."""
    lp = list(lp)
    xs = V[lp, 0]
    m = len(lp)
    if m % 2:
        return None
    # the corners: the pair of opposite ring positions (m / 2 apart: equal sides) spanning the widest x
    i0 = int(np.argmax([xs[(i + m // 2) % m] - xs[i] for i in range(m)]))
    i1 = (i0 + m // 2) % m
    A = [lp[(i0 + k) % m] for k in range((i1 - i0) % m + 1)]
    B = [lp[(i1 + k) % m] for k in range((i0 - i1) % m + 1)]
    a_in, b_in = A[1:-1], B[1:-1][::-1]
    if len(a_in) != len(b_in) or not a_in:
        return None
    parent = np.arange(len(V))
    V2 = V.copy()
    for a, b in zip(a_in, b_in):
        parent[b] = a
        V2[a] = 0.5 * (V[a] + V[b])
    Q2 = parent[Q]
    s = np.sort(Q2, 1)
    if (s[:, 1:] == s[:, :-1]).any():
        return None
    d = np.stack([Q2, np.roll(Q2, -1, 1)], 2).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    if (dc > 1).any():
        return None
    for a, b in zip(a_in, b_in):
        lin.rows[a] = Lin.mix([lin.rows[a], lin.rows[b]], [0.5, 0.5])
    return V2, dissolve_doublets(Q2)


def dissolve_doublets(Q: np.ndarray, max_iter: int = 64) -> np.ndarray:
    """Remove DOUBLETS (an interior vertex in only two quads, which then share two edges: the zip leaves one at each
    mouth corner) by merging the two quads into one (Daniels et al. 2008, doublet removal): (v, a, x, b) + (v, b, y, a)
    -> (a, x, b, y). Bounded by max_iter."""
    Q = np.asarray(Q, np.int64).copy()
    for _ in range(max_iter):
        nq = np.bincount(Q.reshape(-1))
        done = False
        for v in np.flatnonzero(nq == 2).tolist():
            qs = np.flatnonzero((Q == v).any(1))
            q1, q2 = [list(np.roll(Q[i], -int(np.flatnonzero(Q[i] == v)[0]))) for i in qs]
            _, a, x, b = q1
            _, b2, y, a2 = q2
            if (a2, b2) != (a, b):
                continue                  # not a doublet (a boundary vertex in two quads)
            keep = np.ones(len(Q), bool)
            keep[qs] = False
            Q = np.vstack([Q[keep], np.asarray([[a, x, b, y]], np.int64)])
            done = True
            break
        if not done:
            break
    return Q


EYE_MARGIN_T = 0.3       # the kept inner lid ring is moved this far from the outer lid ring towards its centre


def _flatten_margin(V, Q, lp, lin):
    """The kept inner lid ring (the margin, facing across the eye opening: upper lid facing the lower one, a double
    wall) laid into the lid's own surface: each ring vertex := lerp(its outward neighbours' mean, the outer ring's
    centre, EYE_MARGIN_T). Linear in the base vertices, so the weights stay exact; the loop topology is unchanged and
    the cap closes a near-flat disc (the input's own eye is closed flat)."""
    ring = set(lp)
    nb: dict[int, set[int]] = {v: set() for v in lp}
    for q in np.asarray(Q).tolist():
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            if a in ring and b not in ring:
                nb[a].add(b)
            if b in ring and a not in ring:
                nb[b].add(a)
    outer = {v: sorted(nb[v]) for v in lp}
    ov = sorted({o for v in lp for o in outer[v]})
    c_row = Lin.mix([lin.rows[o] for o in ov], [1.0 / len(ov)] * len(ov))
    c = V[ov].mean(0)
    V = V.copy()
    for v in lp:
        os_ = outer[v]
        if not os_:
            continue
        orow = Lin.mix([lin.rows[o] for o in os_], [1.0 / len(os_)] * len(os_))
        lin.rows[v] = Lin.mix([orow, c_row], [1 - EYE_MARGIN_T, EYE_MARGIN_T])
        V[v] = (1 - EYE_MARGIN_T) * V[os_].mean(0) + EYE_MARGIN_T * c
    return V


def _cap_ring(V, Q, lp, lin):
    """Flat cap of one boundary loop: an inset ring (CAP_INSET of the way to the centre) + a centre fan paired into
    quads (one pole of valence m/2). The boundary half-edge a -> b has the mesh on its left: the cap uses b -> a."""
    lp = list(lp)
    m = len(lp)
    c = V[lp].mean(0)
    crow = Lin.mix([lin.rows[i] for i in lp], [1.0 / m] * m)
    newV = []
    s = []
    for i in lp:
        s.append(len(V) + len(newV))
        newV.append((1 - CAP_INSET) * V[i] + CAP_INSET * c)
        lin.add(Lin.mix([lin.rows[i], crow], [1 - CAP_INSET, CAP_INSET]))
    quads = [[lp[(i + 1) % m], lp[i], s[i], s[(i + 1) % m]] for i in range(m)]
    if m % 2 == 0:
        ci = len(V) + len(newV)
        newV.append(c)
        lin.add(crow)
        quads += [[ci, s[(i + 2) % m], s[i + 1], s[i]] for i in range(0, m, 2)]
        centre = [ci]
    else:
        # odd ring: two centre vertices on the ring's long axis split it into an even fan (rare; kept all quads)
        raise ValueError(f"odd cap ring ({m}): not supported")
    V = np.vstack([V, np.asarray(newV)])
    Q = np.vstack([Q, np.asarray(quads, np.int64)])
    return V, Q, {"ring": m, "inset": s, "centre": centre, "verts": s + centre}


# ---------------------------------------------------------------- 2. the ladder

def _closest_tri_bary(P: np.ndarray, V: np.ndarray, F: np.ndarray, tree=None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point of each P on the triangles (V, F): triangle index, barycentric coordinates, distance."""
    import terms as T
    from scipy.spatial import cKDTree
    tree = tree if tree is not None else cKDTree(V[F].mean(1))
    k = int(min(16, len(F)))
    _, J = tree.query(P, k=k)
    J = J.reshape(len(P), k)
    best = np.full(len(P), np.inf)
    bj = np.zeros(len(P), np.int64)
    bc = P.copy()
    for col in range(k):
        T3 = V[F[J[:, col]]]
        c = T._closest_on_tri(P, T3[:, 0], T3[:, 1], T3[:, 2])
        d = np.linalg.norm(c - P, axis=1)
        mm = d < best
        best[mm] = d[mm]
        bj[mm] = J[mm, col]
        bc[mm] = c[mm]
    T3 = V[F[bj]]
    v0, v1, v2 = T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0], bc - T3[:, 0]
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    B = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    B /= B.sum(1, keepdims=True)
    return bj, B, best


def _stroke_feats(V: np.ndarray, Q: np.ndarray, feats: dict[str, Any], names) -> tuple[list, np.ndarray]:
    """Open strokes as edge paths of the mesh (shortest edge paths through their vertices) + a pin label per vertex."""
    from terms.template import edge_ring
    pin = np.full(len(V), -1, np.int64)
    out = []
    for i, nm in enumerate(names):
        f = feats.get(nm)
        if not f or len(f["ids"]) < 2:
            continue
        path = edge_ring(V, Q, list(f["ids"]), False)
        if len(path) < 2:
            continue
        pin[np.asarray(path)] = i
        out.append({"name": nm, "points": V[path], "path": path})
    return out, pin


def build_ladder(root: Path | None = None, log=print, ckpt: Path | None = None) -> dict[str, Any]:
    """The whole ladder (coarse -> fine) as a dict of cages {name: {V, Q, W (csr over LOD2), parent, roles, report}}."""
    from terms import chord_lod as CL
    from terms.template import quads_to_tris
    from terms.loops_measure import closed_quad_loops, loops_around
    fine = closed_fine_head(root)
    Vf, Qf = fine["V"], fine["Q"]
    Wf = fine["W"].matrix(fine["n_base"])
    Ff = quads_to_tris(Qf)
    feats = fine["features"]
    closed = [feats[k] for k in CLOSED_FEATURES]

    tree_f = None

    def proj(P):
        bj, B, _ = _closest_tri_bary(P, Vf, Ff, tree_f)
        return (Vf[Ff[bj]] * B[:, :, None]).sum(1)

    nf_ = np.cross(Vf[Ff[:, 1]] - Vf[Ff[:, 0]], Vf[Ff[:, 2]] - Vf[Ff[:, 0]])
    from scipy.spatial import cKDTree
    ref = (Vf, Ff, nf_ / np.maximum(np.linalg.norm(nf_, axis=1), 1e-30)[:, None], cKDTree(Vf[Ff].mean(1)))
    tree_f = ref[3]
    slow = CL._stroke_shares
    CL._stroke_shares = stroke_shares         # the same numbers, faster (edge set built once); restored below

    cages: dict[str, Any] = {"fine": {"V": Vf, "Q": Qf, "W": Wf, "parent": None, "report": fine["report"]}}
    V, Q = Vf, Qf
    cur_feats = {k: dict(v) for k, v in feats.items()}
    prev_name = "fine"
    import pickle
    done = pickle.loads(ckpt.read_bytes()) if (ckpt is not None and ckpt.is_file()) else {}
    for spec in LADDER[::-1]:
        if spec["name"] in done:          # resume: this step finished in an earlier (killed) build
            cages[spec["name"]], cur_feats = done[spec["name"]]
            V, Q = cages[spec["name"]]["V"], cages[spec["name"]]["Q"]
            prev_name = spec["name"]
            log(f"{spec['name']}: resumed ({len(Q)} quads)")
            continue
        if spec.get("method") in ("relayout", "split"):
            continue                      # FYM-FS9b: built from the closed fine head after the collapses (derived_rungs)
        strokes, pin_s = _stroke_feats(V, Q, cur_feats, spec["strokes"])
        pin = pin_s.copy()
        for j, k in enumerate(CLOSED_FEATURES[:2]):        # the lid rings keep their line (label per eye)
            ids = np.asarray(cur_feats[k].get("ring_ids", cur_feats[k]["ids"]), np.int64)
            pin[ids[pin[ids] < 0]] = 100 + j
        prot = [{"name": f["name"], "centre": f["centre"], "radius": f["radius"]} for f in closed]
        floors = {"eye_R": spec["eye"], "eye_L": spec["eye"], "mouth": spec["mouth"]}
        import time
        t0 = time.time()
        Vn, Qn, rep = _reduce_with_floors(CL, V, Q, spec["quads"], prot, floors, proj, strokes, pin, ref, log)
        rep["seconds"] = round(time.time() - t0, 1)
        # parents: a ONE-TO-ONE assignment to the finer cage's vertices of least total distance (Hungarian method,
        # scipy linear_sum_assignment): the morph target of each coarse vertex
        from scipy.spatial import cKDTree
        from scipy.optimize import linear_sum_assignment
        Dm = np.linalg.norm(Vn[:, None, :] - V[None, :, :], axis=2)
        _, parent = linear_sum_assignment(Dm)
        # follow the features: nearest new vertex of each feature vertex
        tr = cKDTree(Vn)
        nf = {}
        for k, f in cur_feats.items():
            ids = np.unique(tr.query(V[np.asarray(f["ids"], np.int64)])[1]) if len(f["ids"]) else np.zeros(0, int)
            g = dict(f)
            g["ids"] = [int(i) for i in tr.query(V[np.asarray(f["ids"], np.int64)])[1]] if len(f["ids"]) else []
            g["ids"] = list(dict.fromkeys(g["ids"]))
            nf[k] = g
        cur_feats = nf
        bj, B, dist = _closest_tri_bary(Vn, Vf, Ff)
        Wn = _weights_from_bary(Wf, Ff[bj], B)
        rep.update(edge_count_ok(Qn), volume=round(signed_volume(Vn, Qn), 6), max_off_fine=float(dist.max()))
        roles = role_loops(Vn, Qn, cur_feats)
        log(f"{spec['name']}: {len(Qn)} quads, loops {rep['loops_after']}, strokes {rep['stroke_share_after']}")
        cages[spec["name"]] = {"V": Vn, "Q": Qn, "W": Wn, "parent": np.asarray(parent, np.int64), "parent_of": prev_name,
                               "roles": roles, "report": rep, "spec": spec}
        V, Q = Vn, Qn
        prev_name = spec["name"]
        if ckpt is not None:
            done[spec["name"]] = (cages[spec["name"]], cur_feats)
            ckpt.write_bytes(pickle.dumps(done))
    CL._stroke_shares = slow
    cages.update(derived_rungs(fine, cages, log))
    cages["fine"]["roles"] = role_loops(Vf, Qf, feats)
    return {"cages": cages, "features": feats}


def _fine_feature_paths(Vf: np.ndarray, Qf: np.ndarray, feats: dict[str, Any]) -> dict[str, list[int]]:
    """Feature vertex ids in the closed fine head's numbering, open strokes as edge paths (as save_ladder writes)."""
    from terms.template import edge_ring
    out = {}
    for k, f in feats.items():
        ids = [int(i) for i in f["ids"]]
        if not f["closed"] and len(ids) >= 2:
            ids = [int(i) for i in edge_ring(Vf, Qf, ids, False)] or ids
        out[k] = ids
    return out


def _rung_entry(name: str, Vn: np.ndarray, Qn: np.ndarray, Wn, fine: dict[str, Any], rep: dict[str, Any],
                spec: dict[str, Any]) -> dict[str, Any]:
    """A derived rung's ladder entry: features followed to its vertices (nearest), role loops, the report with the
    strict loop counts, stroke shares and the largest distance off the fine head. Parents are set by the caller."""
    from terms.template import quads_to_tris
    from terms.loops_measure import count_feature_loops
    from scipy.spatial import cKDTree
    Vf, Qf, feats = fine["V"], fine["Q"], fine["features"]
    paths = _fine_feature_paths(Vf, Qf, feats)
    tr = cKDTree(Vn)
    cur = {}
    for k, f in feats.items():
        g = dict(f)
        g["ids"] = list(dict.fromkeys(int(i) for i in tr.query(Vf[np.asarray(f["ids"], np.int64)])[1])) \
            if len(f["ids"]) else []
        cur[k] = g
    closed = [{"name": k, "centre": feats[k]["centre"], "radius": feats[k]["radius"], "closed": True}
              for k in CLOSED_FEATURES]
    strokes = [{"name": k, "points": Vf[np.asarray(p, np.int64)]} for k, p in paths.items()
               if not feats[k]["closed"] and len(p) >= 2]
    _, _, dist = _closest_tri_bary(Vn, Vf, quads_to_tris(Qf))
    rep = dict(rep)
    rep.update(edge_count_ok(Qn), loops_after=count_feature_loops(Vn, Qn, closed),
               stroke_share_after=stroke_shares(Vn, Qn, strokes), max_off_fine=float(dist.max()),
               floor=int(spec["eye"]))
    return {"V": Vn, "Q": Qn, "W": Wn, "parent": None, "parent_of": None, "roles": role_loops(Vn, Qn, cur),
            "report": rep, "spec": spec}


def _hungarian_parent(Vn: np.ndarray, V_finer: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment
    Dm = np.linalg.norm(Vn[:, None, :] - V_finer[None, :, :], axis=2)
    return np.asarray(linear_sum_assignment(Dm)[1], np.int64)


def derived_rungs(fine: dict[str, Any], cages: dict[str, Any], log=print) -> dict[str, Any]:
    """FYM-FS9b: the rungs NOT made by collapses, from the closed fine head (terms/head_relayout.py): cage_250 and
    cage_60 by the global re-layout, cage_1000 as cage_250 split once + refit. Parents: cage_60 -> cage_250 and
    cage_1000 -> cage_3000 by the one-to-one least-distance assignment (Hungarian method, as the collapsed rungs);
    cage_250 -> cage_1000 exact (the split keeps cage_250's vertices as cage_1000's first vertices)."""
    from terms import head_relayout as HR
    from terms.template import quads_to_tris
    Vf, Qf = fine["V"], fine["Q"]
    Wf = fine["W"].matrix(fine["n_base"]) if isinstance(fine["W"], Lin) else fine["W"]
    feats = fine["features"]
    paths = _fine_feature_paths(Vf, Qf, feats)
    fr = HR.HeadFrame(Vf, quads_to_tris(Qf))
    S = fr.star_samples()
    by = {sp["name"]: sp for sp in LADDER}
    hs = {r["name"]: r for r in HR.LOW_RUNGS}
    out: dict[str, Any] = {}
    r = HR.build_low_rung(hs["cage_250"], Vf, Qf, Wf, feats, fr, S, log=log, fine_ids=paths)
    out["cage_250"] = _rung_entry("cage_250", r["V"], r["Q"], r["W"], fine, r["report"], by["cage_250"])
    s = HR.build_split_rung(r["V"], r["Q"], Vf, Qf, Wf, feats, HR.SPLIT_RUNG, fr, S, log=log)
    out["cage_1000"] = _rung_entry("cage_1000", s["V"], s["Q"], s["W"], fine, s["report"], by["cage_1000"])
    out["cage_250"].update(parent=s["parent_of_coarse"], parent_of="cage_1000")
    if "cage_3000" in cages:
        V3 = cages["cage_3000"]["V"]
        out["cage_1000"].update(parent=_hungarian_parent(s["V"], V3), parent_of="cage_3000")
    r60 = HR.build_low_rung(hs["cage_60"], Vf, Qf, Wf, feats, fr, S, log=log, fine_ids=paths)
    out["cage_60"] = _rung_entry("cage_60", r60["V"], r60["Q"], r60["W"], fine, r60["report"], by["cage_60"])
    out["cage_60"].update(parent=_hungarian_parent(r60["V"], r["V"]), parent_of="cage_250")
    return out


def rebuild_derived(cage_dir: Path = CAGE_DIR, log=print) -> dict[str, Any]:
    """FYM-FS9b: rebuild only the derived rungs (cage_60 / cage_250 / cage_1000) inside the committed ladder data:
    cage_3000 and the fine head stay byte for byte (their collapse build is the slow part). Writes cage_<n>.obj,
    cages.npz, cages.json."""
    from terms.template import load_template
    man = json.loads((cage_dir / "cages.json").read_text())
    A = dict(np.load(cage_dir / "cages.npz"))
    lad = {c["name"]: c for c in load_ladder(cage_dir)}
    V2 = np.asarray(load_template(TID).lods[-1]["V"], float)
    fine = closed_fine_head()
    Vf = np.asarray(lad["fine"]["W"] @ V2)
    if np.abs(Vf - fine["V"]).max() > 1e-6 or not np.array_equal(lad["fine"]["Q"], fine["Q"]):
        raise RuntimeError("committed fine head differs from closed_fine_head(): run the full build")
    fine = dict(fine, W=lad["fine"]["W"])
    cages = {"cage_3000": {"V": np.asarray(lad["cage_3000"]["W"] @ V2)}} if "cage_3000" in lad else {}
    new = derived_rungs(fine, cages, log)
    for nm, c in new.items():
        with open(cage_dir / f"{nm}.obj", "w") as f:
            f.write(f"# {nm}: {len(c['Q'])} quads. {LICENCE_NOTE}\n")
            f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in c["V"]))
            f.write("".join("f " + " ".join(str(int(i) + 1) for i in q) + "\n" for q in c["Q"]))
        W = c["W"].tocsr()
        A[f"{nm}_Q"] = c["Q"].astype(np.int32)
        A[f"{nm}_W_data"] = W.data.astype(np.float64)      # affine weights off the surface: full precision
        A[f"{nm}_W_indices"] = W.indices.astype(np.int32)
        A[f"{nm}_W_indptr"] = W.indptr.astype(np.int32)
        A[f"{nm}_parent"] = c["parent"].astype(np.int32)
        rep = {k: v for k, v in c["report"].items() if isinstance(v, (int, float, str, bool, dict, list))}
        rep["volume"] = round(signed_volume(c["V"], c["Q"]), 6)
        entry = {"name": nm, "quads": int(len(c["Q"])), "verts": int(len(c["V"])), "parent_of": c["parent_of"],
                 "roles": {r: len(v) for r, v in c["roles"].items()}, "role_loops": c["roles"],
                 "report": _jsonable(rep)}
        man["cages"] = [entry if e["name"] == nm else e for e in man["cages"]]
    man["cages"].sort(key=lambda x: x["quads"])
    man["method"] = LADDER_METHOD
    np.savez_compressed(cage_dir / "cages.npz", **A)
    (cage_dir / "cages.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    _LADDER_CACHE.pop(str(cage_dir), None)
    return man


QC_MAX_ROUNDS = 300          # bounded quad-collapse rounds per ladder step
QC_MAX_REJECTS = 2000
QC_FOLD_DOT = 0.0            # a collapse is refused when a quad around the merged vertex flips (normal . its own
                             # pre-collapse normal < this)
QC_GEO_TOL = 0.25            # ... or when a quad around it lies off the fine head by more than this x its mean edge
QC_STATS: dict[str, int] = {}   # rejection reasons of the quad collapses (diagnostics)
ALTERNATE = 6                # chord rounds and quad-collapse rounds alternate at most this often per ladder step


def _reduce_with_floors(CL, V, Q, target, prot, floors, proj, strokes, pin, ref=None, log=None):
    """One ladder step: poly-chord collapse (chord_lod.reduce_keep_loops) while chords can go, then QUAD COLLAPSES
    (diagonal collapse: Daniels et al. 2008's local operation, also Tarini et al. 2010's 'diagonal collapse'), which
    remove one quad each and keep the mesh all quads, alternating (a quad collapse can free a chord). Every accepted
    step keeps the loop floors around the eyes / mouth and the stroke floors (FS8's checks)."""
    f = max(floors.values())
    if f != min(floors.values()):
        raise ValueError("mixed floors not used")
    rep_all: dict[str, Any] = {"chord_collapses": 0, "quad_collapses": 0}
    base = CL._loop_counts(V, Q, prot)
    s_base = CL._stroke_shares(V, Q, strokes)
    for _ in range(ALTERNATE):        # bounded
        n0 = len(Q)
        V, Q, rep = CL.reduce_keep_loops(V, Q, target, prot, proj, floor=f, strokes=strokes, pinned=pin,
                                         return_pin=True)
        pin = rep.pop("pin")
        rep_all["chord_collapses"] += rep["collapses"]
        if len(Q) <= target:
            break
        V, Q, pin, nq = quad_collapse(CL, V, Q, target, prot, {k: min(f, v) for k, v in base.items()}, proj, strokes,
                                      {k: min(CL.STROKE_FLOOR, v) for k, v in s_base.items()}, pin, ref, log)
        rep_all["quad_collapses"] += nq
        if len(Q) <= target or len(Q) == n0:
            break
    rep_all.update(quads=int(len(Q)), target_quads=int(target), loops_before=base, loops_after=CL._loop_counts(V, Q, prot),
                   floor=f, stroke_share_before=s_base, stroke_share_after=CL._stroke_shares(V, Q, strokes),
                   method="poly-chord collapse + quad (diagonal) collapse, Daniels et al. 2008")
    return V, Q, rep_all


def _valence(Q, n):
    return np.bincount(np.asarray(Q).reshape(-1), minlength=n)


def _quad_ok(Qn: np.ndarray) -> bool:
    s = np.sort(Qn, 1)
    if (s[:, 1:] == s[:, :-1]).any():
        return False
    d = np.stack([Qn, np.roll(Qn, -1, 1)], 2).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    if (dc > 1).any():
        return False
    _, uc = np.unique(np.sort(d, 1), axis=0, return_counts=True)
    if (uc != 2).any():
        return False
    nq = np.bincount(Qn.reshape(-1))
    return not ((nq > 0) & (nq < 3)).any()


def quad_collapse(CL, V, Q, target, prot, need, proj, strokes, s_need, pin, ref=None, log=None):
    """Greedy diagonal collapses towards `target` quads: quad (a, b, c, d) -> a and c merged (midpoint projected onto
    the reference; onto the pinned one when one end is pinned; refused across two different pins). Cheapest first:
    diagonal length x (1 + the valence irregularity added) x NEAR_FEATURE_COST near a protected feature; a batch of
    collapses with disjoint 1-rings per round, checked (manifold all-quad, no doublet, no fold, loop + stroke floors);
    a failing batch is split in halves (bounded recursion) down to single collapses, which are banned when they fail.
    Vertex ids stay fixed during the search (compacted at the end). Returns V, Q, pin, collapses."""
    from scipy.spatial import cKDTree
    from terms.loops_measure import closed_quad_loops, loops_around
    V = np.asarray(V, float).copy()
    Q = np.asarray(Q, np.int64).copy()
    pin = np.asarray(pin, np.int64).copy()
    cen = np.array([p["centre"] for p in prot]) if prot else np.zeros((0, 3))
    rad = np.array([p["radius"] for p in prot]) if prot else np.zeros(0)
    if strokes:
        sp = [np.asarray(s_["points"], float) for s_ in strokes]
        cen = np.vstack([cen] + sp)
        rad = np.concatenate([rad] + [np.full(len(p_), max(1e-9, 0.15 * float(np.linalg.norm(np.ptp(p_, 0)))))
                                      for p_ in sp])
    banned: list[np.ndarray] = []
    state = {"V": V, "Q": Q, "done": 0, "rejects": 0}

    def ok(Vn, Qn, merged, old_n):
        if not _quad_ok(Qn):
            QC_STATS["invalid"] = QC_STATS.get("invalid", 0) + 1
            return False
        # the quads around the merged vertices must not flip: their normal against the same quad's normal before
        # the collapse (old_n, one row per quad of Qn; NaN for the quads a doublet removal made)
        m = np.isin(Qn, merged).any(1) & np.isfinite(old_n[:, 0])
        if m.any():
            nq, _ = quad_normals(Vn, Qn[m])
            if float((nq * old_n[m]).sum(1).min()) < QC_FOLD_DOT:
                QC_STATS["fold"] = QC_STATS.get("fold", 0) + 1
                return False
        if ref is not None:
            # the quads around the merged vertices must stay ON the head: a quad whose centre lies off the fine
            # surface by more than QC_GEO_TOL x its mean edge cuts through the inside (chains of collapses otherwise
            # cave the head in: volume 0.0023 vs 0.050 at 357 quads before this guard)
            mm = np.isin(Qn, merged).any(1)
            Qm = Qn[mm]
            if len(Qm):
                _, _, dg = _closest_tri_bary(Vn[Qm].mean(1), ref[0], ref[1], ref[3] if len(ref) > 3 else None)
                el = np.linalg.norm(Vn[Qm] - Vn[np.roll(Qm, -1, 1)], axis=2).mean(1)
                if (dg > QC_GEO_TOL * el).any():
                    QC_STATS["off_surface"] = QC_STATS.get("off_surface", 0) + 1
                    return False
        cnt = CL._loop_counts(Vn, Qn, prot)
        if not all(cnt[k] >= need[k] for k in need):
            QC_STATS["loops"] = QC_STATS.get("loops", 0) + 1
            return False
        sh = stroke_shares(Vn, Qn, strokes)
        return all(sh[k] >= s_need[k] for k in s_need)

    def apply(pairs, mode="mid"):
        V0_, Q0_ = state["V"], state["Q"]
        parent = np.arange(len(V0_))
        Vn = V0_.copy()
        moved = []
        dropkeys = set()
        for a, c in pairs:
            if pin[a] >= 0 and pin[c] >= 0 and pin[a] != pin[c]:
                return None
            if pin[c] >= 0 and pin[a] < 0:
                a, c = c, a
            parent[c] = a
            if pin[a] < 0:
                # the merged vertex: the midpoint (projected), or one of the two ends as they are
                Vn[a] = 0.5 * (V0_[a] + V0_[c]) if mode == "mid" else (V0_[a] if mode == "a" else V0_[c])
                if mode == "mid":
                    moved.append(a)
            dropkeys.add((min(a, c), max(a, c)))
        # the collapsed quads: those holding both ends of a pair
        hold = np.zeros(len(Q0_), bool)
        for a, c in dropkeys:
            hold |= (Q0_ == a).any(1) & (Q0_ == c).any(1)
        Qn = parent[Q0_[~hold]]
        n_old, _ = quad_normals(V0_, Q0_[~hold])
        # doublets the collapse made (a valence-3 neighbour left in two quads): removed at once (Daniels et al.
        # 2008's cleanup), the two quads merged into one
        n_before = len(Qn)
        Qn = dissolve_doublets(Qn)
        if len(Qn) < n_before:
            # dissolve_doublets keeps the untouched rows in order and appends each merged quad: compare by vertex set
            old_map = {tuple(sorted(q)): n_old[i] for i, q in enumerate(parent[Q0_[~hold]].tolist())}
            n_old = np.array([old_map.get(tuple(sorted(q)), np.full(3, np.nan)) for q in Qn.tolist()])
        if moved:
            mv = np.asarray(moved)
            Vn[mv] = proj(Vn[mv])
        return Vn, Qn, np.asarray([parent[a] for a, _ in pairs], np.int64), n_old

    def attempt(pairs, depth=0):
        r = apply(pairs)
        if r is not None and ok(*r):
            state["V"], state["Q"] = r[0], r[1]
            state["done"] += len(pairs)
            return
        if len(pairs) == 1:
            for mode in ("a", "c"):          # a midpoint that folds a neighbour: keep one end where it is
                r = apply(pairs, mode)
                if r is not None and ok(*r):
                    state["V"], state["Q"] = r[0], r[1]
                    state["done"] += 1
                    return
        if len(pairs) == 1 or depth >= 8:
            state["rejects"] += len(pairs)
            for a, c in pairs:
                banned.append(0.5 * (state["V"][a] + state["V"][c]))
            return
        h = len(pairs) // 2
        attempt(pairs[:h], depth + 1)
        attempt(pairs[h:], depth + 1)

    for rnd in range(QC_MAX_ROUNDS):          # bounded
        V, Q = state["V"], state["Q"]
        if len(Q) <= target or state["rejects"] >= QC_MAX_REJECTS:
            break
        val = _valence(Q, len(V))
        # the loops that carry each feature's floor (the `need` loops nearest the feature's own radius) are kept out of
        # the candidates: a collapse touching one changes a valence on it and breaks it (most rejections otherwise)
        guard = np.zeros(len(V), bool)
        if prot:
            Lq = closed_quad_loops(V, Q)
            for p_ in prot:
                around = [lp for lp in Lq if loops_around(V, [lp], p_["centre"], p_["radius"])]
                around.sort(key=lambda lp: abs(float(np.linalg.norm(V[lp] - p_["centre"], axis=1).mean())
                                               - p_["radius"]))
                for lp in around[:need.get(p_["name"], 0)]:
                    guard[np.asarray(lp)] = True
        C = []
        for k in (0, 1):
            a, b, c, d = Q[:, k], Q[:, k + 1], Q[:, (k + 2) % 4], Q[:, (k + 3) % 4]
            C.append(np.stack([np.arange(len(Q)), a, b, c, d], 1))
        C = np.vstack(C)
        qi, a, b, c, d = C.T
        okp = ~((pin[a] >= 0) & (pin[c] >= 0) & (pin[a] != pin[c]))
        okp &= ~guard[Q[qi]].any(1)
        mid = 0.5 * (V[a] + V[c])
        if banned:
            okp &= cKDTree(np.asarray(banned)).query(mid)[0] > 1e-9
        dev0 = np.abs(val[a] - 4) + np.abs(val[c] - 4) + np.abs(val[b] - 4) + np.abs(val[d] - 4)
        dev1 = np.abs(val[a] + val[c] - 6) + np.abs(val[b] - 5) + np.abs(val[d] - 5)
        ln = np.linalg.norm(V[a] - V[c], axis=1)
        near = (np.linalg.norm(mid[:, None, :] - cen[None], axis=2) / rad[None] <= CL.NEAR_FEATURE_K).any(1) \
            if len(cen) else np.zeros(len(C), bool)
        cost = ln * (1.0 + np.maximum(0, dev1 - dev0)) * np.where(near, CL.NEAR_FEATURE_COST, 1.0)
        idx = np.flatnonzero(okp)
        if not len(idx):
            break
        idx = idx[np.argsort(cost[idx], kind="stable")]
        excess = len(Q) - target
        vq: dict[int, list[int]] = {}
        for i_, q in enumerate(Q.tolist()):
            for v in q:
                vq.setdefault(v, []).append(i_)
        pairs, used_v = [], set()
        cap = max(1, min(64, excess // 3))
        for i_ in idx.tolist():
            ring = {v for x in Q[qi[i_]].tolist() for qq in vq[x] for v in Q[qq].tolist()}
            if ring & used_v:
                continue
            pairs.append((int(a[i_]), int(c[i_])))
            used_v |= ring
            if len(pairs) >= cap:
                break
        n_before = state["done"]
        attempt(pairs)
        if log and rnd % 10 == 0:
            log(f"  quad collapse round {rnd}: {len(state['Q'])} quads, rejects {state['rejects']}")
        if state["done"] == n_before and len(pairs) == len(idx):
            break
    V, Q = state["V"], state["Q"]
    used, inv = np.unique(Q, return_inverse=True)
    return V[used], inv.reshape(Q.shape).astype(np.int64), pin[used], state["done"]


def stroke_shares(V: np.ndarray, Q: np.ndarray, strokes: list[dict[str, Any]]) -> dict[str, float]:
    """chord_lod._stroke_shares (the same numbers: share of each stroke's samples within 0.25 x the median edge of a
    mesh edge), with the edge set built once for all strokes."""
    from terms.chord_lod import STROKE_TOL
    from scipy.spatial import cKDTree
    if not strokes:
        return {}
    Q = np.asarray(Q, np.int64)
    h = float(np.median(np.linalg.norm(V[Q[:, 1]] - V[Q[:, 0]], axis=1)))
    tol = STROKE_TOL * h
    E = np.unique(np.sort(np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    A, B = V[E[:, 0]], V[E[:, 1]]
    tr = cKDTree(0.5 * (A + B))
    half = 0.5 * float(np.linalg.norm(B - A, axis=1).max())
    out = {}
    for s_ in strokes:
        pts = np.asarray(s_["points"], float)
        if len(pts) < 2:
            out[s_["name"]] = 0.0
            continue
        S = [pts[i] * (1 - t) + pts[i + 1] * t for i in range(len(pts) - 1)
             for t in np.linspace(0, 1, 6, endpoint=False)] + [pts[-1]]
        ok_ = 0
        for p_ in S:
            ids = tr.query_ball_point(p_, half + tol)
            if not ids:
                continue
            a_, b_ = A[ids], B[ids]
            ab = b_ - a_
            t = np.clip(((p_ - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
            ok_ += float(np.linalg.norm(a_ + t[:, None] * ab - p_, axis=1).min()) <= tol
        out[s_["name"]] = round(float(ok_ / len(S)), 3)
    return out


def _weights_from_bary(Wf, tri, B):
    from scipy.sparse import csr_matrix
    n = len(tri)
    rows = np.repeat(np.arange(n), 3)
    S = csr_matrix((B.reshape(-1), (rows, tri.reshape(-1))), shape=(n, Wf.shape[0]))
    W = (S @ Wf).tocsr()
    W.eliminate_zeros()
    return W


def role_loops(V: np.ndarray, Q: np.ndarray, feats: dict[str, Any]) -> dict[str, list[list[int]]]:
    """Edges by ROLE for colouring / counting: the closed quad loops around each eye / the mouth (FS4's strict counter)
    and the open strokes (nose, jaw, brow, nasolabial) as edge paths."""
    from terms.loops_measure import closed_quad_loops, loops_around
    from terms.template import edge_ring
    L = closed_quad_loops(V, Q)
    out: dict[str, list[list[int]]] = {r: [] for r in ROLES}
    for k in CLOSED_FEATURES:
        f = feats[k]
        role = "eye" if k.startswith("eye") else "mouth"
        for lp in L:
            if loops_around(V, [lp], f["centre"], f["radius"]):
                out[role].append([int(x) for x in lp])
    for k, f in feats.items():
        if f.get("closed") or len(f.get("ids", [])) < 2:
            continue
        role = ("nose" if k.startswith("nose") else "jaw" if k == "jaw" else "brow" if k.startswith("brow")
                else "nasolabial")
        p = edge_ring(V, Q, list(f["ids"]), False)
        if len(p) >= 2:
            out[role].append([int(x) for x in p])
    return out


# ---------------------------------------------------------------- 3. data files + placement

def save_ladder(lad: dict[str, Any], out_dir: Path = CAGE_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    man: dict[str, Any] = {"schema": "fymesher.head_cages/1", "template": TID, "licence": "MIT",
                           "licence_note": LICENCE_NOTE, "method": LADDER_METHOD, "cages": []}
    for name, c in lad["cages"].items():
        V, Q, W = c["V"], c["Q"], c["W"].tocsr()
        if name != "fine":
            with open(out_dir / f"{name}.obj", "w") as f:
                f.write(f"# {name}: {len(Q)} quads. {LICENCE_NOTE}\n")
                f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
                f.write("".join("f " + " ".join(str(int(i) + 1) for i in q) + "\n" for q in Q))
        arrays[f"{name}_Q"] = Q.astype(np.int32)
        relaid = any(sp["name"] == name and sp.get("method") in ("relayout", "split") for sp in LADDER)
        arrays[f"{name}_W_data"] = W.data.astype(np.float64 if relaid else np.float32)
        arrays[f"{name}_W_indices"] = W.indices.astype(np.int32)
        arrays[f"{name}_W_indptr"] = W.indptr.astype(np.int32)
        if c.get("parent") is not None:
            arrays[f"{name}_parent"] = c["parent"].astype(np.int32)
        rep = {k: v for k, v in c["report"].items() if isinstance(v, (int, float, str, bool, dict, list))}
        man["cages"].append({"name": name, "quads": int(len(Q)), "verts": int(len(V)), "parent_of": c.get("parent_of"),
                             "roles": {r: len(v) for r, v in c.get("roles", {}).items()},
                             "role_loops": c.get("roles", {}), "report": _jsonable(rep)})
    man["cages"].sort(key=lambda x: x["quads"])
    # features in the closed fine head's numbering (eye / mouth rings, strokes as edge paths): the output count
    from terms.template import edge_ring
    fine = lad["cages"]["fine"]
    fe = {}
    for k, f in lad["features"].items():
        ids = [int(i) for i in f["ids"]]
        if not f["closed"] and len(ids) >= 2:
            ids = [int(i) for i in edge_ring(fine["V"], fine["Q"], ids, False)] or ids
        fe[k] = {"closed": bool(f["closed"]), "ids": ids}
    man["features"] = fe
    man["n_base"] = int(lad["cages"]["fine"]["W"].shape[1])
    np.savez_compressed(out_dir / "cages.npz", **arrays)
    (out_dir / "cages.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    return man


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


_LADDER_CACHE: dict[str, Any] = {}


def load_ladder(cage_dir: Path = CAGE_DIR) -> list[dict[str, Any]]:
    """The committed ladder, coarse -> fine: [{name, quads, Q, W (csr), roles}]."""
    key = str(cage_dir)
    if key not in _LADDER_CACHE:
        from scipy.sparse import csr_matrix
        man = json.loads((cage_dir / "cages.json").read_text())
        A = np.load(cage_dir / "cages.npz")
        out = []
        for c in man["cages"]:
            n = c["name"]
            ptr = A[f"{n}_W_indptr"]
            W = csr_matrix((A[f"{n}_W_data"].astype(float), A[f"{n}_W_indices"], ptr),
                           shape=(len(ptr) - 1, man["n_base"]))
            out.append({"name": n, "quads": int(c["quads"]), "Q": A[f"{n}_Q"].astype(np.int64), "W": W,
                        "roles": c["role_loops"], "parent": A[f"{n}_parent"].astype(np.int64)
                        if f"{n}_parent" in A else None, "parent_of": c.get("parent_of")})
        _LADDER_CACHE[key] = out
    return _LADDER_CACHE[key]


def load_features(cage_dir: Path = CAGE_DIR) -> dict[str, Any]:
    """Eye / mouth rings and strokes as vertex ids of the closed fine head (the ladder's finest cage)."""
    return json.loads((cage_dir / "cages.json").read_text())["features"]


def place_cage(cage: dict[str, Any], V_lod2_fitted: np.ndarray, mirrored: bool = False, flip: bool = False
               ) -> tuple[np.ndarray, np.ndarray]:
    """The cage on a fitted template: V = W @ V_lod2 (linear, exact for the fit), quads oriented like the fit's
    emission (mirrored / flipped fits reverse the winding), then made outward (positive volume)."""
    V = np.asarray(cage["W"] @ np.asarray(V_lod2_fitted, float))
    Q = cage["Q"].copy()
    if mirrored:
        Q = Q[:, ::-1].copy()
    if flip:
        Q = Q[:, ::-1].copy()
    if signed_volume(V, Q) < 0:
        Q = Q[:, ::-1].copy()
    return V, Q


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--out", type=Path, default=CAGE_DIR)
    ap.add_argument("--derived-only", action="store_true",
                    help="FYM-FS9b: rebuild only cage_60 / cage_250 / cage_1000 (re-layout + split) inside the data "
                         "in --out; cage_3000 and the fine head stay as they are")
    a = ap.parse_args()
    if a.derived_only:
        man = rebuild_derived(a.out)
        print(json.dumps([{k: c[k] for k in ("name", "quads", "verts", "roles")} for c in man["cages"]]))
        sys.exit(0)
    lad = build_ladder(ckpt=a.out / "_build_ckpt.pkl")
    man = save_ladder(lad, a.out)
    (a.out / "_build_ckpt.pkl").unlink(missing_ok=True)
    print(json.dumps([{k: c[k] for k in ("name", "quads", "verts", "roles")} for c in man["cages"]]))
