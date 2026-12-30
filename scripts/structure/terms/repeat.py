"""FYM-FS3 family 4: REPETITION, SYMMETRY, SELF-SIMILARITY.

Math. A GENERATOR term g (a fitted family-1 / family-2 term, or the prototype mesh when no term explains it) and a
transform set:
    radial(g, centre c, axis a, n, k)   copies Rot(a, 2 pi i / n) about c, i in the k present slots
    linear(g, step s, n)                copies g + i s
    lattice(g, s1, s2, n1 x n2)         copies g + i s1 + j s2
    free(g, [T_i])                      rigid instances with no pattern (instancing only)
    fractal(g, maps M_1..M_m, depth D)  self-similar: tier d = every composition of d maps applied to g, each M_j a
                                        similarity (scale s, rotation, translation): an iterated function system
                                        (J. E. Hutchinson, "Fractals and self-similarity", Indiana Univ. Math. J. 1981)
                                        in the L-system sense of P. Prusinkiewicz and A. Lindenmayer, "The Algorithmic
                                        Beauty of Plants" (1990): branches, spikes, teeth, studs
    mirror(plane n.x = d)               a global reflection symmetry (a relation; emits guides only)

Fit. Connected components of the region; congruent components grouped by a signature (area, sorted PCA extents)
and a PCA-frame + Procrustes ICP alignment (the method of the structure spike's `widened.detect_repetitions`, ported
here because that module needs manifold3d); the member transforms are then classified: rotations about one common
axis by multiples of 2 pi / n -> radial; pure translations on a line with equal steps -> linear; on a 2D integer grid
-> lattice; else free. Self-similar tiers: components grouped by the SCALE-NORMALISED signature, tiers by size,
similarity maps root -> tier-1 members, verified by predicting tier 2 from all map pairs. Mirror: candidate planes
(world axes and PCA axes through the area centroid), reflected samples scored by the mean distance to the surface.
The generator itself is fitted by family 1 (deformed) on the prototype component.

Emit per level (res = LEVEL_RES[level] * diag): every copy emits the generator at the same level; a copy whose size
(bounding diagonal) is below 2 res is dropped (below the level's resolution the studs / teeth vanish into their
parent's silhouette); a fractal keeps the tiers whose copies are >= 2 res (the recursion depth falls with the level).
Mirror emits a guide `symmetry` entry when the plane is a world axis (the guide-file format allows x / y / z only).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

try:
    from . import _fs3_core as core
    from . import deformed as DEF
except ImportError:
    import _fs3_core as core
    import deformed as DEF

FAMILY = "repeat"


# ------------------------------------------------------------------ components + signatures

def components(V, F):
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = coo_matrix((np.ones(len(e0), np.int8), (e0, e1)), shape=(len(V), len(V)))
    nc, lab = connected_components(A, directed=False)
    flab = lab[F[:, 0]]
    out = []
    for c in range(nc):
        m = flab == c
        if not m.any():
            continue
        Fs = F[m]
        u = np.unique(Fs)
        remap = -np.ones(len(V), np.int64)
        remap[u] = np.arange(len(u))
        out.append((V[u], remap[Fs]))
    return out


def signature(V, F, n=3000, seed=0):
    P, _, _ = core.sample_surface(V, F, n, seed)
    area = float(core.face_areas(V, F).sum())
    c, U = core.pca_frame(P)
    L = (P - c) @ U
    ext = np.ptp(L, axis=0)
    return {"P": P, "c": c, "U": U, "ext": ext, "area": area, "size": float(np.linalg.norm(ext)),
            "tree": cKDTree(P)}


def _align(sa, sb, scale=1.0, iters=6):
    """Similarity root a -> b: PCA frames (4 proper sign choices) then Procrustes ICP. Returns (M 4x4, p95 rel)."""
    best = None
    Pa = (sa["P"] - sa["c"]) * scale
    for sx in (1, -1):
        for sy in (1, -1):
            S = np.diag([sx, sy, sx * sy])
            R = sb["U"] @ S @ sa["U"].T
            X = Pa @ R.T + sb["c"]
            d = sb["tree"].query(X)[0]
            if best is None or np.mean(d) < best[0]:
                best = (np.mean(d), R)
    R = best[1]
    t = sb["c"].copy()
    for _ in range(iters):
        X = Pa @ R.T + t
        d, j = sb["tree"].query(X)
        Y = sb["P"][j]
        mx, my = Pa.mean(0), Y.mean(0)
        H = (Pa - mx).T @ (Y - my)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = my - R @ mx
    X = Pa @ R.T + t
    d = sb["tree"].query(X)[0]
    M = np.eye(4)
    M[:3, :3] = R * scale
    M[:3, 3] = t - (R * scale) @ sa["c"]
    return M, float(np.percentile(d, 95)) / sb["size"]


def _apply(M, X):
    return X @ M[:3, :3].T + M[:3, 3]


# ------------------------------------------------------------------ pattern classification

def _rot_axis_angle(R):
    ang = math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-6:
        return None, 0.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    nrm = np.linalg.norm(ax)
    if nrm < 1e-9:
        w, U = np.linalg.eigh((R + R.T) / 2)
        ax = U[:, np.argmax(w)]
    else:
        ax = ax / nrm
    return ax, ang


def _free(Ms):
    return {"type": "free", "transforms": [np.asarray(M).tolist() for M in Ms]}


def _linear_lattice(cen, size, tol):
    n = len(cen)
    D = cen - cen[0]
    nz = [d for d in D[1:] if np.linalg.norm(d) > 1e-9]
    if not nz:
        return []
    out = []
    s1 = min(nz, key=np.linalg.norm)
    ki = np.round(D @ s1 / (s1 @ s1))
    if len(set(ki.astype(int))) == n:
        # least-squares origin + step over all members (the shortest difference alone carries the centroid noise)
        A = np.stack([np.ones(n), ki], 1)
        sol, *_ = np.linalg.lstsq(A, cen, rcond=None)
        o, s1r = sol[0], sol[1]
        if np.linalg.norm(cen - (o + ki[:, None] * s1r), axis=1).max() <= tol * size:
            lo = int(ki.min())
            out.append({"type": "linear", "origin": (o + lo * s1r).tolist(), "step": s1r.tolist(),
                        "slots": sorted(int(x) - lo for x in ki), "proto_slot": -lo, "n": int(np.ptp(ki) + 1)})
    par = [d for d in nz if np.linalg.norm(np.cross(d, s1)) > 0.2 * np.linalg.norm(d) * np.linalg.norm(s1)]
    if par:
        s2 = min(par, key=np.linalg.norm)
        A = np.stack([s1, s2], 1)
        ij, *_ = np.linalg.lstsq(A, D.T, rcond=None)
        iji = np.round(ij)
        B = np.stack([np.ones(n), iji[0], iji[1]], 1)
        sol, *_ = np.linalg.lstsq(B, cen, rcond=None)
        o, s1, s2 = sol
        A = np.stack([s1, s2], 1)
        if np.linalg.norm(cen - B @ sol, axis=1).max() <= tol * size and len({tuple(x) for x in iji.T}) == n:
            lo = iji.min(1)
            out.append({"type": "lattice", "origin": (o + A @ lo).tolist(), "step1": s1.tolist(), "step2": s2.tolist(),
                        "slots": [[int(a - lo[0]), int(b - lo[1])] for a, b in iji.T],
                        "proto_slot": [int(-lo[0]), int(-lo[1])], "n": [int(np.ptp(iji[0]) + 1), int(np.ptp(iji[1]) + 1)]})
    return out


def _radial(cen, c, A, n):
    u = cen[0] - c
    u = u - (u @ A) * A
    if np.linalg.norm(u) < 1e-12:
        return None
    angs = []
    for X in cen:
        v = X - c
        v = v - (v @ A) * A
        angs.append(math.atan2(float(np.cross(u, v) @ A), float(u @ v)) % (2 * math.pi))
    angs = np.array(angs)
    nz = np.sort(angs[angs > 1e-3])
    if not len(nz):
        return None
    base = float(min(np.diff(np.r_[0.0, nz, 2 * math.pi])))
    if not math.isfinite(base) or base < math.radians(1.0):
        return None  # coincident angles (e.g. a pure translation set): no rotation pattern
    nn = int(round(2 * math.pi / base))
    if nn < 2:
        return None
    slots = np.round(angs / (2 * math.pi / nn)).astype(int) % nn
    err = np.abs(angs - slots * 2 * math.pi / nn)
    err = np.minimum(err, 2 * math.pi - err)
    if err.max() > math.radians(2.0) or len(set(slots)) != n:
        return None
    return {"type": "radial", "centre": c.tolist(), "axis": A.tolist(), "n": nn, "slots": sorted(int(s) for s in slots),
            "proto_slot": 0, "radius": float(np.linalg.norm(u))}


def _radial_from_centroids(cen):
    if len(cen) < 3:
        return None
    m = cen.mean(0)
    _, _, vt = np.linalg.svd(cen - m)
    A = vt[2]
    e1, e2 = vt[0], vt[1]
    x, y = (cen - m) @ e1, (cen - m) @ e2
    # Kasa circle fit
    M = np.stack([x, y, np.ones_like(x)], 1)
    sol, *_ = np.linalg.lstsq(M, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    c = m + cx * e1 + cy * e2
    return _radial(cen, c, A, len(cen))


def _radial_from_rotations(Ms, cen):
    Rs = [np.asarray(M)[:3, :3] for M in Ms]
    ts = [np.asarray(M)[:3, 3] for M in Ms]
    axes = []
    for R in Rs[1:]:
        ax, ang = _rot_axis_angle(R)
        if ax is None:
            return None
        if axes and ax @ axes[0] < 0:
            ax = -ax
        axes.append(ax)
    A = np.mean(axes, 0)
    A /= np.linalg.norm(A)
    if max(math.degrees(math.acos(min(1.0, abs(float(a @ A))))) for a in axes) > 2.0:
        return None
    Ls = np.concatenate([np.eye(3) - R for R in Rs[1:]] + [A[None]])
    bs = np.concatenate([t for t in ts[1:]] + [[A @ cen[0]]])
    c, *_ = np.linalg.lstsq(Ls, bs, rcond=None)
    return _radial(cen, c, A, len(cen))


def classify(Ms, proto_c, size, tol=0.02, cen=None, proto_P=None, member_tree=None):
    """Member transforms (identity first) -> pattern. Candidates come from the member CENTROIDS (linear, lattice, radial
    by a circle fit) and from the ICP rotations (radial about their common axis); with `proto_P` / `member_tree` a
    candidate is kept only if its own transforms map the prototype's samples onto the members (p95 <= 3 % of the
    part size), so a rotationally symmetric part (a stud) whose ICP rotation is ambiguous still classifies."""
    Ms = [np.asarray(M) for M in Ms]
    if cen is None:
        cen = np.array([_apply(M, np.asarray(proto_c)[None])[0] for M in Ms])
    cands = _linear_lattice(cen, size, tol)
    for f in (lambda: _radial_from_rotations(Ms, cen), lambda: _radial_from_centroids(cen)):
        r = f()
        if r is not None:
            cands.append(r)
    for pat in cands:
        if proto_P is None or member_tree is None:
            return pat
        d = np.concatenate([member_tree.query(_apply(T, proto_P))[0] for T in pattern_transforms(pat)])
        if np.percentile(d, 95) <= 0.03 * size:
            return pat
    return _free(Ms)


def pattern_transforms(pat):
    """Copy transforms (4x4) from a pattern; the generator as fitted sits at `proto_slot` (identity)."""
    t = pat["type"]
    if t == "free":
        return [np.asarray(M) for M in pat["transforms"]]
    if t == "linear":
        s = np.asarray(pat["step"])
        s0 = pat.get("proto_slot", pat["slots"][0])
        out = []
        for k in pat["slots"]:
            M = np.eye(4)
            M[:3, 3] = (k - s0) * s
            out.append(M)
        return out
    if t == "lattice":
        s1, s2 = np.asarray(pat["step1"]), np.asarray(pat["step2"])
        a0, b0 = pat.get("proto_slot", pat["slots"][0])
        out = []
        for a, b in pat["slots"]:
            M = np.eye(4)
            M[:3, 3] = (a - a0) * s1 + (b - b0) * s2
            out.append(M)
        return out
    if t == "radial":
        c, A, n = np.asarray(pat["centre"]), np.asarray(pat["axis"]), pat["n"]
        s0 = pat.get("proto_slot", pat["slots"][0])
        out = []
        for k in pat["slots"]:
            R = core.rotvec_to_matrix(A * (k - s0) * 2 * math.pi / n)
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = c - R @ c
            out.append(M)
        return out
    raise ValueError(t)



def fractal_transforms(fr):
    maps = [np.asarray(M) for M in fr["maps"]]
    tiers = [[np.eye(4)]]
    for _ in range(fr["depth"]):
        tiers.append([Mj @ T for T in tiers[-1] for Mj in maps])
    return tiers


# ------------------------------------------------------------------ generator (a family-1 term or a mesh)

def gen_emit(g, level, res):
    if g["type"] == "term":
        return DEF.emit(g["params"], level, res=res)[0]
    V, F = np.asarray(g["V"]), np.asarray(g["F"], np.int64)
    return V, F


def gen_size(g):
    if g["type"] == "term":
        return DEF.term_diag(g["params"])
    V = np.asarray(g["V"])
    return float(np.linalg.norm(np.ptp(V, axis=0)))


def gen_sdf(g, P):
    return DEF.sdf(P, g["params"])


def fit_generator(V, F, use_terms=True):
    if use_terms:
        reg = core.make_region(V, F, n=12000)
        p, loss = DEF.search(reg)
        if loss["accepted"]:
            return {"type": "term", "params": p, "describe": DEF.describe(p), "loss": {k: v for k, v in loss.items()
                                                                                       if k != "sil_views"}}
    return {"type": "mesh", "V": V.tolist(), "F": F.tolist(), "describe": f"mesh instance ({len(F)} tris)"}


# ------------------------------------------------------------------ contract

def propose(region, min_faces=8):
    """Components -> (1) a self-similar fractal (scale-normalised similar parts, verified tier by tier), then (2) congruent
    groups among the parts the fractal did not use, then (3) mirror planes of the whole region."""
    comps = [c for c in components(region["V"], region["F"]) if len(c[1]) >= min_faces]
    sigs = [signature(V, F, seed=i) for i, (V, F) in enumerate(comps)]
    cands = []
    used = set()
    by_size = sorted(range(len(comps)), key=lambda i: -sigs[i]["size"])
    for ri in by_size:
        a = sigs[ri]
        kids = []
        for j in by_size:
            b = sigs[j]
            if j == ri or b["size"] >= 0.9 * a["size"]:
                continue
            s = b["size"] / a["size"]
            if np.abs(a["ext"] * s - b["ext"]).max() > 0.05 * b["size"]:
                continue
            if abs(a["area"] * s * s - b["area"]) > 0.08 * b["area"]:
                continue
            kids.append((j, s))
        if len(kids) < 2:
            continue
        fr = _fit_fractal({"root": ri, "similar": kids}, sigs)
        if fr is not None and fr["n_children"] >= 2:
            cands.append({"family": FAMILY, "kind": "fractal", "root": ri, "fit": fr})
            used |= {ri, *fr["used"]}
            break
    order = sorted((i for i in range(len(comps)) if i not in used), key=lambda i: -sigs[i]["area"])
    for i in order:
        if i in used:
            continue
        mem = [(i, np.eye(4))]
        for j in order:
            if j == i or j in used:
                continue
            a, b = sigs[i], sigs[j]
            if abs(a["area"] - b["area"]) > 0.06 * max(a["area"], b["area"]):
                continue
            if np.abs(a["ext"] - b["ext"]).max() > 0.05 * max(a["size"], b["size"]):
                continue
            M, p95 = _align(a, b)
            if p95 <= 0.03:
                mem.append((j, M))
        if len(mem) >= 2:
            used |= {m[0] for m in mem}
            cands.append({"family": FAMILY, "kind": "pattern", "members": [m[0] for m in mem],
                          "Ms": [m[1] for m in mem]})
    cands.append({"family": FAMILY, "kind": "mirror"})
    return {"components": comps, "sigs": sigs, "candidates": cands}


def _fit_fractal(cand, sigs, tol=0.03):
    ri = cand["root"]
    a = sigs[ri]
    sizes = np.array([s for _, s in cand["similar"]])
    s1 = sizes.max()
    t1 = [j for j, s in cand["similar"] if abs(s - s1) <= 0.04 * s1]
    maps = []
    for j in t1:
        M, p95 = _align(a, sigs[j], scale=s1)
        if p95 > 0.05:
            return None
        maps.append(M)
    used = set(t1)
    others0 = [j for j, _ in cand["similar"] if j not in used]
    if others0:
        maps = _resolve_roll(maps, a, np.array([sigs[j]["c"] for j in others0]))
    tiers = [[np.eye(4)], maps]
    depth = 1
    others = [j for j, _ in cand["similar"] if j not in used]
    while others and depth < 6:
        pred = [Mj @ T for T in tiers[-1] for Mj in maps]
        C = np.array([sigs[j]["c"] for j in others])
        pc = np.array([_apply(M, a["c"][None])[0] for M in pred])
        d, k = cKDTree(C).query(pc)
        lvl_size = a["size"] * s1 ** (depth + 1)
        ok = d <= tol * lvl_size
        if ok.mean() < 0.9:
            break
        hit = {others[x] for x in k[ok]}
        used |= hit
        others = [j for j in others if j not in hit]
        tiers.append(pred)
        depth += 1
    return {"maps": [M.tolist() for M in maps], "depth": depth, "scale": float(s1), "n_children": len(maps),
            "unexplained_similar": len(others), "used": sorted(used)}



def _resolve_roll(maps, a, C, steps=120, rounds=2):
    """A rotationally symmetric generator (a cone, a stud) leaves each map's roll about the root's long axis undefined
    by the alignment; pick the roll of every map that puts the predicted grandchildren on the observed deeper-tier
    centroids C (grid search, two rounds since the inner maps change too)."""
    ax = a["U"][:, 0]
    c = a["c"]
    tree = cKDTree(C)
    maps = [np.asarray(M) for M in maps]
    for _ in range(rounds):
        new = []
        for Mj in maps:
            best = None
            for th in np.linspace(0, 2 * math.pi, steps, endpoint=False):
                Rr = np.eye(4)
                Rr[:3, :3] = core.rotvec_to_matrix(ax * th)
                Rr[:3, 3] = c - Rr[:3, :3] @ c
                Mt = Mj @ Rr
                pc = np.array([_apply(Mt @ Mk, c[None])[0] for Mk in maps])
                cost = float(tree.query(pc)[0].sum())
                if best is None or cost < best[0]:
                    best = (cost, Mt)
            new.append(best[1])
        maps = new
    return maps


def _mirror_planes(region, tol=0.003):
    P = region["P"][:6000]
    tr = cKDTree(region["P"])
    c, U = core.pca_frame(region["P"])
    cands = [np.eye(3)[k] for k in range(3)] + [U[:, k] for k in range(3)]
    out = []
    for nrm in cands:
        nrm = nrm / np.linalg.norm(nrm)
        d0 = float(c @ nrm)
        X = P - 2 * ((P @ nrm) - d0)[:, None] * nrm
        dist = tr.query(X)[0]
        m = float(dist.mean()) / region["diag"]
        if m <= tol and not any(abs(abs(nrm @ np.asarray(o["normal"])) - 1) < 1e-3 for o in out):
            out.append({"normal": nrm.tolist(), "offset": d0, "mean_rel": m})
    return out


def search(region, use_terms=True):
    """All repetition / self-similarity / mirror terms of the region. params = {"terms": [...], "diag"}; the loss of the
    repeat terms is measured on the parts they claim (the union of their member components)."""
    pr = propose(region)
    comps, sigs = pr["components"], pr["sigs"]
    terms = []
    claimed = []
    for c in pr["candidates"]:
        if c["kind"] == "pattern":
            mem = c["members"]
            tree = cKDTree(np.concatenate([sigs[i]["P"] for i in mem]))
            pat = classify(c["Ms"], sigs[mem[0]]["c"], sigs[mem[0]]["size"], cen=np.array([sigs[i]["c"] for i in mem]),
                           proto_P=sigs[mem[0]]["P"], member_tree=tree)
            Vg, Fg = comps[mem[0]]
            g = fit_generator(Vg, Fg, use_terms)
            terms.append({"kind": "pattern", "pattern": pat, "generator": g, "members": mem,
                          "area": float(sum(sigs[i]["area"] for i in mem))})
            claimed += mem
        elif c["kind"] == "fractal":
            fr = dict(c["fit"])
            Vg, Fg = comps[c["root"]]
            fr["generator"] = fit_generator(Vg, Fg, use_terms)
            fr["kind"] = "fractal"
            fr["copies"] = sum(len(t) for t in fractal_transforms(fr))
            fr["area"] = float(sum(sigs[i]["area"] for i in [c["root"], *fr["used"]]))
            terms.append(fr)
            claimed += [c["root"], *fr["used"]]
        else:
            for pl in _mirror_planes(region):
                terms.append({"kind": "mirror", **pl})
    params = {"family": FAMILY, "kind": "set", "terms": terms, "diag": region["diag"]}
    acc = [t for t in terms if t["kind"] != "mirror"]
    explained = sum(t["area"] for t in acc) / max(region["area"], 1e-300)
    loss = {"n_terms": len(terms), "n_repeat_terms": len(acc), "n_mirror": len(terms) - len(acc),
            "explained_area": explained, "accepted": len(terms) > 0}
    if acc:
        V, F = emit(params, 0)[0]
        Vc, Fc = core.concat([comps[i] for i in sorted(set(claimed))])
        if len(F) and len(Fc):
            sub = core.make_region(Vc, Fc, n=8000)
            sub["diag"] = region["diag"]
            loss.update({k: v for k, v in core.common_loss(sub, V, F, n=6000, with_sil=False).items()
                         if k in ("d_in", "d_out", "d_in_p95")})
    return params, loss



def emit(p, level, res=None):
    diag = p["diag"]
    res = core.level_res(level, diag) if res is None else res
    meshes, guides = [], {"version": 1, "meta": {"model": "fymesher FS3 term library (repeat)", "level": level},
                          "strokes": [], "loops": []}
    for t in p["terms"]:
        if t["kind"] == "mirror":
            nrm = np.asarray(t["normal"])
            k = int(np.argmax(np.abs(nrm)))
            if abs(nrm[k]) > 0.9999:
                guides["symmetry"] = {"axis": "xyz"[k], "offset": float(t["offset"] * np.sign(nrm[k])),
                                      "tolerance": 0.002 * diag}
            continue
        g = t["generator"]
        size = gen_size(g)
        if t["kind"] == "pattern":
            if size < 2 * res:
                continue
            V0, F0 = gen_emit(g, level, res)
            for M in pattern_transforms(t["pattern"]):
                meshes.append((_apply(M, V0), F0))
        else:
            for d, tier in enumerate(fractal_transforms(t)):
                sz = size * t["scale"] ** d
                if sz < 2 * res:
                    break
                V0, F0 = gen_emit(g, level, res / t["scale"] ** d)
                for M in tier:
                    meshes.append((_apply(M, V0), F0))
    V, F = core.concat(meshes)
    return (V, F), guides


def describe(p):
    out = []
    for t in p["terms"]:
        if t["kind"] == "mirror":
            out.append("mirror(n=(" + ", ".join(f"{x:.3g}" for x in t["normal"]) + f"), d={t['offset']:.4g})")
        elif t["kind"] == "pattern":
            pat = t["pattern"]
            g = t["generator"]["describe"]
            if pat["type"] == "radial":
                out.append(f"radial({g}, n={pat['n']}, slots={len(pat['slots'])}, r={pat['radius']:.4g})")
            elif pat["type"] == "linear":
                out.append(f"linear({g}, n={len(pat['slots'])}, step={np.linalg.norm(pat['step']):.4g})")
            elif pat["type"] == "lattice":
                out.append(f"lattice({g}, {pat['n'][0]} x {pat['n'][1]})")
            else:
                out.append(f"instances({g}, {len(pat['transforms'])})")
        else:
            out.append(f"fractal({t['generator']['describe']}, {t['n_children']} maps, scale {t['scale']:.3g}, "
                       f"depth {t['depth']})")
    return "; ".join(out) if out else "(none)"


def term_diag(p):
    return p["diag"]


# ------------------------------------------------------------------ ground truth programs (for the generator)

def gt_parts(p):
    """World-space part list of a ground-truth program: [(generator dict, 4x4)] + extra deformed terms."""
    parts = []
    g = {"type": "term", "params": p["generator"]}
    if p["kind"] == "pattern":
        for M in pattern_transforms(p["pattern"]):
            parts.append((g, M))
    elif p["kind"] == "fractal":
        for tier in fractal_transforms(p):
            for M in tier:
                parts.append((g, M))
    elif p["kind"] == "mirror_pair":
        parts.append((g, np.eye(4)))
        n = np.asarray(p["normal"], float)
        n /= np.linalg.norm(n)
        Hm = np.eye(4)
        Hm[:3, :3] = np.eye(3) - 2 * np.outer(n, n)
        Hm[:3, 3] = 2 * p["offset"] * n
        parts.append((g, Hm))
    for e in p.get("extras", []):
        parts.append(({"type": "term", "params": e}, np.eye(4)))
    return parts


def gt_emit(p, level, res=None):
    meshes = []
    for g, M in gt_parts(p):
        V, F = DEF.emit(g["params"], level, res=res)[0]
        V2 = _apply(M, V)
        if np.linalg.det(M[:3, :3]) < 0:
            F = F[:, ::-1]
        meshes.append((V2, F))
    return core.concat(meshes), None


def gt_sdf(P, p):
    d = np.full(len(P), np.inf)
    for g, M in gt_parts(p):
        A = M[:3, :3]
        s = abs(np.linalg.det(A)) ** (1 / 3)
        Minv = np.linalg.inv(M)
        d = np.minimum(d, DEF.sdf(_apply(Minv, P), g["params"]) * s)
    return d


def gt_term_diag(p):
    V = gt_emit(p, 4)[0][0]
    return float(np.linalg.norm(np.ptp(V, axis=0)))


def gt_describe(p):
    return f"{p['kind']} of {DEF.describe(p['generator'])}"


def param_errors(fit_p, true_p, diag):
    """Recovery of the main pattern term: type, count and the geometric parameters (2 % rules, see README)."""
    terms = fit_p["terms"]
    k = true_p["kind"]
    if k == "mirror_pair":
        n = np.asarray(true_p["normal"], float)
        n /= np.linalg.norm(n)
        ms = [t for t in terms if t["kind"] == "mirror"]
        if not ms:
            return {"found": False}
        best = max(ms, key=lambda t: abs(np.asarray(t["normal"]) @ n))
        sg = np.sign(np.asarray(best["normal"]) @ n)
        return {"found": True, "normal_deg": math.degrees(math.acos(min(1.0, abs(float(np.asarray(best["normal"]) @ n))))),
                "offset": abs(sg * best["offset"] - true_p["offset"]) / diag}
    if k == "fractal":
        fs = [t for t in terms if t["kind"] == "fractal"]
        if not fs:
            return {"found": False}
        f = fs[0]
        return {"found": True, "depth_ok": f["depth"] == true_p["depth"], "children_ok": f["n_children"] == len(true_p["maps"]),
                "scale": abs(f["scale"] - true_p["scale"]) / true_p["scale"], **_gen_err(f["generator"], true_p["generator"])}
    pats = [t for t in terms if t["kind"] == "pattern"]
    tp = true_p["pattern"]
    match = [t for t in pats if t["pattern"]["type"] == tp["type"]]
    if not match:
        return {"found": False, "types": [t["pattern"]["type"] for t in pats]}
    t = max(match, key=lambda t: len(t["members"]))
    fp = t["pattern"]
    out = {"found": True, "count_ok": len(t["members"]) == len(tp["slots"])}
    if tp["type"] == "radial":
        out["n_ok"] = fp["n"] == tp["n"]
        out["axis_deg"] = math.degrees(math.acos(min(1.0, abs(float(np.asarray(fp["axis"]) @ np.asarray(tp["axis"]))))))
        ta, tc = np.asarray(tp["axis"]), np.asarray(tp["centre"])
        dc = np.asarray(fp["centre"]) - tc
        dc -= (dc @ ta) * ta
        out["centre"] = float(np.linalg.norm(dc)) / tp["radius"]
    elif tp["type"] == "linear":
        a, b = np.asarray(fp["step"]), np.asarray(tp["step"])
        out["step"] = float(min(np.linalg.norm(a - b), np.linalg.norm(a + b))) / float(np.linalg.norm(b))
    elif tp["type"] == "lattice":
        fa = sorted([np.asarray(fp["step1"]), np.asarray(fp["step2"])], key=np.linalg.norm)
        ta_ = sorted([np.asarray(tp["step1"]), np.asarray(tp["step2"])], key=np.linalg.norm)
        out["step"] = float(max(min(np.linalg.norm(x - y), np.linalg.norm(x + y)) / np.linalg.norm(y) for x, y in zip(fa, ta_)))
    out.update(_gen_err(t["generator"], true_p["generator"]))
    return out


def _gen_err(g, tp):
    """Generator shape (position-free): kind, sorted half extents and bevel, relative to the largest half extent."""
    if g["type"] != "term":
        return {"gen_term_ok": False}
    fp = g["params"]
    hf, ht = sorted(fp["half"]), sorted(tp["half"])
    s = max(ht)
    return {"gen_term_ok": fp["kind"] == tp["kind"], "gen_half": max(abs(a - b) for a, b in zip(hf, ht)) / s,
            "gen_r": abs(fp["r"] - tp["r"]) / s}


def recovered(err, tol=0.02):
    if not err.get("found"):
        return False
    ok = True
    for k, v in err.items():
        if k.endswith("_ok"):
            ok &= bool(v)
        elif k in ("scale", "step", "centre", "offset", "gen_half", "gen_r"):
            ok &= v <= tol
        elif k.endswith("_deg"):
            ok &= v <= math.degrees(tol)
    return bool(ok)
