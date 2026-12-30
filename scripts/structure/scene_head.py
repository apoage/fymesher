"""FYM-FS9 steps 2-3 (scene mode, run.py --split parts): the head drawn as ONE closed cage from the template ladder,
and the level budget allocated to the parts by NEED.

Step 2, placement by level. The recognised head (FS4's `human_head` template term) is drawn as the cage of the ladder
(terms/head_cages.py: closed all-quad heads of about 60 / 250 / 1,000 / 3,000 quads and the closed fine head, nested)
whose triangles fit the head's allocation. The cage is placed on the template fit the term already holds (landmarks
+ PCA + non-rigid ICP: FS4's fitter; V = W @ V_lod2_fitted, exact for the fit) and enters the EXACT UNION (manifold3d)
as a solid like every other term, with one face id per quad so its quads come back whole: no stitch, no face mask, the
neck ring and the cranium are cheap loops of the same cage. Rule: when the head cannot get 2 x the smallest cage's quads
(PLANES_RULE), the head is PLANES: cooked with the voxel residual as in FS6 / FS8.

Step 3, the budget by need. Every part gets an error-vs-triangles curve: a term emitted at a geometric series of
resolutions (error = area-weighted mean distance of its emission to its own fine emission: the chord error), a box by
its bevel segment count (a sharp box is exact at 12 triangles), the head by its cage ladder (error of each cage against
the fitted closed fine head), the voxel residual by two trial cooks (error = mean distance of the cook to the residual
solid, a power law through the two). The level budget is split by solving for ONE COMMON ERROR LEVEL lambda: each part
takes its cheapest option with error <= lambda, lambda bisected until the parts fill the budget (the min-max form of
the classic LOD selection problem: Funkhouser & Sequin 1993, "Adaptive display algorithm for interactive frame rates",
choose a level per object under a cost budget; they maximise the summed benefit with a greedy benefit / cost rule, we
equalise the error, i.e. the screen-space-error criterion used by later LOD selectors). Simple primitives stop
hoarding triangles: a flat box face needs none for its shape.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

HEAD_CAGE = True             # FYM-FS9: the recognised human head is drawn as a cage of the ladder (else FS8's patch)
NEED_BUDGET = True           # FYM-FS9: the level budget is split by need (else FS8's area shares)
PLANES_MIN_QUADS = 60        # the PLANES rule: below 2 x this many triangles for the head, it is planes (residual)
SEAM_RESERVE = 0.12          # share of the budget left for the union's seams (cut bands) before the residual cook
RES_RANGE = tuple(2.0 ** (k / 2.0) for k in range(-8, 9))   # term resolutions tried: level resolution x these
RESIDUAL_TRIAL = (0.06, 0.4)  # the residual's two trial cooks at these shares of the budget
BOX_SEGMENTS = (1, 2, 3, 4, 6, 8, 12, 16)


# ---------------------------------------------------------------- geometry helpers

def tri_area(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def surface_samples(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4 samples per triangle (centroid + 3 edge midpoints) with area weights: where a coarse emission is farthest
    from the surface it stands for (the chord sag peaks inside the face)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    P = np.vstack([(a + b + c) / 3.0, 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)])
    w = np.tile(tri_area(V, F) / 4.0, 4)
    return P, w


def mean_dist_to(P: np.ndarray, w: np.ndarray, V: np.ndarray, F: np.ndarray, tree=None) -> float:
    from terms.head_cages import _closest_tri_bary
    _, _, d = _closest_tri_bary(np.asarray(P, float), np.asarray(V, float), np.asarray(F, np.int64), tree)
    return float((d * w).sum() / max(w.sum(), 1e-30))


def emission_error(V: np.ndarray, F: np.ndarray, Vr: np.ndarray, Fr: np.ndarray) -> float:
    """Area-weighted mean distance of the emission (V, F) to the reference surface (Vr, Fr)."""
    if len(F) == 0:
        return float("inf")
    P, w = surface_samples(V, F)
    return mean_dist_to(P, w, Vr, Fr)


# ---------------------------------------------------------------- step 2: the head cage

def is_head_term(t: dict[str, Any]) -> bool:
    return t.get("family") == "template" and t["params"].get("template") == "human_head" and not t["params"].get(
        "declined")


def head_cages(an: dict[str, Any], t: dict[str, Any], log=None) -> list[dict[str, Any]] | None:
    """The ladder placed on this term's fit (cached in `an`): [{name, quads, tris, V, Q, err (vs the fitted closed
    fine head), fit (mean / p90 distance input head region <-> cage, x diag)}], coarse -> fine; None without data."""
    key = f"head_cages_{t['id']}"
    if key in an:
        return an[key]
    from terms import head_cages as HC
    from terms.template import unpack, quads_to_tris
    try:
        lad = HC.load_ladder()
    except (OSError, KeyError, ValueError) as e:
        if log:
            log(f"head cages: no ladder data ({e})")
        an[key] = None
        return None
    V_hi = unpack(t["params"]["V_hi"])
    if V_hi.shape[0] != lad[-1]["W"].shape[1]:
        an[key] = None
        return None
    placed = []
    for c in lad:
        V, Q = HC.place_cage(c, V_hi, bool(t["params"].get("mirrored")), bool(t["params"].get("flip")))
        placed.append({"name": c["name"], "quads": int(len(Q)), "tris": int(2 * len(Q)), "V": V, "Q": Q,
                       "roles": c["roles"]})
    Vf, Qf = placed[-1]["V"], placed[-1]["Q"]
    Ff = quads_to_tris(Qf)
    for p in placed:
        p["err"] = 0.0 if p is placed[-1] else emission_error(p["V"], quads_to_tris(p["Q"]), Vf, Ff)
    # fit error per level: the input's head region (the faces the template owns) <-> the cage
    own = an["owner"] == t["id"]
    Vi, Fi = an["V"], an["F"][own]
    diag = float(an["diag"])
    if len(Fi):
        Pi, wi = surface_samples(Vi, Fi)
        for p in placed:
            F3 = quads_to_tris(p["Q"])
            from terms.head_cages import _closest_tri_bary
            _, _, d = _closest_tri_bary(Pi, p["V"], F3)
            Pc, wc = surface_samples(p["V"], F3)
            _, _, d2 = _closest_tri_bary(Pc, Vi, Fi)
            # cage -> input only where the cage stands for the owned region (its part inside other terms is hidden)
            near = d2 <= 0.02 * diag
            p["fit"] = {"in_to_cage_mean": round(float((d * wi).sum() / wi.sum()) / diag, 6),
                        "in_to_cage_p90": round(float(np.quantile(d, 0.9)) / diag, 6),
                        "cage_to_in_mean": round(float((d2[near] * wc[near]).sum() / max(wc[near].sum(), 1e-30))
                                                 / diag, 6)}
    an[key] = placed
    if log:
        log("head cages: " + ", ".join(f"{p['name']} {p['quads']}q err {p['err']:.4g}" for p in placed))
    return placed


def cage_for_tris(placed: list[dict[str, Any]], tris: float) -> dict[str, Any] | None:
    """The finest cage whose triangles fit `tris`; None under the PLANES rule (fewer than 2 x PLANES_MIN_QUADS)."""
    if tris < 2 * PLANES_MIN_QUADS:
        return None
    fit = [p for p in placed if p["tris"] <= tris]
    return fit[-1] if fit else None


def cage_part(p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """The cage as a union part: triangles + one face id per quad (both triangles), every id a quad."""
    Q = p["Q"]
    F = np.empty((2 * len(Q), 3), np.int64)
    F[0::2] = Q[:, [0, 1, 2]]
    F[1::2] = Q[:, [0, 2, 3]]
    fid = np.repeat(np.arange(len(Q), dtype=np.int64), 2)
    return p["V"], F, fid, list(range(len(Q)))


def head_features(an: dict[str, Any], t: dict[str, Any]) -> list[dict[str, Any]]:
    """Eye / mouth rings and the strokes in the fitted pose, from the ladder's fine head (for the output count)."""
    placed = head_cages(an, t)
    if not placed:
        return []
    from terms import head_cages as HC
    fine = placed[-1]
    feats = HC.load_features()
    out = []
    for name, f in feats.items():
        P = fine["V"][np.asarray(f["ids"], np.int64)]
        if f["closed"]:
            c = P.mean(0)
            out.append({"name": name, "closed": True, "centre": c, "radius": float(np.linalg.norm(P - c, axis=1).mean()),
                        "points": P})
        else:
            out.append({"name": name, "closed": False, "points": P})
    return out


def head_loops(V: np.ndarray, polys: list[list[int]], feats: list[dict[str, Any]]) -> dict[str, Any]:
    """Loops at the output by ROLE: closed quad loops around each eye / the mouth (FS4's strict counter) and the share of
    each stroke (nose, jaw, brow, nasolabial) on output edges (within 0.25 x the median quad edge)."""
    from terms.loops_measure import count_feature_loops
    from terms.chord_lod import feature_edge_share
    out: dict[str, Any] = {"loops": count_feature_loops(V, polys, [f for f in feats if f["closed"]])}
    q = [p for p in polys if len(p) == 4]
    if q:
        Qa = np.asarray(q)
        h = float(np.median(np.linalg.norm(V[Qa[:, 1]] - V[Qa[:, 0]], axis=1)))
        out["strokes_on_edges"] = {f["name"]: round(feature_edge_share(V, polys, f["points"], 0.25 * h), 3)
                                   for f in feats if not f["closed"]}
    return out


# ---------------------------------------------------------------- step 3: need-based allocation

def monotone(opts: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """Options sorted by triangles with the error made non-increasing (a finer option that is not better is dropped)."""
    out: list[tuple[int, float]] = []
    for n, e in sorted(opts):
        if out and e >= out[-1][1]:
            continue
        if out and n == out[-1][0]:
            out[-1] = (n, min(e, out[-1][1]))
            continue
        out.append((int(n), float(e)))
    return out


def allocate_common_error(parts: list[dict[str, Any]], budget: float) -> dict[str, Any]:
    """ONE common error level over the parts' error-vs-triangles curves (see the module doc). A part: {name, options:
    [(tris, err)] (discrete) or 'curve': (A, p, n_min, n_max) for err = A n^-p (continuous: the residual)}. Each part
    takes its cheapest option with err <= lambda (its finest when none); lambda is the smallest level whose total fits
    the budget (bisection, bounded). Returns {lambda, alloc: {name: (tris, err)}, total}."""
    def take(p, lam):
        if "curve" in p:
            A, pw, n0, n1 = p["curve"]
            if lam <= 0:
                n = n1
            else:
                n = (A / lam) ** (1.0 / pw)
            n = float(min(max(n, n0), n1))
            return n, A * n ** (-pw)
        opts = p["options"]
        for n, e in opts:
            if e <= lam:
                return float(n), float(e)
        return float(opts[-1][0]), float(opts[-1][1])

    errs = [e for p in parts if "options" in p for _, e in p["options"]]
    for p in parts:
        if "curve" in p:
            A, pw, n0, n1 = p["curve"]
            errs += [A * n0 ** (-pw), A * n1 ** (-pw)]
    hi = max(errs + [1e-12]) * 1.001
    lo = 0.0

    def total(lam):
        return sum(take(p, lam)[0] for p in parts)

    if total(hi) > budget:       # even the cheapest options do not fit
        lam = hi
    else:
        for _ in range(80):      # bounded bisection
            mid = 0.5 * (lo + hi)
            if total(mid) <= budget:
                hi = mid
            else:
                lo = mid
        lam = hi
    alloc = {p["name"]: take(p, lam) for p in parts}
    # the common level leaves budget where a discrete part's next option jumps over it: the leftover goes by
    # Funkhouser & Sequin's greedy benefit / cost rule (error drop per triangle) to discrete upgrades that fit, the
    # continuous part (the residual) takes what is left (bounded)
    for _ in range(sum(len(p.get("options", [])) for p in parts)):
        left = budget - sum(v[0] for v in alloc.values())
        best = None
        for p in parts:
            if "options" not in p:
                continue
            n0, e0 = alloc[p["name"]]
            for n, e in p["options"]:
                if n > n0 and n - n0 <= left and e < e0:
                    r = (e0 - e) / (n - n0)
                    if best is None or r > best[0]:
                        best = (r, p["name"], (float(n), float(e)))
                    break
        if best is None:
            break
        alloc[best[1]] = best[2]
    for p in parts:
        if "curve" in p:
            A, pw, n0, n1 = p["curve"]
            left = budget - sum(v[0] for k, v in alloc.items() if k != p["name"])
            n = float(min(max(left, n0), n1))
            alloc[p["name"]] = (n, A * n ** (-pw))
            break
    return {"lambda": lam, "alloc": alloc, "total": sum(v[0] for v in alloc.values())}


def term_options(fam, params: dict[str, Any], base_res: float, T) -> tuple[list[tuple[int, float]], dict[int, float]]:
    """(tris, err) per resolution of RES_RANGE for a curved term, the error against its emission at the finest
    resolution / 2; returns the options and the resolution per triangle count."""
    fine = fam.emit(params, T.Level("ref", None, base_res * min(RES_RANGE) / 2.0))
    Vr, Fr = np.asarray(fine.V, float), np.asarray(fine.F, np.int64)
    opts, res_of = [], {}
    for k in RES_RANGE:
        em = fam.emit(params, T.Level("opt", None, base_res * k))
        n = int(len(em.F))
        if n == 0 or n in res_of:
            continue
        res_of[n] = base_res * k
        opts.append((n, emission_error(np.asarray(em.V, float), np.asarray(em.F, np.int64), Vr, Fr)))
    return opts, res_of


def box_options(params: dict[str, Any]) -> tuple[list[tuple[int, float]], dict[int, int]]:
    """A box: sharp = exact at 12 triangles; an edge-class bevel (bevel_v) by its segment count (error against 32
    segments), each on the coarsest lattice (one cell per face where it fits)."""
    import scene_boxgrid as BG
    from terms.template import quads_to_tris
    rv = float(params.get("bevel_v", 0.0))
    ax = int(params.get("bevel_axis", 2))
    half = np.asarray(params["half"], float)
    big = float(2.0 * half.max())
    if rv <= 0:
        return [(12, 0.0)], {12: 0}
    Vr, Qr, _ = BG.grid_box(params["c"], params["R"], params["half"], ax, rv, big, 32)
    Fr = quads_to_tris(Qr)
    opts, seg_of = [], {}
    for k in BOX_SEGMENTS:
        V, Q, _ = BG.grid_box(params["c"], params["R"], params["half"], ax, rv, big, k)
        n = int(2 * len(Q))
        seg_of[n] = k
        opts.append((n, emission_error(V, quads_to_tris(Q), Vr, Fr)))
    return opts, seg_of


def residual_curve(errs: list[tuple[int, float]], n_max: float) -> tuple[float, float, float, float]:
    """err = A n^-p through the trial cooks (p clipped to [0.25, 2]; one point: p = 0.5, the edge-length law)."""
    pts = [(n, e) for n, e in errs if n > 0 and e > 0]
    if len(pts) >= 2:
        (n1, e1), (n2, e2) = pts[0], pts[-1]
        p = -math.log(e2 / e1) / math.log(n2 / n1) if n2 != n1 else 0.5
        p = float(min(max(p, 0.25), 2.0))
        A = e1 * n1 ** p
    elif pts:
        p = 0.5
        A = pts[0][1] * pts[0][0] ** p
    else:
        p, A = 0.5, 0.0
    return float(A), p, 16.0, float(max(16.0, n_max))


__all__ = ["HEAD_CAGE", "NEED_BUDGET", "PLANES_MIN_QUADS", "head_cages", "cage_for_tris", "cage_part",
           "allocate_common_error", "term_options", "box_options", "residual_curve", "emission_error", "head_loops",
           "head_features", "monotone"]
