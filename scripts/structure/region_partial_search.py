"""FYM-FS13opt-search: OPT-IN research helper - a physical-incidence ear SEARCH for the cut-open annulus of
`region_partial._unrolled_annulus`. NOT wired into the pipeline; `region_partial` and its guard are untouched.

Why: the ear clip takes the first ear every time, so it can use one physical edge (same vertex-id pair) 3-4 times and
`_check_patch` then refuses the patch ("new triangles reuse an edge"). This search keeps the ear clip's order (ears k = 0..m-1,
the same ear test) but backtracks (memoised dead states) with two prunings:
  - incidence: every physical (id-keyed) undirected edge is used by <= 2 faces: all polygon sides (the cut edge is a side
    twice) are reserved, a new diagonal whose key is reserved is refused, and is reserved after it is taken;
  - per triangle: the guard's own deviation test (same 7 sample points, limit max(tol, the old faces' deviation)) and fold test
    (cos 60 degrees, the median sign is unknown in the search, so both global signs are tried, +1 then -1).
A leaf is returned only when the UNCHANGED `_check_patch` accepts it. The node budget is an explicit argument (no default,
no policy number here): reaching it is 'inconclusive', never 'no patch exists'. Deterministic: no clock, no randomness."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable

import numpy as np

import region_partial as R

BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5],
                 [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])   # = _check_patch's sample points
COS_FOLD = math.cos(math.radians(60.0))                                                    # = _check_patch's fold limit


def annulus_polygon(kind, p, V, seqs, annulus_fn: Callable | None = None):
    """(P2, ids): the unrolled polygon `annulus_fn` (default R._unrolled_annulus) hands to ear_clip, captured by running it
    with a recording ear_clip in ITS module globals (restored afterwards; not thread-safe)."""
    fn = annulus_fn or R._unrolled_annulus
    g = fn.__globals__
    got: dict[str, Any] = {}

    def rec(P2, ids=None):
        got["P2"], got["ids"] = np.asarray(P2, float), list(ids) if ids is not None else None
        return None
    old = g["ear_clip"]
    g["ear_clip"] = rec
    try:
        fn(kind, p, V, seqs)
    finally:
        g["ear_clip"] = old
    return got.get("P2"), got.get("ids")


def ear_search(P2: np.ndarray, ids: list[int], node_budget: int,
               tri_ok: Callable[[int, int, int], bool] | None = None,
               leaf_ok: Callable[[list[tuple[int, int, int]]], bool] | None = None, *,
               leaf_order_invariant: bool = False) -> dict[str, Any]:
    """Backtracking ear search over polygon corner indices. Returns dict(tris, nodes, capHit, refusedByKey).
    tris is None when no leaf was accepted; capHit says whether the budget (nodes visited) ran out first.
    Explicit DFS stack (no Python recursion, any polygon size); same visiting order and node / refusal counting as the
    recursive form. tri_ok must be a pure function of its id triple. Dead-state memo (FYM-FS13optfix-review), sound by key:
    a fully explored subtree's outcome depends on (residual corners, diagonal keys) plus whatever of the triangle prefix the
    leaf test reads, so the key is (corners, diagonals) without leaf_ok, (corners, diagonals, SET of prefix triangles) with
    leaf_order_invariant=True (caller promises leaf_ok depends only on the set of its triangles), and there is NO memo for
    a leaf_ok of unknown order dependence (the full ordered prefix never repeats)."""
    n = len(P2)
    st = dict(tris=None, nodes=0, capHit=False, refusedByKey=0)
    if n < 3:
        return st
    idx0 = list(range(n))
    if R._area2(P2) < 0:
        idx0.reverse()
    scale = 1e-14 * max(1.0, float(np.abs(P2).max()) ** 2)
    key = lambda a, b: frozenset((ids[a], ids[b]))
    sides = Counter(key(idx0[k], idx0[(k + 1) % n]) for k in range(n))

    def ear(idx, k):                       # = ear_clip's ear test, verbatim
        m = len(idx)
        i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
        if len({ids[i0], ids[i1], ids[i2]}) < 3:
            return None
        a, b, c = P2[i0], P2[i1], P2[i2]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= scale:
            return None
        for j in idx:
            if j in (i0, i1, i2) or ids[j] in (ids[i0], ids[i1], ids[i2]):
                continue
            if R._point_in_tri(P2[j], a, b, c):
                return None
        return i0, i1, i2

    dead: set = set()
    memo = leaf_ok is None or leaf_order_invariant

    def enter(idx, diag, tris):            # one node: True = accepted leaf, False = dead / leaf refused / cap, else a frame
        st["nodes"] += 1
        if st["nodes"] > node_budget:
            st["capHit"] = True
            return False
        if len(idx) == 3:
            if len({ids[idx[0]], ids[idx[1]], ids[idx[2]]}) < 3:
                return False
            last = (idx[0], idx[1], idx[2])
            if tri_ok is not None and not tri_ok(*(ids[i] for i in last)):
                return False
            res = tris + [last]
            if leaf_ok is not None and not leaf_ok(res):
                return False
            st["tris"] = res
            return True
        sk = None
        if memo:
            sk = (tuple(idx), diag) if leaf_ok is None else (tuple(idx), diag, frozenset(tris))
            if sk in dead:
                return False
        return [idx, diag, tris, 0, sk]   # frame: corners, diagonal keys, prefix, next ear index, memo key

    top = enter(idx0, frozenset(), [])
    stack = [top] if isinstance(top, list) else []
    while stack:
        f = stack[-1]
        idx, diag, tris, k, sk = f
        child = None
        while k < len(idx):
            e = ear(idx, k)
            kk = k
            k += 1
            if e is None:
                continue
            i0, i1, i2 = e
            if tri_ok is not None and not tri_ok(ids[i0], ids[i1], ids[i2]):
                continue
            dk = key(i0, i2)
            if dk in sides or dk in diag:
                st["refusedByKey"] += 1
                continue
            f[3] = k
            r = enter(idx[:kk] + idx[kk + 1:], diag | {dk}, tris + [e])
            if r is True or st["capHit"]:
                return st
            if r is not False:
                child = r
                break
        if child is not None:
            stack.append(child)
            continue
        if sk is not None:
            dead.add(sk)
        stack.pop()
    return st


def search_annulus_patch(kind, p, V, seqs, S_F, rest_F, tol, closed, *, node_budget: int,
                         annulus_fn: Callable | None = None) -> dict[str, Any]:
    """Opt-in replacement for the annulus ear clip. status: 'accepted' (triangles checked by the unchanged _check_patch; 'T' is
    their (n,3) array of global vertex ids), 'exhausted' (the search ended inside the budget without an accepted patch),
    'inconclusive' (the budget ran out first: NOT an obstruction), 'no-polygon' (no polygon to triangulate).
    The budget counts search nodes per global sign; the sign loop is +1 then -1. T rows are in sorted corner order
    (the leaf test sees the triangle set, never the clip order, which keeps the dead-state memo sound)."""
    V = np.asarray(V, float)
    S_F = np.asarray(S_F, np.int64)
    P2, pids = annulus_polygon(kind, p, V, seqs, annulus_fn)
    if P2 is None:
        return dict(status="no-polygon", T=None, nodes=0)
    QS = np.einsum("kj,fjd->fkd", BARY, V[S_F]).reshape(-1, 3)
    lim = max(tol, float(np.abs(R.surface_eval(kind, p, QS)[0]).max()))
    cache: dict[tuple, tuple[bool, float]] = {}

    def geom(a, b, c):
        k = (a, b, c)
        if k not in cache:
            A = V[[a, b, c]]
            dev = float(np.abs(R.surface_eval(kind, p, np.einsum("kj,jd->kd", BARY, A))[0]).max())
            cr = np.cross(A[1] - A[0], A[2] - A[0])
            cos = float((cr / max(np.linalg.norm(cr), 1e-300) * R.surface_eval(kind, p, A.mean(0)[None])[1][0]).sum())
            cache[k] = (dev <= lim, cos)
        return cache[k]

    nodes, cap, refused, last = 0, False, 0, None
    for sgn in (1.0, -1.0):
        tri_ok = lambda a, b, c, sgn=sgn: geom(a, b, c)[0] and geom(a, b, c)[1] * sgn >= COS_FOLD
        checked: dict[str, Any] = {}

        def leaf_ok(res):                             # reads only the SET of triangles (sorted rows): order-invariant memo
            T = np.array([(pids[a], pids[b], pids[c]) for a, b, c in sorted(res)], np.int64)
            if any(len({a, b, c}) < 3 for a, b, c in T.tolist()):
                return False
            bnd = lambda F: (lambda h: {e for e in h if (e[1], e[0]) not in h})(
                {(a, b) for t in F.tolist() for a, b in zip(t, t[1:] + t[:1])})
            if bnd(T) != bnd(S_F) and bnd(T[:, ::-1]) == bnd(S_F):
                T = T[:, ::-1]                        # same orientation fix the pipeline applies to the clip's output
            if R._check_patch(kind, p, V, S_F, T, rest_F, tol, closed) is not None:
                return False
            checked["T"] = T
            return True
        st = ear_search(P2, pids, node_budget, tri_ok, leaf_ok, leaf_order_invariant=True)
        nodes += st["nodes"]; cap = cap or st["capHit"]; refused += st["refusedByKey"]
        if st["tris"] is not None:
            return dict(status="accepted", T=checked["T"], nodes=nodes, sign=sgn, refusedByKey=refused)
    return dict(status="inconclusive" if cap else "exhausted", T=None, nodes=nodes, refusedByKey=refused)
