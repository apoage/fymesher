#!/usr/bin/env python3
"""FYM-G1q loop counter: does a guide curve become an edge LOOP of a quad(-dominant) mesh?

Definitions (h = mean edge length of the measured mesh; tol = tol_rel x h, default 0.2):
- on-curve edge: both end points AND the mid point lie within tol of the guide polyline C.
- edge-on-curve share: the arc length of C covered by on-curve edges (each edge covers the arc between the closest
  points of its two end points on C, shorter way round on a closed C), divided by the length of C.
- regular vertex: valence 4, every incident face a quad, no incident boundary edge. Any other vertex is a pole.
- edge loop (the 'opposite edge' rule of quad-mesh loop selection): from edge (u, v), at a regular v continue on the one
  edge of v that shares no face with (u, v); at a pole continue on the edge that shares no face with (u, v) and is the
  straightest (largest cos of the turn, cos > 0.5), counted as one pole pass. A walk is a CLOSED LOOP when it returns to
  its first edge having passed at most `max_poles` poles (walks that revisit a vertex, hit a boundary or exceed the
  pole budget are open).
- loop on C (with p poles): a closed loop (walked with any number of pole passes) whose edges are >= 90 % on-curve and
  which covers >= 90 % of C (no gap > 10 % of C); loop_poles = its pole passes (None: no such loop);
  loop_on_curve = such a loop with loop_poles <= max_poles (default 2).
- chain poles: irregular vertices on the on-curve edge set, by valence (-1: a non-quad face touches the chain there).
- chain turns: vertices of the on-curve edge set (degree 2 in it) whose two on-curve edges share a face, i.e. the chain
  turns a quad corner there (a staircase): an on-curve chain with turns is not an edge loop.
- concentric loops (k): closed loops (<= max_poles poles) that do not touch C (every vertex farther than tol), lie
  within `ring_band` x h of C, follow it (std of the vertex distance to C <= 0.35 x mean, and every sample of C lies
  within max-distance + h of the loop), counted once each.
Pure numpy; no repository imports (usable from any venv with numpy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def read_obj(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    V, F = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.asarray(V, float), F


def read_guide_loops(path: Path) -> list[dict]:
    g = json.loads(Path(path).read_text())
    return [{"id": lp["id"], "points": np.asarray(lp["points"], float), "closed": True} for lp in g.get("loops", [])]


class Mesh:
    def __init__(self, V: np.ndarray, F: list[list[int]]):
        self.V = np.asarray(V, float)
        self.F = [list(f) for f in F if len(f) >= 3]
        self.ef: dict[tuple[int, int], list[int]] = {}
        for fi, f in enumerate(self.F):
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                self.ef.setdefault((min(a, b), max(a, b)), []).append(fi)
        self.vadj: list[list[int]] = [[] for _ in range(len(self.V))]
        for a, b in self.ef:
            self.vadj[a].append(b)
            self.vadj[b].append(a)
        vf: list[list[int]] = [[] for _ in range(len(self.V))]
        for fi, f in enumerate(self.F):
            for v in f:
                vf[v].append(fi)
        bnd = np.zeros(len(self.V), bool)
        for (a, b), fs in self.ef.items():
            if len(fs) != 2:
                bnd[a] = bnd[b] = True
        self.regular = np.array([len(self.vadj[v]) == 4 and not bnd[v] and all(len(self.F[fi]) == 4 for fi in vf[v])
                                 for v in range(len(self.V))], bool)
        E = np.array(list(self.ef.keys()), int).reshape(-1, 2)
        self.h = float(np.linalg.norm(self.V[E[:, 0]] - self.V[E[:, 1]], axis=1).mean()) if len(E) else 0.0

    def faces_of(self, a: int, b: int) -> list[int]:
        return self.ef.get((min(a, b), max(a, b)), [])

    def next_edge(self, u: int, v: int) -> tuple[int | None, bool]:
        """Continue the loop (u, v) at v: (w, passed_a_pole)."""
        fs = set(self.faces_of(u, v))
        cand = [w for w in self.vadj[v] if w != u and not (fs & set(self.faces_of(v, w)))]
        if self.regular[v]:
            return (cand[0] if len(cand) == 1 else None), False
        d0 = self.V[v] - self.V[u]
        d0 /= np.linalg.norm(d0) + 1e-300
        best, bc = None, 0.5
        for w in cand:
            d1 = self.V[w] - self.V[v]
            c = float(np.dot(d0, d1 / (np.linalg.norm(d1) + 1e-300)))
            if c > bc:
                best, bc = w, c
        return best, True

    def walk(self, a: int, b: int, max_poles: int, max_steps: int = 100000) -> tuple[list[int] | None, int]:
        """Closed loop through edge (a, b) as its vertex list, and its pole count; (None, poles) if open."""
        seq, seen, poles = [a, b], {a, b}, 0
        u, v = a, b
        for _ in range(max_steps):
            w, pole = self.next_edge(u, v)
            poles += int(pole)
            if w is None or poles > max_poles:
                return None, poles
            if w == a and v != a:
                # back at the start vertex: closed if the next step would be the first edge again
                w2, pole2 = self.next_edge(v, w)
                if w2 == b and poles + int(pole2) <= max_poles:
                    return seq, poles + int(pole2)
                return None, poles
            if w in seen:
                return None, poles
            seq.append(w)
            seen.add(w)
            u, v = v, w
        return None, poles

    def all_loops(self, max_poles: int) -> list[tuple[list[int], int]]:
        done: set[tuple[int, int]] = set()
        out = []
        for (a, b) in self.ef:
            if (a, b) in done:
                continue
            seq, p = self.walk(a, b, max_poles)
            done.add((a, b))
            if seq is None:
                continue
            key = frozenset((min(x, y), max(x, y)) for x, y in zip(seq, seq[1:] + seq[:1]))
            for e in key:
                done.add(e)
            out.append((seq, p))
        return out


def resample(P: np.ndarray, closed: bool, step: float) -> np.ndarray:
    pts = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(math.ceil(s[-1] / max(step, 1e-12))), 8)
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], axis=1)


def closest_on_polyline(X: np.ndarray, P: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Distance of each X to the polyline and its arc parameter; also the total length."""
    A = P
    B = np.roll(P, -1, axis=0) if closed else P[1:]
    A = A[: len(B)]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-300)
    seg = np.sqrt(L2)
    s0 = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    d_best = np.full(len(X), np.inf)
    t_best = np.zeros(len(X))
    for i0 in range(0, len(X), 2048):
        x = X[i0:i0 + 2048]
        t = np.clip(((x[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
        q = A[None] + t[..., None] * AB[None]
        d = np.linalg.norm(x[:, None, :] - q, axis=2)
        j = d.argmin(1)
        d_best[i0:i0 + 2048] = d[np.arange(len(x)), j]
        t_best[i0:i0 + 2048] = s0[j] + t[np.arange(len(x)), j] * seg[j]
    return d_best, t_best, float(seg.sum())


def measure_guide(m: Mesh, P: np.ndarray, closed: bool = True, tol_rel: float = 0.2, max_poles: int = 2,
                  ring_band: float = 4.0, loops: list | None = None) -> dict:
    h = m.h
    tol = tol_rel * h
    C = resample(P, closed, h / 8)
    dv, tv, L = closest_on_polyline(m.V, C, closed)
    E = np.array(list(m.ef.keys()), int)
    near = (dv[E[:, 0]] <= tol) & (dv[E[:, 1]] <= tol)
    cand = E[near]
    if len(cand):
        dm, _, _ = closest_on_polyline(0.5 * (m.V[cand[:, 0]] + m.V[cand[:, 1]]), C, closed)
        on = cand[dm <= tol]
    else:
        on = cand
    on_set = {(int(a), int(b)) for a, b in on}
    # coverage
    ivs = []
    for a, b in on:
        ta, tb = tv[a], tv[b]
        lo, hi = min(ta, tb), max(ta, tb)
        if closed and hi - lo > L / 2:
            ivs += [(hi, L), (0.0, lo)]
        else:
            ivs.append((lo, hi))
    ivs.sort()
    cov, cur_lo, cur_hi = 0.0, None, None
    for lo, hi in ivs:
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                cov += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        cov += cur_hi - cur_lo
    share = cov / L if L > 0 else 0.0
    # chain turns
    deg: dict[int, list[tuple[int, int]]] = {}
    for a, b in on_set:
        deg.setdefault(a, []).append((a, b))
        deg.setdefault(b, []).append((a, b))
    turns = 0
    chain_poles = 0
    chain_valence: dict[int, int] = {}
    for v, es in deg.items():
        if len(es) == 2 and set(m.faces_of(*es[0])) & set(m.faces_of(*es[1])):
            turns += 1
        if not m.regular[v]:
            chain_poles += 1
            key = len(m.vadj[v]) if all(len(m.F[f]) == 4 for e in es for f in m.faces_of(*e)) else -1
            chain_valence[key] = chain_valence.get(key, 0) + 1
    # loop on C
    best_p = None
    for a, b in on_set:
        for s, t in ((a, b), (b, a)):
            seq, p = m.walk(s, t, 10 ** 6)
            if seq is None:
                continue
            le = [(min(x, y), max(x, y)) for x, y in zip(seq, seq[1:] + seq[:1])]
            if sum(e in on_set for e in le) < 0.9 * len(le):
                continue
            # coverage by this loop
            tl = np.sort(tv[seq])
            gaps = np.diff(np.concatenate([tl, [tl[0] + L]]))
            if gaps.max() <= 0.1 * L + 1e-12 and (best_p is None or p < best_p):
                best_p = p
        if best_p is not None:
            break
    # concentric loops
    if loops is None:
        loops = m.all_loops(max_poles)
    k = 0
    for seq, _p in loops:
        d = dv[seq]
        if d.min() <= tol or d.max() > ring_band * h:
            continue
        if d.std() > 0.35 * d.mean():
            continue
        dc, _, _ = closest_on_polyline(C, m.V[seq + seq[:1]], True)
        if dc.max() > d.max() + h:
            continue
        k += 1
    return {"edge_on_curve_share": round(share, 4), "on_curve_edges": len(on_set), "chain_turns": turns,
            "chain_poles": chain_poles, "chain_pole_valence": {str(k_): v for k_, v in sorted(chain_valence.items())},
            "loop_on_curve": best_p is not None and best_p <= max_poles, "loop_on_curve_any_poles": best_p is not None,
            "loop_poles": best_p, "concentric_loops": k,
            "curve_len_over_h": round(L / h, 2) if h else None}


def mesh_stats(m: Mesh) -> dict:
    nq = sum(len(f) == 4 for f in m.F)
    used = np.zeros(len(m.V), bool)
    for f in m.F:
        used[f] = True
    irr = int((~m.regular & used).sum())
    bnd_edges = sum(1 for fs in m.ef.values() if len(fs) != 2)
    return {"faces": len(m.F), "quad_share": round(nq / max(len(m.F), 1), 4), "irregular_vertices": irr,
            "open_edges": bnd_edges, "h": m.h}


def measure(mesh_path: Path, guides_path: Path, **kw) -> dict:
    V, F = read_obj(mesh_path)
    m = Mesh(V, F)
    loops = m.all_loops(kw.get("max_poles", 2))
    res = {"mesh": mesh_stats(m), "closed_loops_in_mesh": len(loops), "guides": {}}
    for g in read_guide_loops(guides_path):
        res["guides"][g["id"]] = measure_guide(m, g["points"], g["closed"], loops=loops, **kw)
    return res


if __name__ == "__main__":
    import sys
    print(json.dumps(measure(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
