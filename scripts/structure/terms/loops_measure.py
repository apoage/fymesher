"""Loop counting for the face / body terms (FYM-FS4): closed quad edge loops around a landmark.

A loop is a pure closed straight-through valence-4 edge loop (Blender's Alt+Click loop), traced with the rule of the
rings spike's detector (scripts/spikes/rings/guides_metrics.py `trace_pure_closed_quad_loops`).
A loop ENCIRCLES a landmark (centre c, radius r) when
  - the landmark centre lies within 1.0 x the loop's own radius of the loop's best-fit plane (a joint window
    of about one limb radius on each side; concentric rings around an eye lie in about one plane),
  - the winding number of the loop around c, in that plane, is non-zero,
  - the loop's mean radius is in [0.25 r, 2.5 r] (concentric rings around an eye count; the loop around the whole
    head does not).
This is the check of TOPOLOGY_BY_PURPOSE `JOINT_ORBITAL_CONCENTRIC_LOOPS` (>= 2 closed loops around each eye / mouth)
and of the joint cards (closed loops across a joint). Triangle outputs have no quad loops: they count 0.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

R_MIN, R_MAX, PLANE_TOL = 0.25, 2.5, 1.0


def closed_quad_loops(V: np.ndarray, faces: list[list[int]] | np.ndarray) -> list[list[int]]:
    """Every pure closed straight-through valence-4 edge loop (Blender Alt+Click): at an interior valence-4 vertex v
    entered from u through an edge whose two faces are quads, continue along the one edge of v that shares no face
    with (u, v). The same rule as the rings spike's `guides_metrics.trace_pure_closed_quad_loops` (whose module needs
    libigl, absent from the repo venv)."""
    faces = [list(map(int, f)) for f in faces]
    n = len(V)
    adj: list[set[int]] = [set() for _ in range(n)]
    ef: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            a, b = f[i], f[(i + 1) % m]
            if a == b:
                continue
            adj[a].add(b)
            adj[b].add(a)
            ef.setdefault((a, b) if a < b else (b, a), []).append(fi)

    def nxt(u: int, v: int) -> int | None:
        if len(adj[v]) != 4:
            return None
        fin = ef.get((u, v) if u < v else (v, u), [])
        if len(fin) != 2 or any(len(faces[x]) != 4 for x in fin):
            return None
        fs = set(fin)
        c = [w for w in adj[v] if w != u and not (fs & set(ef.get((v, w) if v < w else (w, v), [])))]
        return c[0] if len(c) == 1 else None

    seen: set[tuple[int, int]] = set()
    out: list[list[int]] = []
    for (a, b) in sorted(ef):
        for st in ((a, b), (b, a)):
            if st in seen:
                continue
            path, cur, loc, closed = [st[0], st[1]], st, {st}, False
            while True:
                w = nxt(cur[0], cur[1])
                if w is None:
                    break
                nd = (cur[1], w)
                if nd == st:
                    closed = True
                    break
                if nd in loc:
                    break
                loc.add(nd)
                path.append(w)
                cur = nd
            if closed:
                lv = path[:-1]
                for i in range(len(lv)):
                    seen.add((lv[i], lv[(i + 1) % len(lv)]))
                    seen.add((lv[(i + 1) % len(lv)], lv[i]))
                if len(lv) >= 3:
                    out.append(lv)
    return out


def _winding(P2: np.ndarray, c2: np.ndarray) -> float:
    a = np.arctan2(P2[:, 1] - c2[1], P2[:, 0] - c2[0])
    d = np.diff(np.concatenate([a, a[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(d.sum() / (2 * np.pi))


def loops_around(V: np.ndarray, loops: list[list[int]], centre: np.ndarray, radius: float) -> int:
    V = np.asarray(V, float)
    c = np.asarray(centre, float)
    n = 0
    for lp in loops:
        P = V[lp]
        m = P.mean(0)
        _, _, Vt = np.linalg.svd(P - m, full_matrices=False)
        rl = float(np.linalg.norm(P - m, axis=1).mean())
        if not (R_MIN * radius <= rl <= R_MAX * radius):
            continue
        if abs(float((c - m) @ Vt[2])) > PLANE_TOL * rl:
            continue
        P2 = (P - m) @ Vt[:2].T
        c2 = (c - m) @ Vt[:2].T
        if abs(_winding(P2, c2)) >= 0.5:
            n += 1
    return n


def count_feature_loops(V: np.ndarray, faces: list[list[int]] | np.ndarray,
                        features: list[dict[str, Any]]) -> dict[str, int]:
    """Closed quad loops around each feature {name: count} (features: dicts with name, centre, radius, closed)."""
    faces = [list(map(int, f)) for f in faces]
    if not faces or all(len(f) != 4 for f in faces):
        return {f["name"]: 0 for f in features if f.get("closed", True)}
    loops = closed_quad_loops(V, faces)
    return {f["name"]: loops_around(V, loops, f["centre"], float(f["radius"]))
            for f in features if f.get("closed", True)}


def read_poly_obj(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    V, Fs = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            Fs.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.asarray(V, float), Fs
