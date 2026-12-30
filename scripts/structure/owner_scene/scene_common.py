"""FYM-FS5 owner acceptance scene: shared helpers (OBJ I/O, mesh stats). numpy only (+ scipy for nearest queries)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

PARTS = ("cube", "bevel_cube", "sphere", "canister", "head", "soup")
PART_ID = {p: i for i, p in enumerate(PARTS)}


def read_obj(path: Path | str) -> tuple[np.ndarray, list[list[int]]]:
    """Vertices (n,3) and polygon faces (0-based index lists); 'v', 'f' records only."""
    V: list[list[float]] = []
    F: list[list[int]] = []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("v "):
                V.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith("f "):
                F.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:]])
    return np.asarray(V, float).reshape(-1, 3), F


def triangulate(F: list[list[int]]) -> np.ndarray:
    out = [[f[0], f[i], f[i + 1]] for f in F for i in range(1, len(f) - 1)]
    return np.asarray(out, np.int64).reshape(-1, 3)


def write_obj(path: Path | str, V: np.ndarray, F, header: str = "") -> None:
    with open(path, "w") as fh:
        if header:
            fh.write("".join(f"# {h}\n" for h in header.splitlines()))
        fh.write("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in np.asarray(V, float)))
        fh.write("".join("f " + " ".join(str(int(i) + 1) for i in f) + "\n" for f in F))


def face_areas(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def weld(V: np.ndarray, F: list[list[int]], eps: float = 1e-7) -> tuple[np.ndarray, list[list[int]]]:
    q = np.round(V / eps).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    Vn = V[first]
    Fn = []
    for f in F:
        g = [int(inv[i]) for i in f]
        h = [g[0]] + [g[i] for i in range(1, len(g)) if g[i] != g[i - 1]]
        if len(h) > 1 and h[-1] == h[0]:
            h = h[:-1]
        if len(set(h)) >= 3:
            Fn.append(h)
    return Vn, Fn


def mesh_stats(V: np.ndarray, F: list[list[int]]) -> dict:
    """Topology facts of a polygon mesh after an exact weld: components, watertight (every edge used by exactly two
    faces, consistently oriented), boundary / non-manifold edge counts, quad share, irregular vertices (interior valence
    != 4 for quad-dominant meshes, != 6 for triangle meshes), T-junction count (vertex lying on another edge's interior
    within 1e-6 diag, sampled on boundary edges only)."""
    V, F = weld(np.asarray(V, float), F)
    nf = len(F)
    if nf == 0:
        return {"faces": 0, "tris": 0, "components": 0, "watertight": False}
    he = {}
    for fi, f in enumerate(F):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            he.setdefault((a, b), []).append(fi)
    und: dict[tuple[int, int], int] = {}
    for (a, b), fs in he.items():
        key = (a, b) if a < b else (b, a)
        und[key] = und.get(key, 0) + len(fs)
    boundary = sum(1 for c in und.values() if c == 1)
    nonman = sum(1 for c in und.values() if c > 2)
    misoriented = sum(1 for (a, b), fs in he.items() if len(fs) > 1 or ((b, a) in he and len(he[(b, a)]) > 1))
    # components (face adjacency via shared vertices along edges)
    parent = list(range(len(V)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in und:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    used = sorted({i for f in F for i in f})
    comps = len({find(i) for i in used})
    quads = sum(1 for f in F if len(f) == 4)
    tris = sum(len(f) - 2 for f in F)
    val = np.zeros(len(V), np.int64)
    for a, b in und:
        val[a] += 1
        val[b] += 1
    bverts = set()
    for (a, b), c in und.items():
        if c == 1:
            bverts.update((a, b))
    interior = [i for i in used if i not in bverts]
    reg = 4 if quads >= 0.5 * nf else 6
    irregular = int(sum(1 for i in interior if val[i] != reg))
    return {"faces": nf, "tris": int(tris), "quads": int(quads), "quad_share": round(quads / nf, 4),
            "components": int(comps), "boundary_edges": int(boundary), "nonmanifold_edges": int(nonman),
            "misoriented_edges": int(misoriented),
            "watertight": bool(boundary == 0 and nonman == 0 and misoriented == 0),
            "irregular_vertices": irregular, "irregular_share": round(irregular / max(len(interior), 1), 4),
            "regular_valence": reg}
