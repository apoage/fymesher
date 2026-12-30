"""Polygon mesh loading, exact vertex welding, and discrete topology helpers."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


@dataclass
class PolyMeshData:
    """Welded indexed polygon mesh (supports triangles, quads, and n-gons)."""

    V: np.ndarray  # (N, 3) float64
    faces: list[list[int]]  # list of vertex index lists (len >= 3)
    center: np.ndarray  # (3,) float64 bbox center
    diag: float  # bbox diagonal
    face_areas: np.ndarray  # (F,) float64
    face_normals: np.ndarray  # (F, 3) float64
    face_centroids: np.ndarray  # (F, 3) float64
    vertex_normals: np.ndarray  # (N, 3) float64
    edge_faces: dict[tuple[int, int], list[int]]
    vert_adj: list[list[int]]
    vert_faces: list[list[int]]
    bnd_verts: set[int]
    bnd_edges: set[tuple[int, int]]
    nm_edges: set[tuple[int, int]]
    median_edge_len: float
    mean_edge_len: float

    def to_tri_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Fan-triangulate polygon faces into (V, T) for geometric queries."""
        tris: list[list[int]] = []
        for f in self.faces:
            if len(f) == 3:
                tris.append([f[0], f[1], f[2]])
            elif len(f) == 4:
                # Choose shorter diagonal to avoid unnecessary sliver splits
                d02 = float(np.sum((self.V[f[0]] - self.V[f[2]]) ** 2))
                d13 = float(np.sum((self.V[f[1]] - self.V[f[3]]) ** 2))
                if d02 <= d13:
                    tris.append([f[0], f[1], f[2]])
                    tris.append([f[0], f[2], f[3]])
                else:
                    tris.append([f[0], f[1], f[3]])
                    tris.append([f[1], f[2], f[3]])
            else:
                for i in range(1, len(f) - 1):
                    tris.append([f[0], f[i], f[i + 1]])
        T = np.asarray(tris, dtype=np.int64) if tris else np.zeros((0, 3), dtype=np.int64)
        return self.V, T


def _parse_obj_poly(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """Read OBJ preserving quad and polygon face connectivity directly."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                parts = s.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif s.startswith("f "):
                parts = s.split()[1:]
                idx: list[int] = []
                n_cur = len(verts)
                for p in parts:
                    tok = p.split("/")[0]
                    if not tok:
                        continue
                    vi = int(tok)
                    idx.append(vi - 1 if vi > 0 else n_cur + vi)
                if len(idx) >= 3:
                    faces.append(idx)
    V = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    return V, faces


def _weld_vertices(
    V: np.ndarray,
    faces: list[list[int]],
    rel_tol: float = 1e-7,
) -> tuple[np.ndarray, list[list[int]]]:
    """Exact/near-exact spatial vertex welding (merges UV-seam duplicates) + clean degenerate faces."""
    if len(V) == 0 or not faces:
        return np.zeros((0, 3), dtype=np.float64), []
    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    scale = max(diag * rel_tol, 1e-12)
    keys = np.round((V - bmin[None, :]) / scale).astype(np.int64)
    # Deterministic unique mapping preserving first-occurrence index order
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    new_id = np.empty_like(order)
    new_id[order] = np.arange(len(order))
    V_w = V[first_idx[order]].copy()
    remap = new_id[inv]

    clean_faces: list[list[int]] = []
    seen_faces: set[tuple[int, ...]] = set()
    used = np.zeros(len(V_w), dtype=bool)
    for f in faces:
        mf = [int(remap[i]) for i in f if 0 <= i < len(V)]
        # Drop consecutive duplicates
        dedup: list[int] = []
        for vi in mf:
            if not dedup or dedup[-1] != vi:
                dedup.append(vi)
        if len(dedup) >= 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3 or len(set(dedup)) < len(dedup):
            continue
        fkey = tuple(sorted(dedup))
        if fkey in seen_faces:
            continue
        seen_faces.add(fkey)
        clean_faces.append(dedup)
        for vi in dedup:
            used[vi] = True

    if not clean_faces:
        return np.zeros((0, 3), dtype=np.float64), []

    # Compact to used vertices only
    used_idx = np.where(used)[0]
    if len(used_idx) < len(V_w):
        compact = np.full(len(V_w), -1, dtype=np.int64)
        compact[used_idx] = np.arange(len(used_idx))
        V_w = V_w[used_idx]
        clean_faces = [[int(compact[i]) for i in f] for f in clean_faces]
    return V_w, clean_faces


def make_poly_mesh(
    V: np.ndarray,
    faces: list[list[int]] | np.ndarray,
    *,
    weld: bool = True,
    weld_rel_tol: float = 1e-7,
) -> PolyMeshData:
    """Construct PolyMeshData from arrays/lists with complete topology & geometry tables."""
    V_arr = np.asarray(V, dtype=np.float64)
    if V_arr.ndim == 2 and V_arr.shape[1] == 2:
        V_arr = np.column_stack([V_arr, np.zeros(len(V_arr), dtype=np.float64)])
    face_list = [list(map(int, f)) for f in faces]
    if weld and len(V_arr) > 0 and face_list:
        V_arr, face_list = _weld_vertices(V_arr, face_list, rel_tol=weld_rel_tol)

    n_v = len(V_arr)
    n_f = len(face_list)
    if n_v == 0 or n_f == 0:
        z3 = np.zeros(3, dtype=np.float64)
        return PolyMeshData(
            V=np.zeros((0, 3), dtype=np.float64),
            faces=[],
            center=z3,
            diag=1.0,
            face_areas=np.zeros(0, dtype=np.float64),
            face_normals=np.zeros((0, 3), dtype=np.float64),
            face_centroids=np.zeros((0, 3), dtype=np.float64),
            vertex_normals=np.zeros((0, 3), dtype=np.float64),
            edge_faces={},
            vert_adj=[],
            vert_faces=[],
            bnd_verts=set(),
            bnd_edges=set(),
            nm_edges=set(),
            median_edge_len=1e-6,
            mean_edge_len=1e-6,
        )

    bmin = V_arr.min(axis=0)
    bmax = V_arr.max(axis=0)
    center = 0.5 * (bmin + bmax)
    diag = max(float(np.linalg.norm(bmax - bmin)), 1e-12)

    face_areas = np.zeros(n_f, dtype=np.float64)
    face_normals = np.zeros((n_f, 3), dtype=np.float64)
    face_centroids = np.zeros((n_f, 3), dtype=np.float64)
    v_norm_acc = np.zeros((n_v, 3), dtype=np.float64)

    edge_faces: dict[tuple[int, int], list[int]] = {}
    adj_sets: list[set[int]] = [set() for _ in range(n_v)]
    vert_faces: list[list[int]] = [[] for _ in range(n_v)]

    for fi, f in enumerate(face_list):
        pts = V_arr[f]
        c = pts.mean(axis=0)
        face_centroids[fi] = c
        # Newell / fan area vector
        rel = pts - c[None, :]
        rel_next = np.roll(rel, -1, axis=0)
        crosses = np.cross(rel, rel_next)
        avec = 0.5 * crosses.sum(axis=0)
        area = float(np.linalg.norm(avec))
        face_areas[fi] = area
        if area > 1e-18:
            fn = avec / area
            face_normals[fi] = fn
            for vi in f:
                v_norm_acc[vi] += avec
        m = len(f)
        for i in range(m):
            a, b = f[i], f[(i + 1) % m]
            vert_faces[a].append(fi)
            if a == b:
                continue
            adj_sets[a].add(b)
            adj_sets[b].add(a)
            ek = (a, b) if a < b else (b, a)
            edge_faces.setdefault(ek, []).append(fi)

    vn_lens = np.linalg.norm(v_norm_acc, axis=1, keepdims=True)
    vertex_normals = np.where(vn_lens > 1e-15, v_norm_acc / np.maximum(vn_lens, 1e-15), 0.0)
    vert_adj = [sorted(s) for s in adj_sets]

    bnd_verts: set[int] = set()
    bnd_edges: set[tuple[int, int]] = set()
    nm_edges: set[tuple[int, int]] = set()
    elens = np.empty(len(edge_faces), dtype=np.float64)
    for idx, (ek, flist) in enumerate(edge_faces.items()):
        a, b = ek
        elens[idx] = float(np.linalg.norm(V_arr[b] - V_arr[a]))
        if len(flist) == 1:
            bnd_edges.add(ek)
            bnd_verts.add(a)
            bnd_verts.add(b)
        elif len(flist) > 2:
            nm_edges.add(ek)

    med_e = float(np.median(elens)) if len(elens) else 1e-6
    mean_e = float(np.mean(elens)) if len(elens) else 1e-6

    return PolyMeshData(
        V=V_arr,
        faces=face_list,
        center=center,
        diag=diag,
        face_areas=face_areas,
        face_normals=face_normals,
        face_centroids=face_centroids,
        vertex_normals=vertex_normals,
        edge_faces=edge_faces,
        vert_adj=vert_adj,
        vert_faces=vert_faces,
        bnd_verts=bnd_verts,
        bnd_edges=bnd_edges,
        nm_edges=nm_edges,
        median_edge_len=max(med_e, 1e-12),
        mean_edge_len=max(mean_e, 1e-12),
    )


def load_poly_mesh(path: str | Path, *, weld: bool = True) -> PolyMeshData:
    """Load OBJ (preserving quads/ngons) or GLB/GLTF/PLY/STL via trimesh."""
    p = Path(path)
    if p.suffix.lower() == ".obj":
        V, faces = _parse_obj_poly(p)
        return make_poly_mesh(V, faces, weld=weld)
    m = trimesh.load(str(p), force="mesh", process=False)
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    return make_poly_mesh(V, F, weld=weld)


def save_poly_obj(path: str | Path, V: np.ndarray, faces: list[list[int]] | np.ndarray) -> None:
    """Write polygon mesh as standard OBJ."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for v in V:
            fh.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for f in faces:
            fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")


def compute_euler_pole_budget(mesh: PolyMeshData) -> dict[str, Any]:
    """Compute per-component Euler characteristic, boundary corner turns, and Gauss-Bonnet minimum poles.

    By Discrete Gauss-Bonnet (TOPOLOGY_RULES_v01 Law 2):
        sum_{v in int}(4 - deg(v)) + sum_{v in bnd}(3 - deg(v)) = 4 * chi
    On a component with boundary loops, smooth boundary vertices contribute (3 - 3) = 0,
    while sharp convex 90-deg corners have deg = 2 (contributing +1) and concave 270-deg
    corners have deg = 4 (contributing -1). We estimate expected boundary corner turns
    from geometry (turning angle > 45 deg along boundary chains), so:
        N_min_c = |4 * chi_c - expected_bnd_turn_c|
    Exact for spheres (8), tori (0), open cylinders (0), flat square grids (0),
    circular disk caps (4), flat grid with circular hole (4), and 3-way T-pipes (4).
    """
    n_f = len(mesh.faces)
    if n_f == 0:
        return {"components": 0, "euler_total": 0, "n_min_poles": 0, "per_component": []}

    # Build boundary adjacency (only edges with 1 incident face)
    bnd_adj: dict[int, list[int]] = {}
    for a, b in mesh.bnd_edges:
        bnd_adj.setdefault(a, []).append(b)
        bnd_adj.setdefault(b, []).append(a)

    # Geometric corner turn at each 2-regular boundary vertex
    bnd_corner_turn: dict[int, int] = {}
    for v, nbrs in bnd_adj.items():
        if len(nbrs) != 2:
            bnd_corner_turn[v] = 0
            continue
        u, w = nbrs[0], nbrs[1]
        e1 = mesh.V[v] - mesh.V[u]
        e2 = mesh.V[w] - mesh.V[v]
        l1 = float(np.linalg.norm(e1))
        l2 = float(np.linalg.norm(e2))
        if l1 < 1e-12 or l2 < 1e-12:
            bnd_corner_turn[v] = 0
            continue
        e1 /= l1
        e2 /= l2
        cos_t = float(np.clip(np.dot(e1, e2), -1.0, 1.0))
        turn_deg = math.degrees(math.acos(cos_t))
        if turn_deg <= 45.0:
            bnd_corner_turn[v] = 0
        else:
            # Determine convex (+1) vs concave (-1) corner using vertex normal & oriented boundary
            # Check orientation from the single incident face on boundary edge (u, v) or (v, w)
            ek = (u, v) if u < v else (v, u)
            fi = mesh.edge_faces[ek][0]
            f = mesh.faces[fi]
            m = len(f)
            iu = f.index(u)
            forward = f[(iu + 1) % m] == v
            t_in = e1 if forward else -e2
            t_out = e2 if forward else -e1
            fn = mesh.face_normals[fi]
            sign = 1 if float(np.dot(np.cross(t_in, t_out), fn)) >= 0.0 else -1
            steps = max(1, int(round(turn_deg / 90.0)))
            bnd_corner_turn[v] = sign * min(steps, 2)

    # Connected components of faces (via shared edges)
    face_vis = np.zeros(n_f, dtype=bool)
    per_comp: list[dict[str, Any]] = []
    total_n_min = 0
    total_euler = 0

    for seed in range(n_f):
        if face_vis[seed]:
            continue
        q = deque([seed])
        face_vis[seed] = True
        comp_faces: list[int] = []
        comp_verts: set[int] = set()
        comp_edges: set[tuple[int, int]] = set()
        while q:
            fi = q.popleft()
            comp_faces.append(fi)
            f = mesh.faces[fi]
            m = len(f)
            for i in range(m):
                a, b = f[i], f[(i + 1) % m]
                comp_verts.add(a)
                ek = (a, b) if a < b else (b, a)
                comp_edges.add(ek)
                for nb_f in mesh.edge_faces.get(ek, []):
                    if not face_vis[nb_f]:
                        face_vis[nb_f] = True
                        q.append(nb_f)
        V_c = len(comp_verts)
        E_c = len(comp_edges)
        F_c = len(comp_faces)
        chi_c = V_c - E_c + F_c
        comp_bnd_verts = [v for v in comp_verts if v in mesh.bnd_verts]
        bnd_turn_sum = sum(bnd_corner_turn.get(v, 0) for v in comp_bnd_verts)
        n_min_c = abs(4 * chi_c - bnd_turn_sum)
        total_n_min += n_min_c
        total_euler += chi_c
        per_comp.append(
            {
                "verts": V_c,
                "edges": E_c,
                "faces": F_c,
                "chi": chi_c,
                "bnd_verts": len(comp_bnd_verts),
                "bnd_corner_turn_sum": bnd_turn_sum,
                "n_min_poles": n_min_c,
            }
        )

    return {
        "components": len(per_comp),
        "euler_total": total_euler,
        "n_min_poles": total_n_min,
        "per_component": per_comp,
    }
