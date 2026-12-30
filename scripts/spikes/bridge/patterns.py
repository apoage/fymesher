"""Data-driven quad bridge pattern vocabulary and parametric topology generators.

Pure NumPy + SciPy only (runs in the repo base venv with zero extra dependencies).

Every pattern is registered in ``PATTERN_CATALOG`` as declarative metadata
(``PatternSpec``) paired with a parametric generator returning a ``PatchMesh``
with guaranteed manifold CCW faces, exact boundary vertex chains, Tutte/polar
2D UV embedding, and explicit irregular-vertex (pole) diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class PatchMesh:
    """2D parametric topology patch produced by a bridge pattern generator.

    Conventions:
      - ``uv``: (V, 2) float64 canonical 2D coordinates.
      - ``faces``: list of CCW polygon vertex-index lists (length 4 for quads,
        length 3 only for the single parity-repair triangle when boundary sum is odd).
      - ``topology_kind``: ``"disc"`` (1 outer boundary loop split into ``k`` sides)
        or ``"annulus"`` (2 closed loops: ``side_chains = [outer_loop_ccw, inner_loop_ccw]``;
        note ``inner_loop`` is stored in geometric CCW order so callers have consistent
        loop ordering, while faces traverse the inner hole CW so material stays on the left).
      - ``side_chains``:
          * For ``"disc"``: list of ``k`` lists, ``len(side_chains[i]) == n_i + 1`` with
            ``side_chains[i][-1] == side_chains[(i+1)%k][0]`` tracing the outer boundary CCW.
          * For ``"annulus"``: ``[outer_verts, inner_verts]``, each a cyclic list of unique
            vertex indices (length ``n_out`` and ``n_in``) in CCW geometric order.
          * For ``"circle_in_grid"``: ``[side0, side1, side2, side3, inner_circle_ccw]``
            where ``side0..side3`` are the 4 outer frame chains (``n_i + 1`` verts) and
            ``side_chains[4]`` is the cyclic inner circle vertex list (length ``n_c``).
      - ``interior_poles``: list of ``(vertex_idx, valence)`` for interior vertices with val != 4.
      - ``boundary_defects``: list of ``(vertex_idx, face_deg, expected_face_deg)`` for boundary
        vertices whose incident face count deviates from a regular 90-deg corner (1) or
        180-deg side/loop vertex (2).
    """

    uv: np.ndarray
    faces: list[list[int]]
    side_chains: list[list[int]]
    topology_kind: str
    pattern_name: str
    params: dict[str, Any] = field(default_factory=dict)
    interior_poles: list[tuple[int, int]] = field(default_factory=list)
    boundary_defects: list[tuple[int, int, int]] = field(default_factory=list)
    parity_tri_faces: list[int] = field(default_factory=list)

    @property
    def n_quads(self) -> int:
        return sum(1 for f in self.faces if len(f) == 4)

    @property
    def n_tris(self) -> int:
        return sum(1 for f in self.faces if len(f) == 3)

    @property
    def n_interior_poles(self) -> int:
        return len(self.interior_poles)

    @property
    def n_total_poles_welded(self) -> int:
        """Total irregular vertices once welded to regular surrounding quad meshes."""
        return len(self.interior_poles) + len(self.boundary_defects)

    @property
    def side_counts(self) -> list[int]:
        if self.topology_kind == "disc":
            return [len(ch) - 1 for ch in self.side_chains]
        if self.topology_kind == "annulus":
            return [len(self.side_chains[0]), len(self.side_chains[1])]
        if self.topology_kind == "circle_in_grid":
            return [len(ch) - 1 for ch in self.side_chains[:4]] + [len(self.side_chains[4])]
        raise ValueError(f"Unknown topology_kind: {self.topology_kind}")


@dataclass(frozen=True)
class PatternSpec:
    """Declarative metadata for a pattern in the bridge vocabulary."""

    name: str
    family: str
    topology_kind: str
    sides: int | str
    pole_signature: str
    constraints: str
    practitioner_ref: str
    all_quad: bool = True


# ---------------------------------------------------------------------------
# Topology analysis & validation helpers
# ---------------------------------------------------------------------------

def analyze_patch_topology(patch: PatchMesh) -> dict[str, Any]:
    """Verify manifoldness, orientation, boundary chains, pole valences, and 2D UV quality."""
    n_v = len(patch.uv)
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    v_faces: list[int] = [0] * n_v
    v_nbrs: list[set[int]] = [set() for _ in range(n_v)]

    for f in patch.faces:
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            directed[(u, v)] = directed.get((u, v), 0) + 1
            ek = (u, v) if u < v else (v, u)
            undirected[ek] = undirected.get(ek, 0) + 1
            v_nbrs[u].add(v)
            v_nbrs[v].add(u)
            v_faces[u] += 1

    duplicate_directed = sum(1 for c in directed.values() if c > 1)
    nonmanifold_edges = sum(1 for c in undirected.values() if c > 2)
    boundary_edges = [(u, v) for (u, v), c in directed.items() if directed.get((v, u), 0) == 0]
    bnd_verts: set[int] = set()
    for u, v in boundary_edges:
        bnd_verts.add(u)
        bnd_verts.add(v)

    # Expected face degree on boundary
    expected_bnd_fdeg: dict[int, int] = {}
    if patch.topology_kind == "disc":
        if patch.pattern_name == "circle_cap_grid":
            # Smooth circular cylinder-rim cap: every perimeter vertex expects 2 quads (no 90-deg corners)
            for ch in patch.side_chains:
                for v in ch:
                    expected_bnd_fdeg[v] = 2
        else:
            corners = {ch[0] for ch in patch.side_chains}
            for ch in patch.side_chains:
                for v in ch:
                    expected_bnd_fdeg[v] = 1 if v in corners else 2
    elif patch.topology_kind == "annulus":
        for loop in patch.side_chains:
            for v in loop:
                expected_bnd_fdeg[v] = 2
    elif patch.topology_kind == "circle_in_grid":
        corners = {ch[0] for ch in patch.side_chains[:4]}
        for ch in patch.side_chains[:4]:
            for v in ch:
                expected_bnd_fdeg[v] = 1 if v in corners else 2
        for v in patch.side_chains[4]:
            expected_bnd_fdeg[v] = 2

    interior_poles: list[tuple[int, int]] = []
    boundary_defects: list[tuple[int, int, int]] = []
    used_verts = 0
    for v in range(n_v):
        deg = len(v_nbrs[v])
        if deg == 0:
            continue
        used_verts += 1
        if v in bnd_verts:
            exp = expected_bnd_fdeg.get(v, 2)
            if v_faces[v] != exp:
                boundary_defects.append((v, v_faces[v], exp))
        else:
            if deg != 4:
                interior_poles.append((v, deg))

    # 2D signed scaled Jacobian / area check
    min_sj_2d = 1.0
    mean_sj_2d_sum = 0.0
    n_flipped_2d = 0
    uv = patch.uv
    for f in patch.faces:
        if len(f) == 4:
            pts = [uv[idx] for idx in f]
            sjs = []
            for k in range(4):
                e_next = pts[(k + 1) % 4] - pts[k]
                e_prev = pts[(k - 1) % 4] - pts[k]
                l1 = float(np.hypot(e_next[0], e_next[1]))
                l2 = float(np.hypot(e_prev[0], e_prev[1]))
                if l1 < 1e-14 or l2 < 1e-14:
                    sjs.append(0.0)
                else:
                    cross = float(e_next[0] * e_prev[1] - e_next[1] * e_prev[0])
                    sjs.append(cross / (l1 * l2))
            sj = min(sjs)
            if sj <= 0.0:
                n_flipped_2d += 1
            if sj < min_sj_2d:
                min_sj_2d = sj
            mean_sj_2d_sum += sj
        elif len(f) == 3:
            p0, p1, p2 = uv[f[0]], uv[f[1]], uv[f[2]]
            e1 = p1 - p0
            e2 = p2 - p0
            cross = float(e1[0] * e2[1] - e1[1] * e2[0])
            if cross <= 0.0:
                n_flipped_2d += 1
            l1 = float(np.hypot(e1[0], e1[1]))
            l2 = float(np.hypot(e2[0], e2[1]))
            sj = cross / max(l1 * l2, 1e-14)
            if sj < min_sj_2d:
                min_sj_2d = sj
            mean_sj_2d_sum += sj

    euler = used_verts - len(undirected) + len(patch.faces)
    return {
        "vertices": used_verts,
        "edges": len(undirected),
        "faces": len(patch.faces),
        "quads": patch.n_quads,
        "tris": patch.n_tris,
        "euler": euler,
        "boundary_edges": len(boundary_edges),
        "nonmanifold_edges": nonmanifold_edges,
        "duplicate_directed": duplicate_directed,
        "interior_poles": interior_poles,
        "boundary_defects": boundary_defects,
        "n_interior_poles": len(interior_poles),
        "n_boundary_defects": len(boundary_defects),
        "n_total_poles_welded": len(interior_poles) + len(boundary_defects),
        "min_sj_2d": float(min_sj_2d) if patch.faces else 0.0,
        "mean_sj_2d": float(mean_sj_2d_sum / max(len(patch.faces), 1)),
        "n_flipped_2d": n_flipped_2d,
    }


def _populate_pole_metadata(patch: PatchMesh) -> PatchMesh:
    info = analyze_patch_topology(patch)
    patch.interior_poles = info["interior_poles"]
    patch.boundary_defects = info["boundary_defects"]
    patch.parity_tri_faces = [i for i, f in enumerate(patch.faces) if len(f) == 3]
    return patch


# ---------------------------------------------------------------------------
# Canonical 2D Tutte / harmonic embedding for any disc / annulus patch
# ---------------------------------------------------------------------------

def canonical_polygon_boundary_uv(side_counts: list[int]) -> np.ndarray:
    """Return canonical CCW 2D coordinates for the k corners of a k-sided polygon."""
    k = len(side_counts)
    if k == 2:
        return np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    if k == 4:
        # Place bottom horizontal from (-1, -1) to (1, -1) for intuitive reducer orientation
        return np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float64,
        )
    # Regular k-gon on unit circle with side 0 horizontal at bottom
    base_ang = -0.5 * math.pi - math.pi / k
    ang = base_ang + 2.0 * math.pi * np.arange(k) / k
    return np.column_stack([np.cos(ang), np.sin(ang)])


def embed_disc_tutte(
    n_verts: int,
    faces: list[list[int]],
    side_chains: list[list[int]],
    corner_uv: np.ndarray | None = None,
) -> np.ndarray:
    """Bijective Tutte harmonic 2D embedding of any k-sided disc onto a convex polygon."""
    k = len(side_chains)
    counts = [len(ch) - 1 for ch in side_chains]
    uv = np.zeros((n_verts, 2), dtype=np.float64)
    fixed = np.zeros(n_verts, dtype=bool)

    if k == 2:
        # Place 2-gon boundary uniformly on the unit circle (strictly convex!)
        n0, n1 = counts
        for j, vid in enumerate(side_chains[0]):
            th = -math.pi + math.pi * (j / n0)
            uv[vid] = [math.cos(th), math.sin(th)]
            fixed[vid] = True
        for j, vid in enumerate(side_chains[1]):
            th = math.pi * (j / n1)
            uv[vid] = [math.cos(th), math.sin(th)]
            fixed[vid] = True
    else:
        if corner_uv is None:
            corner_uv = canonical_polygon_boundary_uv(counts)
        for s in range(k):
            p0 = corner_uv[s]
            p1 = corner_uv[(s + 1) % k]
            ch = side_chains[s]
            ns = len(ch) - 1
            for j, vid in enumerate(ch):
                t = j / max(ns, 1)
                uv[vid] = (1.0 - t) * p0 + t * p1
                fixed[vid] = True

    free = np.where(~fixed)[0]
    if len(free) == 0:
        return uv

    # Build uniform graph Laplacian over face edges (plus slight diagonal coupling inside quads
    # is NOT needed for 3-connected quad graphs, uniform edges give exact Tutte embedding)
    nbrs: list[set[int]] = [set() for _ in range(n_verts)]
    for f in faces:
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            nbrs[u].add(v)
            nbrs[v].add(u)

    free_map = np.full(n_verts, -1, dtype=np.int64)
    free_map[free] = np.arange(len(free), dtype=np.int64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs = np.zeros((len(free), 2), dtype=np.float64)

    for fi, v in enumerate(free):
        nb = nbrs[v]
        deg = len(nb)
        if deg == 0:
            rows.append(fi)
            cols.append(fi)
            vals.append(1.0)
            continue
        rows.append(fi)
        cols.append(fi)
        vals.append(float(deg))
        for u in nb:
            if fixed[u]:
                rhs[fi] += uv[u]
            else:
                rows.append(fi)
                cols.append(int(free_map[u]))
                vals.append(-1.0)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(len(free), len(free)))
    sol = spla.spsolve(A, rhs)
    if sol.ndim == 1:
        sol = sol.reshape(-1, 2)
    uv[free] = sol
    return uv


# ---------------------------------------------------------------------------
# Composable MeshBuilder for block-structured patterns
# ---------------------------------------------------------------------------

class _BlockBuilder:
    """Allocates vertices & chains cleanly and fills rectangular grid blocks without index bugs."""

    def __init__(self) -> None:
        self.n_verts = 0
        self.faces: list[list[int]] = []

    def new_vertex(self) -> int:
        v = self.n_verts
        self.n_verts += 1
        return v

    def new_chain(self, start: int, end: int, n_edges: int) -> list[int]:
        """Create a chain of ``n_edges + 1`` vertices from ``start`` to ``end``."""
        assert n_edges >= 1, f"chain must have >=1 edge, got {n_edges}"
        return [start] + [self.new_vertex() for _ in range(n_edges - 1)] + [end]

    def add_grid(
        self,
        bot: list[int],
        right: list[int],
        top_ccw: list[int],
        left_ccw: list[int],
    ) -> None:
        """Fill a regular (nu x nv) CCW quad grid bounded by 4 CCW chains.

        Chain endpoints must match cyclically:
          bot[-1] == right[0], right[-1] == top_ccw[0],
          top_ccw[-1] == left_ccw[0], left_ccw[-1] == bot[0].
        """
        nu = len(bot) - 1
        nv = len(right) - 1
        assert len(top_ccw) - 1 == nu, f"top len {len(top_ccw)-1} != bot len {nu}"
        assert len(left_ccw) - 1 == nv, f"left len {len(left_ccw)-1} != right len {nv}"
        assert bot[-1] == right[0]
        assert right[-1] == top_ccw[0]
        assert top_ccw[-1] == left_ccw[0]
        assert left_ccw[-1] == bot[0]

        top_lr = list(reversed(top_ccw))
        left_bt = list(reversed(left_ccw))

        grid = [[-1] * (nu + 1) for _ in range(nv + 1)]
        for i in range(nu + 1):
            grid[0][i] = bot[i]
            grid[nv][i] = top_lr[i]
        for j in range(nv + 1):
            grid[j][0] = left_bt[j]
            grid[j][nu] = right[j]
        for j in range(1, nv):
            for i in range(1, nu):
                grid[j][i] = self.new_vertex()

        for j in range(nv):
            for i in range(nu):
                self.faces.append([
                    grid[j][i],
                    grid[j][i + 1],
                    grid[j + 1][i + 1],
                    grid[j + 1][i],
                ])


def _finalize_disc(
    n_verts: int,
    faces: list[list[int]],
    side_chains: list[list[int]],
    pattern_name: str,
    params: dict[str, Any],
) -> PatchMesh:
    uv = embed_disc_tutte(n_verts, faces, side_chains)
    patch = PatchMesh(
        uv=uv,
        faces=faces,
        side_chains=side_chains,
        topology_kind="disc",
        pattern_name=pattern_name,
        params=dict(params),
    )
    return _populate_pole_metadata(patch)


# ---------------------------------------------------------------------------
# Universal topological operators: side padding, collar wrap, rotate, mirror, join
# ---------------------------------------------------------------------------

def pad_side(patch: PatchMesh, side_idx: int, layers: int = 1) -> PatchMesh:
    """Extrude ``layers`` quad rows off ``side_idx``; grows adjacent sides by +layers with 0 new poles."""
    assert patch.topology_kind == "disc"
    if layers <= 0:
        return patch
    k = len(patch.side_chains)
    side_idx = side_idx % k
    n_verts = len(patch.uv)
    faces = [list(f) for f in patch.faces]
    chains = [list(ch) for ch in patch.side_chains]

    for _ in range(layers):
        ch = chains[side_idx]
        m = len(ch) - 1
        new_ch = list(range(n_verts, n_verts + m + 1))
        n_verts += m + 1
        for j in range(m):
            faces.append([new_ch[j], new_ch[j + 1], ch[j + 1], ch[j]])
        prev_s = (side_idx - 1) % k
        next_s = (side_idx + 1) % k
        if k == 2:
            other = 1 - side_idx
            chains[other] = [new_ch[-1]] + chains[other] + [new_ch[0]]
        else:
            chains[prev_s] = chains[prev_s] + [new_ch[0]]
            chains[next_s] = [new_ch[-1]] + chains[next_s]
        chains[side_idx] = new_ch

    params = dict(patch.params)
    pads = list(params.get("pads", [0] * k))
    pads[side_idx] += layers
    params["pads"] = pads
    return _finalize_disc(n_verts, faces, chains, patch.pattern_name, params)


def wrap_collar(patch: PatchMesh, exclude_side: int, layers: int = 1) -> PatchMesh:
    """Wrap ``layers`` quad collars around all sides except ``exclude_side`` (+2*layers on exclude_side)."""
    assert patch.topology_kind == "disc"
    if layers <= 0:
        return patch
    k = len(patch.side_chains)
    exclude_side = exclude_side % k
    n_verts = len(patch.uv)
    faces = [list(f) for f in patch.faces]
    chains = [list(ch) for ch in patch.side_chains]

    for _ in range(layers):
        other_sides = [(exclude_side + 1 + j) % k for j in range(k - 1)]
        # Concatenate chains of other_sides without duplicating shared corners
        full_chain: list[int] = [chains[other_sides[0]][0]]
        side_spans: list[tuple[int, int, int]] = []
        for s in other_sides:
            start = len(full_chain) - 1
            full_chain.extend(chains[s][1:])
            end = len(full_chain)
            side_spans.append((s, start, end))
        L = len(full_chain) - 1
        new_full = list(range(n_verts, n_verts + L + 1))
        n_verts += L + 1
        for j in range(L):
            faces.append([new_full[j], new_full[j + 1], full_chain[j + 1], full_chain[j]])
        for s, start, end in side_spans:
            chains[s] = new_full[start:end]
        chains[exclude_side] = [new_full[-1]] + chains[exclude_side] + [new_full[0]]

    params = dict(patch.params)
    params["collar_exclude"] = exclude_side
    params["collar_layers"] = params.get("collar_layers", 0) + layers
    return _finalize_disc(n_verts, faces, chains, patch.pattern_name, params)


def rotate_disc_patch(patch: PatchMesh, shift: int) -> PatchMesh:
    """Cyclically relabel sides so new side ``i`` is old side ``(i + shift) % k`` (O(V) UV rotation)."""
    assert patch.topology_kind == "disc"
    k = len(patch.side_chains)
    shift = shift % k
    if shift == 0:
        return patch
    chains = [list(patch.side_chains[(i + shift) % k]) for i in range(k)]
    # Rotate UV clockwise by 2*pi*shift/k so new side 0 lands at the canonical side 0 position!
    ang = -2.0 * math.pi * shift / k
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    uv = patch.uv @ R.T
    params = dict(patch.params)
    params["rot"] = (params.get("rot", 0) + shift) % k
    out = PatchMesh(
        uv=uv,
        faces=[list(f) for f in patch.faces],
        side_chains=chains,
        topology_kind="disc",
        pattern_name=patch.pattern_name,
        params=params,
        interior_poles=list(patch.interior_poles),
        boundary_defects=list(patch.boundary_defects),
        parity_tri_faces=list(patch.parity_tri_faces),
    )
    return out


def mirror_disc_patch(patch: PatchMesh) -> PatchMesh:
    """Mirror topology (reversing side order and face winding to stay CCW) via O(V) UV reflection."""
    assert patch.topology_kind == "disc"
    k = len(patch.side_chains)
    faces = [list(reversed(f)) for f in patch.faces]
    # Reversing every side chain and reversing the list of sides keeps CCW order;
    # rotating so side 0 stays side 0 -> new side i is old side (-i % k) reversed!
    chains = [list(reversed(patch.side_chains[(-i) % k])) for i in range(k)]
    # Reflect UV across x=0 (reverses side 0 horizontally and swaps sides i <-> -i mod k!)
    uv = patch.uv.copy()
    uv[:, 0] = -uv[:, 0]
    params = dict(patch.params)
    params["mirrored"] = not params.get("mirrored", False)
    out = PatchMesh(
        uv=uv,
        faces=faces,
        side_chains=chains,
        topology_kind="disc",
        pattern_name=patch.pattern_name,
        params=params,
        interior_poles=list(patch.interior_poles),
        boundary_defects=list(patch.boundary_defects),
        parity_tri_faces=list(patch.parity_tri_faces),
    )
    return out


def pillow_disc(patch: PatchMesh) -> PatchMesh:
    """Insert a 1-ring boundary pillow collar around a disc patch (preserves exact side counts).

    Eliminates any 180-degree collinear boundary quad (face_deg==1 on a straight side) by pushing
    the entire old boundary strictly interior so every new side-interior vertex has face_deg==2.
    """
    assert patch.topology_kind == "disc"
    k = len(patch.side_chains)
    # Collect cyclic boundary loop (length L, CCW) and side slices
    old_loop: list[int] = []
    side_lens: list[int] = []
    for ch in patch.side_chains:
        old_loop.extend(ch[:-1])
        side_lens.append(len(ch) - 1)
    L = len(old_loop)
    n_verts = len(patch.uv)
    new_loop = list(range(n_verts, n_verts + L))
    n_verts += L

    faces = [list(f) for f in patch.faces]
    for j in range(L):
        jn = (j + 1) % L
        # Existing boundary edge is old_loop[j] -> old_loop[jn]; collar quad uses old_loop[jn] -> old_loop[j]
        faces.append([new_loop[j], new_loop[jn], old_loop[jn], old_loop[j]])

    new_chains: list[list[int]] = []
    off = 0
    for ns in side_lens:
        ch = [new_loop[(off + j) % L] for j in range(ns + 1)]
        new_chains.append(ch)
        off += ns

    params = dict(patch.params)
    params["pillowed"] = params.get("pillowed", 0) + 1
    return _finalize_disc(n_verts, faces, new_chains, f"{patch.pattern_name}+pillow", params)


def glue_two_discs_along_side(
    p1: PatchMesh,
    side1: int,
    p2: PatchMesh,
    side2: int,
    out_side_specs: list[tuple[int, int]],
    pattern_name: str,
    params: dict[str, Any],
) -> PatchMesh:
    """Weld two disc patches along shared edge chain ``p1.side[side1]`` <-> ``reversed(p2.side[side2])``.

    ``out_side_specs`` lists the output boundary sides as ``(patch_id in {1,2}, side_idx)``
    OR ``(0, ...)`` merged consecutive chains (passed as list of lists of ``(patch_id, side_idx)``).
    """
    ch1 = p1.side_chains[side1]
    ch2 = p2.side_chains[side2]
    assert len(ch1) == len(ch2), f"Glue mismatch: {len(ch1)-1} vs {len(ch2)-1}"

    n1 = len(p1.uv)
    n2 = len(p2.uv)
    remap2: dict[int, int] = {}
    # p1 side runs u -> v (CCW), so p2 side must run v -> u (CCW) to glue manifoldly!
    for v1, v2 in zip(ch1, reversed(ch2)):
        remap2[v2] = v1
    next_id = n1
    for v2 in range(n2):
        if v2 not in remap2:
            remap2[v2] = next_id
            next_id += 1

    faces = [list(f) for f in p1.faces] + [[remap2[v] for v in f] for f in p2.faces]

    def _get_chain(pid: int, sidx: int) -> list[int]:
        if pid == 1:
            return list(p1.side_chains[sidx])
        return [remap2[v] for v in p2.side_chains[sidx]]

    out_chains: list[list[int]] = []
    for spec in out_side_specs:
        if isinstance(spec, list):
            merged: list[int] = []
            for pid, sidx in spec:
                seg = _get_chain(pid, sidx)
                if not merged:
                    merged.extend(seg)
                else:
                    assert merged[-1] == seg[0], f"Disjoint merged side: {merged[-1]} != {seg[0]}"
                    merged.extend(seg[1:])
            out_chains.append(merged)
        else:
            pid, sidx = spec
            out_chains.append(_get_chain(pid, sidx))

    return _finalize_disc(next_id, faces, out_chains, pattern_name, params)


# ---------------------------------------------------------------------------
# Core Pattern Generators
# ---------------------------------------------------------------------------

def gen_grid_4(a: int, b: int) -> PatchMesh:
    """Regular 4-sided grid (a, b, a, b) with 0 irregular vertices."""
    assert a >= 1 and b >= 1
    bb = _BlockBuilder()
    c0, c1, c2, c3 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    s0 = bb.new_chain(c0, c1, a)
    s1 = bb.new_chain(c1, c2, b)
    s2 = bb.new_chain(c2, c3, a)
    s3 = bb.new_chain(c3, c0, b)
    bb.add_grid(s0, s1, s2, s3)
    return _finalize_disc(bb.n_verts, bb.faces, [s0, s1, s2, s3], "grid_4", {"a": a, "b": b})


def gen_reduce_3_to_1(height: int = 1, minpole: bool = False) -> PatchMesh:
    """3-to-1 quad density reducer: bottom=3, right=height, top=1, left=height.

    - ``minpole=False`` (default, symmetric): height >= 1, 4 quads at height=1,
      2 interior val-3 + 2 narrow-corner/side val-5 poles (TopologyGuides symmetric 3-to-1).
    - ``minpole=True`` (asymmetric 2-pole): height >= 2, 3 quads at height=2,
      ONLY 1 val-3 + 1 val-5 pole!
    """
    if minpole:
        assert height >= 2, "minpole 3-to-1 requires height >= 2"
        p = gen_quad_4_diamond(a_left=1, a_right=0, t1=1, t2=1, h=height - 1)
        p.pattern_name = "reduce_3_to_1_minpole"
        p.params["height"] = height
        return p
    assert height >= 1
    core = gen_grid_4(1, height)
    p = wrap_collar(core, exclude_side=0, layers=1)
    p.pattern_name = "reduce_3_to_1"
    p.params = {"height": height, "minpole": False}
    return p


def gen_reduce_4_to_2(height: int = 2, pad_bottom: int = 0, symmetric_h1: bool = False) -> PatchMesh:
    """Symmetric 4-to-2 quad reducer: bottom=4, right=h, top=2, left=h.

    - ``symmetric_h1=True`` (height >= 1): mirrored pair of 2-to-1 step-downs (6 quads at h=1,
      ZERO 180-deg straight-edge corners, 2 interior val-3 + 2 top-corner val-5 poles).
    - ``symmetric_h1=False`` (default diamond, height >= 2): 5 quads at h=2, ONLY 2 poles total
      (1 val-3 + 1 interior val-5); with ``pad_bottom=1`` (h=3) -> 9 quads, 0 boundary defects,
      strictly positive SJ on straight edges, and ONLY 2 strictly interior poles!
    """
    if symmetric_h1:
        assert height >= 1
        # Mirrored pair of quad_4_1(1, height, 1) glued along their length-(height+1) middle chain!
        # Left piece: sides (2, height+1, 1, height) -> mirror of quad_4_1(1, height, 1) has (2, height+1, 1, height)?
        # Check mirror_disc_patch on quad_4_1(1, height, 1) (sides [2, height, 1, height+1]):
        # new side 0 = old 0 rev (2), new side 1 = old 3 rev (height+1), new side 2 = old 2 rev (1), new side 3 = old 1 rev (height)!
        left = mirror_disc_patch(gen_quad_4_1(1, height, 1))
        right = gen_quad_4_1(1, height, 1)
        return glue_two_discs_along_side(
            left, 1, right, 3,
            [[(1, 0), (2, 0)], (2, 1), [(2, 2), (1, 2)], (1, 3)],
            "reduce_4_to_2_sym",
            {"height": height, "symmetric_h1": True},
        )
    assert height >= 2 and pad_bottom >= 0
    p = gen_quad_4_diamond(a_left=1, a_right=1, t1=1, t2=1, h=height - 1)
    if pad_bottom > 0:
        p = pad_side(p, 0, pad_bottom)
    p.pattern_name = "reduce_4_to_2"
    p.params["height"] = height + pad_bottom
    p.params["pad_bottom"] = pad_bottom
    return p


def gen_reduce_5_to_3(height: int = 1, minpole: bool = False) -> PatchMesh:
    """5-to-3 quad density reducer: bottom=5, right=height, top=3, left=height.

    - ``minpole=False`` (symmetric, height >= 1): flanked 3-to-1 (6 quads at height=1, 2 val-3 + 2 val-5).
    - ``minpole=True`` (height >= 2): flanked 4-to-2 diamond (7 quads at height=2, ONLY 1 val-3 + 1 val-5).
    """
    if minpole:
        assert height >= 2, "minpole 5-to-3 requires height >= 2"
        p = gen_quad_4_diamond(a_left=2, a_right=1, t1=1, t2=1, h=height - 1)
        p.pattern_name = "reduce_5_to_3_minpole"
        p.params["height"] = height
        return p
    assert height >= 1
    # Build left regular col (1 x h) + symmetric 3-to-1 (3, h, 1, h) + right regular col (1 x h)
    # Wait: even cleaner — wrap_collar(grid_4(3, height), exclude_side=0, layers=1) ALSO gives (5, height, 3, height)!
    # Check: grid_4(3, h) wrapped by 1 collar on (right+top+left) gives bottom=5, right=h, top=3, left=h,
    # with 2 interior val-3 poles + 2 top-corner val-5 poles.
    # For strictly interior E-poles on the top edge (true TopologyGuides flanked 3-to-1):
    g_l = gen_grid_4(1, height)
    mid = gen_reduce_3_to_1(height=height, minpole=False)
    g_r = gen_grid_4(1, height)
    lm = glue_two_discs_along_side(
        g_l, 1, mid, 3,
        [[(1, 0), (2, 0)], (2, 1), [(2, 2), (1, 2)], (1, 3)],
        "reduce_5_to_3_tmp", {},
    )
    p = glue_two_discs_along_side(
        lm, 1, g_r, 3,
        [[(1, 0), (2, 0)], (2, 1), [(2, 2), (1, 2)], (1, 3)],
        "reduce_5_to_3", {"height": height, "minpole": False},
    )
    return p


def gen_quad_4_1(a: int, b: int, d: int) -> PatchMesh:
    """Generalized 2-to-1 pure-quad step-down: sides (a+d, b, a, b+d).

    3 grid blocks, ONLY 1 interior val-3 pole + 1 corner val-5 pole at corner c2.
    When a=b=d=1 -> sides (2, 1, 1, 2), the canonical 3-quad 2-to-1 step-down.
    """
    assert a >= 1 and b >= 1 and d >= 1
    bb = _BlockBuilder()
    c0, c1, c2, c3 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    b1 = bb.new_vertex()
    l1 = bb.new_vertex()
    ctr = bb.new_vertex()

    c0_b1 = bb.new_chain(c0, b1, a)
    b1_c1 = bb.new_chain(b1, c1, d)
    c1_c2 = bb.new_chain(c1, c2, b)
    c2_c3 = bb.new_chain(c2, c3, a)
    c3_l1 = bb.new_chain(c3, l1, d)
    l1_c0 = bb.new_chain(l1, c0, b)

    b1_ctr = bb.new_chain(b1, ctr, b)
    l1_ctr = bb.new_chain(l1, ctr, a)
    ctr_c2 = bb.new_chain(ctr, c2, d)

    # Block 1 (bottom-left): a x b
    bb.add_grid(c0_b1, b1_ctr, list(reversed(l1_ctr)), l1_c0)
    # Block 2 (bottom-right): d x b
    bb.add_grid(b1_c1, c1_c2, list(reversed(ctr_c2)), list(reversed(b1_ctr)))
    # Block 3 (top-left): a x d
    bb.add_grid(l1_ctr, ctr_c2, c2_c3, c3_l1)

    s0 = c0_b1 + b1_c1[1:]
    s1 = c1_c2
    s2 = c2_c3
    s3 = c3_l1 + l1_c0[1:]
    name = "reduce_2_to_1_quad" if (a == 1 and b == 1 and d == 1) else "quad_4_1"
    return _finalize_disc(bb.n_verts, bb.faces, [s0, s1, s2, s3], name, {"a": a, "b": b, "d": d})


def gen_reduce_2_to_1_tri(height: int = 1) -> PatchMesh:
    """Minimal odd-parity 2-to-1 reducer: sides (2, height, 1, height) with EXACTLY 1 triangle."""
    assert height >= 1
    bb = _BlockBuilder()
    c0, b1, c1 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    c2, c3 = bb.new_vertex(), bb.new_vertex()
    # Base height=1: 1 quad [c0, b1, c2, c3] + 1 triangle [b1, c1, c2]
    # Wait: symmetric version with 1 quad + 1 triangle? Even cleaner:
    # [c0, b1, m, c3] + [b1, c1, c2] + [c3, m, c2] -> 2 tris (worse!).
    # Single-triangle minimum on (2, 1, 1, 1) has E_b = 5 => 1 quad + 1 tri (minimum possible!).
    s0 = [c0, b1, c1]
    s1 = [c1, c2]
    s2 = [c2, c3]
    s3 = [c3, c0]
    bb.faces.append([c0, b1, c2, c3])  # quad
    bb.faces.append([b1, c1, c2])      # single parity triangle
    p = _finalize_disc(bb.n_verts, bb.faces, [s0, s1, s2, s3], "reduce_2_to_1_tri", {"height": 1})
    if height > 1:
        p = pad_side(p, 2, height - 1)
        p.params["height"] = height
    return p


def gen_quad_4_diamond(a_left: int, a_right: int, t1: int, t2: int, h: int) -> PatchMesh:
    """Generalized 5-block diamond reducer: sides (aL+t1+t2+aR, t1+h, aL+aR, t2+h).

    Contains ONLY 2 poles total: 1 val-3 (at bottom diamond tip) + 1 interior val-5 (at d).
    Handles both symmetric opposite-side reduction (t1=t2, aL=aR) and asymmetric 4-sided patches.
    """
    assert a_left >= 0 and a_right >= 0 and (a_left + a_right) >= 1
    assert t1 >= 1 and t2 >= 1 and h >= 1
    bb = _BlockBuilder()

    bL = bb.new_vertex()
    bM = bb.new_vertex()
    bR = bb.new_vertex()
    d = bb.new_vertex()
    tM = bb.new_vertex()

    bL_bM = bb.new_chain(bL, bM, t1)
    bM_bR = bb.new_chain(bM, bR, t2)
    bR_d = bb.new_chain(bR, d, t1)
    d_bL = bb.new_chain(d, bL, t2)
    d_tM = bb.new_chain(d, tM, h)

    # Center diamond block (t1 x t2)
    bb.add_grid(bL_bM, bM_bR, bR_d, d_bL)

    if a_left > 0:
        c0, l1, c3 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
        c0_bL = bb.new_chain(c0, bL, a_left)
        l1_d = bb.new_chain(l1, d, a_left)
        l1_c0 = bb.new_chain(l1, c0, t2)
        tM_c3 = bb.new_chain(tM, c3, a_left)
        c3_l1 = bb.new_chain(c3, l1, h)
        # Bottom-left block (aL x t2)
        bb.add_grid(c0_bL, list(reversed(d_bL)), list(reversed(l1_d)), l1_c0)
        # Top-left block (aL x h)
        bb.add_grid(l1_d, d_tM, tM_c3, c3_l1)
        s0_left = c0_bL[:-1]
        s2_left = tM_c3[1:]
        s3 = c3_l1 + l1_c0[1:]
    else:
        s0_left = []
        s2_left = []
        s3 = list(reversed(d_tM)) + d_bL[1:]

    if a_right > 0:
        c1, r1, c2 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
        bR_c1 = bb.new_chain(bR, c1, a_right)
        c1_r1 = bb.new_chain(c1, r1, t1)
        d_r1 = bb.new_chain(d, r1, a_right)
        r1_c2 = bb.new_chain(r1, c2, h)
        c2_tM = bb.new_chain(c2, tM, a_right)
        # Bottom-right block (aR x t1)
        bb.add_grid(bR_c1, c1_r1, list(reversed(d_r1)), list(reversed(bR_d)))
        # Top-right block (aR x h)
        bb.add_grid(d_r1, r1_c2, c2_tM, list(reversed(d_tM)))
        s0_right = bR_c1[1:]
        s1 = c1_r1 + r1_c2[1:]
        s2_right = c2_tM[:-1]
    else:
        s0_right = []
        s1 = bR_d + d_tM[1:]
        s2_right = []

    s0 = s0_left + bL_bM + bM_bR[1:] + s0_right
    s2 = s2_right + [tM] + s2_left
    return _finalize_disc(
        bb.n_verts, bb.faces, [s0, s1, s2, s3],
        "quad_4_diamond",
        {"a_left": a_left, "a_right": a_right, "t1": t1, "t2": t2, "h": h},
    )


def gen_lens_2(n0: int, n1: int) -> PatchMesh:
    """2-sided lens patch for any even n0 + n1 >= 4 (n0, n1 >= 1), exact 2 val-3 poles."""
    assert n0 >= 1 and n1 >= 1 and (n0 + n1) % 2 == 0 and (n0 + n1) >= 4
    if n0 % 2 == 0 and n1 % 2 == 0:
        # Start from base (2, 2) = 1 quad [c0, a, c1, b]
        c0, a, c1, b = 0, 1, 2, 3
        p = _finalize_disc(4, [[c0, a, c1, b]], [[c0, a, c1], [c1, b, c0]], "lens_2", {"base": (2, 2)})
        p0_layers = (n1 - 2) // 2
        p1_layers = (n0 - 2) // 2
        if p0_layers > 0:
            p = pad_side(p, 0, p0_layers)
        if p1_layers > 0:
            p = pad_side(p, 1, p1_layers)
        p.params = {"n0": n0, "n1": n1}
        return p
    else:
        # Both odd, at least one >= 3. Base (3, 1) = 1 quad [c0, b1, b2, c1]
        swapped = n0 < n1
        a0, a1 = (n1, n0) if swapped else (n0, n1)
        assert a0 >= 3 and a1 >= 1
        c0, b1, b2, c1 = 0, 1, 2, 3
        p = _finalize_disc(4, [[c0, b1, b2, c1]], [[c0, b1, b2, c1], [c1, c0]], "lens_2", {"base": (3, 1)})
        p0_layers = (a1 - 1) // 2
        p1_layers = (a0 - 3) // 2
        if p0_layers > 0:
            p = pad_side(p, 0, p0_layers)
        if p1_layers > 0:
            p = pad_side(p, 1, p1_layers)
        if swapped:
            p = rotate_disc_patch(p, 1)
        p.params = {"n0": n0, "n1": n1}
        return p


def gen_tri_3_0(x: int, y: int, z: int) -> PatchMesh:
    """3-sided star fill: sides (x+z, y+x, z+y) with EXACTLY 1 interior val-3 pole."""
    assert x >= 1 and y >= 1 and z >= 1
    bb = _BlockBuilder()
    c0, c1, c2 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    m0, m1, m2 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    ctr = bb.new_vertex()

    c0_m0 = bb.new_chain(c0, m0, x)
    m0_c1 = bb.new_chain(m0, c1, z)
    c1_m1 = bb.new_chain(c1, m1, y)
    m1_c2 = bb.new_chain(m1, c2, x)
    c2_m2 = bb.new_chain(c2, m2, z)
    m2_c0 = bb.new_chain(m2, c0, y)

    m0_ctr = bb.new_chain(m0, ctr, y)
    m1_ctr = bb.new_chain(m1, ctr, z)
    m2_ctr = bb.new_chain(m2, ctr, x)

    # Grid 0 (corner c0): x by y
    bb.add_grid(c0_m0, m0_ctr, list(reversed(m2_ctr)), m2_c0)
    # Grid 1 (corner c1): z by y
    bb.add_grid(m0_c1, c1_m1, m1_ctr, list(reversed(m0_ctr)))
    # Grid 2 (corner c2): x by z
    bb.add_grid(m1_c2, c2_m2, m2_ctr, list(reversed(m1_ctr)))

    s0 = c0_m0 + m0_c1[1:]
    s1 = c1_m1 + m1_c2[1:]
    s2 = c2_m2 + m2_c0[1:]
    return _finalize_disc(bb.n_verts, bb.faces, [s0, s1, s2], "tri_3_0", {"x": x, "y": y, "z": z})


def gen_tri_3_collar(n0: int, n1: int, n2: int) -> PatchMesh:
    """Unbalanced 3-sided fill when n0 >= n1 + n2 (even sum): folded grid + chain-wrap collar.

    O(1) poles regardless of n0; handles every degenerate-triangle-inequality case!
    """
    assert (n0 + n1 + n2) % 2 == 0 and n0 >= n1 + n2 and n1 >= 1 and n2 >= 1
    excess_pairs = (n0 - (n1 + n2)) // 2
    # Start from folded (n2 x n1) grid:
    # bottom=n2, right=n1 -> merged into side 0 of length n1+n2; top=n2 (side 2), left=n1 (side 1)?
    # Check CCW order: in grid_4(n2, n1):
    #   s0 = c0->c1 (len n2), s1 = c1->c2 (len n1), s2 = c2->c3 (len n2), s3 = c3->c0 (len n1).
    # Merge (s0 + s1) into triangle side 0 (len n2+n1), triangle side 1 = s2 (len n2? want n1!).
    # So use grid_4(n1, n2): s0 (n1) + s1 (n2) = tri_s0 (n1+n2), tri_s1 = s2 (n1), tri_s2 = s3 (n2)!
    g = gen_grid_4(n1, n2)
    s0_tri = g.side_chains[0] + g.side_chains[1][1:]
    s1_tri = g.side_chains[2]
    s2_tri = g.side_chains[3]
    p = _finalize_disc(len(g.uv), g.faces, [s0_tri, s1_tri, s2_tri], "tri_3_collar", {"n": [n0, n1, n2]})
    if excess_pairs > 0:
        p = wrap_collar(p, exclude_side=0, layers=excess_pairs)
    p.pattern_name = "tri_3_collar"
    p.params["n"] = [n0, n1, n2]
    return p


def gen_pent_5_0(s0: int, s1: int, s2: int, s3: int, s4: int) -> PatchMesh:
    """5-sided star fill: n_k = s_{k-1} + s_{k+1} with EXACTLY 1 interior val-5 E-pole."""
    s = [s0, s1, s2, s3, s4]
    assert all(x >= 1 for x in s)
    bb = _BlockBuilder()
    corners = [bb.new_vertex() for _ in range(5)]
    mids = [bb.new_vertex() for _ in range(5)]
    ctr = bb.new_vertex()

    # For each side k: c_k --(s_{k-1})--> m_k --(s_{k+1})--> c_{k+1}
    first_half: list[list[int]] = []
    second_half: list[list[int]] = []
    spokes: list[list[int]] = []  # m_k -> ctr (len s_k)
    for k in range(5):
        first_half.append(bb.new_chain(corners[k], mids[k], s[(k - 1) % 5]))
        second_half.append(bb.new_chain(mids[k], corners[(k + 1) % 5], s[(k + 1) % 5]))
        spokes.append(bb.new_chain(mids[k], ctr, s[k]))

    # Grid k at corner c_k:
    # bot = c_k -> m_k (s_{k-1}), right = m_k -> ctr (s_k),
    # top_ccw = ctr -> m_{k-1} (s_{k-1}), left_ccw = m_{k-1} -> c_k (s_k)
    for k in range(5):
        kp = (k - 1) % 5
        bb.add_grid(first_half[k], spokes[k], list(reversed(spokes[kp])), second_half[kp])

    side_chains = [first_half[k] + second_half[k][1:] for k in range(5)]
    return _finalize_disc(bb.n_verts, bb.faces, side_chains, "pent_5_0", {"s": s})


def gen_hex_6_2pole(
    x1: int, x2: int, x4: int, x5: int, y0: int, y3: int, w: int
) -> PatchMesh:
    """6-sided 2-pole fill (8 grids, 2 interior val-5 E-poles) or 1-pole val-6 when w == 0.

    Side counts:
      n0 = x5 + w + x1, n1 = y0 + x2, n2 = x1 + y3,
      n3 = x2 + w + x4, n4 = y3 + x5, n5 = x4 + y0.
    """
    assert all(v >= 1 for v in (x1, x2, x4, x5, y0, y3)) and w >= 0
    bb = _BlockBuilder()
    c = [bb.new_vertex() for _ in range(6)]
    m1, m2, m4, m5 = bb.new_vertex(), bb.new_vertex(), bb.new_vertex(), bb.new_vertex()
    p = bb.new_vertex()

    if w > 0:
        q = bb.new_vertex()
        m0p, m0q = bb.new_vertex(), bb.new_vertex()
        m3q, m3p = bb.new_vertex(), bb.new_vertex()
    else:
        q = p
        m0p = m0q = bb.new_vertex()
        m3q = m3p = bb.new_vertex()

    # Outer boundary segments
    c0_m0p = bb.new_chain(c[0], m0p, x5)
    m0q_c1 = bb.new_chain(m0q, c[1], x1)
    c1_m1 = bb.new_chain(c[1], m1, y0)
    m1_c2 = bb.new_chain(m1, c[2], x2)
    c2_m2 = bb.new_chain(c[2], m2, x1)
    m2_c3 = bb.new_chain(m2, c[3], y3)
    c3_m3q = bb.new_chain(c[3], m3q, x2)
    m3p_c4 = bb.new_chain(m3p, c[4], x4)
    c4_m4 = bb.new_chain(c[4], m4, y3)
    m4_c5 = bb.new_chain(m4, c[5], x5)
    c5_m5 = bb.new_chain(c[5], m5, x4)
    m5_c0 = bb.new_chain(m5, c[0], y0)

    # Interior spokes
    m0p_p = bb.new_chain(m0p, p, y0)
    p_m3p = bb.new_chain(p, m3p, y3)
    m5_p = bb.new_chain(m5, p, x5)
    m4_p = bb.new_chain(m4, p, x4)
    q_m1 = bb.new_chain(q, m1, x1)
    q_m2 = bb.new_chain(q, m2, x2)

    if w > 0:
        m0p_m0q = bb.new_chain(m0p, m0q, w)
        m3q_m3p = bb.new_chain(m3q, m3p, w)
        p_q = bb.new_chain(p, q, w)
        m0q_q = bb.new_chain(m0q, q, y0)
        q_m3q = bb.new_chain(q, m3q, y3)
        # 1. Bottom-center (w x y0)
        bb.add_grid(m0p_m0q, m0q_q, list(reversed(p_q)), list(reversed(m0p_p)))
        # 2. Top-center (w x y3)
        bb.add_grid(p_q, q_m3q, m3q_m3p, list(reversed(p_m3p)))
        s0 = c0_m0p + m0p_m0q[1:] + m0q_c1[1:]
        s3 = c3_m3q + m3q_m3p[1:] + m3p_c4[1:]
    else:
        m0q_q = m0p_p
        q_m3q = p_m3p
        s0 = c0_m0p + m0q_c1[1:]
        s3 = c3_m3q + m3p_c4[1:]

    # 3. Corner c0 (x5 x y0)
    bb.add_grid(c0_m0p, m0p_p, list(reversed(m5_p)), m5_c0)
    # 4. Corner c5 (x4 x x5)
    bb.add_grid(c5_m5, m5_p, list(reversed(m4_p)), m4_c5)
    # 5. Corner c4 (x4 x y3)
    bb.add_grid(m4_p, p_m3p, m3p_c4, c4_m4)
    # 6. Corner c1 (x1 x y0)
    bb.add_grid(m0q_c1, c1_m1, list(reversed(q_m1)), list(reversed(m0q_q)))
    # 7. Corner c2 (x1 x x2)
    bb.add_grid(q_m1, m1_c2, c2_m2, list(reversed(q_m2)))
    # 8. Corner c3 (x2 x y3)
    bb.add_grid(q_m2, m2_c3, c3_m3q, list(reversed(q_m3q)))

    s1 = c1_m1 + m1_c2[1:]
    s2 = c2_m2 + m2_c3[1:]
    s4 = c4_m4 + m4_c5[1:]
    s5 = c5_m5 + m5_c0[1:]
    name = "hex_6_2pole" if w > 0 else "hex_6_1pole"
    return _finalize_disc(
        bb.n_verts, bb.faces, [s0, s1, s2, s3, s4, s5],
        name, {"x1": x1, "x2": x2, "x4": x4, "x5": x5, "y0": y0, "y3": y3, "w": w},
    )


# ---------------------------------------------------------------------------
# Annulus & Circle-in-Grid & Circle-Cap Generators
# ---------------------------------------------------------------------------

def _embed_annulus_polar(
    n_verts: int,
    faces: list[list[int]],
    outer_loop: list[int],
    inner_loop: list[int],
    init_uv: np.ndarray,
    n_smooth: int = 12,
) -> np.ndarray:
    """Smooth interior 2D vertices of an annulus / circle-in-grid while guarding positive quad areas."""
    uv = init_uv.copy()
    fixed = np.zeros(n_verts, dtype=bool)
    fixed[outer_loop] = True
    fixed[inner_loop] = True

    nbrs: list[set[int]] = [set() for _ in range(n_verts)]
    v_faces: list[list[int]] = [[] for _ in range(n_verts)]
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            nbrs[u].add(v)
            nbrs[v].add(u)
            v_faces[u].append(fi)
    nbr_lists = [list(s) for s in nbrs]

    def _min_inc_area(vi: int, pos: np.ndarray) -> float:
        old = uv[vi].copy()
        uv[vi] = pos
        ma = 1e9
        for fi in v_faces[vi]:
            f = faces[fi]
            if len(f) == 4:
                for k in range(4):
                    a = uv[f[(k + 1) % 4]] - uv[f[k]]
                    b = uv[f[(k - 1) % 4]] - uv[f[k]]
                    cr = float(a[0] * b[1] - a[1] * b[0])
                    if cr < ma:
                        ma = cr
            else:
                a = uv[f[1]] - uv[f[0]]
                b = uv[f[2]] - uv[f[0]]
                cr = float(a[0] * b[1] - a[1] * b[0])
                if cr < ma:
                    ma = cr
        uv[vi] = old
        return ma

    for _ in range(max(n_smooth, 30)):
        moved = False
        for vi in range(n_verts):
            if fixed[vi] or not nbr_lists[vi]:
                continue
            # For valence-3 interior vertices (e.g. diamond reducer tips), include diagonal quad corners
            # so smoothing feels the outer diamond vertex instead of pinching toward the inner ring!
            if len(nbr_lists[vi]) == 3:
                inc_other = sorted({u for fi in v_faces[vi] for u in faces[fi] if u != vi})
                target = 0.35 * uv[nbr_lists[vi]].mean(axis=0) + 0.65 * uv[inc_other].mean(axis=0)
            else:
                target = uv[nbr_lists[vi]].mean(axis=0)
            cur_a = _min_inc_area(vi, uv[vi])
            # In untangling mode (cur_a <= 1e-9), accept ANY move that strictly increases min corner cross!
            if cur_a <= 1e-9:
                best_pos = None
                best_a = cur_a
                for lam in (1.0, 0.75, 0.5, 0.25, 0.1):
                    cand = (1.0 - lam) * uv[vi] + lam * target
                    na = _min_inc_area(vi, cand)
                    if na > best_a + 1e-12:
                        best_a = na
                        best_pos = cand
                if best_pos is not None:
                    uv[vi] = best_pos
                    moved = True
            else:
                for lam in (0.5, 0.25, 0.1):
                    cand = (1.0 - lam) * uv[vi] + lam * target
                    na = _min_inc_area(vi, cand)
                    if na > 1e-9 and na >= min(cur_a * 0.85, 1e-4):
                        uv[vi] = cand
                        moved = True
                        break
        if not moved:
            break
    return uv


def gen_annulus_equal(n: int, rings: int = 1, r_in: float = 0.45, r_out: float = 1.0) -> PatchMesh:
    """Equal-count annulus bridge between outer loop (n) and inner loop (n) with ``rings`` quad strips."""
    assert n >= 3 and rings >= 1
    uv_list: list[list[float]] = []
    ring_ids: list[list[int]] = []
    for r in range(rings + 1):
        rad = r_out + (r_in - r_out) * (r / rings)
        ids = []
        for k in range(n):
            th = 2.0 * math.pi * k / n
            ids.append(len(uv_list))
            uv_list.append([rad * math.cos(th), rad * math.sin(th)])
        ring_ids.append(ids)

    faces: list[list[int]] = []
    for r in range(rings):
        out_r = ring_ids[r]
        in_r = ring_ids[r + 1]
        for k in range(n):
            kn = (k + 1) % n
            # Outer CCW: out_r[k] -> out_r[kn]; inner CW: in_r[kn] -> in_r[k]
            faces.append([out_r[k], out_r[kn], in_r[kn], in_r[k]])

    uv = np.asarray(uv_list, dtype=np.float64)
    patch = PatchMesh(
        uv=uv,
        faces=faces,
        side_chains=[ring_ids[0], ring_ids[-1]],
        topology_kind="annulus",
        pattern_name="annulus_equal",
        params={"n": n, "rings": rings},
    )
    return _populate_pole_metadata(patch)


def _distribute_blocks_cyclic(
    n_hi: int,
    blocks: list[tuple[str, int, int]],
    edge_lengths_hi: np.ndarray | None = None,
) -> list[tuple[str, int, int]]:
    """Interleave reducer blocks with 1-to-1 regular columns around a cyclic ring of length n_hi.

    If ``edge_lengths_hi`` (length n_hi) is provided, places reducer blocks greedily onto the
    densest (shortest-edge) non-overlapping sectors of the high-density loop so sparse sectors stay 1:1
    and avoid tangential phase drift around non-uniform boundaries (e.g. anatomical templates!).
    """
    used_hi = sum(b[1] for b in blocks)
    n_reg = n_hi - used_hi
    assert n_reg >= 0
    if not blocks:
        return [("reg", 1, 1)] * n_reg

    if edge_lengths_hi is not None and len(edge_lengths_hi) == n_hi:
        el = np.asarray(edge_lengths_hi, dtype=np.float64)
        # Greedily assign each block to the non-overlapping contiguous span [start, start + w_hi)
        # with minimum mean edge length (highest local vertex density!).
        occupied = np.zeros(n_hi, dtype=bool)
        placed: list[tuple[int, tuple[str, int, int]]] = []
        # Sort larger blocks first so they get best non-overlapping slots
        for blk in sorted(blocks, key=lambda b: -b[1]):
            w = blk[1]
            best_pos = -1
            best_cost = 1e18
            for s in range(n_hi - w + 1):
                if not np.any(occupied[s : s + w]):
                    cost = float(np.sum(el[s : s + w])) / w
                    if cost < best_cost:
                        best_cost = cost
                        best_pos = s
            if best_pos >= 0:
                occupied[best_pos : best_pos + w] = True
                placed.append((best_pos, blk))
            else:
                placed = []
                break
        if len(placed) == len(blocks):
            placed.sort(key=lambda x: x[0])
            seq: list[tuple[str, int, int]] = []
            cur = 0
            for pos, blk in placed:
                while cur < pos:
                    seq.append(("reg", 1, 1))
                    cur += 1
                seq.append(blk)
                cur += blk[1]
            while cur < n_hi:
                seq.append(("reg", 1, 1))
                cur += 1
            return seq

    m = len(blocks)
    # Default uniform Bresenham distribution of n_reg regular columns across m gaps
    seq = []
    rem = n_reg
    for i, blk in enumerate(blocks):
        seq.append(blk)
        g = rem // (m - i)
        rem -= g
        for _ in range(g):
            seq.append(("reg", 1, 1))
    return seq


def _build_annulus_stage(
    uv_list: list[list[float]],
    faces: list[list[int]],
    top_ring: list[int],
    r_hi: float,
    r_lo: float,
    stage_kind: str,
    n_reducers: int,
    n_tri_reducers: int = 0,
    edge_lengths_hi: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray | None]:
    """Emit one periodic reduction stage from ``top_ring`` (len n_hi, radius r_hi) down to a new
    smaller ring (radius r_lo), preserving CCW outer / CW inner winding.
    """
    n_hi = len(top_ring)
    if stage_kind == "reg":
        n_lo = n_hi
        bot_ring: list[int] = []
        for k in range(n_lo):
            th = 2.0 * math.pi * k / n_lo
            bot_ring.append(len(uv_list))
            uv_list.append([r_lo * math.cos(th), r_lo * math.sin(th)])
        for k in range(n_lo):
            kn = (k + 1) % n_lo
            faces.append([top_ring[k], top_ring[kn], bot_ring[kn], bot_ring[k]])
        return bot_ring, edge_lengths_hi

    blocks: list[tuple[str, int, int]] = []
    if stage_kind == "4to2":
        blocks.extend([("4to2", 4, 2)] * n_reducers)
    elif stage_kind == "3to1_sym":
        blocks.extend([("3to1_sym", 3, 1)] * n_reducers)
    elif stage_kind == "3to1_min":
        blocks.extend([("3to1_min", 3, 1)] * n_reducers)
    elif stage_kind == "tri_2to1":
        pass
    else:
        raise ValueError(f"Unknown stage_kind: {stage_kind}")
    blocks.extend([("tri_2to1", 2, 1)] * n_tri_reducers)

    seq = _distribute_blocks_cyclic(n_hi, blocks, edge_lengths_hi=edge_lengths_hi)
    n_lo = sum(b[2] for b in seq)
    assert n_lo >= 3, f"Annulus ring cannot shrink below 3 edges (got {n_lo})"

    # Propagate physical edge lengths down to the reduced ring so multi-stage reducers stay density-aware!
    next_el: np.ndarray | None = None
    if edge_lengths_hi is not None and len(edge_lengths_hi) == n_hi:
        el_out: list[float] = []
        off_e = 0
        for _, w_hi, w_lo in seq:
            span_len = float(np.sum(edge_lengths_hi[off_e : off_e + w_hi]))
            for _ in range(w_lo):
                el_out.append(span_len / w_lo)
            off_e += w_hi
        next_el = np.asarray(el_out, dtype=np.float64)

    # Compute exact angular coordinates of top_ring vertices (monotone increasing in [0, 2*pi))
    top_ang = np.array([math.atan2(uv_list[v][1], uv_list[v][0]) for v in top_ring], dtype=np.float64)
    # Unwrap monotonically starting from top_ang[0]
    for i in range(1, n_hi):
        while top_ang[i] <= top_ang[i - 1]:
            top_ang[i] += 2.0 * math.pi

    def _ang_at_top(idx_mod: int, wrap_extra: float = 0.0) -> float:
        return float(top_ang[idx_mod % n_hi]) + wrap_extra

    is_height2 = stage_kind in ("4to2", "3to1_min")
    r_mid = 0.5 * (r_hi + r_lo)

    # Pre-allocate shared seam vertices at block boundaries (and mid-seam for height-2 stages)
    # Block j spans top vertices [off_hi[j] .. off_hi[j] + w_hi] and bot vertices [off_lo[j] .. off_lo[j] + w_lo]
    m_blk = len(seq)
    seam_bot: list[int] = []
    seam_mid: list[int] = []
    off_hi = 0
    for j, (bkind, w_hi, w_lo) in enumerate(seq):
        th = float(top_ang[off_hi % n_hi])
        v_bot = len(uv_list)
        uv_list.append([r_lo * math.cos(th), r_lo * math.sin(th)])
        seam_bot.append(v_bot)
        if is_height2:
            v_mid = len(uv_list)
            uv_list.append([r_mid * math.cos(th), r_mid * math.sin(th)])
            seam_mid.append(v_mid)
        off_hi += w_hi
    assert off_hi == n_hi

    def _pt(rad: float, ang: float) -> list[float]:
        return [rad * math.cos(ang), rad * math.sin(ang)]

    bot_ring_out: list[int] = []
    off_hi = 0
    for j, (bkind, w_hi, w_lo) in enumerate(seq):
        jn = (j + 1) % m_blk
        # Top vertices for this block: b0, b1, ..., b_{w_hi}
        b = [top_ring[(off_hi + s) % n_hi] for s in range(w_hi + 1)]
        a_start = float(top_ang[off_hi % n_hi])
        a_end = (float(top_ang[(off_hi + w_hi) % n_hi])
                 + (2.0 * math.pi if (off_hi + w_hi) >= n_hi else 0.0))
        t_left = seam_bot[j]
        t_right = seam_bot[jn]

        if bkind == "reg":
            bot_ring_out.append(t_left)
            if is_height2:
                m_left = seam_mid[j]
                m_right = seam_mid[jn]
                faces.append([b[0], b[1], m_right, m_left])
                faces.append([m_left, m_right, t_right, t_left])
            else:
                faces.append([b[0], b[1], t_right, t_left])

        elif bkind == "4to2":
            # 5-quad diamond reducer: top b[0..4] (4 edges) -> bot t_left, t_mid, t_right (2 edges), height 2!
            # Mid seam: m_left = seam_mid[j], m_right = seam_mid[jn], interior val-5 pole d!
            m_left = seam_mid[j]
            m_right = seam_mid[jn]
            a_mid = 0.5 * (a_start + a_end)
            t_mid = len(uv_list)
            uv_list.append(_pt(r_lo, a_mid))
            d_v = len(uv_list)
            uv_list.append(_pt(r_mid, a_mid))
            bot_ring_out.extend([t_left, t_mid])
            # Check exact CCW winding (outer = b0->b1->b2->b3->b4, inner = t_right->t_mid->t_left):
            # Q_mid: [b1, b2, b3, d] -> uses b1->b2, b2->b3 ✓
            # Q_L1:  [b0, b1, d, m_left] -> uses b0->b1, b1->d (opp d->b1 in Q_mid!), m_left->b0 ✓
            # Q_R1:  [b3, b4, m_right, d] -> uses b3->b4, d->b3 (opp b3->d in Q_mid!), b4->m_right ✓
            # Q_L2:  [m_left, d, t_mid, t_left] -> uses m_left->d (opp d->m_left!), t_mid->t_left ✓
            # Q_R2:  [d, m_right, t_right, t_mid] -> uses d->m_right (opp m_right->d!), t_right->t_mid ✓
            faces.append([b[1], b[2], b[3], d_v])
            faces.append([b[0], b[1], d_v, m_left])
            faces.append([b[3], b[4], m_right, d_v])
            faces.append([m_left, d_v, t_mid, t_left])
            faces.append([d_v, m_right, t_right, t_mid])

        elif bkind == "3to1_min":
            # 3-quad 2-pole reducer: top b[0..3] (3 edges) -> bot t_left, t_right (1 edge), height 2!
            # Uses m_right as the val-5 pole (welds cleanly to next block's m_left = 2+3=5!)
            m_left = seam_mid[j]
            m_right = seam_mid[jn]
            bot_ring_out.append(t_left)
            faces.append([b[1], b[2], b[3], m_right])
            faces.append([b[0], b[1], m_right, m_left])
            faces.append([m_left, m_right, t_right, t_left])

        elif bkind == "3to1_sym":
            # 4-quad symmetric height-1 3-to-1 reducer: top b[0..3] -> bot t_left, t_right (1 edge)
            pL = len(uv_list)
            uv_list.append(_pt(r_mid, a_start + (a_end - a_start) / 3.0))
            pR = len(uv_list)
            uv_list.append(_pt(r_mid, a_start + 2.0 * (a_end - a_start) / 3.0))
            bot_ring_out.append(t_left)
            faces.append([b[0], b[1], pL, t_left])
            faces.append([b[1], b[2], pR, pL])
            faces.append([b[2], b[3], t_right, pR])
            faces.append([t_left, pL, pR, t_right])

        elif bkind == "tri_2to1":
            # Minimal odd-parity 2-to-1: top b[0..2] -> bot t_left, t_right (1 edge)
            bot_ring_out.append(t_left)
            if is_height2:
                m_left = seam_mid[j]
                m_right = seam_mid[jn]
                faces.append([b[0], b[1], m_right, m_left])
                faces.append([b[1], b[2], m_right])
                faces.append([m_left, m_right, t_right, t_left])
            else:
                faces.append([b[0], b[1], t_right, t_left])
                faces.append([b[1], b[2], t_right])

        off_hi += w_hi

    assert len(bot_ring_out) == n_lo
    return bot_ring_out, next_el


def gen_annulus_reduced(
    n_out: int,
    n_in: int,
    target_rings: int = 2,
    prefer_minpole: bool = True,
    r_in: float = 0.45,
    r_out: float = 1.0,
    edge_lengths_out: np.ndarray | None = None,
    edge_lengths_in: np.ndarray | None = None,
) -> PatchMesh:
    """Annulus bridge for unequal loop counts (n_out, n_in >= 3) via distributed quad reducers.

    If ``|n_out - n_in|`` is even -> 100% all-quad.
    If ``|n_out - n_in|`` is odd  -> quad-dominant with EXACTLY 1 parity triangle.
    """
    assert n_out >= 3 and n_in >= 3 and target_rings >= 1
    if n_out == n_in:
        return gen_annulus_equal(n_out, rings=target_rings, r_in=r_in, r_out=r_out)

    flipped = n_in > n_out
    n_hi, n_lo = (n_in, n_out) if flipped else (n_out, n_in)

    # Plan reduction stages from n_hi down to n_lo
    stages: list[tuple[str, int, int, int]] = []  # (kind, n_red, n_tri, height_cost)
    cur = n_hi
    odd_done = False
    while cur > n_lo:
        diff = cur - n_lo
        if diff % 2 == 1 and not odd_done:
            # Handle odd parity with 1 tri_2to1 (can piggyback on a 4to2/3to1 stage if room!)
            if prefer_minpole and target_rings >= 2 and cur >= 6 and (diff - 1) >= 2:
                max_4to2 = min((diff - 1) // 2, (cur - 2) // 4)
                if max_4to2 >= 1:
                    stages.append(("4to2", max_4to2, 1, 2))
                    cur -= 2 * max_4to2 + 1
                    odd_done = True
                    continue
            if cur >= 4:
                max_3to1 = min((diff - 1) // 2, (cur - 2) // 3)
                if max_3to1 >= 1 and not prefer_minpole:
                    stages.append(("3to1_sym", max_3to1, 1, 1))
                    cur -= 2 * max_3to1 + 1
                    odd_done = True
                    continue
            stages.append(("tri_2to1", 0, 1, 1))
            cur -= 1
            odd_done = True
            continue

        # Even diff remaining
        k_need = diff // 2
        # Prefer 4-to-2 diamond (only 2 poles per -2 reduction, symmetric!) whenever possible
        can_4to2 = cur // 4
        can_3to1 = cur // 3
        if prefer_minpole and can_4to2 >= 1 and (target_rings >= 2 or cur - 2 * can_4to2 >= n_lo):
            use_r = min(k_need, can_4to2)
            # Make sure next ring has >= 3 edges
            while use_r > 0 and cur - 2 * use_r < 3:
                use_r -= 1
            if use_r >= 1:
                stages.append(("4to2", use_r, 0, 2))
                cur -= 2 * use_r
                continue
        if prefer_minpole and can_3to1 >= 1:
            use_r = min(k_need, can_3to1)
            while use_r > 0 and cur - 2 * use_r < 3:
                use_r -= 1
            if use_r >= 1:
                stages.append(("3to1_min", use_r, 0, 2))
                cur -= 2 * use_r
                continue
        # Fallback height-1 symmetric 3-to-1
        use_r = min(k_need, max(1, can_3to1))
        while use_r > 0 and cur - 2 * use_r < 3:
            use_r -= 1
        assert use_r >= 1, f"Cannot reduce cur={cur} -> n_lo={n_lo}"
        stages.append(("3to1_sym", use_r, 0, 1))
        cur -= 2 * use_r

    total_h = sum(st[3] for st in stages)
    extra_reg = max(0, target_rings - total_h)
    # When expanding outward from a concave inner circle (flipped=True) with 4to2/3to1_min diamond
    # reducers, guarantee at least 1 inner regular buffer ring so the val-3 diamond tip is interior
    # and can relax to a strictly convex ~120-deg angle!
    needs_inner_buf = flipped and any(st[0] in ("4to2", "3to1_min") for st in stages)
    if needs_inner_buf and extra_reg == 0:
        extra_reg = 1
    # Place 1 regular buffer ring on the high-density side if requested so val-3 poles become interior
    stage_plan: list[tuple[str, int, int, int]] = []
    if extra_reg >= 1:
        stage_plan.append(("reg", 0, 0, 1))
        extra_reg -= 1
    stage_plan.extend(stages)
    for _ in range(extra_reg):
        stage_plan.append(("reg", 0, 0, 1))

    total_h = sum(st[3] for st in stage_plan)

    # Build initial outer (or inner-as-outer if flipped) ring
    uv_list: list[list[float]] = []
    faces: list[list[int]] = []
    start_r = r_in if flipped else r_out
    end_r = r_out if flipped else r_in

    ring0: list[int] = []
    for k in range(n_hi):
        th = 2.0 * math.pi * k / n_hi
        ring0.append(len(uv_list))
        uv_list.append([start_r * math.cos(th), start_r * math.sin(th)])

    cur_ring = ring0
    cur_el = edge_lengths_in if flipped else edge_lengths_out
    acc_h = 0
    for st_kind, n_red, n_tri, h_cost in stage_plan:
        r0 = start_r + (end_r - start_r) * (acc_h / total_h)
        acc_h += h_cost
        r1 = start_r + (end_r - start_r) * (acc_h / total_h)
        cur_ring, cur_el = _build_annulus_stage(
            uv_list, faces, cur_ring, r0, r1, st_kind, n_red, n_tri, edge_lengths_hi=cur_el
        )

    if flipped:
        # We built from inner (r_in) outward to outer (r_out), so face winding is reversed -> flip!
        faces = [list(reversed(f)) for f in faces]
        outer_loop = cur_ring
        inner_loop = ring0
    else:
        outer_loop = ring0
        inner_loop = cur_ring

    init_uv = np.asarray(uv_list, dtype=np.float64)
    uv = _embed_annulus_polar(len(init_uv), faces, outer_loop, inner_loop, init_uv, n_smooth=10)
    patch = PatchMesh(
        uv=uv,
        faces=faces,
        side_chains=[outer_loop, inner_loop],
        topology_kind="annulus",
        pattern_name="annulus_reduced",
        params={
            "n_out": n_out,
            "n_in": n_in,
            "rings": total_h,
            "stages": [(s[0], s[1], s[2]) for s in stage_plan],
            "prefer_minpole": prefer_minpole,
        },
    )
    return _populate_pole_metadata(patch)


def gen_circle_in_grid(
    frame_sides: tuple[int, int, int, int],
    n_circle: int,
    support_rings: int = 1,
    r_circle: float = 0.42,
) -> PatchMesh:
    """Circle-in-grid transition: outer 4-sided rectangular frame (n0, n1, n2, n3) to inner circle (n_circle).

    Places ``support_rings`` pole-free concentric quad rings around the inner circle (ideal for
    fillets / SubD bosses), then transitions to the outer rectilinear frame using ``annulus_reduced``
    (or ``annulus_equal`` when sum(frame_sides) == n_circle) with outer boundary vertices placed on
    the unit square [-1, 1]^2.
    """
    n0, n1, n2, n3 = frame_sides
    assert min(n0, n1, n2, n3) >= 1 and n_circle >= 4 and support_rings >= 1
    n_outer = n0 + n1 + n2 + n3
    assert n_outer >= 4

    # Build annulus with at least support_rings + transition height
    # First build the transition from n_outer -> n_circle, then append pole-free inner support rings!
    if n_outer == n_circle:
        ann = gen_annulus_equal(n_outer, rings=support_rings + 1, r_in=r_circle, r_out=1.0)
    else:
        # Build transition annulus (outer -> inner_mid) + inner support rings on the circle side
        ann = gen_annulus_reduced(
            n_out=n_outer, n_in=n_circle, target_rings=support_rings + 2,
            prefer_minpole=True, r_in=r_circle, r_out=1.0,
        )

    outer_loop = ann.side_chains[0]
    inner_loop = ann.side_chains[1]
    assert len(outer_loop) == n_outer and len(inner_loop) == n_circle

    # Partition outer_loop into 4 sides starting at bottom-left corner (-1, -1)
    # Shift outer_loop so index 0 is closest to angle -3*pi/4 (bottom-left corner)
    outer_pts = ann.uv[outer_loop]
    ang = np.arctan2(outer_pts[:, 1], outer_pts[:, 0])
    target_bl = -0.75 * math.pi
    d_ang = np.abs((ang - target_bl + math.pi) % (2.0 * math.pi) - math.pi)
    shift = int(np.argmin(d_ang))
    outer_shifted = outer_loop[shift:] + outer_loop[:shift]

    # Slice into 4 side chains sharing corners
    s_chains: list[list[int]] = []
    idx = 0
    for ns in (n0, n1, n2, n3):
        ch = [outer_shifted[(idx + j) % n_outer] for j in range(ns + 1)]
        s_chains.append(ch)
        idx += ns

    # Snap outer vertices onto the unit square [-1, 1]^2 smoothly without shifting interior phases!
    # First rotate the entire annulus UV so outer_shifted[0] sits at angle target_bl (-3*pi/4)
    ang0 = math.atan2(ann.uv[outer_shifted[0], 1], ann.uv[outer_shifted[0], 0])
    drot = target_bl - ang0
    c_r, s_r = math.cos(drot), math.sin(drot)
    R = np.array([[c_r, -s_r], [s_r, c_r]], dtype=np.float64)
    uv = ann.uv @ R.T

    # Smooth radial map from unit disc to square on the outer ring (blended by radius so inner stays circular)
    radii = np.linalg.norm(uv, axis=1)
    max_xy = np.maximum(np.abs(uv[:, 0]), np.abs(uv[:, 1]))
    scale_sq = np.where(max_xy > 1e-12, radii / max_xy, 1.0)
    blend = np.clip((radii - r_circle) / max(1.0 - r_circle, 1e-6), 0.0, 1.0)
    uv = uv * (1.0 + blend * (scale_sq - 1.0))[:, None]

    # Exact linear spacing on each of the 4 outer square sides
    sq_corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    for s, ch in enumerate(s_chains):
        p0, p1 = sq_corners[s], sq_corners[(s + 1) % 4]
        ns = len(ch) - 1
        for j, vid in enumerate(ch):
            t = j / ns
            uv[vid] = (1.0 - t) * p0 + t * p1

    # Keep inner circle vertices at exact radius r_circle preserving their exact rotated angular order!
    in_pts = uv[inner_loop]
    in_ang = np.arctan2(in_pts[:, 1], in_pts[:, 0])
    in_shift = int(np.argmin(np.abs((in_ang - target_bl + math.pi) % (2.0 * math.pi) - math.pi)))
    inner_shifted = inner_loop[in_shift:] + inner_loop[:in_shift]
    for vid in inner_shifted:
        p = uv[vid]
        r_p = float(np.hypot(p[0], p[1]))
        if r_p > 1e-12:
            uv[vid] = p * (r_circle / r_p)

    # Solve harmonic UV for interior vertices first, then guard-smooth if any quad inverted
    uv = _embed_annulus_polar(len(uv), ann.faces, outer_shifted, inner_shifted, uv, n_smooth=25)
    patch = PatchMesh(
        uv=uv,
        faces=ann.faces,
        side_chains=s_chains + [inner_shifted],
        topology_kind="circle_in_grid",
        pattern_name="circle_in_grid",
        params={
            "frame_sides": list(frame_sides),
            "n_circle": n_circle,
            "support_rings": support_rings,
        },
    )
    return _populate_pole_metadata(patch)


def gen_circle_cap_grid(n: int, outer_rings: int = 1) -> PatchMesh:
    """TopologyGuides cylinder / circular hole grid cap for even n >= 4.

    Fills an n-gon circle with a regular a x b interior grid surrounded by ``outer_rings``
    concentric quad rings, placing the 4 val-3 N-poles strictly INTERIOR (0 boundary defects!).
    """
    assert n >= 4 and n % 2 == 0 and outer_rings >= 1
    a = max(1, n // 4)
    b = n // 2 - a
    assert 2 * (a + b) == n

    core = gen_grid_4(a, b)
    # Extract the perimeter cyclic loop of core (length n, CCW)
    perim = (
        core.side_chains[0][:-1]
        + core.side_chains[1][:-1]
        + core.side_chains[2][:-1]
        + core.side_chains[3][:-1]
    )
    assert len(perim) == n
    n_verts = len(core.uv)
    faces = [list(f) for f in core.faces]

    cur_loop = perim
    for _ in range(outer_rings):
        nxt_loop = list(range(n_verts, n_verts + n))
        n_verts += n
        for k in range(n):
            kn = (k + 1) % n
            # Existing core face has cur_loop[k] -> cur_loop[kn], so ring quad uses cur_loop[kn] -> cur_loop[k]
            faces.append([nxt_loop[k], nxt_loop[kn], cur_loop[kn], cur_loop[k]])
        cur_loop = nxt_loop

    # Represent as 4-sided disc split evenly along cur_loop, mapped onto unit circle!
    s0 = cur_loop[0 : a + 1]
    s1 = cur_loop[a : a + b + 1]
    s2 = cur_loop[a + b : 2 * a + b + 1]
    s3 = cur_loop[2 * a + b :] + [cur_loop[0]]
    side_chains = [s0, s1, s2, s3]

    # Embed on the unit circle via Tutte!
    uv = np.zeros((n_verts, 2), dtype=np.float64)
    fixed = np.zeros(n_verts, dtype=bool)
    for k, vid in enumerate(cur_loop):
        th = -0.75 * math.pi + 2.0 * math.pi * k / n
        uv[vid] = [math.cos(th), math.sin(th)]
        fixed[vid] = True

    free = np.where(~fixed)[0]
    if len(free) > 0:
        nbrs: list[set[int]] = [set() for _ in range(n_verts)]
        for f in faces:
            for i in range(4):
                u, v = f[i], f[(i + 1) % 4]
                nbrs[u].add(v)
                nbrs[v].add(u)
        fmap = np.full(n_verts, -1, dtype=np.int64)
        fmap[free] = np.arange(len(free), dtype=np.int64)
        rows, cols, vals = [], [], []
        rhs = np.zeros((len(free), 2), dtype=np.float64)
        for fi, v in enumerate(free):
            nb = nbrs[v]
            rows.append(fi); cols.append(fi); vals.append(float(len(nb)))
            for u in nb:
                if fixed[u]:
                    rhs[fi] += uv[u]
                else:
                    rows.append(fi); cols.append(int(fmap[u])); vals.append(-1.0)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(len(free), len(free)))
        uv[free] = spla.spsolve(A, rhs)

    patch = PatchMesh(
        uv=uv,
        faces=faces,
        side_chains=side_chains,
        topology_kind="disc",
        pattern_name="circle_cap_grid",
        params={"n": n, "a": a, "b": b, "outer_rings": outer_rings},
    )
    return _populate_pole_metadata(patch)


# ---------------------------------------------------------------------------
# Declarative Pattern Vocabulary Table (Data!)
# ---------------------------------------------------------------------------

PATTERN_CATALOG: dict[str, PatternSpec] = {
    "grid_4": PatternSpec(
        name="grid_4",
        family="regular",
        topology_kind="disc",
        sides=4,
        pole_signature="0 poles",
        constraints="n0==n2, n1==n3, all >=1",
        practitioner_ref="Regular quad grid (Takayama 4-0)",
    ),
    "annulus_equal": PatternSpec(
        name="annulus_equal",
        family="annulus",
        topology_kind="annulus",
        sides="2 loops",
        pole_signature="0 poles",
        constraints="n_out==n_in >=3, rings>=1",
        practitioner_ref="Equal-count bridge edge loops",
    ),
    "annulus_reduced": PatternSpec(
        name="annulus_reduced",
        family="annulus",
        topology_kind="annulus",
        sides="2 loops",
        pole_signature="1x(val3+val5) per -2 edges (+1 tri if odd)",
        constraints="n_out,n_in >=3; even diff -> all-quad; odd -> 1 tri",
        practitioner_ref="Distributed 4-to-2 / 3-to-1 loop reduction rings",
        all_quad=True,
    ),
    "reduce_3_to_1": PatternSpec(
        name="reduce_3_to_1",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="2x val3 + 2x val5 (symmetric)",
        constraints="sides=(3,h,1,h), h>=1",
        practitioner_ref="TopologyGuides symmetric 3-to-1 U-turn reducer",
    ),
    "reduce_3_to_1_minpole": PatternSpec(
        name="reduce_3_to_1_minpole",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="1x val3 + 1x val5 (min-pole)",
        constraints="sides=(3,h,1,h), h>=2",
        practitioner_ref="Minimum-pole 3-to-1 diamond reducer",
    ),
    "reduce_4_to_2": PatternSpec(
        name="reduce_4_to_2",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="1x val3 + 1x val5 (symmetric diamond)",
        constraints="sides=(4,h,2,h), h>=2",
        practitioner_ref="TopologyGuides 4-to-2 diamond reduction (2 poles total)",
    ),
    "reduce_5_to_3": PatternSpec(
        name="reduce_5_to_3",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="2x val3 + 2x val5 (symmetric)",
        constraints="sides=(5,h,3,h), h>=1",
        practitioner_ref="TopologyGuides 5-to-3 flanked 3-to-1 reducer",
    ),
    "reduce_5_to_3_minpole": PatternSpec(
        name="reduce_5_to_3_minpole",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="1x val3 + 1x val5 (min-pole)",
        constraints="sides=(5,h,3,h), h>=2",
        practitioner_ref="Flanked 4-to-2 diamond 5-to-3 reducer",
    ),
    "reduce_2_to_1_quad": PatternSpec(
        name="reduce_2_to_1_quad",
        family="reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="1x val3 + 1x val5",
        constraints="sides=(2,1,1,2) / general (a+d,b,a,b+d)",
        practitioner_ref="TopologyGuides 2-to-1 side-transfer step-down (Takayama 4-1)",
    ),
    "reduce_2_to_1_tri": PatternSpec(
        name="reduce_2_to_1_tri",
        family="parity_reducer",
        topology_kind="disc",
        sides=4,
        pole_signature="1 triangle + 1x val5 corner",
        constraints="sides=(2,h,1,h), h>=1 (odd parity repair)",
        practitioner_ref="TopologyGuides 2-to-1 minimal-triangle parity fallback",
        all_quad=False,
    ),
    "lens_2": PatternSpec(
        name="lens_2",
        family="k_gon",
        topology_kind="disc",
        sides=2,
        pole_signature="2x val3 (theoretical min)",
        constraints="n0+n1 >=4 even, n0,n1>=1",
        practitioner_ref="Takayama 2014 2-sided lens (2-0) + padding",
    ),
    "tri_3_0": PatternSpec(
        name="tri_3_0",
        family="k_gon",
        topology_kind="disc",
        sides=3,
        pole_signature="1x val3 (theoretical min)",
        constraints="sum even, strict triangle inequality n_i < n_j+n_k",
        practitioner_ref="Classic 3-way triangle quad fill (Takayama 3-0)",
    ),
    "tri_3_collar": PatternSpec(
        name="tri_3_collar",
        family="k_gon",
        topology_kind="disc",
        sides=3,
        pole_signature="1x val3 + 1x(val3,val5) O(1)",
        constraints="sum even, n_max >= n_mid + n_min",
        practitioner_ref="Unbalanced 3-sided fill via collar wrap (Takayama 3-1/3-2)",
    ),
    "quad_4_diamond": PatternSpec(
        name="quad_4_diamond",
        family="k_gon",
        topology_kind="disc",
        sides=4,
        pole_signature="1x val3 + 1x val5 (2 poles)",
        constraints="n0-n2 = t1+t2, n1-n3 = t1-t2, h>=1",
        practitioner_ref="Generalized 4-sided diamond (Takayama 4-2)",
    ),
    "quad_4_collar": PatternSpec(
        name="quad_4_collar",
        family="k_gon",
        topology_kind="disc",
        sides=4,
        pole_signature="2x val3 + 2x val5 (4 poles O(1))",
        constraints="any even 4-gon with shallow height",
        practitioner_ref="High-ratio 4-sided collar wrap (Takayama 4-3/4-4)",
    ),
    "pent_5_0": PatternSpec(
        name="pent_5_0",
        family="k_gon",
        topology_kind="disc",
        sides=5,
        pole_signature="1x val5 (theoretical min)",
        constraints="sum even, ILP-feasible padding + s_k >= 1",
        practitioner_ref="5-way pentagon star fill + padding (Takayama 5-0)",
    ),
    "pent_5_split": PatternSpec(
        name="pent_5_split",
        family="k_gon",
        topology_kind="disc",
        sides=5,
        pole_signature="1-3 poles (two 4-gons)",
        constraints="any even 5-gon (100% complete fallback)",
        practitioner_ref="Chord-split pentagon into optimal 4-gons",
    ),
    "hex_6_2pole": PatternSpec(
        name="hex_6_2pole",
        family="k_gon",
        topology_kind="disc",
        sides=6,
        pole_signature="2x val5 (theoretical min)",
        constraints="sum even, ILP-feasible 8-grid + padding",
        practitioner_ref="Takayama 2014 6-sided 2-pole pattern (6-0)",
    ),
    "hex_6_1pole": PatternSpec(
        name="hex_6_1pole",
        family="k_gon",
        topology_kind="disc",
        sides=6,
        pole_signature="1x val6",
        constraints="sum even, 6-grid symmetric",
        practitioner_ref="6-way hexagon val-6 star fill",
    ),
    "hex_6_split": PatternSpec(
        name="hex_6_split",
        family="k_gon",
        topology_kind="disc",
        sides=6,
        pole_signature="2-4 poles (two 4-gons)",
        constraints="any even 6-gon (100% complete fallback)",
        practitioner_ref="Opposite-corner chord-split hexagon into optimal 4-gons",
    ),
    "circle_in_grid": PatternSpec(
        name="circle_in_grid",
        family="transition",
        topology_kind="circle_in_grid",
        sides="4 + circle",
        pole_signature="0 poles if sum==n_c; else 2 poles per -2 diff",
        constraints="frame sides >=1, n_circle >=4, inner support ring",
        practitioner_ref="TopologyGuides circle-in-grid with concentric fillet support loop",
    ),
    "circle_cap_grid": PatternSpec(
        name="circle_cap_grid",
        family="cap",
        topology_kind="disc",
        sides="even loop",
        pole_signature="4x interior val3 (0 boundary defects)",
        constraints="even loop n >= 4",
        practitioner_ref="TopologyGuides cylinder / circular grid cap",
    ),
}


PATTERN_GENERATORS: dict[str, Callable[..., PatchMesh]] = {
    "grid_4": gen_grid_4,
    "annulus_equal": gen_annulus_equal,
    "annulus_reduced": gen_annulus_reduced,
    "reduce_3_to_1": gen_reduce_3_to_1,
    "reduce_3_to_1_minpole": lambda height=2: gen_reduce_3_to_1(height=height, minpole=True),
    "reduce_4_to_2": gen_reduce_4_to_2,
    "reduce_5_to_3": gen_reduce_5_to_3,
    "reduce_5_to_3_minpole": lambda height=2: gen_reduce_5_to_3(height=height, minpole=True),
    "reduce_2_to_1_quad": lambda a=1, b=1, d=1: gen_quad_4_1(a, b, d),
    "reduce_2_to_1_tri": gen_reduce_2_to_1_tri,
    "lens_2": gen_lens_2,
    "tri_3_0": gen_tri_3_0,
    "tri_3_collar": gen_tri_3_collar,
    "quad_4_diamond": gen_quad_4_diamond,
    "pent_5_0": gen_pent_5_0,
    "hex_6_2pole": gen_hex_6_2pole,
    "hex_6_1pole": lambda x1, x2, x4, x5, y0, y3: gen_hex_6_2pole(x1, x2, x4, x5, y0, y3, 0),
    "circle_in_grid": gen_circle_in_grid,
    "circle_cap_grid": gen_circle_cap_grid,
}
