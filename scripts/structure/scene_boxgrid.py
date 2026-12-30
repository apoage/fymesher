"""FYM-FS8 step 2: box terms drawn as axis-aligned QUAD GRIDS in scene mode (run.py --split parts; opt-in).

FS6 drew a box as 12 triangles (an edge-class bevelled box as an extruded rounded rectangle with fan caps); the exact
union then cut those big faces into sliver fans. Here a box is emitted as an all-quad closed mesh on an axis-aligned
lattice (the 'structured grid' of a planar face: Thompson, Soni, Weatherill,
Handbook of Grid Generation 1999, ch. 3; the simplest constrained quad mesh of an axis-aligned face, chosen over
paving / Q-Morph, Owen et al. 1999, as the brief asks):

- spacing: the box's quads take BOX_DENSITY x its area share of the level budget (never finer than the level
  resolution);
- the cross-section across the bevel axis is a rounded rectangle: straight sides subdivided on the lattice, each
  quarter arc in k segments (k from the level's chord tolerance, as FS6; rounded up to EVEN), extruded along the
  axis on the lattice -> the bevel is k quad strips per edge;
- each cap: the inner rectangle (inset by the bevel radius) as a lattice grid, a one-quad band to the straight
  sides, and per corner a fan from the inner corner to its k + 1 arc vertices paired into k / 2 quads (k even);
- a sharp box is the same with radius 0 (no band, no fans).

The union (manifold3d, face ids as FS6) keeps every lattice quad it does not cut whole; only the cells a cut passes
through come back as triangles: triangles live in a one-cell band along the cuts, the faces stay flat (the lattice
quads are planar), and no T-junction is made (the grid is inside one closed solid; the union triangulates the cut
cells conformingly).
"""
from __future__ import annotations

import math

import numpy as np

BOX_DENSITY = 0.5     # a box's lattice takes this x its area share of the budget (spacing >= level resolution)
MAX_CELLS_AXIS = 64   # bound per axis


def _lin(a: float, b: float, n: int) -> np.ndarray:
    return np.linspace(a, b, n + 1)


def rounded_rect_ring(h0: float, h1: float, rv: float, n0: int, n1: int, k: int) -> np.ndarray:
    """ccw ring of the rounded rectangle |x| <= h0, |y| <= h1 with corner radius rv: straight sides on the lattice
    (n0 / n1 cells), quarter arcs in k segments; rv = 0 -> the rectangle (corners once)."""
    a0, a1 = h0 - rv, h1 - rv
    pts = []
    # side +x (y from -a1 to a1), arc (+,+), side +y (x from a0 to -a0), arc (-,+), side -x, arc (-,-), side -y, arc (+,-)
    sides = [((h0, None), (-a1, a1), n1), ((None, h1), (a0, -a0), n0), ((-h0, None), (a1, -a1), n1),
             ((None, -h1), (-a0, a0), n0)]
    arcs = [((a0, a1), 0.0), ((-a0, a1), 0.5 * math.pi), ((-a0, -a1), math.pi), ((a0, -a1), 1.5 * math.pi)]
    for si in range(4):
        (fx, fy), (t0, t1), n = sides[si]
        ts = _lin(t0, t1, n)
        for t in ts[:-1] if rv > 0 else ts[:-1]:
            pts.append((fx, t) if fx is not None else (t, fy))
        if rv > 0:
            (cx, cy), ang0 = arcs[si]
            for j in range(k):
                a = ang0 + j * (0.5 * math.pi) / k
                pts.append((cx + rv * math.cos(a), cy + rv * math.sin(a)))
    return np.asarray(pts, float)


def grid_box(c, R, half, ax: int, rv: float, spacing: float, k: int):
    """All-quad closed box (bevelled on the 4 edges along `ax` with radius rv, or sharp when rv = 0). Returns V (world),
    Q (quads, outward), info."""
    c, R, half = np.asarray(c, float), np.asarray(R, float), np.asarray(half, float)
    o = [i for i in range(3) if i != ax]
    rv = float(min(max(rv, 0.0), half[o].min()))
    if rv > 0:
        k = max(2, int(k) + (int(k) % 2))
    else:
        k = 0
    h0, h1 = half[o[0]], half[o[1]]
    n0 = int(min(MAX_CELLS_AXIS, max(1, round(2 * (h0 - rv) / spacing))))
    n1 = int(min(MAX_CELLS_AXIS, max(1, round(2 * (h1 - rv) / spacing))))
    nz = int(min(MAX_CELLS_AXIS, max(1, round(2 * half[ax] / spacing))))
    ring = rounded_rect_ring(h0, h1, rv, n0, n1, k)
    m = len(ring)
    V = []
    zs = _lin(-half[ax], half[ax], nz)
    for z in zs:
        for x, y in ring:
            p = np.zeros(3)
            p[o[0]], p[o[1]], p[ax] = x, y, z
            V.append(p)
    Q = []
    for li in range(nz):
        for i in range(m):
            j = (i + 1) % m
            a, b = li * m + i, li * m + j
            Q.append([a, b, b + m, a + m])          # side quads (orientation fixed below)
    # caps
    a0, a1 = h0 - rv, h1 - rv
    gx, gy = _lin(-a0, a0, n0), _lin(-a1, a1, n1)
    for cap, z in ((0, -half[ax]), (1, half[ax])):
        base = len(V)
        if rv > 0:
            gid = {}
            for ix, x in enumerate(gx):
                for iy, y in enumerate(gy):
                    p = np.zeros(3)
                    p[o[0]], p[o[1]], p[ax] = x, y, z
                    gid[(ix, iy)] = len(V)
                    V.append(p)
            for ix in range(n0):
                for iy in range(n1):
                    Q.append([gid[(ix, iy)], gid[(ix + 1, iy)], gid[(ix + 1, iy + 1)], gid[(ix, iy + 1)]])
            # inner-rectangle boundary, ccw, starting at (+a0, -a1) like the ring's side +x
            inner = ([gid[(n0, iy)] for iy in range(n1)] + [gid[(ix, n1)] for ix in range(n0, 0, -1)]
                     + [gid[(0, iy)] for iy in range(n1, 0, -1)] + [gid[(ix, 0)] for ix in range(0, n0)])
            ring_ids = [(cap * nz) * m + i for i in range(m)]
            # walk: side +x has n1 straight cells, then the arc's k cells around inner corner (n0, n1), ...
            pos = 0
            ii = 0
            side_n = [n1, n0, n1, n0]
            corner_inner = [gid[(n0, n1)], gid[(0, n1)], gid[(0, 0)], gid[(n0, 0)]]
            for si in range(4):
                for t in range(side_n[si]):
                    r0, r1 = ring_ids[pos % m], ring_ids[(pos + 1) % m]
                    i0, i1 = inner[ii % len(inner)], inner[(ii + 1) % len(inner)]
                    Q.append([r0, r1, i1, i0])
                    pos += 1
                    ii += 1
                ci = corner_inner[si]
                for t in range(0, k, 2):
                    Q.append([ring_ids[pos % m], ring_ids[(pos + 1) % m], ring_ids[(pos + 2) % m], ci])
                    pos += 2
        else:
            # sharp: the cap is the lattice grid whose boundary is the ring
            gid = {}
            ring_ids = [(cap * nz) * m + i for i in range(m)]
            # ring order: side +x (ix = n0, iy 0..n1-1), side +y (ix n0..1, iy = n1), side -x (ix 0, iy n1..1), side -y
            ri = 0
            for iy in range(n1):
                gid[(n0, iy)] = ring_ids[ri]; ri += 1
            for ix in range(n0, 0, -1):
                gid[(ix, n1)] = ring_ids[ri]; ri += 1
            for iy in range(n1, 0, -1):
                gid[(0, iy)] = ring_ids[ri]; ri += 1
            for ix in range(0, n0):
                gid[(ix, 0)] = ring_ids[ri]; ri += 1
            for ix in range(1, n0):
                for iy in range(1, n1):
                    p = np.zeros(3)
                    p[o[0]], p[o[1]], p[ax] = gx[ix], gy[iy], z
                    gid[(ix, iy)] = len(V)
                    V.append(p)
            for ix in range(n0):
                for iy in range(n1):
                    Q.append([gid[(ix, iy)], gid[(ix + 1, iy)], gid[(ix + 1, iy + 1)], gid[(ix, iy + 1)]])
    V = np.asarray(V, float)
    Q = np.asarray(Q, np.int64)
    # outward orientation per quad (the solid is convex: the normal points away from the centre)
    nrm = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    out = (nrm * (V[Q].mean(1))).sum(1) < 0
    Q[out] = Q[out][:, ::-1]
    Vw = V @ R.T + c
    info = {"cells": [n0, n1, nz], "bevel_strips": k, "quads": int(len(Q)), "spacing": float(spacing),
            "method": "axis-aligned lattice quads (rounded-rectangle caps: inset grid + band + paired corner fans)"}
    return Vw, Q, info


def quads_to_tris(Q: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q, np.int64)
    return np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if len(Q) else np.zeros((0, 3), np.int64)


def lattice_spacing(params: dict, resolution: float, budget: int | None, share: float) -> float:
    """Lattice spacing: the box's quads take BOX_DENSITY x its area share of the level budget (a flat face needs no
    triangles for its shape; the lattice only sets how far a cut's triangle band reaches), never finer than the level
    resolution."""
    half = np.asarray(params["half"], float)
    area = 8.0 * (half[0] * half[1] + half[1] * half[2] + half[0] * half[2])
    if budget is None or share <= 0:
        return float(resolution)
    tris = max(12.0, BOX_DENSITY * share * float(budget))
    return float(max(resolution, math.sqrt(2.0 * area / tris)))


def emit_box_grid(params: dict, resolution: float, chord_frac: float, budget: int | None = None,
                  share: float = 0.0):
    """The scene-mode emission of a box term: (V, F triangles, face ids pairing each quad's two triangles, quad ids,
    info). Plain boxes and edge-class bevels (bevel_v); an all-edge bevel (bevel) over the level tolerance is not
    gridded (None)."""
    from terms.primitives import segments_for_chord
    rb = float(params.get("bevel", 0.0))
    if rb > 0:
        if rb * (1 - 1 / math.sqrt(2)) >= chord_frac * resolution:
            return None
        # FS6's rule (BoxTerm.emit): an all-edge bevel whose sagitta is under the level tolerance is dropped: a plain
        # box, so it is gridded like one (v1's cube carried r = 0.0019)
    rv = float(params.get("bevel_v", 0.0))
    ax = int(params.get("bevel_axis", 2))
    k = 0
    if rv > 0:
        if rv * (1 - 1 / math.sqrt(2)) < chord_frac * resolution:
            rv = 0.0                                  # FS6's rule: a bevel under the level tolerance is dropped
        else:
            k = segments_for_chord(rv, math.pi / 2, chord_frac * resolution, k_min=1, k_max=32)
    V, Q, info = grid_box(params["c"], params["R"], params["half"], ax, rv,
                          lattice_spacing(params, resolution, budget, share), k)
    nq = len(Q)
    F = np.empty((2 * nq, 3), np.int64)
    F[0::2] = Q[:, [0, 1, 2]]
    F[1::2] = Q[:, [0, 2, 3]]
    fid = np.repeat(np.arange(nq, dtype=np.int64), 2)
    info["bevel_r_drawn"] = rv
    return V, F, fid, list(range(nq)), info
