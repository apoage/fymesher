#!/usr/bin/env python3
"""FYM-A11 reproducer: a closed, textured, dense-atlas mesh with the ingredients of a game bake reference, one switch each.

Writes a Wavefront OBJ with per-corner `vt` (UV charts) and, by default, one `v` block PER CHART (vertex duplication at
every chart border, as a glTF export / a baker writes it). Positions are written with 9 significant digits (they read
back as the same f32 on every corner of a seam unless --jitter is given).

Ingredients (each off by default; the A11 hand-back says which one opens the `--attributes` clean + decimate path):
  --charts K      faces per UV chart (BFS patches; default 12 -> thousands of charts on --subdiv 5)
  --jitter E      per-chart position noise of E x bbox diagonal (a baker that writes each chart's copy separately)
  --glue face     parts touch at ONE shared triangle, opposite winding (a duplicate face pair; 3 edges with 4 faces)
  --glue edge     parts touch at one shared edge (4 faces on it, no duplicate face)
  --fins N        N non-manifold fins: an extra triangle on an existing edge (3 faces on it)
  --parts P       closed icospheres in a chain (glued to the next one when --glue is given)

Every part is a convex icosphere; part i+1 is part i mirrored across the supporting plane of the glue face / edge, so
the parts touch exactly there and nowhere else. The position-welded result is closed (0 boundary edges) for every
setting except --jitter.

Usage: a11_glued_atlas.py OUT.obj [--subdiv 4] [--parts 2] [--glue none|face|edge] [--charts 12] [--jitter 0] [--fins 0]
"""
import argparse
import math
import sys


def icosphere(sub):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [tuple(c / math.sqrt(sum(x * x for x in p)) for c in p) for p in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    for _ in range(sub):
        mid = {}

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = [(v[a][i] + v[b][i]) / 2 for i in range(3)]
                n = math.sqrt(sum(x * x for x in p))
                v.append(tuple(x / n for x in p))
                mid[k] = len(v) - 1
            return mid[k]

        nf = []
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return v, f


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(dot(a, a))
    return tuple(x / n for x in a)


def mirror(p, o, n):
    d = dot(sub(p, o), n)
    return tuple(p[i] - 2 * d * n[i] for i in range(3))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--subdiv", type=int, default=4)
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--glue", choices=["none", "face", "edge"], default="none")
    ap.add_argument("--charts", type=int, default=12)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--fins", type=int, default=0)
    a = ap.parse_args(argv)
    v0, f0 = icosphere(a.subdiv)
    # f32-exact coordinates (so a written + re-read position is the same float on every chart copy)
    import struct
    q = lambda x: struct.unpack("f", struct.pack("f", x))[0]
    V, F = [], []
    # glue site on part 0: face 0 (face glue) / edge (0, 1) of face 0 (edge glue); every next part is the mirror of
    # the previous one across that site's supporting plane, so the chain touches only at the site
    cur_v = [tuple(q(c) for c in p) for p in v0]
    cur_f = list(f0)
    site_f = 0
    for k in range(a.parts):
        off = len(V)
        V += cur_v
        F += [(x + off, y + off, z + off) for x, y, z in cur_f]
        if k + 1 == a.parts:
            break
        if a.glue == "none":
            cur_v = [(p[0] + 2.5, p[1], p[2]) for p in cur_v]
            continue
        x, y, z = cur_f[site_f]
        pa, pb, pc = cur_v[x], cur_v[y], cur_v[z]
        if a.glue == "face":
            n = unit(cross(sub(pb, pa), sub(pc, pa)))
            o = pa
            keep = {x, y, z}
        else:
            # supporting plane through edge (x, y): normal = mean of the two adjacent face normals
            adj = [t for t in cur_f if x in t and y in t]
            ns = [unit(cross(sub(cur_v[t[1]], cur_v[t[0]]), sub(cur_v[t[2]], cur_v[t[0]]))) for t in adj]
            n = unit(tuple(ns[0][i] + ns[1][i] for i in range(3)))
            o = pa
            keep = {x, y}
        # mirror, reverse winding; the glue vertices are reused bit-exactly (they lie on the plane)
        nv = [cur_v[i] if i in keep else tuple(q(c) for c in mirror(p, o, n)) for i, p in enumerate(cur_v)]
        cur_v = nv
        cur_f = [(t[0], t[2], t[1]) for t in cur_f]
        # next site: the face farthest from this one (so the chain does not fold back onto an earlier part)
        g = tuple(sum(cur_v[i][j] for i in cur_f[site_f]) / 3 for j in range(3))
        cen = lambda t: tuple(sum(cur_v[i][j] for i in t) / 3 for j in range(3))
        site_f = max(range(len(cur_f)), key=lambda fi: dot(sub(cen(cur_f[fi]), g), sub(cen(cur_f[fi]), g)))
    # fins: an extra triangle on an existing edge, apex pushed outwards (3 faces on that edge)
    if a.fins:
        step = max(1, len(F) // a.fins)
        for i in range(a.fins):
            x, y, z = F[(i * step) % len(F)]
            pa, pb, pc = V[x], V[y], V[z]
            n = unit(cross(sub(pb, pa), sub(pc, pa)))
            m = tuple((pa[j] + pb[j]) / 2 + 0.05 * n[j] for j in range(3))
            V.append(tuple(q(c) for c in m))
            F.append((y, x, len(V) - 1))
    # charts: BFS patches of `charts` faces over edge adjacency
    e2f = {}
    for fi, t in enumerate(F):
        for i in range(3):
            e2f.setdefault((min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3])), []).append(fi)
    chart = [-1] * len(F)
    nc = 0
    for s in range(len(F)):
        if chart[s] >= 0:
            continue
        queue, n_in = [s], 0
        chart[s] = nc
        while queue and n_in < a.charts:
            fi = queue.pop(0)
            n_in += 1
            t = F[fi]
            for i in range(3):
                for g in e2f[(min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3]))]:
                    if chart[g] < 0 and n_in + len(queue) < a.charts:
                        chart[g] = nc
                        queue.append(g)
        nc += 1
    # diag for jitter
    lo = [min(p[i] for p in V) for i in range(3)]
    hi = [max(p[i] for p in V) for i in range(3)]
    diag = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))
    grid = max(1, math.ceil(math.sqrt(nc)))
    cell = 1.0 / grid
    import random
    rnd = random.Random(11)
    out = ["# FYM-A11 glued dense-atlas reproducer: " + " ".join(argv)]
    vt = []
    faces_by_chart = {}
    for fi, c in enumerate(chart):
        faces_by_chart.setdefault(c, []).append(fi)
    vlines, vtl, fl = [], [], []
    nvert = 0
    for c in range(nc):
        fs = faces_by_chart[c]
        vids = sorted({v for fi in fs for v in F[fi]})
        loc = {}
        jit = [(rnd.uniform(-1, 1) * a.jitter * diag) for _ in range(3)] if a.jitter else [0.0, 0.0, 0.0]
        for v in vids:
            p = V[v]
            vlines.append("v %.9g %.9g %.9g" % tuple(p[i] + jit[i] for i in range(3)))
            nvert += 1
            loc[v] = nvert
        # chart UV: planar projection on the chart's mean normal, fitted into its grid cell
        nrm = [0.0, 0.0, 0.0]
        for fi in fs:
            x, y, z = F[fi]
            cr = cross(sub(V[y], V[x]), sub(V[z], V[x]))
            nrm = [nrm[i] + cr[i] for i in range(3)]
        nrm = unit(tuple(nrm)) if any(nrm) else (0, 0, 1)
        ax = unit(cross(nrm, (1, 0, 0) if abs(nrm[0]) < 0.9 else (0, 1, 0)))
        ay = cross(nrm, ax)
        uv = {v: (dot(V[v], ax), dot(V[v], ay)) for v in vids}
        u0, u1 = min(p[0] for p in uv.values()), max(p[0] for p in uv.values())
        w0, w1 = min(p[1] for p in uv.values()), max(p[1] for p in uv.values())
        sc = 0.9 * cell / max(u1 - u0, w1 - w0, 1e-12)
        gx, gy = (c % grid) * cell, (c // grid) * cell
        vtloc = {}
        for v in vids:
            vt.append((gx + 0.05 * cell + (uv[v][0] - u0) * sc, gy + 0.05 * cell + (uv[v][1] - w0) * sc))
            vtloc[v] = len(vt)
        for fi in fs:
            fl.append("f " + " ".join("%d/%d" % (loc[v], vtloc[v]) for v in F[fi]))
    out += vlines
    out += ["vt %.7f %.7f" % p for p in vt]
    out += fl
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"faces {len(F)} charts {nc} vertices_written {nvert} parts {a.parts} glue {a.glue} fins {a.fins} jitter {a.jitter}")


if __name__ == "__main__":
    main(sys.argv[1:])
