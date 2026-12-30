#!/usr/bin/env python3
"""FYM-A13 reproducer: ONE welded piece that is many closed sheets, as the game bake references are after A11's cut.

A closed icosphere (the body) plus small closed tetrahedra (studs) that CROSS the body's surface: each edge stud shares
one body edge (its solid wedge overlaps the body's, so A11's angle cut pairs faces of different sheets and the edge stays
non-manifold), each vertex stud shares one body vertex only (a pinch). Everything is one position-welded piece with no
open edge; after `clean.t210` (weld + A11 cut) it is still one edge-connected piece, so A12's hidden / crumb culls
cannot drop the studs and each stud floors at 4 faces: K studs need >= 4 K faces whatever the budget.

UVs (per corner `vt`): the body by planar projection along its dominant axis per face (6 charts), each stud its own
small chart in the right tenth of UV space.

Usage: a13_glued_sheets.py OUT.obj [--subdiv 4] [--edge-studs 300] [--vertex-studs 100]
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
    return [list(p) for p in v], f


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def add(a, b, s=1.0):
    return [a[i] + s * b[i] for i in range(3)]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(sum(x * x for x in a)) or 1.0
    return [x / n for x in a]


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def tetra(P, ids):
    """Faces of the tetrahedron on 4 vertex ids, oriented outward."""
    c = [sum(P[i][k] for i in ids) / 4 for k in range(3)]
    out = []
    for t in ((ids[0], ids[1], ids[2]), (ids[0], ids[3], ids[1]), (ids[1], ids[3], ids[2]), (ids[0], ids[2], ids[3])):
        n = cross(sub(P[t[1]], P[t[0]]), sub(P[t[2]], P[t[0]]))
        out.append(t if dot(n, sub(P[t[0]], c)) >= 0 else (t[0], t[2], t[1]))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--subdiv", type=int, default=4)
    ap.add_argument("--edge-studs", type=int, default=300)
    ap.add_argument("--vertex-studs", type=int, default=100)
    a = ap.parse_args(argv)
    if not (0 <= a.subdiv <= 6 and 0 <= a.edge_studs <= 100000 and 0 <= a.vertex_studs <= 100000):
        ap.error("subdiv 0..6, studs 0..100000")
    P, F = icosphere(a.subdiv)
    corners = []  # per face: 3 (u, v)
    faces = []
    for t in F:
        c = [sum(P[i][k] for i in t) / 3 for k in range(3)]
        faces.append(t)
        # planar projection with the face centre choosing the chart (continuous inside a chart)
        ax = max(range(3), key=lambda i: abs(c[i]))
        side = 0 if c[ax] >= 0 else 1
        oth = [i for i in range(3) if i != ax]
        cell = ax * 2 + side
        cu, cv = cell % 3, cell // 3
        corners.append([(0.3 * cu + 0.15 * (P[i][oth[0]] + 1) * 0.9, 0.5 * cv + 0.25 * (P[i][oth[1]] + 1) * 0.9) for i in t])
    # body edges with their two faces; studs on edges that share no vertex with an earlier stud
    edges = {}
    for t in F:
        for k in range(3):
            e = (min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))
            edges.setdefault(e, 0)
            edges[e] += 1
    used = set()
    n_body = len(P)
    stud = 0

    def stud_uv(ids):
        # each stud its own chart: a small box in the right tenth of UV space
        k = stud
        u0, v0 = 0.905 + 0.09 * ((k * 0.618) % 1.0), (k * 0.0137) % 0.98
        return [(u0 + 0.004 * (j % 2), v0 + 0.004 * (j // 2)) for j in range(len(ids))]

    made_e = made_v = 0
    for e in sorted(edges):
        if made_e >= a.edge_studs:
            break
        if e[0] in used or e[1] in used:
            continue
        pa, pb = P[e[0]], P[e[1]]
        m = [(pa[i] + pb[i]) / 2 for i in range(3)]
        n = unit(m)
        L = math.sqrt(dot(sub(pb, pa), sub(pb, pa)))
        tg = unit(cross(n, sub(pb, pa)))
        p = add(add(m, n, 0.6 * L), tg, 0.3 * L)   # outside
        q = add(add(m, n, -0.6 * L), tg, 0.3 * L)  # inside: the stud crosses the surface
        P.append(p)
        P.append(q)
        ids = [e[0], e[1], len(P) - 2, len(P) - 1]
        for t in tetra(P, ids):
            faces.append(t)
            uv = stud_uv(ids)
            corners.append([uv[ids.index(i)] for i in t])
        used.update(e)
        stud += 1
        made_e += 1
    for v in range(n_body):
        if made_v >= a.vertex_studs:
            break
        if v in used:
            continue
        n = unit(P[v])
        tg = unit(cross(n, [0.3, 0.5, 0.8]))
        bt = cross(n, tg)
        L = 0.6 / (2 ** a.subdiv)
        new = [add(add(P[v], n, 0.7 * L), tg, 0.4 * L), add(add(P[v], n, -0.5 * L), bt, 0.5 * L),
               add(add(P[v], n, 0.4 * L), bt, -0.6 * L)]
        base = len(P)
        P.extend(new)
        ids = [v, base, base + 1, base + 2]
        for t in tetra(P, ids):
            faces.append(t)
            uv = stud_uv(ids)
            corners.append([uv[ids.index(i)] for i in t])
        used.add(v)
        stud += 1
        made_v += 1
    with open(a.out, "w", encoding="utf-8") as fo:
        fo.write(f"# FYM-A13 glued sheets: icosphere subdiv {a.subdiv} + {made_e} edge studs + {made_v} vertex studs\n")
        for p in P:
            fo.write("v %.9g %.9g %.9g\n" % tuple(p))
        k = 0
        for t, uv in zip(faces, corners):
            for (u, w) in uv:
                fo.write("vt %.7f %.7f\n" % (u, w))
            fo.write("f %d/%d %d/%d %d/%d\n" % (t[0] + 1, k + 1, t[1] + 1, k + 2, t[2] + 1, k + 3))
            k += 3
    print(f"{a.out}: {len(P)} vertices, {len(faces)} faces ({len(F)} body), {made_e} edge studs, {made_v} vertex studs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
