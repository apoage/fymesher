"""Pure-python conversion between Blender-side drawings and the fymesher guide file (docs/API.md §guides).
No bpy import here, so it is unit-testable outside Blender. The operators feed it plain lists:
- annotation / Grease Pencil strokes -> list of (kind, [xyz...], closed) in object space
- a vertex group painted as density -> per-vertex weights in 0..1 -> a list of density spheres
- the guides being edited live as one dict on the object (custom property "fymesher_guides", JSON); the helpers below
  add strokes / loops / poles to it (M4).
"""

from __future__ import annotations

import json
import math

KINDS = {"flow", "feature", "seam"}
KEEPS = {"exact", "soft"}


def strokes_to_guides(strokes, loops=(), density=(), symmetry_axis=None, source="human", meta=None):
    g = {"version": 1, "strokes": [], "loops": [], "density": [], "poles": []}
    for i, (kind, pts, closed) in enumerate(strokes):
        if kind not in KINDS:
            raise ValueError(f"stroke kind {kind!r} not in {sorted(KINDS)}")
        if len(pts) < 2:
            continue
        g["strokes"].append({"id": f"s{i:03d}", "kind": kind, "points": [list(map(float, p)) for p in pts],
                             "closed": bool(closed), "source": source})
    for i, (pts, keep, extra) in enumerate(loops):
        g["loops"].append({"id": f"l{i:03d}", "points": [list(map(float, p)) for p in pts], "keep": keep,
                           "extra_loops": int(extra), "source": source})
    g["density"] = list(density)
    if symmetry_axis:
        g["symmetry"] = {"axis": symmetry_axis, "offset": 0.0, "tolerance": 1e-3}
    if meta:
        g["meta"] = meta
    return g


def empty_guides():
    return {"version": 1, "strokes": [], "loops": [], "density": [], "poles": []}


def loads(s):
    """The guides dict stored on an object (empty guides for None / '')."""
    if not s:
        return empty_guides()
    g = json.loads(s)
    if not isinstance(g, dict):
        raise ValueError("guides JSON must be an object")
    for k in ("strokes", "loops", "density", "poles"):
        g.setdefault(k, [])
    return g


def _next_id(items, prefix):
    used = {it.get("id") for it in items}
    i = len(items)
    while f"{prefix}{i:03d}" in used:
        i += 1
    return f"{prefix}{i:03d}"


def add_stroke(g, kind, pts, closed=False, weight=1.0, source="human"):
    if kind not in KINDS:
        raise ValueError(f"stroke kind {kind!r} not in {sorted(KINDS)}")
    pts = dedup_points(pts)
    if len(pts) < 2:
        raise ValueError("a stroke needs >= 2 distinct points")
    s = {"id": _next_id(g["strokes"], "s"), "kind": kind, "points": [list(map(float, p)) for p in pts],
         "closed": bool(closed), "weight": float(weight), "source": source}
    g["strokes"].append(s)
    return s["id"]


def add_loop(g, pts, keep="exact", extra_loops=0, source="human"):
    if keep not in KEEPS:
        raise ValueError(f"loop keep {keep!r} not in {sorted(KEEPS)}")
    pts = dedup_points(pts)
    if len(pts) < 3:
        raise ValueError("a loop needs >= 3 distinct points")
    lp = {"id": _next_id(g["loops"], "l"), "points": [list(map(float, p)) for p in pts], "keep": keep,
          "extra_loops": int(extra_loops), "source": source}
    g["loops"].append(lp)
    return lp["id"]


def with_poles_density_symmetry(g, poles=(), density=(), symmetry_axis=None, offset=0.0, tolerance=1e-3):
    """A copy of `g` with its poles / density / symmetry replaced by the given ones (pole = (xyz, valence))."""
    out = json.loads(json.dumps(g))
    out["poles"] = [{"position": list(map(float, p)), "valence": int(v), "source": "human"} for p, v in poles]
    out["density"] = list(density)
    if symmetry_axis:
        out["symmetry"] = {"axis": symmetry_axis, "offset": float(offset), "tolerance": float(tolerance)}
    else:
        out.pop("symmetry", None)
    return out


def dedup_points(pts, eps=1e-9):
    out = []
    for p in pts:
        if not out or math.dist(out[-1], p) > eps:
            out.append(tuple(float(x) for x in p))
    return out


def resample_polyline(pts, step):
    """Points every `step` along a polyline (first and last kept)."""
    pts = dedup_points(pts)
    if len(pts) < 2 or step <= 0:
        return pts
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        seg = math.dist(a, b)
        t = step - acc
        while t <= seg:
            out.append(tuple(a[k] + (b[k] - a[k]) * t / seg for k in range(3)))
            t += step
        acc = (acc + seg) % step
    if math.dist(out[-1], pts[-1]) > 1e-9:
        out.append(pts[-1])
    return out


def order_edge_chain(edges):
    """Order undirected edges (vertex-index pairs) into one chain. Returns (vertex list, closed). Raises ValueError when
    the edges do not form one simple path or cycle."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if not adj:
        raise ValueError("no edges")
    if any(len(n) > 2 for n in adj.values()):
        raise ValueError("the edges branch (a vertex has more than two selected edges)")
    ends = [v for v, n in adj.items() if len(n) == 1]
    start = ends[0] if ends else min(adj)
    chain, prev, cur = [start], None, start
    while True:
        nxt = [x for x in adj[cur] if x != prev]
        if not nxt or (not ends and nxt[0] == start):
            break
        prev, cur = cur, nxt[0]
        if cur in chain:
            break
        chain.append(cur)
    if len(chain) != len(adj):
        raise ValueError("the edges form more than one chain")
    return chain, not ends


def density_from_weights(positions, weights, edge_scale_at_full=0.5, threshold=0.5, radius=None):
    """Turn a painted vertex group into density spheres: one sphere per painted cluster (greedy, radius-based).
    weight 1 -> edge length * edge_scale_at_full; unpainted -> unchanged."""
    pts = [(p, w) for p, w in zip(positions, weights) if w >= threshold]
    if not pts:
        return []
    if radius is None:
        xs = [p[0] for p, _ in pts] + [0.0]
        radius = max(1e-6, 0.1 * (max(xs) - min(xs) + 1e-6))
    out, used = [], [False] * len(pts)
    for i, (p, w) in enumerate(pts):
        if used[i]:
            continue
        members = [j for j, (q, _) in enumerate(pts) if not used[j] and math.dist(p, q) <= radius]
        for j in members:
            used[j] = True
        cx = [sum(pts[j][0][k] for j in members) / len(members) for k in range(3)]
        wmean = sum(pts[j][1] for j in members) / len(members)
        out.append({"id": f"d{len(out):03d}", "shape": "sphere", "center": cx, "radius": radius,
                    "scale": 1.0 + (edge_scale_at_full - 1.0) * wmean, "falloff": radius * 0.5, "source": "human"})
    return out


def read_poly_obj(path):
    """Vertices and faces (any size) of an OBJ file."""
    vs, fs = [], []
    with open(path) as fh:
        for line in fh:
            s = line.split()
            if not s:
                continue
            if s[0] == "v":
                if len(s) < 4:
                    raise ValueError(f"{path}: truncated vertex line {line.strip()!r}")
                vs.append(tuple(float(x) for x in s[1:4]))
            elif s[0] == "f":
                f = []
                for x in s[1:]:
                    i = int(x.split("/")[0])
                    if i == 0:
                        raise ValueError(f"{path}: OBJ face index 0 is invalid")
                    # negative indices are relative to the vertices read so far (OBJ spec)
                    f.append(i - 1 if i > 0 else len(vs) + i)
                fs.append(f)
    n = len(vs)
    for f in fs:
        if any(i < 0 or i >= n for i in f):
            raise ValueError(f"{path}: face index out of range for {n} vertices")
    return vs, fs


def write_obj(path, verts, tris):
    with open(path, "w") as fh:
        fh.writelines(f"v {x!r} {y!r} {z!r}\n" for x, y, z in verts)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)


def dumps(g) -> str:
    return json.dumps(g, indent=1)
