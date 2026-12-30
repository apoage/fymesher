"""Machine check of the exact quad patterns in recipes/tree/topology_rules.json (lane GLM-V1).

Every rule card that carries an `exact_pattern` (vertex coordinates, face list and the counts the card
states about them) is rebuilt as a mesh and tested against the conventions declared in the same file.
One line is printed per card: PASS, or FAIL with the exact reasons.

Usage (repo root):
    python scripts/spikes/bridge_patterns/check_patterns.py [--verbose] [--fails] [--rules ID ...] [--json OUT]

Exit code 0 when every card with pattern data passes (or is flagged `exact: false`), 1 otherwise.

Conventions (recipes/tree/topology_rules.json -> "conventions"):
  - faces are CCW seen from outside / +Z;
  - `corners` lists the corner vertices of the first boundary loop, in boundary order;
  - embedded valence = patch degree + 0 (interior) / + 1 (boundary side) / + 2 (boundary corner).
    A vertex is regular when that embedded valence is 4.

Checks (name: what must hold):
  structure          vertex array is finite (n, dim); face indices in range; no face repeats a vertex
  faces              every face has >= 3 vertices; all are quads unless the card says otherwise
  edges              every interior edge lies in exactly 2 faces, every boundary edge in exactly 1
  vertex_manifold    the faces around each vertex form a single fan; a boundary vertex has 2 boundary edges
  orientation        the two half-edges of an interior edge point in opposite directions
  connected          one connected component; no unused vertex
  faces_distinct     no duplicate face (same vertex set)
  boundary_loops     the number of boundary loops equals the stated number
  sides              the boundary splits into the stated sides with the stated edge counts
  valences_interior  interior vertices with degree != 4 == the stated interior irregular vertices
  valences_boundary  boundary vertices whose embedded valence != 4 == the stated corner / side entries
  valence_summary    `irregular_summary` == histogram of embedded valences of those vertices
  counts             stated V / E / F / quads / arity / chi / boundary edge sum == computed
  parity             pure quad -> even boundary sum; #odd-sided faces == boundary sum (mod 2)
  gauss_bonnet       sum_int(4-deg) + sum_bnd(3-deg) + sum_f(4-k) = 4*chi
  pole_budget        sum over irregular vertices of (4 - embedded valence) = 4*chi - N_corners - sum_f(4-k)
  law_4_minus_N      sum_int(4-deg) = 4*chi - N_corners - sum_f(4-k) when every boundary vertex is regular
                     (an N-sided disc: 4 - N); with irregular boundary vertices it is reported as not applicable
  geometry           2D: signed area > 0 for every face, no crossing or T-junction, faces tile the boundary
                     exactly
                     3D: every face convex in its own plane; the whole patch faces outward (capped volume > 0),
                     except for zero-thickness sheets, which have no outside
  domain             2D: boundary on the outline of the named domain, interior strictly inside; unit-square
                     corners and sides where the card says; regular_* polygons are regular

The same `check_mesh` is run by test_patterns.py on every mesh that patterns.py instantiates.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
RULES_PATH = REPO_ROOT / "recipes" / "tree" / "topology_rules.json"

# embedded valence = patch degree + ROLE_DELTA[role]; a vertex is regular at REGULAR_DEGREE[role]
ROLE_DELTA = {"interior": 0, "side": 1, "corner": 2}
REGULAR_DEGREE = {"interior": 4, "side": 3, "corner": 2}

AREA_EPS = 1e-12          # a face with |signed area| below this is degenerate
CROSS_EPS = 1e-12         # orientation predicate tolerance (coordinates are unit scale, 4 decimals)
TJUNCTION_TOL = 1e-3      # a vertex closer than this to a non-incident edge sits on it
DOMAIN_TOL = 2e-3         # "lies on the domain outline" tolerance (coordinates have 4 decimals)

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
L_POLYGON = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]])
POLYGON_DOMAINS = {"regular_triangle": 3, "regular_pentagon": 5, "regular_hexagon": 6, "regular_ngon": None}
# zero-thickness sheets: a capped volume says nothing about an "outside"
THIN_SHEET_DOMAINS = {"folded_strip_3d"}

_AFTER_STRUCTURE = ["faces", "edges", "vertex_manifold", "orientation", "connected", "faces_distinct",
                    "boundary_loops", "sides", "valences_interior", "valences_boundary", "valence_summary",
                    "counts", "parity", "gauss_bonnet", "pole_budget", "law_4_minus_N", "geometry"]
_AFTER_TOPOLOGY = ["boundary_loops", "sides", "valences_interior", "valences_boundary", "valence_summary",
                   "counts", "parity", "gauss_bonnet", "pole_budget", "law_4_minus_N", "geometry"]


# ----------------------------------------------------------------------------- report

@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""
    level: str = "error"  # "error" fails the card; "note" only reports


@dataclass
class Report:
    rule_id: str
    checks: list[Check] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)  # checks not evaluated because an earlier one failed

    def add(self, name: str, ok: bool, detail: str = "", level: str = "error") -> bool:
        self.checks.append(Check(name, ok, detail, level))
        return ok

    def skip(self, names: list[str], why: str) -> None:
        self.skipped.extend(names)
        self.checks.append(Check("skipped", True, f"{', '.join(names)}: {why}", "note"))

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.level == "error" and not c.ok]

    @property
    def notes(self) -> list[Check]:
        return [c for c in self.checks if c.level == "note"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def line(self, with_notes: bool = False) -> str:
        whole = next((c.detail for c in self.checks if c.name == "skipped" and c.detail.startswith("all:")), None)
        if whole is not None:                      # nothing was checked: do not print PASS for it
            return "SKIP (" + whole.removeprefix("all: ") + ")"
        text = "PASS" if self.ok else "FAIL: " + "; ".join(f"{c.name}: {c.detail}" for c in self.failures)
        notes = [f"{c.name}: {c.detail}" for c in self.notes]
        if with_notes and notes:
            text += "  | note: " + "; ".join(notes)
        return text

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "ok": self.ok,
            "failures": [f"{c.name}: {c.detail}" for c in self.failures],
            "notes": [f"{c.name}: {c.detail}" for c in self.notes],
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail, "level": c.level} for c in self.checks],
            "facts": {k: v for k, v in self.facts.items()
                      if k not in ("loops", "roles", "irregular", "degree", "side_vertices")},
        }


def _fmt(vals) -> str:
    return ",".join(str(v) for v in vals)


def _more(items: list, shown: int) -> str:
    return f" (+{len(items) - shown} more)" if len(items) > shown else ""


# ----------------------------------------------------------------------------- topology

class Topo:
    """Combinatorial mesh built from faces given as index lists."""

    def __init__(self, n_vertices: int, faces: list[list[int]]):
        self.n_vertices = n_vertices
        self.faces = faces
        self.half: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)  # (u, v) -> [(face, pos)]
        self.edge_half: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for fi, f in enumerate(faces):
            n = len(f)
            for i in range(n):
                u, v = f[i], f[(i + 1) % n]
                self.half[(u, v)].append((fi, i))
                self.edge_half[(min(u, v), max(u, v))].append((u, v))
        self.interior_edges = [e for e, hs in self.edge_half.items() if len(hs) == 2]
        self.boundary_edges = [e for e, hs in self.edge_half.items() if len(hs) == 1]
        self.bad_edges = [e for e, hs in self.edge_half.items() if len(hs) > 2]
        self.boundary_half: list[tuple[int, int]] = [self.edge_half[e][0] for e in self.boundary_edges]
        self.bnd_verts = {v for e in self.boundary_edges for v in e}
        self.bnd_degree = Counter(v for e in self.boundary_edges for v in e)
        nbrs: list[set[int]] = [set() for _ in range(n_vertices)]
        for (a, b) in self.edge_half:
            if a != b:
                nbrs[a].add(b)
                nbrs[b].add(a)
        self.degree = [len(s) for s in nbrs]
        self.vfaces: list[set[int]] = [set() for _ in range(n_vertices)]
        self.face_adj: dict[int, set[int]] = {i: set() for i in range(len(faces))}
        for e in self.interior_edges:
            (d1, d2) = self.edge_half[e]
            # a mis-oriented edge carries the same directed half-edge twice; take its two owners in order
            f1 = self.half[d1][0][0]
            f2 = self.half[d2][-1][0] if d1 == d2 else self.half[d2][0][0]
            self.face_adj[f1].add(f2)
            self.face_adj[f2].add(f1)
        for fi, f in enumerate(faces):
            for v in f:
                self.vfaces[v].add(fi)

    def edge_count(self) -> int:
        return len(self.edge_half)

    def next_boundary_halfedge(self, u: int, v: int) -> tuple[int, int] | None:
        """Boundary half-edge after (u, v): rotate around v through interior edges (faces stay on the left)."""
        cur = (u, v)
        for _ in range(4 * len(self.faces) + 8):
            owners = self.half.get(cur)
            if not owners or len(owners) != 1:
                return None
            fi, pos = owners[0]
            f = self.faces[fi]
            w = f[(pos + 2) % len(f)]  # face fi continues with the half-edge (v, w)
            if len(self.edge_half[(min(v, w), max(v, w))]) == 1:
                return (v, w)
            cur = (w, v)
        return None

    def boundary_loops(self) -> list[list[int]] | None:
        """Boundary loops as vertex cycles, walked along the face orientation (faces on the left)."""
        loops: list[list[int]] = []
        seen: set[tuple[int, int]] = set()
        for start in sorted(self.boundary_half):
            if start in seen:
                continue
            loop = [start[0], start[1]]
            cur = start
            closed = start[1] == start[0]
            for _ in range(len(self.boundary_half) + 1):
                seen.add(cur)
                if closed:
                    break
                nxt = self.next_boundary_halfedge(*cur)
                if nxt is None:
                    return None
                closed = nxt[1] == loop[0]
                if not closed:
                    loop.append(nxt[1])
                cur = nxt
            if not closed:
                return None
            loops.append(loop)
        return loops


def classify_vertices(topo: Topo, corners) -> tuple[dict[int, str], dict[int, tuple[str, int, int]]]:
    """Roles of all vertices and the irregular ones: v -> (role, patch degree, embedded valence)."""
    corner_set = set(corners)
    roles: dict[int, str] = {}
    irregular: dict[int, tuple[str, int, int]] = {}
    for v in range(topo.n_vertices):
        if v not in topo.bnd_verts:
            role = "interior"
        elif v in corner_set:
            role = "corner"
        else:
            role = "side"
        roles[v] = role
        d = topo.degree[v]
        if d != REGULAR_DEGREE[role]:
            irregular[v] = (role, d, d + ROLE_DELTA[role])
    return roles, irregular


def split_sides(loop: list[int], corners) -> list[int] | None:
    """Edge counts between consecutive listed corners along `loop`; None when the corners do not fit."""
    if not corners or len(set(loop)) != len(loop):
        return None
    pos = {v: i for i, v in enumerate(loop)}
    if any(c not in pos for c in corners):
        return None
    idx = [pos[c] for c in corners]
    if len(set(idx)) != len(idx):
        return None
    length = len(loop)
    return [(idx[(i + 1) % len(idx)] - idx[i]) % length for i in range(len(idx))]


def cyclic_increasing(values: list[int]) -> bool:
    """True when `values` is a rotation of a strictly increasing sequence (one wrap at most)."""
    n = len(values)
    return len(set(values)) == n and sum(1 for i in range(n) if values[(i + 1) % n] < values[i]) <= 1


def _components(adj: dict) -> list[int]:
    seen: set = set()
    sizes = []
    for start in adj:
        if start in seen:
            continue
        stack, n = [start], 0
        seen.add(start)
        while stack:
            cur = stack.pop()
            n += 1
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        sizes.append(n)
    return sizes


# ----------------------------------------------------------------------------- 2D geometry helpers

def _turn(a, b, c) -> float:
    """2D cross product (b - a) x (c - a)."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _in_box(a, b, p) -> bool:
    return (min(a[0], b[0]) - CROSS_EPS <= p[0] <= max(a[0], b[0]) + CROSS_EPS
            and min(a[1], b[1]) - CROSS_EPS <= p[1] <= max(a[1], b[1]) + CROSS_EPS)


def segments_touch(p1, p2, p3, p4) -> bool:
    """True when the closed segments p1p2 and p3p4 share at least one point."""
    d1, d2 = _turn(p3, p4, p1), _turn(p3, p4, p2)
    d3, d4 = _turn(p1, p2, p3), _turn(p1, p2, p4)
    if ((d1 > CROSS_EPS and d2 < -CROSS_EPS) or (d1 < -CROSS_EPS and d2 > CROSS_EPS)) and \
            ((d3 > CROSS_EPS and d4 < -CROSS_EPS) or (d3 < -CROSS_EPS and d4 > CROSS_EPS)):
        return True
    return any(abs(d) <= CROSS_EPS and _in_box(a, b, p)
               for d, a, b, p in ((d1, p3, p4, p1), (d2, p3, p4, p2), (d3, p1, p2, p3), (d4, p1, p2, p4)))


def _point_segment_distance(p, a, b) -> float:
    ab, ap = b - a, p - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(ap, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(ap - t * ab))


def _outline_distance(p, outline: np.ndarray) -> float:
    return min(_point_segment_distance(p, outline[i], outline[(i + 1) % len(outline)])
               for i in range(len(outline)))


def _inside_polygon(p, outline: np.ndarray) -> bool:
    """Crossing-number test; `p` must not lie on the outline."""
    x, y = float(p[0]), float(p[1])
    inside = False
    for i in range(len(outline)):
        a, b = outline[i], outline[(i + 1) % len(outline)]
        if (a[1] > y) != (b[1] > y):
            if x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                inside = not inside
    return inside


def _newell_normal(pts: np.ndarray) -> np.ndarray:
    n = np.zeros(3)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n += np.cross(a, b)
    return n  # length == 2 * area for planar polygons


# ----------------------------------------------------------------------------- the checker

def check_mesh(vertices, faces, *, pure_quad: bool = True, boundary_sides=None, corners=None,
               boundary_loops: int | None = None, coord_dim: int | None = None, domain: str | None = None,
               inner_hole_edges=None, stated: dict | None = None) -> Report:
    """Check one mesh against what is claimed about it.

    `vertices` and `faces` are the mesh. The keyword arguments are the claims: with none of them only the
    claims that need no stated data are tested (manifoldness, orientation, quads, parity, Gauss-Bonnet,
    geometry). `stated` is the card's `exact_pattern` whose counts and irregular-vertex list are compared.
    """
    rep = Report("mesh")
    corners = [int(c) for c in (corners or [])]
    try:
        V = np.asarray(vertices, dtype=float)
    except (TypeError, ValueError) as exc:
        rep.add("structure", False, f"vertex array is not numeric: {exc}")
        rep.skip(_AFTER_STRUCTURE, "vertex structure is invalid")
        return rep
    if V.ndim != 2 or V.shape[0] == 0 or V.shape[1] not in (2, 3) or not np.all(np.isfinite(V)):
        rep.add("structure", False, f"vertex array has shape {V.shape} (need (n, 2|3), all finite)")
        rep.skip(_AFTER_STRUCTURE, "vertex structure is invalid")
        return rep
    dim = int(V.shape[1])
    n_vertices = int(V.shape[0])
    structure = []
    if coord_dim is not None and dim != int(coord_dim):
        structure.append(f"coordinates have {dim} components, card says coord_dim={coord_dim}")
    faces = [list(map(int, f)) for f in faces]
    if not faces:
        structure.append("no faces")
    for fi, f in enumerate(faces):
        bad = [v for v in f if v < 0 or v >= n_vertices]
        if bad:
            structure.append(f"face {fi} uses out-of-range vertex index {_fmt(bad)}")
        if len(f) < 3:
            structure.append(f"face {fi} has {len(f)} vertices")
        dup = [v for v, c in Counter(f).items() if c > 1]
        if dup:
            structure.append(f"face {fi} repeats vertex {_fmt(dup)}")
    if structure:
        rep.add("structure", False, "; ".join(structure[:6]) + _more(structure, 6))
        rep.skip(_AFTER_STRUCTURE, "vertex / face structure is invalid")
        return rep
    rep.add("structure", True, f"{n_vertices} vertices, {len(faces)} faces, dim {dim}")

    arity = Counter(len(f) for f in faces)
    non_quad = {k: c for k, c in sorted(arity.items()) if k != 4}
    if pure_quad and non_quad:
        rep.add("faces", False, f"card says pure quad but face arities are {dict(sorted(arity.items()))}")
    elif not pure_quad and not non_quad:
        rep.add("faces", False, "card says pure_quad=false but every face is a quad")
    else:
        rep.add("faces", True, f"arity {dict(sorted(arity.items()))}, pure_quad={pure_quad}")

    topo = Topo(n_vertices, faces)
    _check_topology(rep, topo, faces)
    if any(c.name in ("edges", "vertex_manifold", "orientation") for c in rep.failures):
        rep.skip(_AFTER_TOPOLOGY, "edges / vertices / orientation are not a consistently oriented manifold")
        return rep
    loops = topo.boundary_loops()
    if loops is None:
        rep.add("orientation", False, "boundary cannot be walked: half-edges do not pair up")
        rep.skip(_AFTER_TOPOLOGY, "boundary cannot be walked")
        return rep

    facts = rep.facts
    facts.update({"n_vertices": n_vertices, "n_edges": topo.edge_count(), "n_faces": len(faces),
                  "quad_count": arity.get(4, 0), "arity": arity,
                  "chi": n_vertices - topo.edge_count() + len(faces),
                  "boundary_edge_sum": len(topo.boundary_edges), "n_loops": len(loops), "loops": loops,
                  "degree": topo.degree})
    _check_boundary(rep, facts, boundary_sides, corners, inner_hole_edges, boundary_loops,
                    (stated or {}).get("side_labels"))
    roles, irregular = classify_vertices(topo, corners)
    facts["roles"] = roles
    facts["irregular"] = irregular
    _check_valences(rep, facts, roles, irregular, stated)
    _check_counts(rep, facts, stated)
    _check_laws(rep, topo, faces, facts, corners, pure_quad, roles)
    if dim == 2:
        _check_geometry_2d(rep, V, topo, faces, loops, domain, corners)
    else:
        _check_geometry_3d(rep, V, faces, loops, domain)
    return rep


def _check_topology(rep: Report, topo: Topo, faces: list[list[int]]) -> None:
    if topo.bad_edges:
        rep.add("edges", False, f"{len(topo.bad_edges)} edge(s) in more than 2 faces, "
                                f"e.g. {_fmt(topo.bad_edges[:4])}{_more(topo.bad_edges, 4)}")
    else:
        rep.add("edges", True, f"{len(topo.interior_edges)} interior + {len(topo.boundary_edges)} boundary edges")

    fan_errors: list[str] = []
    for v in range(topo.n_vertices):
        inc = topo.vfaces[v]
        if not inc:
            fan_errors.append(f"v{v} unused")
            continue
        adj = {f: {g for g in topo.face_adj[f] if g in inc} for f in inc}
        if len(_components(adj)) != 1:
            fan_errors.append(f"v{v}: {len(_components(adj))} face fans")
            continue
        if v in topo.bnd_verts:
            if topo.bnd_degree[v] != 2:
                fan_errors.append(f"v{v}: {topo.bnd_degree[v]} boundary edges")
        elif any(len(adj[f]) != 2 for f in inc):
            fan_errors.append(f"v{v}: interior vertex with an open face fan")
    if fan_errors:
        rep.add("vertex_manifold", False, "; ".join(fan_errors[:4]) + _more(fan_errors, 4))
    else:
        rep.add("vertex_manifold", True, "every vertex is one fan")

    flipped = [e for e in topo.interior_edges if topo.edge_half[e][0] == topo.edge_half[e][1]]
    if flipped:
        rep.add("orientation", False, f"{len(flipped)} interior edge(s) traversed twice in the same direction, "
                                      f"e.g. {_fmt(flipped[:4])}{_more(flipped, 4)}")
    else:
        rep.add("orientation", True, "consistent")

    comps = _components(topo.face_adj)
    unused = [v for v in range(topo.n_vertices) if not topo.vfaces[v]]
    if len(comps) > 1:
        rep.add("connected", False, f"{len(comps)} face components")
    elif unused:
        rep.add("connected", False, f"unused vertices {_fmt(unused[:8])}{_more(unused, 8)}")
    else:
        rep.add("connected", True, "one component")

    first: dict[frozenset[int], int] = {}
    dup: list[str] = []
    for fi, f in enumerate(faces):
        key = frozenset(f)
        if key in first:
            dup.append(f"{first[key]}=={fi}")
        else:
            first[key] = fi
    rep.add("faces_distinct", not dup, "duplicate faces " + ", ".join(dup[:4]) if dup else "no duplicate face")


def _as_list(value) -> list[int]:
    if value is None:
        return []
    return [int(value)] if isinstance(value, (int, float)) else [int(v) for v in value]


def _check_boundary(rep: Report, facts: dict, boundary_sides, corners, inner_hole_edges, boundary_loops,
                    side_labels=None) -> None:
    loops: list[list[int]] = facts["loops"]
    lengths = sorted(len(loop) for loop in loops)
    if boundary_loops is not None:
        rep.add("boundary_loops", len(loops) == int(boundary_loops),
                f"{len(loops)} boundary loop(s) with {lengths} edges, card says {int(boundary_loops)}")
    if boundary_sides is None:
        return
    want = [int(s) for s in boundary_sides]
    problems: list[str] = []
    if corners:
        owners = [loop for loop in loops if set(corners) <= set(loop)]
        if len(owners) != 1:
            rep.add("sides", False, f"corners {_fmt(corners)} are not all on one boundary loop")
            return
        loop = owners[0]
        pos = {v: i for i, v in enumerate(loop)}
        if not cyclic_increasing([pos[c] for c in corners]):
            problems.append(f"corners {_fmt(corners)} are not listed in boundary order")
        got = split_sides(loop, corners)
        if got != want:
            problems.append(f"side edge counts {got} != stated {want}")
        holes = _as_list(inner_hole_edges)
        others = sorted(len(other) for other in loops if other is not loop)
        if others != sorted(holes):
            problems.append(f"other boundary loops have {others} edges, stated {sorted(holes)}")
        facts["side_vertices"] = [
            [loop[(pos[corners[i]] + k) % len(loop)] for k in range(want[i])] for i in range(len(want))]
        if side_labels is not None and len(side_labels) != len(want):
            problems.append(f"{len(side_labels)} side labels for {len(want)} sides")
    else:
        holes = _as_list(inner_hole_edges)
        if lengths != sorted(want + holes):
            problems.append(f"boundary loops have {lengths} edges, stated {sorted(want + holes)}")
    rep.add("sides", not problems, "; ".join(problems) if problems else f"sides {want} match the boundary")


def _check_valences(rep: Report, facts: dict, roles: dict, irregular: dict, stated: dict | None) -> None:
    emb_hist = Counter(f"v{emb}" for (_, _, emb) in irregular.values())
    rep.facts["irregular_summary"] = dict(sorted(emb_hist.items()))
    if stated is None:
        rep.add("valences_interior", True, f"{len(irregular)} irregular vertex(es) "
              f"({', '.join(f'v{v}:{role}{d}/e{emb}' for v, (role, d, emb) in sorted(irregular.items())) or 'none'})",
              "note")
        return
    listed = {int(item["vertex"]): item for item in stated.get("irregular_vertices", [])}
    problems: list[str] = []
    int_irr = {v: t for v, t in irregular.items() if t[0] == "interior"}
    int_listed = {v: it for v, it in listed.items() if it.get("role") == "interior"}
    for v in sorted(set(int_irr) - set(int_listed)):
        problems.append(f"v{v} has interior degree {int_irr[v][1]} but is not listed")
    for v in sorted(set(int_listed) - set(int_irr)):
        problems.append(f"v{v} is listed as interior irregular but is {roles[v]} with degree {facts['degree'][v]}")
    for v in sorted(set(int_irr) & set(int_listed)):
        role, d, emb = int_irr[v]
        it = int_listed[v]
        if int(it.get("patch_degree", -1)) != d or int(it.get("embedded_valence", -1)) != emb:
            problems.append(f"v{v} degree {d} (embedded v{emb}), card says degree {it.get('patch_degree')} "
                            f"embedded v{it.get('embedded_valence')}")
    rep.add("valences_interior", not problems, "; ".join(problems) if problems else
            f"{len(int_irr)} interior irregular vertex(es) match the card")

    problems = []
    bnd_irr = {v: t for v, t in irregular.items() if t[0] != "interior"}
    bnd_listed = {v: it for v, it in listed.items() if it.get("role") != "interior"}
    for v in sorted(set(bnd_irr) - set(bnd_listed)):
        role, d, emb = bnd_irr[v]
        problems.append(f"v{v} is a {role} vertex with degree {d} (embedded v{emb}) but is not listed")
    for v in sorted(set(bnd_listed) - set(bnd_irr)):
        problems.append(f"v{v} is listed as {bnd_listed[v].get('role')} irregular but is {roles[v]} with "
                        f"degree {facts['degree'][v]}")
    for v in sorted(set(bnd_irr) & set(bnd_listed)):
        role, d, emb = bnd_irr[v]
        it = bnd_listed[v]
        if it.get("role") != role or int(it.get("patch_degree", -1)) != d or int(it.get("embedded_valence", -1)) != emb:
            problems.append(f"v{v} is {role} degree {d} embedded v{emb}, card says {it.get('role')} degree "
                            f"{it.get('patch_degree')} embedded v{it.get('embedded_valence')}")
    rep.add("valences_boundary", not problems, "; ".join(problems) if problems else
            f"{len(bnd_irr)} irregular boundary vertex(es) match the card")

    want = {str(k): int(v) for k, v in (stated.get("irregular_summary") or {}).items()}
    rep.add("valence_summary", want == dict(emb_hist),
            f"embedded histogram {dict(sorted(emb_hist.items()))} != stated {want}" if want != dict(emb_hist)
            else f"irregular_summary {want} matches")


def _check_counts(rep: Report, facts: dict, stated: dict | None) -> None:
    if stated is None:
        return
    problems = []
    for key, got in (("vertex_count", facts["n_vertices"]), ("edge_count", facts["n_edges"]),
                     ("face_count", facts["n_faces"]), ("quad_count", facts["quad_count"]),
                     ("euler_characteristic", facts["chi"]), ("boundary_edge_sum", facts["boundary_edge_sum"])):
        if key in stated and int(stated[key]) != got:
            problems.append(f"{key}: stated {stated[key]}, computed {got}")
    if "face_counts_by_arity" in stated:
        want = {str(k): int(v) for k, v in stated["face_counts_by_arity"].items()}
        got = {str(k): v for k, v in sorted(facts["arity"].items())}
        if want != got:
            problems.append(f"face_counts_by_arity: stated {want}, computed {got}")
    rep.add("counts", not problems, "; ".join(problems) if problems else
            f"V={facts['n_vertices']} E={facts['n_edges']} F={facts['n_faces']} chi={facts['chi']} "
            f"boundary={facts['boundary_edge_sum']} match the card")


def _check_laws(rep: Report, topo: Topo, faces, facts: dict, corners, pure_quad: bool, roles: dict) -> None:
    deg = topo.degree
    sum_int = sum(4 - deg[v] for v, role in roles.items() if role == "interior")
    sum_bnd = sum(3 - deg[v] for v, role in roles.items() if role != "interior")
    sum_face = sum(4 - len(f) for f in faces)
    chi = facts["chi"]
    facts["sum_int"] = sum_int
    facts["sum_bnd"] = sum_bnd
    facts["sum_face"] = sum_face
    rep.add("gauss_bonnet", sum_int + sum_bnd + sum_face == 4 * chi,
            f"sum_int(4-deg)={sum_int} + sum_bnd(3-deg)={sum_bnd} + sum_f(4-k)={sum_face} != 4*chi={4 * chi}"
            if sum_int + sum_bnd + sum_face != 4 * chi else
            f"sum_int(4-deg)={sum_int} + sum_bnd(3-deg)={sum_bnd} + sum_f(4-k)={sum_face} = 4*chi={4 * chi}")

    irregular: dict = facts["irregular"]
    budget = sum(4 - emb for (_, _, emb) in irregular.values())
    want = 4 * chi - len(corners) - sum_face
    rep.add("pole_budget", budget == want,
            f"sum over irregular vertices of (4 - embedded) = {budget} != 4*chi - N_corners - sum_f(4-k) = {want}"
            if budget != want else
            f"irregular budget {budget} = 4*chi - N_corners - sum_f(4-k) = {want}")

    n_odd = sum(1 for f in faces if len(f) % 2 == 1)
    bsum = facts["boundary_edge_sum"]
    problems = []
    if n_odd % 2 != bsum % 2:
        problems.append(f"{n_odd} odd-sided face(s) but boundary sum {bsum} (parities differ)")
    if pure_quad:
        if bsum % 2:
            problems.append(f"pure quad claimed but boundary sum {bsum} is odd")
        if n_odd:
            problems.append(f"pure quad claimed but {n_odd} odd-sided face(s)")
    rep.add("parity", not problems, "; ".join(problems) if problems else
            f"boundary sum {bsum}, {n_odd} odd-sided face(s)")

    bnd_irregular = sorted(v for v, (role, _, _) in irregular.items() if role != "interior")
    if bnd_irregular:
        rep.add("law_4_minus_N", True, f"not applicable as interior-only sum: {len(bnd_irregular)} boundary "
              f"vertex(es) are irregular (v{_fmt(bnd_irregular[:6])}); their embedded poles are balanced in "
              f"pole_budget (interior sum {sum_int}, boundary term {sum_bnd})", "note")
    else:
        want = 4 * chi - len(corners) - sum_face
        rep.add("law_4_minus_N", sum_int == want,
                f"sum_int(4-deg)={sum_int} != 4*chi - N_corners - sum_f(4-k) = {want}" if sum_int != want else
                (f"N-sided disc: sum_int(4-deg)={sum_int} = 4 - N = {4 - len(corners)}" if chi == 1 and not sum_face
                 else f"regular boundary: sum_int(4-deg)={sum_int} = 4*chi - N_corners - sum_f(4-k) = {want}"))


def _flat_corners(V: np.ndarray, faces, tol: float = 1e-9) -> list[int]:
    """Faces with a 180-degree corner (three consecutive collinear vertices).

    Such a face is a proper face topologically but geometrically a triangle with an extra vertex.  It is
    reported as a note, not a failure: the flat reference layouts of the kite reducers have it by design,
    because a pole sits on a straight boundary side.
    """
    P = np.hstack([V, np.zeros((len(V), 3 - V.shape[1]))]) if V.shape[1] < 3 else V
    out = []
    for fi, f in enumerate(faces):
        for i in range(len(f)):
            a, b, c = P[f[i - 1]], P[f[i]], P[f[(i + 1) % len(f)]]
            if np.linalg.norm(np.cross(b - a, c - b)) <= tol * np.linalg.norm(b - a) * np.linalg.norm(c - b):
                out.append(fi)
                break
    return out


def _note_flat_corners(rep: Report, V: np.ndarray, faces) -> None:
    flat = _flat_corners(V, faces)
    if flat:
        rep.add("flat_corners", True, f"{len(flat)} face(s) with a 180-degree corner (three collinear vertices): "
                 f"faces {_fmt(flat)}; proper faces topologically, triangles geometrically", "note")


def _check_geometry_2d(rep: Report, V: np.ndarray, topo: Topo, faces, loops, domain, corners) -> None:
    problems: list[str] = []
    areas = []
    for fi, f in enumerate(faces):
        a = _signed_area(V[f])
        areas.append(a)
        if a <= AREA_EPS:
            problems.append(f"face {fi} signed area {a:.6g}")
        n = len(f)
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if segments_touch(V[f[i]], V[f[(i + 1) % n]], V[f[j]], V[f[(j + 1) % n]]):
                    problems.append(f"face {fi} intersects itself (edges {i}-{i + 1} and {j}-{j + 1})")
    edges = sorted(topo.edge_half)
    crossing = 0
    for i, (a, b) in enumerate(edges):
        for (c, d) in edges[i + 1:]:
            if a in (c, d) or b in (c, d):
                continue
            if segments_touch(V[a], V[b], V[c], V[d]):
                crossing += 1
                if crossing <= 3:
                    problems.append(f"edges {a}-{b} and {c}-{d} cross or touch")
    if crossing > 3:
        problems.append(f"{crossing} crossing / touching edge pairs in total")
    tj = 0
    for v in range(topo.n_vertices):
        for (a, b) in edges:
            if v in (a, b):
                continue
            if _point_segment_distance(V[v], V[a], V[b]) < TJUNCTION_TOL:
                tj += 1
                if tj <= 3:
                    problems.append(f"vertex {v} lies on non-incident edge {a}-{b} (T-junction)")
    if tj > 3:
        problems.append(f"{tj} vertices on non-incident edges in total")
    for v in range(topo.n_vertices):
        w = np.argmax(np.all(V == V[v], axis=1))
        if int(w) != v:
            problems.append(f"vertices {w} and {v} share coordinates")
            break
    tiled = sum(areas)
    enclosed = sum(_signed_area(V[loop]) for loop in loops)
    if abs(tiled - enclosed) > 1e-9 * max(1.0, abs(enclosed)):
        problems.append(f"faces cover {tiled:.6f} but the boundary encloses {enclosed:.6f}")
    rep.add("geometry", not problems, "; ".join(problems[:8]) + _more(problems, 8) if problems else
            f"all {len(faces)} faces CCW (min area {min(areas):.4g}), no crossing, faces tile the boundary "
            f"({tiled:.4f})")
    _note_flat_corners(rep, V, faces)
    if domain is not None:
        _check_domain(rep, V, topo, loops, domain, corners)


def _check_domain(rep: Report, V: np.ndarray, topo: Topo, loops, domain: str, corners) -> None:
    outer = loops[0]
    if corners:
        owners = [loop for loop in loops if set(corners) <= set(loop)]
        if owners:
            outer = owners[0]
    holes = [loop for loop in loops if loop is not outer]
    outer_pts = V[outer]
    interior = [v for v in range(topo.n_vertices) if v not in topo.bnd_verts]
    problems: list[str] = []

    def on_outline(pts, label):
        far = [i for i, p in enumerate(pts) if _outline_distance(p, outline) > DOMAIN_TOL]
        if far:
            problems.append(f"{label} {_fmt(far[:4])} not on the {domain} outline")

    def strictly_inside(pts, label):
        out = [i for i, p in enumerate(pts) if _outline_distance(p, outline) <= DOMAIN_TOL
               or not _inside_polygon(p, outline)]
        if out:
            problems.append(f"{label} {_fmt(out[:4])} not strictly inside the {domain}")

    outline = None
    if domain == "unit_square" or domain == "annulus_in_unit_square":
        outline = SQUARE
        corner_pts = V[corners] if corners else np.zeros((0, 2))
        is_square_corner = [any(np.linalg.norm(p - q) <= DOMAIN_TOL for q in SQUARE) for p in corner_pts]
        if len(corners) != 4 or not all(is_square_corner) or not _cyclic_order(corner_pts, SQUARE):
            problems.append(f"corners {_fmt(corners)} are not the 4 unit-square corners in CCW order")
        on_outline(outer_pts, "boundary vertices " + _fmt(outer))
        sides = rep.facts.get("side_vertices") or []
        if len(sides) == 4:
            for i, side in enumerate(sides):
                a, b = SQUARE[i], SQUARE[(i + 1) % 4]
                off = [v for v in side if _point_segment_distance(V[v], a, b) > DOMAIN_TOL]
                if off:
                    problems.append(f"side {i} is not on square edge {i}: vertices {_fmt(off[:4])}")
        for hole in holes:
            strictly_inside(V[hole], "hole vertices " + _fmt(hole))
    elif domain == "l_polygon":
        outline = L_POLYGON
        on_outline(outer_pts, "boundary vertices " + _fmt(outer))
        convex = {(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 1.0)}
        for c in corners:
            if not any(np.linalg.norm(V[c] - np.array(q)) <= DOMAIN_TOL for q in convex):
                problems.append(f"listed corner v{c} {V[c].tolist()} is not a convex corner of the L-shape")
    elif domain in POLYGON_DOMAINS:
        corner_pts = V[corners]
        if POLYGON_DOMAINS[domain] is not None and len(corners) != POLYGON_DOMAINS[domain]:
            problems.append(f"{domain} has {len(corners)} listed corners")
        if len(corners) >= 3:
            if not _cyclic_order(corner_pts, corner_pts):
                problems.append("listed corners are not in CCW boundary order")
            sides = [float(np.linalg.norm(corner_pts[i] - corner_pts[(i + 1) % len(corner_pts)]))
                     for i in range(len(corner_pts))]
            angles = [_interior_angle(corner_pts, i) for i in range(len(corner_pts))]
            if max(sides) - min(sides) > DOMAIN_TOL:
                problems.append(f"{domain} corners have side lengths {[round(s, 4) for s in sides]}: not regular")
            if max(angles) - min(angles) > math.radians(0.5):
                problems.append(f"{domain} corners have interior angles {[round(math.degrees(a), 2) for a in angles]}"
                                " degrees: not regular")
            outline = corner_pts
            on_outline(outer_pts, "boundary vertices " + _fmt(outer))
    elif domain == "unit_disk":
        centre = outer_pts.mean(axis=0)
        radii = np.linalg.norm(outer_pts - centre, axis=1)
        if np.linalg.norm(centre - np.array([0.5, 0.5])) > DOMAIN_TOL:
            problems.append(f"rim centre {centre.tolist()} is not (0.5, 0.5)")
        off = [int(outer[i]) for i, r in enumerate(radii) if abs(r - radii.mean()) > DOMAIN_TOL]
        if off:
            problems.append(f"rim vertices {_fmt(off[:4])} are not on one circle")
        inside = [v for v in interior if np.linalg.norm(V[v] - centre) >= radii.mean() - DOMAIN_TOL]
        if inside:
            problems.append(f"interior vertices {_fmt(inside[:4])} are not inside the rim")
    elif domain == "unit_digon":
        if len(corners) != 2 or len(loops) != 1:
            problems.append(f"digon needs 2 corners on 1 loop, found {len(corners)} corners, {len(loops)} loops")
        low, high = V.min(axis=0), V.max(axis=0)
        if np.any(low < -DOMAIN_TOL) or np.any(high > 1.0 + DOMAIN_TOL):
            problems.append(f"coordinates outside the unit square: min {low.tolist()} max {high.tolist()}")
    else:
        rep.add("domain", True, f"no 2D outline defined for domain '{domain}': containment not checked", "note")
        return
    if outline is not None and domain != "unit_disk":
        strictly_inside(V[interior], "interior vertices " + _fmt(interior[:6]))
        if domain == "annulus_in_unit_square":
            for hole in holes:
                outside = [v for v in interior if _inside_polygon(V[v], V[hole])]
                if outside:
                    problems.append(f"interior vertices {_fmt(outside[:4])} lie inside the hole")
    rep.add("domain", not problems, "; ".join(problems[:6]) + _more(problems, 6) if problems else
            f"embedding matches domain '{domain}'")


def _check_domain_3d(rep: Report, V: np.ndarray, domain: str | None) -> None:
    """Every vertex lies on the surface of the named 3D domain (never strictly inside its solid)."""
    problems: list[str] = []
    if domain == "cube_corner_3d":
        lo, hi = V.min(axis=1), V.max(axis=1)
        bad = [v for v in range(len(V)) if lo[v] < -DOMAIN_TOL or hi[v] > 1.0 + DOMAIN_TOL
               or np.min(np.minimum(np.abs(V[v]), np.abs(1.0 - V[v]))) > DOMAIN_TOL]
        if bad:
            problems.append(f"vertices {_fmt(bad[:4])} are not on the unit cube's surface")
    elif domain == "cube_dome_3d":
        radius = np.linalg.norm(V, axis=1)
        bad = [int(v) for v in np.flatnonzero(np.abs(radius - 1.0) > DOMAIN_TOL)]
        if bad:
            problems.append(f"vertices {_fmt(bad[:4])} are not on the unit sphere")
    elif domain == "cylinder_sleeve_3d":
        radius = np.hypot(V[:, 0], V[:, 1])
        bad = [int(v) for v in np.flatnonzero(np.abs(radius - 0.5) > DOMAIN_TOL)]
        if bad:
            problems.append(f"vertices {_fmt(bad[:4])} are not on the radius-0.5 cylinder around the z axis")
    elif domain == "t_pipe_3d":
        # a T: junction cube [-1,1]^3 with one square arm in +x, one in -x, one in +z (three 8-edge openings)
        boxes = [(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), (1.0, 2.0, -1.0, 1.0, -1.0, 1.0),
                 (-2.0, -1.0, -1.0, 1.0, -1.0, 1.0), (-1.0, 1.0, -1.0, 1.0, 1.0, 2.0)]
        bad = []
        for v in range(len(V)):
            on = False
            for (x0, x1, y0, y1, z0, z1) in boxes:
                lo = np.array([x0, y0, z0]) + DOMAIN_TOL
                hi = np.array([x1, y1, z1]) - DOMAIN_TOL
                if np.all(V[v] > lo) and np.all(V[v] < hi):
                    on = None  # strictly inside one box of the solid
                    break
                face = np.minimum(V[v] - np.array([x0, y0, z0]), np.array([x1, y1, z1]) - V[v])
                if np.all(V[v] >= lo - DOMAIN_TOL) and np.all(V[v] <= hi + DOMAIN_TOL) and face.min() <= DOMAIN_TOL:
                    on = True
            if on is not True:
                bad.append(v)
        if bad:
            problems.append(f"vertices {_fmt(bad[:4])} are not on the T-pipe surface (junction cube + 3 square arms)")
    elif domain == "folded_strip_3d":
        bad = [v for v in range(len(V)) if not (-DOMAIN_TOL <= V[v, 1] <= 1.0 + DOMAIN_TOL
                or -DOMAIN_TOL <= V[v, 0] <= 1.0 + DOMAIN_TOL or -DOMAIN_TOL <= V[v, 2] <= 1.0 + DOMAIN_TOL)]
        if bad:
            problems.append(f"vertices {_fmt(bad[:4])} leave the unit cube")
    elif domain is not None:
        rep.add("domain", True, f"no 3D surface defined for domain '{domain}': containment not checked", "note")
        return
    rep.add("domain", not problems, "; ".join(problems[:6]) + _more(problems, 6) if problems else
            f"every vertex lies on the surface of domain '{domain}'")


def _cyclic_order(pts: np.ndarray, ref: np.ndarray) -> bool:
    """True when each point of `pts` is a distinct point of `ref`, met in cyclic order along `ref`."""
    if len(pts) != len(ref):
        return False
    idx = []
    for p in pts:
        hits = [i for i, q in enumerate(ref) if np.linalg.norm(p - q) <= DOMAIN_TOL]
        if len(hits) != 1:
            return False
        idx.append(hits[0])
    return len(set(idx)) == len(idx) and cyclic_increasing(idx)


def _interior_angle(pts: np.ndarray, i: int) -> float:
    n = len(pts)
    a = pts[i] - pts[(i - 1) % n]
    b = pts[(i + 1) % n] - pts[i]
    return float(math.atan2(_turn(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]), float(np.dot(a, b))))


def _check_geometry_3d(rep: Report, V: np.ndarray, faces, loops, domain: str | None) -> None:
    problems: list[str] = []
    thin = domain in THIN_SHEET_DOMAINS
    warp = 0.0
    volume = 0.0
    for fi, f in enumerate(faces):
        pts = V[f]
        normal = _newell_normal(pts)
        norm = float(np.linalg.norm(normal))
        if norm <= AREA_EPS:
            problems.append(f"face {fi} has zero area")
            continue
        n_hat = normal / norm
        centre = pts.mean(axis=0)
        warp = max(warp, float(np.max(np.abs((pts - centre) @ n_hat))))
        e1 = pts[0] - centre
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(n_hat, e1)
        flat = np.stack([(pts - centre) @ e1, (pts - centre) @ e2], axis=1)
        turns = [_turn(flat[i], flat[(i + 1) % len(f)], flat[(i + 2) % len(f)]) for i in range(len(f))]
        if min(turns) <= AREA_EPS:
            problems.append(f"face {fi} is not convex in its own plane")
        for i in range(1, len(f) - 1):
            volume += float(np.dot(pts[0], np.cross(pts[i], pts[i + 1]))) / 6.0
    for loop in loops:
        pts = V[loop]
        for i in range(1, len(loop) - 1):
            volume += float(np.dot(pts[0], np.cross(pts[i], pts[i + 1]))) / 6.0
    for v in range(V.shape[0]):
        if int(np.argmax(np.all(V == V[v], axis=1))) != v:
            problems.append(f"vertices {_fmt(np.flatnonzero(np.all(V == V[v], axis=1)))} share coordinates")
            break
    if thin:
        rep.add("geometry", not problems, "; ".join(problems[:8]) + _more(problems, 8) if problems else
                f"all {len(faces)} faces convex in their own plane (max warp {warp:.4f})")
        rep.add("orientation_sign", True, f"'{domain}' is a zero-thickness sheet: it has no outside, so the winding "
              f"is checked for consistency only (capped volume {volume:.4f} is not judged)", "note")
    else:
        if volume <= AREA_EPS:
            problems.append(f"patch faces inward or is flat: capped signed volume {volume:.6g}")
        rep.add("geometry", not problems, "; ".join(problems[:8]) + _more(problems, 8) if problems else
                f"all {len(faces)} faces convex in their own plane, outward (capped volume {volume:.4f}, "
                f"max warp {warp:.4f})")
    _note_flat_corners(rep, V, faces)
    _check_domain_3d(rep, V, domain)


# ----------------------------------------------------------------------------- rule cards

def check_pattern(pattern: dict, rule_id: str = "pattern") -> Report:
    """Check one `exact_pattern` object of a rule card."""
    rep = check_mesh(
        pattern["vertices"], pattern["faces"],
        pure_quad=bool(pattern.get("pure_quad", True)),
        boundary_sides=pattern.get("boundary_sides"),
        corners=pattern.get("corners", []),
        boundary_loops=pattern.get("boundary_loops"),
        coord_dim=pattern.get("coord_dim"),
        domain=pattern.get("domain"),
        inner_hole_edges=pattern.get("inner_hole_edges"),
        stated=pattern,
    )
    rep.rule_id = rule_id
    return rep


def check_rule(rule: dict) -> Report:
    pattern = rule.get("exact_pattern")
    if not pattern:
        rep = Report(rule["id"])
        rep.skip(["all"], "no exact pattern (non-combinatorial rule)")
        return rep
    return check_pattern(pattern, rule["id"])


def load_rules(path: str | Path = RULES_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Machine-check the exact quad patterns of the rule cards.")
    parser.add_argument("--rules", nargs="*", default=None, help="only these rule ids")
    parser.add_argument("--rules-path", default=str(RULES_PATH), help="topology_rules.json to read")
    parser.add_argument("--verbose", action="store_true", help="print every check with its numbers")
    parser.add_argument("--fails", action="store_true", help="print only cards that fail or are exact:false")
    parser.add_argument("--json", default=None, help="write the full report to this file")
    args = parser.parse_args(argv)

    rules = load_rules(args.rules_path)["rules"]
    if args.rules:
        # fail closed: a typo in --rules must not report success by checking nothing
        unknown = [rid for rid in args.rules if rid not in {rule["id"] for rule in rules}]
        if unknown:
            print(f"unknown rule id(s): {', '.join(unknown)} (--rules takes space-separated ids)", file=sys.stderr)
            return 2
    bad = 0
    out = []
    for rule in rules:
        if args.rules and rule["id"] not in args.rules:
            continue
        rep = check_rule(rule)
        known_bad = rule.get("exact") is False and not rep.ok
        if not rep.ok:
            bad += 0 if known_bad else 1
        if args.fails and rep.ok:
            continue
        prefix = f"KNOWN-BAD (exact:false) " if known_bad else ""
        print(f"{rule['id']:34s} {prefix}{rep.line(False)}")
        if args.verbose:
            for c in rep.checks:
                print(f"{'':34s}   {c.name:18s} {'ok' if c.ok else 'XX'} {c.detail}")
        out.append(rep.to_dict())
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
