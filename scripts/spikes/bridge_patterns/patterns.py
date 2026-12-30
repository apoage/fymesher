"""Small pattern library over the exact quad rule cards of recipes/tree/topology_rules.json (lane GLM-V1).

    from patterns import instantiate, check_instance, load_patterns

    load_patterns()                              # {rule_id: card} for the cards that carry an exact pattern
    mesh = instantiate("RED_3_TO_1_UTURN")        # the stored instance of a card (any card with a pattern)
    mesh = instantiate("RED_3_TO_1_UTURN", k=3)   # any member of a parametric family
    mesh = instantiate("FILL_CYL_CAP_GRID", (3, 2))
    vertices, quads, boundary_sides = mesh        # unpacks as the 3-tuple; mesh.corners says where sides start
    assert check_instance(mesh).ok                # the same checker as for the cards (check_patterns.check_mesh)

Parametric families. Every family reproduces its card's stored instance at the stored parameters: same
vertex order, same faces. The coordinates are the card's own layout extended to the general case (2D unit
square / disk, 3D unit sphere); they are a valid embedding for every parameter but are not optimised.

  family            rule id (stored parameters)                 parameter   boundary sides        faces     poles
  uturn_reducer     RED_3_TO_1_UTURN (k=1), RED_4_TO_2_UTURN   k >= 1      [k, 1, k+2, 1]        2k + 2    2 v3, 2 v5
                    (k=2), RED_5_TO_3_UTURN (k=3)
  double_uturn      RED_5_TO_1_DOUBLE_UTURN (x=1)              x >= 1      [1, 1, 2x+3, 1]       3x + 4    2 v3, 2 v5
  half_cascade      RED_4_TO_2_KITE (m=1),                     m >= 1      [2m, 1, 4m, 1]        3m        m v3, m v5
                    DENS_STAGGERED_HALF_CASCADE (m=2)
  grid_cap          FILL_CYL_CAP_GRID (m=2, n=2)               m, n >= 1   [2(m+n)]               m*n       4 v3
  inset_grid_cap    FILL_CYL_CAP_INSET_GRID (m=2, n=2)         m, n >= 1   [2(m+n)]               2(m+n)+m*n  4 v3
  dome_cap          FILL_DOME_QUADSPHERE (m=2)                 m >= 1      [4m] (3D)             4m + m*m  4 v3
  hole_in_grid      FILL_HOLE_FLAT_GRID (r=1),                 r >= 1      [4, 4, 4, 4] + hole 8  12 + 8r   4 v5
                    JOINT_ORBITAL_CONCENTRIC_LOOPS (r=2)
  ngon_fill         FILL_TRI_3QUAD (q=1, n=3),                 q >= 1      [2q]*n                n*q*q     1 v(n)
                    FILL_PENT_5QUAD (q=1, n=5)
  digon_fill        FILL_DIGON_2_SIDED (k=3)                   k >= 3      [k, k]                 2k - 2    2 v3

A single integer is passed to the family's first parameter (grids: m = n). Named parameters also work:
instantiate("FILL_CYL_CAP_GRID", m=3, n=2). For the n-gon fills `n` is fixed by the card; pass q.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
import numpy as np

import check_patterns as cp

RULES_PATH = cp.RULES_PATH
DISK_CENTRE = np.array([0.5, 0.5])
INSET_SCALE = 0.68          # inner ring radius / rim radius (as in FILL_CYL_CAP_INSET_GRID)
HOLE_RING_RATIO = 0.16 / 0.22  # radius ratio of consecutive rings around a grid hole (as in JOINT_ORBITAL_...)
HOLE_RING_RADIUS = 0.22


class Mesh:
    """One instantiated pattern.

    Iterates over exactly (vertices, quads, boundary_sides), so `vertices, quads, sides = instantiate(...)`
    gives the 3-tuple; everything else is an attribute.
    """
    MAIN = ("vertices", "quads", "boundary_sides")

    vertices: np.ndarray                    # (n, 2|3) float
    quads: np.ndarray | list                # (f, 4) int for families; a list of int tuples for mixed-arity cards
    boundary_sides: list[int]               # edge count per side, in `corners` order (whole loops when no corners)
    corners: tuple[int, ...]                # first vertex of every side; empty when the boundary has no corners
    boundary_loops: int
    coord_dim: int
    domain: str | None
    inner_hole_edges: int | None
    rule_id: str | None
    params: tuple[int, ...] | None

    def __init__(self, vertices, quads, boundary_sides, corners=(), boundary_loops: int = 1, coord_dim: int = 2,
                 domain: str | None = None, inner_hole_edges: int | None = None, rule_id: str | None = None,
                 params: tuple[int, ...] | None = None) -> None:
        self.vertices, self.quads, self.boundary_sides = vertices, quads, boundary_sides
        self.corners = tuple(corners)
        self.boundary_loops, self.coord_dim, self.domain = boundary_loops, coord_dim, domain
        self.inner_hole_edges, self.rule_id, self.params = inner_hole_edges, rule_id, params

    def _with(self, **changes) -> "Mesh":
        """A copy with some attributes replaced."""
        fields = {name: getattr(self, name) for name in (*self.MAIN, "corners", "boundary_loops", "coord_dim",
                                                          "domain", "inner_hole_edges", "rule_id", "params")}
        fields.update(changes)
        return Mesh(**fields)

    def __iter__(self):
        return iter((self.vertices, self.quads, self.boundary_sides))

    def __len__(self) -> int:
        return len(self.MAIN)

    def __getitem__(self, index):
        return (self.vertices, self.quads, self.boundary_sides)[index]

    def __eq__(self, other) -> bool:
        if not isinstance(other, Mesh):
            return NotImplemented
        mine, theirs = tuple(self), tuple(other)
        same_quads = ([tuple(f) for f in mine[1]] == [tuple(f) for f in theirs[1]])
        return bool(np.array_equal(mine[0], theirs[0]) and same_quads and mine[2] == theirs[2]
                    and self.corners == other.corners)

    def __repr__(self) -> str:
        return (f"Mesh(rule_id={self.rule_id!r}, params={self.params!r}, {len(self.vertices)} vertices, "
                f"{len(self.quads)} faces, boundary_sides={self.boundary_sides}, corners={self.corners})")


def check_instance(mesh: Mesh) -> cp.Report:
    """Run the card checker on an instantiated mesh with the claims the family makes about it."""
    faces = mesh.quads.tolist() if isinstance(mesh.quads, np.ndarray) else list(mesh.quads)
    pure_quad = not faces or all(len(f) == 4 for f in faces)
    return cp.check_mesh(
        mesh.vertices, faces, pure_quad=pure_quad, boundary_sides=list(mesh.boundary_sides),
        corners=mesh.corners, boundary_loops=mesh.boundary_loops, coord_dim=mesh.coord_dim,
        domain=mesh.domain, inner_hole_edges=mesh.inner_hole_edges)


def load_patterns(path: str | Path = RULES_PATH) -> dict[str, dict]:
    """The rule cards that carry an exact pattern, keyed by id, in file order."""
    with open(path, encoding="utf-8") as fh:
        rules = cp.json.load(fh)["rules"]
    return {rule["id"]: rule for rule in rules if rule.get("exact_pattern")}


def _at_least(value: int, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _mesh(vertices, faces, sides, corners=(), **claims) -> Mesh:
    faces = [tuple(int(v) for v in f) for f in faces]
    regular = all(len(f) == len(faces[0]) for f in faces)
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64) if regular else faces,
                [int(s) for s in sides], tuple(int(c) for c in corners), **claims)


# ----------------------------------------------------------------------------- reducers

def uturn_reducer(k: int) -> Mesh:
    """Symmetric (k+2)-to-k U-turn: k edges leave at the bottom, k+2 arrive at the top."""
    k = _at_least(k, 1, "k")
    bottom = [(i / k, 0.0) for i in range(k + 1)]
    top = [(0.0, 1.0)] + [((i + 1) / (k + 2), 1.0) for i in range(k + 1)] + [(1.0, 1.0)]
    row = [((i + 1) / (k + 2), 0.45) for i in range(k + 1)]
    b = lambda i: i
    t = lambda i: k + 2 + i
    r = lambda i: 2 * k + 4 + i
    tl, tr = k + 1, 2 * k + 3
    faces = [(b(0), r(0), t(0), tl), (b(k), tr, t(k), r(k))]
    faces += [(r(i), r(i + 1), t(i + 1), t(i)) for i in range(k)]
    faces += [(b(i), b(i + 1), r(i + 1), r(i)) for i in range(k)]
    return _mesh(bottom + top + row, faces, [k, 1, k + 2, 1], (0, k, tr, tl), domain="unit_square")


def double_uturn(x: int) -> Mesh:
    """x nested 5-to-3 half-steps around one 3-to-1 U-turn: [1, 1, 2x+3, 1], always 2 v3 + 2 v5."""
    x = _at_least(x, 1, "x")
    verts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    verts += [((i + 1) / (2 * x + 3), 1.0) for i in range(2 * x + 2)] + [(1.0, 1.0)]
    tl, tr = 2, 2 * x + 5
    t = lambda i: 3 + i                    # 2x + 2 interior top vertices
    left = lambda j: 2 * x + 6 + 2 * j
    right = lambda j: 2 * x + 7 + 2 * j
    for j in range(x + 1):
        shift = 0.15 * j / x
        verts += [(0.25 + shift, 0.35 + 0.3 * j / x), (0.75 - shift, 0.35 + 0.3 * j / x)]
    faces = []
    for j in range(x):
        bl, br = (0, 1) if j == 0 else (left(j - 1), right(j - 1))
        faces += [(bl, left(j), t(j), t(j - 1) if j else tl),
                  (br, tr if j == 0 else t(2 * x + 2 - j), t(2 * x + 1 - j), right(j)),
                  (bl, br, right(j), left(j))]
    faces += [(left(x - 1), left(x), t(x), t(x - 1)),
              (right(x - 1), t(x + 2), t(x + 1), right(x)),
              (left(x - 1), right(x - 1), right(x), left(x)),
              (left(x), right(x), t(x + 1), t(x))]
    return _mesh(verts, faces, [1, 1, 2 * x + 3, 1], (0, 1, tr, tl), domain="unit_square")


def half_cascade(m: int) -> Mesh:
    """m kite steps side by side across one quad row: 4m top edges down to 2m bottom edges, m 3-5 pole pairs."""
    m = _at_least(m, 1, "m")
    verts = [(i / (2 * m), 0.0) for i in range(2 * m + 1)]
    verts += [(0.0, 1.0)] + [((j + 1) / (4 * m), 1.0) for j in range(4 * m - 1)] + [(1.0, 1.0)]
    tl, tr = 2 * m + 1, 6 * m + 1
    t = lambda j: 2 * m + 2 + j
    top = lambda j: tr if j == 4 * m - 1 else t(j)
    faces = []
    for i in range(m):
        a = 4 * i
        faces += [(2 * i, 2 * i + 1, t(a), tl if i == 0 else t(a - 1)),
                  (2 * i + 1, top(a + 2), t(a + 1), t(a)),
                  (2 * i + 1, 2 * i + 2, top(a + 3), top(a + 2))]
    return _mesh(verts, faces, [2 * m, 1, 4 * m, 1], (0, 2 * m, tr, tl), domain="unit_square")


# ----------------------------------------------------------------------------- grids on a disk

def _grid_index(m: int, n: int) -> dict[tuple[int, int], int]:
    """Vertex index of grid point (i, j): the rim first (CCW, from the east side), then the interior row by row."""
    order = [(m, j) for j in range(1, n)] + [(m, n)]
    order += [(i, n) for i in range(m - 1, 0, -1)] + [(0, n)]
    order += [(0, j) for j in range(n - 1, 0, -1)] + [(0, 0)]
    order += [(i, 0) for i in range(1, m)] + [(m, 0)]
    order += [(i, j) for j in range(1, n) for i in range(1, m)]
    return {point: index for index, point in enumerate(order)}


def _to_disk(point, scale: float = 1.0) -> list[float]:
    """Radial image of a point of the unit square: concentric squares become concentric circles (rim radius 0.5).

    Every ray from the centre is stretched onto the radius, so the map is a homeomorphism of the square onto
    the disk: a grid stays non-overlapping and every face keeps its orientation.
    """
    d = scale * (np.asarray(point, dtype=float) - DISK_CENTRE)
    length = float(np.linalg.norm(d))
    if length == 0.0:
        return DISK_CENTRE.tolist()
    return (DISK_CENTRE + d * (max(abs(d[0]), abs(d[1])) / length)).tolist()


def grid_cap(m: int, n: int) -> Mesh:
    """m x n quad grid inside a 2(m+n)-edge loop (the cap of a cylinder with that many segments)."""
    m, n = _at_least(m, 1, "m"), _at_least(n, 1, "n")
    index = _grid_index(m, n)
    verts = [_to_disk((i / m, j / n)) for i, j in index]
    faces = [(index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)], index[(i, j)])
             for j in range(n - 1, -1, -1) for i in range(m - 1, -1, -1)]
    return _mesh(verts, faces, [2 * (m + n)], domain="unit_disk")


def inset_grid_cap(m: int, n: int) -> Mesh:
    """One concentric quad ring plus the m x n grid: 2(m+n) ring quads + m*n grid quads."""
    m, n = _at_least(m, 1, "m"), _at_least(n, 1, "n")
    cap = grid_cap(m, n)
    ring = 2 * (m + n)
    inner = [DISK_CENTRE + INSET_SCALE * (p - DISK_CENTRE) for p in cap.vertices]   # scaled copy of the cap
    faces = [(i, (i + 1) % ring, ring + (i + 1) % ring, ring + i) for i in range(ring)]
    faces += [tuple(ring + v for v in f) for f in cap.quads.tolist()]
    outer = [p.tolist() for p in cap.vertices[:ring]]
    return _mesh(outer + [p.tolist() for p in inner], faces, [2 * (m + n)], domain="unit_disk")


def dome_cap(m: int) -> Mesh:
    """Cube-projected hemisphere: 4m rim vertices on the equator, one ring, an m x m crown with the apex."""
    m = _at_least(m, 1, "m")
    cap = grid_cap(m, m)
    ring = 4 * m
    outer = [DISK_CENTRE + INSET_SCALE * (p - DISK_CENTRE) for p in cap.vertices]
    flat = [p.tolist() for p in cap.vertices[:ring]] + [p.tolist() for p in outer]

    def to_sphere(point) -> list[float]:
        d = np.asarray(point, dtype=float) - DISK_CENTRE
        rho = 2.0 * float(np.linalg.norm(d))          # 0 at the axis, 1 on the rim
        azimuth = math.atan2(d[1], d[0])
        polar = 0.5 * math.pi * rho
        return [math.sin(polar) * math.cos(azimuth), math.sin(polar) * math.sin(azimuth), math.cos(polar)]

    faces = [(i, (i + 1) % ring, ring + (i + 1) % ring, ring + i) for i in range(ring)]
    faces += [tuple(ring + v for v in f) for f in cap.quads.tolist()]
    return _mesh([to_sphere(p) for p in flat], faces, [4 * m], coord_dim=3, domain="cube_dome_3d")


# ----------------------------------------------------------------------------- n-gon fills

_NGON_PLACEMENT = {3: ((0.5, 0.5 / math.sqrt(3)), 1.0 / math.sqrt(3), 210.0),
                   5: ((0.5, 0.5), 0.5, 270.0)}   # centre, circumradius, angle of corner 0 in degrees


def ngon_fill(n: int, q: int) -> Mesh:
    """Regular n-gon with 2q edges per side around one n-valent centre: n wedges, each a q x q grid block."""
    n, q = _at_least(n, 3, "n"), _at_least(q, 1, "q")
    centre, radius, start = _NGON_PLACEMENT.get(n, ((0.5, 0.5), 0.5, 270.0))
    corner = [np.array(centre) + radius * np.array([math.cos(math.radians(start + 360.0 * i / n)),
                                                    math.sin(math.radians(start + 360.0 * i / n))])
              for i in range(n)]
    middle = [(corner[i] + corner[(i + 1) % n]) / 2.0 for i in range(n)]
    centre = np.array(centre)
    index: dict[tuple, int] = {}
    verts: list[list[float]] = []

    def key(i: int, a: int, b: int) -> tuple:
        """Wedge i is the q x q block O, middle[i-1], corner[i], middle[i] in (a, b) in [0, q]^2; its left side
        (a = 0) is the next wedge's bottom side (b = 0)."""
        if a == 0:
            return "pole" if b == 0 else ((i + 1) % n, b, 0)
        return (i, a, b)

    def add(k: tuple, position) -> int:
        index[k] = len(verts)
        verts.append([float(position[0]), float(position[1])])
        return index[k]

    def position(i: int, a: int, b: int):
        u, v = a / q, b / q
        return ((1 - u) * (1 - v) * centre + u * (1 - v) * middle[i - 1] + u * v * corner[i]
                + (1 - u) * v * middle[i])

    # boundary: corner, then the first half of the side (wedge i), the side midpoint, the second half (wedge i+1)
    for i in range(n):
        add(key(i, q, q), corner[i])
        for a in range(q - 1, 0, -1):
            add(key(i, a, q), position(i, a, q))
        add(key(i, 0, q), middle[i])
        nxt = (i + 1) % n
        for b in range(q - 1, 0, -1):
            add(key(nxt, q, b), position(nxt, q, b))
    add("pole", centre)
    for i in range(n):                       # the rest of the interior, wedge by wedge
        for a in range(q):
            for b in range(q):
                if key(i, a, b) not in index:
                    add(key(i, a, b), position(i, a, b))
    faces = []
    for i in range(n):
        for a in range(q):
            for b in range(q):
                quad = [index[key(i, a, b)], index[key(i, a + 1, b)], index[key(i, a + 1, b + 1)],
                        index[key(i, a, b + 1)]]
                start_at = quad.index(min(quad))
                faces.append(quad[start_at:] + quad[:start_at])
    return _mesh(verts, faces, [2 * q] * n, tuple(index[key(i, q, q)] for i in range(n)),
                 domain={3: "regular_triangle", 5: "regular_pentagon"}.get(n, "regular_ngon"))


def digon_fill(k: int) -> Mesh:
    """Two-sided lens with k edges per arc: 2 v3, no v2 doublet (k = 3 is the card's instance)."""
    k = _at_least(k, 3, "k")
    depth, half = 0.38, 0.5
    axis = (half * half - depth * depth) / (2.0 * depth)      # circle centre offset for an arc of depth `depth`
    radius = axis + depth

    def arc(x: float, sign: float) -> list[float]:
        """Point of the lower (sign = -1) or upper (sign = +1) arc at abscissa x."""
        depth_here = axis - math.sqrt(max(radius * radius - (x - 0.5) ** 2, 0.0))   # <= 0
        return [x, 0.5 - sign * depth_here]

    def shift(j: int) -> float:
        return 0.05 / k if (j + 1) / k < 0.5 else -0.05 / k if (j + 1) / k > 0.5 else 0.05 / k

    b = lambda i: i
    t = lambda j: k + j                # j = 1 .. k-1, counted from the right corner
    r = lambda j: 2 * k + j            # j = 0 .. k-2
    verts = [arc(i / k, -1.0) for i in range(k + 1)]
    verts += [arc(1.0 - j / k, 1.0) for j in range(1, k)]
    verts += [[(j + 1) / k + shift(j), 0.5] for j in range(k - 1)]
    x = lambda j: t(k - 1) if j < 0 else t(1) if j == k - 1 else r(j)
    faces = [(b(i), b(i + 1), x(i), x(i - 1)) for i in range(k)]
    faces += [(r(j), r(j + 1), t(k - 2 - j), t(k - 1 - j)) for j in range(k - 2)]
    return _mesh(verts, faces, [k, k], (0, k), domain="unit_digon")


# ----------------------------------------------------------------------------- hole in a grid

_HOLE_ANGLES = (225.0, 270.0, 315.0, 0.0, 45.0, 90.0, 135.0, 180.0)


def hole_in_grid(r: int) -> Mesh:
    """4 x 4 unit-square grid with an 8-gon hole in the middle and r quad rings around it: 4 v5."""
    r = _at_least(r, 1, "r")
    grid = lambda i, j: 5 * j + i - (1 if 5 * j + i > 12 else 0)      # 5 x 5 points, the centre removed
    verts = [[i / 4, j / 4] for j in range(5) for i in range(5) if (i, j) != (2, 2)]
    faces = [(grid(i, j), grid(i + 1, j), grid(i + 1, j + 1), grid(i, j + 1))
             for j in range(4) for i in range(4) if not (i in (1, 2) and j in (1, 2))]
    inner = [grid(1, 1), grid(2, 1), grid(3, 1), grid(3, 2), grid(3, 3), grid(2, 3), grid(1, 3), grid(1, 2)]
    for k in range(r):
        rho = HOLE_RING_RADIUS * HOLE_RING_RATIO ** k
        verts += [[0.5 + rho * math.cos(math.radians(a)), 0.5 + rho * math.sin(math.radians(a))]
                  for a in _HOLE_ANGLES]
    for k in range(r):
        ring = 24 + 8 * k
        source = inner if k == 0 else list(range(ring - 8, ring))
        faces += [(source[i], source[(i + 1) % 8], ring + (i + 1) % 8, ring + i) for i in range(8)]
    return _mesh(verts, faces, [4, 4, 4, 4], (grid(0, 0), grid(4, 0), grid(4, 4), grid(0, 4)),
                 boundary_loops=2, domain="annulus_in_unit_square", inner_hole_edges=8)


# ----------------------------------------------------------------------------- families and instantiate

@dataclass(frozen=True)
class Family:
    name: str
    params: tuple[str, ...]
    stored: dict[str, tuple[int, ...]]      # rule id -> parameter values of the card's stored instance
    build: Callable[..., Mesh]
    minimum: int


FAMILIES: dict[str, Family] = {
    "uturn_reducer": Family("uturn_reducer", ("k",), {"RED_3_TO_1_UTURN": (1,), "RED_4_TO_2_UTURN": (2,),
                                                      "RED_5_TO_3_UTURN": (3,)}, uturn_reducer, 1),
    "double_uturn": Family("double_uturn", ("x",), {"RED_5_TO_1_DOUBLE_UTURN": (1,)}, double_uturn, 1),
    "half_cascade": Family("half_cascade", ("m",), {"RED_4_TO_2_KITE": (1,), "DENS_STAGGERED_HALF_CASCADE": (2,)},
                           half_cascade, 1),
    "grid_cap": Family("grid_cap", ("m", "n"), {"FILL_CYL_CAP_GRID": (2, 2)}, grid_cap, 1),
    "inset_grid_cap": Family("inset_grid_cap", ("m", "n"), {"FILL_CYL_CAP_INSET_GRID": (2, 2)}, inset_grid_cap, 1),
    "dome_cap": Family("dome_cap", ("m",), {"FILL_DOME_QUADSPHERE": (2,)}, dome_cap, 1),
    "hole_in_grid": Family("hole_in_grid", ("r",), {"FILL_HOLE_FLAT_GRID": (1,),
                                                    "JOINT_ORBITAL_CONCENTRIC_LOOPS": (2,)}, hole_in_grid, 1),
    "ngon_fill": Family("ngon_fill", ("q",), {"FILL_TRI_3QUAD": (1,), "FILL_PENT_5QUAD": (1,)},
                        lambda q, n: ngon_fill(n, q), 1),
    "digon_fill": Family("digon_fill", ("k",), {"FILL_DIGON_2_SIDED": (3,)}, digon_fill, 3),
}
_NGON_OF_CARD = {"FILL_TRI_3QUAD": 3, "FILL_PENT_5QUAD": 5}
FAMILY_OF: dict[str, Family] = {rule_id: family for family in FAMILIES.values() for rule_id in family.stored}


def _parameters(family: Family, rule_id: str, params, named: dict) -> dict[str, int]:
    values: dict = {}
    if isinstance(params, Mapping):
        values.update(params)
    elif params is None:
        pass
    elif isinstance(params, (int, np.integer)):
        values[family.params[0]] = params
    else:
        try:
            items = list(params)
        except TypeError:
            raise ValueError(f"{rule_id}: parameters must be an int, a pair of ints, a dict or keyword arguments")
        if len(items) != len(family.params) or not all(isinstance(p, (int, np.integer)) for p in items):
            raise ValueError(f"{rule_id}: expected {len(family.params)} integer parameters {family.params}, got {params!r}")
        values.update(zip(family.params, items))
    unknown = sorted(set(values) - {"n"} - set(family.params))
    if unknown:
        raise ValueError(f"{rule_id}: unknown parameter(s) {unknown}; this family takes {family.params}")
    values.update(named)
    if len(family.params) == 2 and family.params[0] in values and family.params[1] not in values:
        values[family.params[1]] = values[family.params[0]]       # one integer: a square grid
    missing = [p for p in family.params if p not in values]
    if missing:
        raise ValueError(f"{rule_id}: missing parameter(s) {missing}; this family takes {family.params}")
    out = {}
    for name in family.params:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < family.minimum:
            raise ValueError(f"{rule_id}: {name} must be an integer >= {family.minimum}, got {value!r}")
        out[name] = int(value)
    extra_n = "n" in values and "n" not in family.params       # the n-gon count, for the n-gon fills only
    if extra_n and rule_id in _NGON_OF_CARD and int(values["n"]) != _NGON_OF_CARD[rule_id]:
        raise ValueError(f"{rule_id}: this card is a {_NGON_OF_CARD[rule_id]}-gon fill; n is fixed (use ngon_fill(n, q) "
                         "for another n)")
    if extra_n:
        out["n"] = _at_least(values["n"], 3, "n")
    elif "n" in values:
        out["n"] = int(values["n"])
    return out


def stored_instance(rule_id: str, patterns: dict[str, dict] | None = None) -> Mesh:
    """The mesh exactly as the card stores it."""
    rule = (patterns or load_patterns())[rule_id]
    pattern = rule["exact_pattern"]
    return Mesh(np.asarray(pattern["vertices"], dtype=float),
                [tuple(int(v) for v in f) for f in pattern["faces"]],
                [int(s) for s in pattern["boundary_sides"]], tuple(int(c) for c in pattern.get("corners", [])),
                int(pattern.get("boundary_loops", 1)), int(pattern.get("coord_dim", 2)), pattern.get("domain"),
                pattern.get("inner_hole_edges"), rule_id)


def instantiate(rule_id: str, params=None, **named) -> Mesh:
    """`instantiate(rule_id)` is the stored instance; with parameters it is that member of the card's family."""
    if rule_id not in load_patterns():
        raise KeyError(f"no rule card with an exact pattern is called {rule_id!r}")
    if params is None and not named:
        return stored_instance(rule_id)
    if rule_id not in FAMILY_OF:
        raise ValueError(f"{rule_id} has no parametric family; parametric cards: {sorted(FAMILY_OF)}")
    family = FAMILY_OF[rule_id]
    values = _parameters(family, rule_id, params, named)
    if "n" not in values and rule_id in _NGON_OF_CARD:
        values["n"] = _NGON_OF_CARD[rule_id]              # the card fixes the n-gon; only q is free
    mesh = family.build(**values)
    return mesh._with(rule_id=rule_id, params=tuple(values[p] for p in family.params))


def _same_faces(a: Mesh, b: Mesh) -> bool:
    """Same faces as cycles (a stored grid face may start at another vertex of the cycle)."""
    return sorted(map(sorted, (tuple(f) for f in a.quads))) == sorted(map(sorted, (tuple(f) for f in b.quads)))


if __name__ == "__main__":      # python scripts/spikes/bridge_patterns/patterns.py: every family, parameters 1..8
    bad = 0
    for name, family in FAMILIES.items():
        for rule_id, stored in family.stored.items():
            same = _same_faces(instantiate(rule_id), instantiate(rule_id, stored))
            first = family.stored[rule_id][0] if name == "digon_fill" else 1     # the digon starts at k = 3
            results = [check_instance(instantiate(rule_id, p)) for p in range(first, first + 8)]
            failed = [p for p, rep in zip(range(first, first + 8), results) if not rep.ok]
            bad += len(failed)
            print(f"{name:16s} {rule_id:32s} stored {stored} faces match: {same!s:5s} "
                  f"parameters {first}..{first + 7}: {'all pass' if not failed else 'FAIL at ' + str(failed)}")
    raise SystemExit(1 if bad else 0)
