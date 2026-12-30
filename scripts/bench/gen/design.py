"""Design identity and class labels of the synthetic benchmark (FYM-L3s): labels from the VISIBLE surface, a pose-free
design identity.

DESIGN IDENTITY (the sign-test unit). Two shapes are the same design when
  (a) they share an explicit design key: the family's parameters without its noise / rounding / hidden-extras
      parameters (noise frequency, amplitude and seed variants of one base are ONE design; inner-copy and debris
      variants of one double_shell base are ONE design), or
  (b) the clustering test cannot tell them apart: equal program signature and every proportion within 10 % (or within
      ABS_TOL absolute: ratios near 0 carry no relative information) (single linkage, so near-duplicates chain).
`design_partition` joins (a) and (b); the design_id of a component is its smallest shape id.

Program signature: the sorted multiset of CANONICAL term kinds: op + solid type + the term's structure (number of
profile loops / segments / arcs, taper, number of blended primitives), where one solid has one kind however the
program builds it: an untapered extrusion of a rectangle is `box`, of one full circle (or a cone with r0 == r1, or a
revolve of an axis-touching rectangle) `cylinder`, of two concentric circles (or a revolve of an off-axis rectangle)
`tube`.

Proportions (pose-, scale- and frame-free: rotation-invariant moments, so a degenerate inertia never picks an arbitrary
basis), measured on the clean construction shells of the design (hidden extras excluded); C = the area-weighted
second-moment tensor of the surface, l1 >= l2 >= l3 its eigenvalues:
  solids        s2 = sqrt(l2 / l1), s3 = sqrt(l3 / l1), fill = V / sqrt(l1 l2 l3), a_v23 = A / V^(2/3)
  thin shells   (the thin_shell label) the MID-SURFACE: C_mid = C - (t/2)^2 <n n^T> (t = the declared thinnest wall,
                <n n^T> the area mean of the normal tensor: the two skins of a wall of thickness t sit at +-t/2 of the
                mid-surface), l_i its eigenvalues, A_mid = A / 2: s2, s3 and area = A_mid / sqrt(l1 l2). A pure
                wall-thickness variant is the same design.
Limit (review S2c, documented, not fixed): proportions are compared only within one signature, so a small structural
tweak that changes the signature (a 10 % draft = a tapered extrusion, a barrel with 2 vs 4 hoops) is a distinct design.

CLASS LABELS (multi-label, `classes_from_shares`): from the VISIBLE SURFACE SHARES of the clean design (surface.py:
planar / revolved / prism / free; hidden cavities and internal overlap carry no area), never from which terms the
program uses. Rule LABEL_RULE = "v3" (default):
  planar_hard   planar >= 0.5
  extrusion     prism >= 0.2 (right prisms of any cross-section: box, cylinder, untapered extrusion, tube)
  revolution    revolved >= 0.2 (revolved terms incl. caps, revolved holes, cylindrical walls)
  organic       free >= 0.5
  mixed         0.1 <= free < 0.8
  assembly      more than one solid term is unioned (>= 2 `add` terms)
  thin_shell    the declared thinnest wall is <= THIN_FRAC of the bounding-box diagonal (unposed program)
  double_shell  the clean mesh carries hidden shells that are not part of the program (inner copy, debris)
  oov_control   a rounded box (fillet: no fillet term in the vocabulary)
LABEL_RULE = "brief" is the FYM-L3s brief's rule verbatim (planar_hard: planar >= 0.5 AND free < 0.2; organic: free
>= 0.8). It violates the coverage property the brief also asks for (no out-of-class design with >= 0.5 of the class's
surface type): 16 mixed shapes are >= 0.5 planar but not planar_hard, 25 mixed shapes are >= 0.5 free-form but not
organic. "v3" lets those overlap (planar_hard + mixed, organic + mixed); see docs/BENCH_SYNTHETIC.md.
"""
from __future__ import annotations

import numpy as np

from surface import concentric_circles, is_rectangle, revolve_is_prism

TOL = 0.10  # relative tolerance of the proportion clustering
ABS_TOL = 0.02  # absolute floor of the tolerance (ratios near 0: a 1 cm vs 2 cm plate on a 2 m part)
THIN_FRAC = 0.04  # thin_shell: thinnest wall <= 4 % of the diagonal
FEATURES = {"solid": ("s2", "s3", "fill", "a_v23"), "mid": ("s2", "s3", "area")}
LABEL_RULE = "v3"  # "v3" (default) | "brief": see the module doc

FREEFORM = ("stone", "metaballs", "tube", "blobs", "sweep", "ntorus", "pebble")


# ---------------------------------------------------------------- signature

def _loops(t):
    p = t["p"]
    if t["type"] == "extrude":
        return p["loops"]
    if t["type"] == "revolve":
        return [p["profile"]]
    return []


def canonical_type(t) -> str:
    """One solid, one kind: rectangle extrusion = box, full-circle extrusion / straight cone / axis rectangle revolve =
    cylinder, two concentric circles / off-axis rectangle revolve = tube."""
    ty, p = t["type"], t["p"]
    if ty == "extrude" and p.get("taper", 1.0) == 1.0:
        L = p["loops"]
        if len(L) == 1 and is_rectangle(L[0]):
            return "box"
        if concentric_circles(L) and len(L) in (1, 2):
            return "cylinder" if len(L) == 1 else "tube"
    if ty in ("cone", "revolve") and revolve_is_prism(t):
        if ty == "cone":
            return "cylinder"
        on_axis = any(abs(s["a"][0]) < 1e-12 and abs(s["b"][0]) < 1e-12 for s in p["profile"])
        return "cylinder" if on_axis else "tube"
    return ty


def term_kind(t) -> str:
    c = canonical_type(t)
    k = f"{t['op']}:{c}"
    ty, p = t["type"], t["p"]
    if c != ty:
        return k
    if ty in ("extrude", "revolve"):
        L = _loops(t)
        k += f"/L{len(L)}S{sum(len(x) for x in L)}A{sum(s['type'] == 'arc' for x in L for s in x)}"
        if ty == "extrude" and p.get("taper", 1.0) != 1.0:
            k += "T"
    elif ty in ("metaballs", "blobs"):
        k += f"/n{len(p['c'])}"
    elif ty == "sweep":
        k += f"/n{len(p['segs'])}"
    elif ty == "pebble":
        k += "/flat"
    return k


def signature(terms) -> str:
    return "|".join(sorted(term_kind(t) for t in terms))


# ---------------------------------------------------------------- proportions

def _moments(shells):
    V = np.concatenate([v for v, _ in shells])
    Fs, off = [], 0
    for v, f in shells:
        Fs.append(f + off)
        off += len(v)
    F = np.concatenate(Fs)
    T = V[F]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a2 = np.linalg.norm(nrm, axis=1)
    a = 0.5 * a2
    A = float(a.sum())
    m = (a[:, None] * T.mean(1)).sum(0) / A
    D = T - m
    s = D.sum(1)
    # exact second moment of each triangle (uniform area density): A/12 (sum v_i v_i^T + s s^T), s = sum v_i
    C = (a[:, None, None] / 12.0 * (np.einsum("tki,tkj->tij", D, D) + s[:, :, None] * s[:, None, :])).sum(0) / A
    n = nrm / np.maximum(a2, 1e-300)[:, None]
    N = (a[:, None, None] * n[:, :, None] * n[:, None, :]).sum(0) / A
    return A, C, N


def _eig(C):
    lam = np.sort(np.maximum(np.linalg.eigvalsh(0.5 * (C + C.T)), 0.0))[::-1]
    return lam


def features(shells, volume, thin=None) -> dict:
    """shells: [(V, F)] of the design's construction (hidden extras excluded); volume: the program volume; thin: the
    declared thinnest wall when the design is a thin shell (mid-surface proportions), else None."""
    A, C, N = _moments(shells)
    if thin:
        lam = _eig(C - (0.5 * thin) ** 2 * N)
        am = 0.5 * A
        return {"kind": "mid", "s2": float(np.sqrt(lam[1] / lam[0])), "s3": float(np.sqrt(lam[2] / lam[0])),
                "area": float(am / np.sqrt(lam[0] * lam[1]))}
    lam = _eig(C)
    vol = float(volume)
    return {"kind": "solid", "s2": float(np.sqrt(lam[1] / lam[0])), "s3": float(np.sqrt(lam[2] / lam[0])),
            "fill": float(vol / np.sqrt(lam[0] * lam[1] * lam[2])), "a_v23": float(A / vol ** (2.0 / 3.0))}


def close(fa, fb, tol=TOL) -> bool:
    if fa["kind"] != fb["kind"]:
        return False
    for k in FEATURES[fa["kind"]]:
        x, y = fa[k], fb[k]
        if abs(x - y) > max(tol * max(abs(x), abs(y)), ABS_TOL):
            return False
    return True


# ---------------------------------------------------------------- partitions

class _UF:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, k):
        while self.p[k] != k:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra


def _groups(uf, keys):
    out = {}
    for k in keys:
        out.setdefault(uf.find(k), []).append(k)
    return {min(v): sorted(v) for v in out.values()}


def clusters(records, tol=TOL):
    """records: {shape_id: {"signature", "features"}} -> {shape_id: cluster id} (single linkage on equal signature
    and all proportions within tol)."""
    keys = sorted(records)
    uf = _UF(keys)
    by_sig = {}
    for k in keys:
        by_sig.setdefault(records[k]["signature"], []).append(k)
    for ks in by_sig.values():
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                if close(records[ks[i]]["features"], records[ks[j]]["features"], tol):
                    uf.union(ks[i], ks[j])
    g = _groups(uf, keys)
    return {k: cid for cid, ks in g.items() for k in ks}


def design_partition(records, tol=TOL):
    """records: {shape_id: {"signature", "features", "design_key"}} -> {shape_id: design_id}: the join of the
    explicit design keys and the proportion clusters (smallest shape id of the component)."""
    keys = sorted(records)
    uf = _UF(keys)
    first = {}
    for k in keys:
        dk = records[k]["design_key"]
        if dk in first:
            uf.union(first[dk], k)
        else:
            first[dk] = k
    for k, c in clusters(records, tol).items():
        uf.union(k, c)
    g = _groups(uf, keys)
    return {k: did for did, ks in g.items() for k in ks}


# ---------------------------------------------------------------- class labels

SURFACE_CLASS = {"planar_hard": "planar", "extrusion": "prism", "revolution": "revolved", "organic": "free"}
RULES = {
    "v3": {"planar_hard": lambda s: s["planar"] >= 0.5,
           "extrusion": lambda s: s["prism"] >= 0.2,
           "revolution": lambda s: s["revolved"] >= 0.2,
           "organic": lambda s: s["free"] >= 0.5,
           "mixed": lambda s: 0.1 <= s["free"] < 0.8},
    "brief": {"planar_hard": lambda s: s["planar"] >= 0.5 and s["free"] < 0.2,
              "extrusion": lambda s: s["prism"] >= 0.2,
              "revolution": lambda s: s["revolved"] >= 0.2,
              "organic": lambda s: s["free"] >= 0.8,
              "mixed": lambda s: 0.1 <= s["free"] < 0.8},
}
ORDER = ("planar_hard", "extrusion", "revolution", "assembly", "organic", "thin_shell", "double_shell", "mixed",
         "oov_control")


def is_thin(thin, diag) -> bool:
    return thin is not None and bool(diag) and thin <= THIN_FRAC * diag


def classes_from_shares(shares, terms, thin=None, diag=None, extras=(), rule=None) -> list:
    """Geometry class labels (see the module doc). shares: surface.surface_shares of the clean design; terms: the
    program terms (assembly, oov_control); diag: the program's bounding-box diagonal (unposed); extras: the clean
    mesh's hidden extras (kinds)."""
    R = RULES[rule or LABEL_RULE]
    on = {c: bool(f(shares)) for c, f in R.items()}
    on["assembly"] = sum(t["op"] == "add" for t in terms) >= 2
    on["thin_shell"] = is_thin(thin, diag)
    on["double_shell"] = any(e in ("inner_copy", "debris") for e in extras)
    on["oov_control"] = any(t["type"] == "rbox" for t in terms)
    return [c for c in ORDER if on[c]]
