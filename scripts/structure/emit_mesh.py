"""FYM-S2: EMIT a clean, budgeted, watertight mesh from a found structure program via exact Booleans (manifold3d).

Each term gets known-optimal modeller topology:
  - box          : 12 tris (fixed; never wastes budget subdividing flat faces)
  - cyl / cone   : n-gon caps + n side quads (4n - 4 tris; pointed cone 2n - 2), n split by visible curved area
                   and halved per LOD step
  - sphere       : geodesic sphere (n^2 / 2 tris, n multiple of 4), n from visible curved area
  - extrusion    : MDL curve-fitted 2D profile (lines stay 1 segment with sharp line-line corners; circles become
                   n-gons; arcs sampled by a chord-error rule tied to budget) + triangulated caps + side quads
  - revolve      : simplified (r, z) profile revolved with n radial segments (~2 * m_seg * n tris)
  - planar_proxy : fitted 2D outline (lines stay lines, arcs by chord error), triangulated slab or open patch

Terms are combined left-to-right with exact manifold3d Booleans (+ for add, - for sub) so interior / hidden faces
vanish by construction and output is watertight. Optional symmetry plane emits half + exact mirror; repeated
congruent components emit one prototype tessellated once and instanced by rigid transforms.

Usage:
  python scripts/spikes/structure/emit_mesh.py <prog.json> --budget <N|min> -o <out.obj> [--sym sym.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import manifold3d as m3d
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import plane_frame, save_obj  # noqa: E402
from curve_terms import fit_curve  # noqa: E402


# ---------------------------------------------------------------- 2D profile analysis & budgeted sampling

def _signed_area_2d(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    return poly[::-1].copy() if _signed_area_2d(poly) < 0 else poly.copy()


def _dedupe_ring(poly: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    if len(poly) <= 3:
        return poly
    out = [poly[0]]
    for p in poly[1:]:
        if np.linalg.norm(p - out[-1]) > eps:
            out.append(p)
    while len(out) > 3 and np.linalg.norm(out[-1] - out[0]) <= eps:
        out.pop()
    return np.asarray(out, dtype=np.float64)


def _dp_simplify_closed(poly: np.ndarray, tol: float, min_pts: int = 4) -> np.ndarray:
    """Douglas-Peucker simplification for a closed 2D polygon."""
    poly = np.asarray(poly, dtype=np.float64)
    n = len(poly)
    if n <= min_pts:
        return poly
    # Split at the two farthest vertices
    c = poly.mean(0)
    i0 = int(np.argmax(np.linalg.norm(poly - c, axis=1)))
    i1 = int(np.argmax(np.linalg.norm(poly - poly[i0], axis=1)))
    if i0 == i1:
        return poly[:min_pts]

    lo, hi = min(i0, i1), max(i0, i1)
    keep = _dp_ring_arc(poly, lo, hi, tol) + _dp_ring_arc(poly, hi, lo, tol)
    if len(keep) < min_pts:
        keep = _refine_closed(poly, keep, tol, min_pts)
    return poly[keep]


def _ring_arc(n: int, a: int, b: int) -> np.ndarray:
    """Indices of a closed ring of `n` vertices from `a` forward to `b` (a != b), both included."""
    return (a + np.arange((b - a) % n + 1)) % n


def _chord_dist(pts: np.ndarray) -> np.ndarray:
    """Distance of every point of the chain `pts` to the segment pts[0]-pts[-1].

    Only a chord of length exactly 0 counts as a point: an absolute length threshold would depend on the scale. A chord
    that is short against rounding is safe, because every `t` in [0, 1] is a point of the segment.
    """
    a, b = pts[0], pts[-1]
    ab = b - a
    l2 = float(ab @ ab)
    if l2 == 0.0:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / l2, 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def _dp_split(pts: np.ndarray, tol: float) -> int | None:
    """Position in the chain `pts` where DP splits it, or None if all of it is within `tol` of its chord.

    Never an end of the chain: both halves are then shorter than `pts`, so the DP recursion ends for any input.
    """
    if len(pts) <= 2:
        return None
    d = _chord_dist(pts)[1:-1]
    k = int(np.argmax(d))
    return k + 1 if d[k] > tol else None


def _dp_ring_arc(poly: np.ndarray, a: int, b: int, tol: float) -> list[int]:
    """Douglas-Peucker on the ring arc a -> b: the kept ring indices, `a` included and `b` left out.

    Uses an explicit work stack: a dense outline can need one split level per vertex, more than Python's call stack.
    """
    keep: list[int] = []
    todo = [(a, b)]
    while todo:
        a, b = todo.pop()
        idx = _ring_arc(len(poly), a, b)
        k = _dp_split(poly[idx], tol)
        if k is None:
            keep.append(a)
            continue
        m = int(idx[k])
        todo.append((m, b))
        todo.append((a, m))  # popped first: arcs finish in ring order
    return keep


# Refinement steps before `_refine_closed` gives up and keeps the whole ring. Each step costs a pass over all arcs and
# edges, and an outline that crosses itself needs steps in proportion to its vertex count.
_REFINE_MAX_STEPS = 64


def _refine_closed(poly: np.ndarray, keep: list[int], tol: float, min_pts: int) -> list[int]:
    """Add ring vertices to the DP result `keep` (ring indices in ring order) until it has `min_pts`.

    Each step splits the arc with the largest error at its farthest vertex. A split can push the OTHER vertices of that
    arc beyond `tol`, so both halves go through DP again: every arc stays within `tol`, and the result can have more than
    `min_pts` vertices. If no arc has an error (dense straight sides), the longest one is split near its middle. Arcs of
    edges that cross are split further. Kept indices are never dropped or reordered. A ring with fewer than `min_pts`
    distinct positions gives fewer vertices. After `_REFINE_MAX_STEPS` steps the whole ring is returned.
    """
    n = len(poly)
    eps = 1e-9 * float(np.ptp(poly, axis=0).max())

    def split(a: int, b: int) -> tuple[int, float, int] | None:
        """(has an error, its size or the distance to the nearer arc end, ring index) of the best split of a -> b."""
        idx = _ring_arc(n, a, b)
        if len(idx) <= 2:
            return None
        pts = poly[idx]
        d = _chord_dist(pts)[1:-1]
        k = int(np.argmax(d))
        if d[k] > eps:
            return 1, float(d[k]), int(idx[k + 1])
        gap = np.minimum(np.linalg.norm(pts[1:-1] - pts[0], axis=1), np.linalg.norm(pts[1:-1] - pts[-1], axis=1))
        k = int(np.argmax(gap))
        return (0, float(gap[k]), int(idx[k + 1])) if gap[k] > eps else None

    for _ in range(_REFINE_MAX_STEPS):
        ends = keep[1:] + keep[:1]
        splits = [split(a, b) for a, b in zip(keep, ends)]
        if len(keep) < min_pts:
            pool = list(range(len(keep)))
        else:
            pool = _crossing_edges(poly[keep], [s is not None for s in splits])
        pool = [i for i in pool if splits[i] is not None]
        if not pool:
            return keep
        i = max(pool, key=lambda e: splits[e][:2])
        m = splits[i][2]
        keep = keep[:i] + _dp_ring_arc(poly, keep[i], m, tol) + _dp_ring_arc(poly, m, ends[i], tol) + keep[i + 1 :]
    return [(keep[0] + j) % n for j in range(n)]


def _crossing_edges(ring: np.ndarray, can_split: list[bool]) -> list[int]:
    """The first two edges of the closed `ring` that properly cross, at least one of them splittable ([] if none)."""
    m = len(ring)
    a, b = ring, np.roll(ring, -1, axis=0)
    eps = 1e-12 * float(np.ptp(ring, axis=0).max()) ** 2

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    for i in range(m - 2):
        j = np.arange(i + 2, m if i else m - 1)
        s1, s2 = side(a[i], b[i], a[j]), side(a[i], b[i], b[j])
        s3, s4 = side(a[j], b[j], a[i]), side(a[j], b[j], b[i])
        hit = ((np.minimum(s1, s2) < -eps) & (np.maximum(s1, s2) > eps)
               & (np.minimum(s3, s4) < -eps) & (np.maximum(s3, s4) > eps))
        for e in j[hit]:
            if can_split[i] or can_split[int(e)]:
                return [i, int(e)]
    return []


def _dp_simplify_open(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker simplification for an open 2D polyline (used for revolve (r, z) profiles)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    keep = [0]
    todo = [(0, len(pts) - 1)]  # explicit work stack, as in _dp_ring_arc
    while todo:
        lo, hi = todo.pop()
        k = _dp_split(pts[lo : hi + 1], tol)
        if k is None:
            keep.append(hi)
            continue
        todo.append((lo + k, hi))
        todo.append((lo, lo + k))  # popped first: ends are appended in polyline order
    return pts[keep]


def _clean_sharp_polygon(verts: np.ndarray, raw_pts: np.ndarray, h: float, diam: float) -> np.ndarray:
    """Remove spurious short rounded-corner chamfer edges from a fitted line-chain polygon."""
    verts = _dedupe_ring(np.asarray(verts, dtype=np.float64), eps=max(1e-6, 0.25 * h))
    changed = True
    while changed and len(verts) > 3:
        changed = False
        k = len(verts)
        for i in range(k):
            p_prev = verts[(i - 1) % k]
            p0 = verts[i]
            p1 = verts[(i + 1) % k]
            p_next = verts[(i + 2) % k]
            elen = float(np.linalg.norm(p1 - p0))
            if elen >= max(4.5 * h, 0.06 * diam):
                continue
            d1 = p0 - p_prev
            d2 = p_next - p1
            l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            d1 /= l1
            d2 /= l2
            # If the two adjacent edges are not near-parallel, intersect them to restore sharp corner
            det = float(d1[0] * (-d2[1]) - d1[1] * (-d2[0]))
            if abs(det) < math.sin(math.radians(15.0)):
                continue
            rhs = p1 - p_prev
            t = float((rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det)
            corner = p_prev + t * d1
            # Accept only if corner is reasonably close to the old short edge midpoint
            if np.linalg.norm(corner - 0.5 * (p0 + p1)) <= max(6.0 * h, 0.12 * diam):
                # Also verify raw points near the removed edge stay within 3*h of the new corner/edges
                mid = 0.5 * (p0 + p1)
                near = np.linalg.norm(raw_pts - mid, axis=1) <= max(5.0 * h, 0.08 * diam)
                if not near.any() or float(np.percentile(np.linalg.norm(raw_pts[near] - corner, axis=1), 90)) <= max(5.0 * h, 0.10 * diam):
                    new_verts = []
                    for j in range(k):
                        if j == i:
                            new_verts.append(corner)
                        elif j == (i + 1) % k:
                            continue
                        else:
                            new_verts.append(verts[j])
                    verts = np.asarray(new_verts, dtype=np.float64)
                    changed = True
                    break
    return _ensure_ccw(verts)


def _line_line_intersections_2d(pieces: list[dict[str, Any]]) -> np.ndarray:
    lines = []
    for pc in pieces:
        a = np.asarray(pc["a"], dtype=np.float64)[:2]
        b = np.asarray(pc["b"], dtype=np.float64)[:2]
        lines.append((a, b - a))
    verts = []
    k = len(lines)
    for i in range(k):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        M = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
        det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
        if l1 < 1e-12 or l2 < 1e-12 or abs(det) < math.sin(math.radians(10.0)) * l1 * l2:
            verts.append(0.5 * (p1 + d1 + p2))
        else:
            st = np.linalg.solve(M, p2 - p1)
            q = p1 + st[0] * d1
            if np.linalg.norm(q - 0.5 * (p1 + d1 + p2)) > 2.0 * max(l1, l2):
                verts.append(0.5 * (p1 + d1 + p2))
            else:
                verts.append(q)
    return np.asarray(verts, dtype=np.float64)


def analyze_profile_2d(poly2: np.ndarray, h: float | None = None) -> dict[str, Any]:
    """Fit an optimal parametric 2D profile (circle / ellipse / sharp polygon / lines+arcs / polyline)
    to a 2D closed polygon `poly2` (N, 2).
    """
    poly2 = np.asarray(poly2, dtype=np.float64)
    diam = float(np.linalg.norm(poly2.max(0) - poly2.min(0)))
    if h is None or h <= 0:
        h = 0.01 * max(diam, 1e-6)
    # If already a clean low-vertex polygon (e.g. exact GT or simplified proxy), keep as lines-only
    if len(poly2) <= 16:
        pts = _ensure_ccw(_dedupe_ring(poly2, eps=1e-7 * max(diam, 1.0)))
        if len(pts) >= 3:
            return {"kind": "polygon", "verts": pts, "diam": diam, "n_lines": len(pts), "arcs": []}

    # Lift to 3D (z=0) for curve_terms.fit_curve
    P3 = np.column_stack([poly2, np.zeros(len(poly2), dtype=np.float64)])
    h_fit = max(float(h), 0.006 * diam)
    best, _ = fit_curve(P3, closed=True, h=h_fit, tol_vox=1.5)
    m = best["model"]
    t = m["type"]

    if t == "circle":
        c2 = np.asarray(m["c"], dtype=np.float64)[:2]
        r = float(m["r"])
        return {"kind": "circle", "center": c2, "r": r, "diam": diam, "n_lines": 0, "arcs": [{"r": r, "dtheta": 2.0 * math.pi}]}

    if t == "ellipse":
        c2 = np.asarray(m["c"], dtype=np.float64)[:2]
        e1 = np.asarray(m["e1"], dtype=np.float64)[:2]
        e2 = np.asarray(m["e2"], dtype=np.float64)[:2]
        r_eq = float(math.sqrt(0.5 * (float(e1 @ e1) + float(e2 @ e2))))
        return {"kind": "ellipse", "center": c2, "e1": e1, "e2": e2, "r_eq": r_eq, "diam": diam,
                "n_lines": 0, "arcs": [{"r": r_eq, "dtheta": 2.0 * math.pi}]}

    if t == "composite" and m["n_arcs"] == 0 and m["n_lines"] >= 3:
        verts = _line_line_intersections_2d(m["pieces"])
        verts = _clean_sharp_polygon(verts, poly2, h_fit, diam)
        if len(verts) >= 3 and abs(_signed_area_2d(verts)) > 1e-8 * diam * diam:
            return {"kind": "polygon", "verts": verts, "diam": diam, "n_lines": len(verts), "arcs": []}

    if t == "composite" and m["n_arcs"] > 0:
        pieces_2d = []
        arcs_meta = []
        n_lines = 0
        for pc in m["pieces"]:
            if pc["type"] == "line":
                n_lines += 1
                pieces_2d.append({
                    "type": "line",
                    "a": np.asarray(pc["a"], dtype=np.float64)[:2],
                    "b": np.asarray(pc["b"], dtype=np.float64)[:2],
                })
            else:
                c = np.asarray(pc["c"], dtype=np.float64)[:2]
                u = np.asarray(pc["u"], dtype=np.float64)[:2]
                v = np.asarray(pc["v"], dtype=np.float64)[:2]
                r = float(pc["r"])
                t0, t1 = float(pc["t0"]), float(pc["t1"])
                dth = abs(t1 - t0)
                arcs_meta.append({"r": r, "dtheta": dth})
                pieces_2d.append({"type": "arc", "c": c, "u": u, "v": v, "r": r, "t0": t0, "t1": t1})
        return {"kind": "mixed", "pieces": pieces_2d, "diam": diam, "n_lines": n_lines, "arcs": arcs_meta}

    # Spline / polyline fallback
    return {"kind": "polyline", "pts": _ensure_ccw(poly2), "diam": diam, "n_lines": 0, "arcs": [{"r": 0.5 * diam, "dtheta": 2.0 * math.pi}]}


def _arc_segments_for_chord_error(r: float, dtheta: float, delta: float, k_min: int = 2, k_max: int = 96) -> int:
    if r <= 1e-12 or dtheta <= 1e-9:
        return k_min
    ratio = max(1e-7, min(1.999, delta / r))
    step = 2.0 * math.acos(max(-1.0, 1.0 - ratio))
    if step <= 1e-9:
        return k_max
    return int(max(k_min, min(k_max, math.ceil(dtheta / step))))


def solve_chord_error_for_vertices(arcs: list[dict[str, float]], target_arc_verts: int, diam: float) -> float:
    """Solve chord error delta so sum of arc segment counts <= target_arc_verts (18-step bisection)."""
    if not arcs:
        return 0.01 * max(diam, 1e-6)
    lo, hi = 1e-6 * max(diam, 1e-6), max(diam, 1e-6)
    for _ in range(20):
        mid = math.sqrt(lo * hi)
        tot = sum(_arc_segments_for_chord_error(a["r"], a["dtheta"], mid) for a in arcs)
        if tot > target_arc_verts:
            lo = mid
        else:
            hi = mid
    return hi


def sample_profile_2d(prof: dict[str, Any], chord_tol: float | None = None, n_circle: int | None = None) -> np.ndarray:
    """Sample a 2D profile according to chord-error / segment rules. Lines always stay 1 segment."""
    kind = prof["kind"]
    diam = prof["diam"]
    delta = chord_tol if (chord_tol is not None and chord_tol > 0) else 0.012 * max(diam, 1e-6)

    if kind == "polygon":
        return _ensure_ccw(prof["verts"])

    if kind == "circle":
        r = prof["r"]
        n = n_circle if n_circle is not None else _arc_segments_for_chord_error(r, 2.0 * math.pi, delta, k_min=8, k_max=96)
        n = max(6, int(n))
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        pts = prof["center"][None, :] + r * np.column_stack([np.cos(th), np.sin(th)])
        return _ensure_ccw(pts)

    if kind == "ellipse":
        n = n_circle if n_circle is not None else _arc_segments_for_chord_error(prof["r_eq"], 2.0 * math.pi, delta, k_min=8, k_max=96)
        n = max(8, int(n))
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        pts = prof["center"][None, :] + np.cos(th)[:, None] * prof["e1"][None, :] + np.sin(th)[:, None] * prof["e2"][None, :]
        return _ensure_ccw(pts)

    if kind == "mixed":
        pts_list: list[np.ndarray] = []
        for pc in prof["pieces"]:
            if pc["type"] == "line":
                pts_list.append(pc["a"][None, :])
            else:
                k = _arc_segments_for_chord_error(pc["r"], abs(pc["t1"] - pc["t0"]), delta, k_min=3, k_max=64)
                th = np.linspace(pc["t0"], pc["t1"], k + 1, endpoint=True)[:-1]
                arc_pts = pc["c"][None, :] + pc["r"] * (np.cos(th)[:, None] * pc["u"][None, :] + np.sin(th)[:, None] * pc["v"][None, :])
                pts_list.append(arc_pts)
        pts = np.vstack(pts_list)
        pts = _dedupe_ring(pts, eps=1e-5 * max(diam, 1.0))
        return _ensure_ccw(pts)

    # Polyline fallback
    pts = _dp_simplify_closed(prof["pts"], tol=max(delta, 0.005 * diam), min_pts=6)
    return _ensure_ccw(_dedupe_ring(pts, eps=1e-5 * max(diam, 1.0)))


# ---------------------------------------------------------------- visible area & budget split

def term_areas(spec: dict[str, Any], prof: dict[str, Any] | None = None, exposed_frac: float | None = None) -> tuple[float, float]:
    """Return (total_visible_area, curved_visible_area) for a term."""
    exp = float(exposed_frac) if (exposed_frac is not None and exposed_frac > 0.0) else 1.0
    t = spec["type"]
    if t == "box":
        hx, hy, hz = [float(x) for x in spec["half"]]
        tot = 8.0 * (hx * hy + hy * hz + hz * hx)
        return tot * exp, 0.0
    if t == "cyl":
        r = float(spec["r"])
        L = max(1e-9, float(spec["h1"]) - float(spec["h0"]))
        lat = 2.0 * math.pi * r * L
        caps = 2.0 * math.pi * r * r
        return (lat + caps) * exp, lat * exp
    if t == "cone":
        h0, h1 = float(spec["h0"]), float(spec["h1"])
        al, be = float(spec["alpha"]), float(spec["beta"])
        r0, r1 = max(0.0, al * h0 + be), max(0.0, al * h1 + be)
        L = max(1e-9, h1 - h0)
        slant = math.hypot(L, r1 - r0)
        lat = math.pi * (r0 + r1) * slant
        caps = math.pi * (r0 * r0 + r1 * r1)
        return (lat + caps) * exp, lat * exp
    if t == "sphere":
        r = float(spec["r"])
        area = 4.0 * math.pi * r * r
        return area * exp, area * exp
    if t == "extrusion":
        poly = np.asarray(spec["poly"], dtype=np.float64)
        perim = float(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1).sum())
        cap = abs(_signed_area_2d(poly))
        depth = max(1e-9, float(spec["depth"]))
        tot = perim * depth + 2.0 * cap
        if prof is not None and prof["kind"] == "polygon":
            return tot * exp, 0.0
        arc_len = sum(a["r"] * a["dtheta"] for a in (prof["arcs"] if prof else []))
        curved = min(perim, arc_len) * depth if arc_len > 0 else perim * depth
        return tot * exp, curved * exp
    if t == "revolve":
        rz = np.asarray(spec["profile_rz"], dtype=np.float64)
        deg = float(spec.get("revolve_degrees", 360.0))
        rad = math.radians(deg)
        area = 0.0
        for i in range(len(rz)):
            r0, z0 = rz[i]
            r1, z1 = rz[(i + 1) % len(rz)]
            seg = math.hypot(r1 - r0, z1 - z0)
            area += rad * 0.5 * (max(0.0, r0) + max(0.0, r1)) * seg
        return area * exp, area * exp
    if t == "planar_proxy":
        poly = np.asarray(spec["poly"], dtype=np.float64)
        cap = abs(_signed_area_2d(poly))
        thk = float(spec.get("thickness", 0.0))
        perim = float(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1).sum())
        tot = (2.0 * cap + perim * thk) if thk > 0 else cap
        curved = (sum(a["r"] * a["dtheta"] for a in prof["arcs"]) * max(thk, 0.05 * prof["diam"])) if (prof and prof["arcs"]) else 0.0
        return tot * exp, curved * exp
    return 1.0, 0.0


def allocate_budget(
    terms: list[dict[str, Any]],
    budget: int | str,
    h: float | None = None,
    diag: float = 1.0,
    lod_divisor: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Explicit budget split across terms by visible curved surface area.

    Rule:
      1. Fixed-topology terms (box = 12 tris, lines-only extrusion = 4k - 4 tris, lines-only planar proxy)
         always receive their exact minimal triangle count. They NEVER waste budget on flat subdivision.
      2. For `budget == 'min'` ('as few as the program needs'):
         - Fixed terms get exact minimum.
         - Cylinders / cones / revolves get n = 12 (or 8 if radius < 0.12*diag); spheres get n = 12 (72 tris);
           arcs use chord error delta = 0.012 * diam (halvable via lod_divisor).
      3. For numeric budget B:
         - Estimate Boolean seam overhead alpha_bool = 1.0 (K=1) or 1.20 (K>1).
         - B_curved = max(0, floor(B / alpha_bool) - T_fixed).
         - Split B_curved across curved terms proportionally to visible curved area A_i^vis:
           b_i = max(T_min_i, floor(B_curved * A_i^vis / sum_j A_j^vis)).
         - Convert b_i -> segment counts:
             cyl/frustum : n = clamp(even((b_i + 4) / 4), 8, 96)          [halves per LOD]
             pointed cone: n = clamp(even((b_i + 2) / 2), 8, 96)          [halves per LOD]
             sphere      : n = clamp(4 * floor(sqrt(2*b_i) / 4), 8, 64)   [tris = n^2/2]
             revolve(m)  : n = clamp(even(b_i / (2 * m)), 8, 64)          [halves per LOD]
             curved ext  : solve uniform arc chord error delta_i so total profile verts <= (b_i + 4)/4
    """
    profiles: list[dict[str, Any] | None] = []
    curved_areas: list[float] = []
    vis_areas: list[float] = []
    is_curved: list[bool] = []
    fixed_tris: list[int] = []
    min_tris: list[int] = []

    for term in terms:
        spec = term["spec"]
        t = spec["type"]
        exp = term.get("fidelity", {}).get("exposed_frac") if isinstance(term.get("fidelity"), dict) else None
        prof = None
        if t in ("extrusion", "planar_proxy"):
            prof = term.get("_prof") or analyze_profile_2d(np.asarray(spec["poly"], dtype=np.float64), h)
        profiles.append(prof)
        va, ca = term_areas(spec, prof, exp)
        vis_areas.append(va)
        curved_areas.append(ca)

        if t == "box":
            is_curved.append(False)
            fixed_tris.append(12)
            min_tris.append(12)
        elif t == "extrusion" and prof is not None and prof["kind"] == "polygon":
            k = len(prof["verts"])
            tri = max(12, 4 * k - 4)
            is_curved.append(False)
            fixed_tris.append(tri)
            min_tris.append(tri)
        elif t == "planar_proxy" and prof is not None and prof["kind"] == "polygon":
            k = len(prof["verts"])
            tri = max(4, (4 * k - 4) if float(spec.get("thickness", 0.0)) > 0 else max(2, k - 2))
            is_curved.append(False)
            fixed_tris.append(tri)
            min_tris.append(tri)
        elif t == "cyl":
            is_curved.append(True)
            fixed_tris.append(0)
            min_tris.append(4 * 8 - 4)
        elif t == "cone":
            is_curved.append(True)
            fixed_tris.append(0)
            r0 = max(0.0, float(spec["alpha"]) * float(spec["h0"]) + float(spec["beta"]))
            r1 = max(0.0, float(spec["alpha"]) * float(spec["h1"]) + float(spec["beta"]))
            pointed = min(r0, r1) < 1e-4 * max(r0, r1, 1e-6)
            min_tris.append(2 * 8 - 2 if pointed else 4 * 8 - 4)
        elif t == "sphere":
            is_curved.append(True)
            fixed_tris.append(0)
            min_tris.append(32)  # n=8 -> 32 tris
        elif t == "revolve":
            is_curved.append(True)
            fixed_tris.append(0)
            m_seg = max(2, len(spec["profile_rz"]) - 1)
            min_tris.append(2 * m_seg * 8)
        else:  # curved extrusion / planar_proxy
            is_curved.append(True)
            fixed_tris.append(0)
            n_l = prof["n_lines"] if prof else 0
            n_a = len(prof["arcs"]) if prof else 1
            min_tris.append(max(24, 4 * (n_l + 3 * max(1, n_a)) - 4))

    total_fixed = sum(fixed_tris)
    total_curved_area = sum(ca for ca, c in zip(curved_areas, is_curved) if c)
    is_min_mode = isinstance(budget, str) and budget.lower() == "min"
    num_budget = None if is_min_mode else max(12, int(budget))
    alpha_bool = 1.0 if len(terms) <= 1 else 1.20
    b_curved_total = 0 if is_min_mode else max(0, int(math.floor(num_budget / alpha_bool)) - total_fixed)

    allocs: list[dict[str, Any]] = []
    for i, term in enumerate(terms):
        spec = term["spec"]
        t = spec["type"]
        prof = profiles[i]
        if not is_curved[i]:
            allocs.append({"kind": "fixed", "prof": prof, "est_tris": fixed_tris[i], "vis_area": vis_areas[i]})
            continue

        if is_min_mode:
            if t == "cyl":
                r = float(spec["r"])
                n = 8 if r < 0.12 * diag else 12
                n = max(6, int(round(n / lod_divisor)) // 2 * 2)
                allocs.append({"kind": "cyl", "segments": n, "est_tris": 4 * n - 4, "vis_area": vis_areas[i]})
            elif t == "cone":
                r0 = max(0.0, float(spec["alpha"]) * float(spec["h0"]) + float(spec["beta"]))
                r1 = max(0.0, float(spec["alpha"]) * float(spec["h1"]) + float(spec["beta"]))
                n = 8 if max(r0, r1) < 0.12 * diag else 12
                n = max(6, int(round(n / lod_divisor)) // 2 * 2)
                pointed = min(r0, r1) < 1e-4 * max(r0, r1, 1e-6)
                allocs.append({"kind": "cone", "segments": n, "est_tris": (2 * n - 2 if pointed else 4 * n - 4), "vis_area": vis_areas[i]})
            elif t == "sphere":
                n = max(8, int(round(12 / lod_divisor / 4.0)) * 4)
                allocs.append({"kind": "sphere", "segments": n, "est_tris": (n * n) // 2, "vis_area": vis_areas[i]})
            elif t == "revolve":
                m_seg = max(2, len(spec["profile_rz"]) - 1)
                n = max(8, int(round(12 / lod_divisor)) // 2 * 2)
                allocs.append({"kind": "revolve", "segments": n, "est_tris": 2 * m_seg * n, "vis_area": vis_areas[i]})
            else:
                delta = 0.015 * prof["diam"] * lod_divisor
                n_circ = max(8, int(round(12 / lod_divisor)) // 2 * 2) if prof["kind"] in ("circle", "ellipse") else None
                allocs.append({"kind": "curved_prof", "prof": prof, "chord_tol": delta, "segments": n_circ, "est_tris": min_tris[i], "vis_area": vis_areas[i]})
            continue

        # Numeric budget proportional to visible curved area
        w = (curved_areas[i] / total_curved_area) if total_curved_area > 1e-18 else (1.0 / max(1, sum(is_curved)))
        bi = max(min_tris[i], int(math.floor(b_curved_total * w)))
        if t == "cyl":
            n = max(8, min(96, int((bi + 4) // 8) * 2))
            if lod_divisor > 1.0:
                n = max(6, int(round(n / lod_divisor)) // 2 * 2)
            allocs.append({"kind": "cyl", "segments": n, "est_tris": 4 * n - 4, "budget_share": bi, "vis_area": vis_areas[i]})
        elif t == "cone":
            r0 = max(0.0, float(spec["alpha"]) * float(spec["h0"]) + float(spec["beta"]))
            r1 = max(0.0, float(spec["alpha"]) * float(spec["h1"]) + float(spec["beta"]))
            pointed = min(r0, r1) < 1e-4 * max(r0, r1, 1e-6)
            n = max(8, min(96, int(((bi + 2) // 4) * 2 if pointed else ((bi + 4) // 8) * 2)))
            if lod_divisor > 1.0:
                n = max(6, int(round(n / lod_divisor)) // 2 * 2)
            allocs.append({"kind": "cone", "segments": n, "est_tris": (2 * n - 2 if pointed else 4 * n - 4), "budget_share": bi, "vis_area": vis_areas[i]})
        elif t == "sphere":
            n = max(8, min(64, int(math.floor(math.sqrt(2.0 * bi) / 4.0)) * 4))
            if lod_divisor > 1.0:
                n = max(8, int(round(n / lod_divisor / 4.0)) * 4)
            allocs.append({"kind": "sphere", "segments": n, "est_tris": (n * n) // 2, "budget_share": bi, "vis_area": vis_areas[i]})
        elif t == "revolve":
            m_seg = max(2, len(spec["profile_rz"]) - 1)
            n = max(8, min(64, int(bi // max(1, 4 * m_seg)) * 2))
            if lod_divisor > 1.0:
                n = max(6, int(round(n / lod_divisor)) // 2 * 2)
            allocs.append({"kind": "revolve", "segments": n, "est_tris": 2 * m_seg * n, "budget_share": bi, "vis_area": vis_areas[i]})
        else:
            thk = float(spec.get("thickness", 1.0)) if t == "planar_proxy" else 1.0
            per_v = 4 if (t == "extrusion" or thk > 0) else 1
            m_tot = max(8, int((bi + 4) // per_v))
            n_l = prof["n_lines"] if prof else 0
            m_arc = max(3 * max(1, len(prof["arcs"])), m_tot - n_l)
            if lod_divisor > 1.0:
                m_arc = max(6, int(round(m_arc / lod_divisor)))
            if prof["kind"] in ("circle", "ellipse"):
                n_circ = max(8, min(96, (m_arc // 2) * 2))
                allocs.append({"kind": "curved_prof", "prof": prof, "segments": n_circ, "chord_tol": None, "est_tris": per_v * n_circ - 4, "budget_share": bi, "vis_area": vis_areas[i]})
            else:
                delta = solve_chord_error_for_vertices(prof["arcs"], m_arc, prof["diam"])
                allocs.append({"kind": "curved_prof", "prof": prof, "segments": None, "chord_tol": delta, "est_tris": per_v * (n_l + m_arc) - 4, "budget_share": bi, "vis_area": vis_areas[i]})

    summary = {
        "budget": budget,
        "n_terms": len(terms),
        "fixed_tris": total_fixed,
        "curved_budget": b_curved_total,
        "est_total_tris": sum(a["est_tris"] for a in allocs),
    }
    return allocs, summary


# ---------------------------------------------------------------- manifold construction

def _mat3x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 3x4 affine transform for Manifold.transform (columns of R = local axes, det(R) > 0)."""
    M = np.zeros((3, 4), dtype=np.float64)
    M[:, :3] = R
    M[:, 3] = t
    return M


def _right_handed_basis(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    w = w / max(float(np.linalg.norm(w)), 1e-12)
    u = u - float(u @ w) * w
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v_rh = np.cross(w, u)
    flipped = float(v_rh @ v) < 0.0
    return u, v_rh, w, flipped


def build_term_manifold(spec: dict[str, Any], alloc: dict[str, Any]) -> m3d.Manifold | None:
    """Build an exact watertight manifold3d.Manifold for one program term."""
    t = spec["type"]

    if t == "box":
        c = np.asarray(spec["c"], dtype=np.float64)
        R = np.asarray(spec["R"], dtype=np.float64).copy()
        half = np.asarray(spec["half"], dtype=np.float64)
        if np.any(half <= 1e-12):
            return None
        # Ensure orthonormal right-handed rotation
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1.0
        cube = m3d.Manifold.cube((2.0 * half[0], 2.0 * half[1], 2.0 * half[2]), center=True)
        return cube.transform(_mat3x4(R, c))

    if t == "cyl":
        c = np.asarray(spec["c"], dtype=np.float64)
        a = np.asarray(spec["axis"], dtype=np.float64)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        r = float(spec["r"])
        h0, h1 = float(spec["h0"]), float(spec["h1"])
        height = h1 - h0
        if r <= 1e-12 or height <= 1e-12:
            return None
        n = int(alloc.get("segments", 16))
        u, v = plane_frame(a)
        R = np.column_stack([u, v, a])
        if np.linalg.det(R) < 0:
            R[:, 1] *= -1.0
        cyl = m3d.Manifold.cylinder(height, r, r, quality=n, center=False)
        return cyl.transform(_mat3x4(R, c + h0 * a))

    if t == "cone":
        c = np.asarray(spec["c"], dtype=np.float64)
        a = np.asarray(spec["axis"], dtype=np.float64)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        h0, h1 = float(spec["h0"]), float(spec["h1"])
        height = h1 - h0
        al, be = float(spec["alpha"]), float(spec["beta"])
        r0 = max(0.0, al * h0 + be)
        r1 = max(0.0, al * h1 + be)
        if height <= 1e-12 or max(r0, r1) <= 1e-12:
            return None
        n = int(alloc.get("segments", 16))
        u, v = plane_frame(a)
        R = np.column_stack([u, v, a])
        if np.linalg.det(R) < 0:
            R[:, 1] *= -1.0
        cone = m3d.Manifold.cylinder(height, r0, r1, quality=n, center=False)
        return cone.transform(_mat3x4(R, c + h0 * a))

    if t == "sphere":
        c = np.asarray(spec["c"], dtype=np.float64)
        r = float(spec["r"])
        if r <= 1e-12:
            return None
        n = max(8, (int(alloc.get("segments", 16)) // 4) * 4)
        return m3d.Manifold.sphere(r, quality=n).translate(tuple(float(x) for x in c))

    if t == "extrusion":
        o = np.asarray(spec["origin"], dtype=np.float64)
        u = np.asarray(spec["u"], dtype=np.float64)
        v = np.asarray(spec["v"], dtype=np.float64)
        w = np.asarray(spec["w"], dtype=np.float64)
        depth = float(spec["depth"])
        if depth <= 1e-12:
            return None
        prof = alloc.get("prof")
        if prof is None:
            prof = analyze_profile_2d(np.asarray(spec["poly"], dtype=np.float64))
        pts2 = sample_profile_2d(prof, chord_tol=alloc.get("chord_tol"), n_circle=alloc.get("segments"))
        u_rh, v_rh, w_rh, flipped = _right_handed_basis(u, v, w)
        if flipped:
            pts2 = np.column_stack([pts2[:, 0], -pts2[:, 1]])
        pts2 = _ensure_ccw(pts2)
        cs = m3d.CrossSection([pts2])
        if cs.is_empty():
            return None
        scale_top = tuple(float(x) for x in spec.get("scale_top", (1.0, 1.0)))
        ext = m3d.Manifold.extrude(cs, depth, n_divisions=0, twist_degrees=0.0, scale_top=scale_top)
        R = np.column_stack([u_rh, v_rh, w_rh])
        return ext.transform(_mat3x4(R, o))

    if t == "revolve":
        o = np.asarray(spec["origin"], dtype=np.float64)
        a = np.asarray(spec["axis"], dtype=np.float64)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        rz = np.asarray(spec["profile_rz"], dtype=np.float64).copy()
        rz[:, 0] = np.maximum(rz[:, 0], 0.0)
        rz = _ensure_ccw(rz)
        cs = m3d.CrossSection([rz])
        if cs.is_empty():
            return None
        n = int(alloc.get("segments", 16))
        deg = float(spec.get("revolve_degrees", 360.0))
        rev = m3d.Manifold.revolve(cs, quality=n, revolve_degrees=deg)
        u, v = plane_frame(a)
        R = np.column_stack([u, v, a])
        if np.linalg.det(R) < 0:
            R[:, 1] *= -1.0
        return rev.transform(_mat3x4(R, o))

    if t == "planar_proxy":
        thk = float(spec.get("thickness", 0.0))
        if thk <= 1e-12:
            return None  # open planar patch emitted separately as mesh
        o = np.asarray(spec["origin"], dtype=np.float64)
        u = np.asarray(spec["u"], dtype=np.float64)
        v = np.asarray(spec["v"], dtype=np.float64)
        n = np.asarray(spec["n"], dtype=np.float64)
        prof = alloc.get("prof") or analyze_profile_2d(np.asarray(spec["poly"], dtype=np.float64))
        pts2 = sample_profile_2d(prof, chord_tol=alloc.get("chord_tol"), n_circle=alloc.get("segments"))
        u_rh, v_rh, w_rh, flipped = _right_handed_basis(u, v, n)
        if flipped:
            pts2 = np.column_stack([pts2[:, 0], -pts2[:, 1]])
        pts2 = _ensure_ccw(pts2)
        rings = [pts2]
        for hole in spec.get("holes", []):
            h2 = np.asarray(hole, dtype=np.float64)
            if flipped:
                h2 = np.column_stack([h2[:, 0], -h2[:, 1]])
            if _signed_area_2d(h2) > 0:
                h2 = h2[::-1].copy()
            rings.append(h2)
        cs = m3d.CrossSection(rings)
        if cs.is_empty():
            return None
        ext = m3d.Manifold.extrude(cs, thk)
        R = np.column_stack([u_rh, v_rh, w_rh])
        return ext.transform(_mat3x4(R, o - 0.5 * thk * w_rh))

    raise ValueError(f"unsupported term type: {t}")


# ---------------------------------------------------------------- contact overlap & punch-through for exact Booleans

def _point_inside_manifold(m: m3d.Manifold, pt: np.ndarray) -> bool:
    bb = m.bounding_box()
    if pt[0] < bb[0] or pt[0] > bb[3] or pt[1] < bb[1] or pt[1] > bb[4] or pt[2] < bb[2] or pt[2] > bb[5]:
        return False
    # Fast ray parity test along +Z via manifold3d ray_cast
    hits = m.ray_cast(tuple(float(x) for x in pt), (float(pt[0]), float(pt[1]), float(bb[5] + 1.0)))
    return (len(hits) % 2) == 1


def _adjust_contact_spec(spec: dict[str, Any], op: str, acc: m3d.Manifold | None, h: float) -> dict[str, Any]:
    """Ensure clean Boolean contacts (no grazing coplanar film or noisy micro-gaps):
      - ADD term: if an axial end cap lies within 2.5*h of acc (point shifted 2.5*h past the cap is inside acc),
        extend that end inward by min(2.5*h, 0.25*length) so union merges cleanly without hidden interior walls.
      - SUB term: if an axial end cap sits at an air boundary of acc (point shifted +2.5*h outward is outside acc,
        while -2.5*h inward is inside acc), push that face outward by 2.5*h into air so subtraction punches cleanly.
    """
    if acc is None or acc.is_empty() or h <= 0:
        return spec
    t = spec["type"]
    s = json.loads(json.dumps(spec))
    eps = 2.5 * h

    if t in ("cyl", "cone"):
        c = np.asarray(s["c"], dtype=np.float64)
        a = np.asarray(s["axis"], dtype=np.float64)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        L = float(s["h1"]) - float(s["h0"])
        if L <= 1e-9:
            return s
        shift = min(eps, 0.25 * L)
        p0 = c + float(s["h0"]) * a
        p1 = c + float(s["h1"]) * a
        if op == "add":
            if _point_inside_manifold(acc, p0 - shift * a):
                s["h0"] = float(s["h0"]) - shift
            if _point_inside_manifold(acc, p1 + shift * a):
                s["h1"] = float(s["h1"]) + shift
        else:  # sub
            if (not _point_inside_manifold(acc, p0 - eps * a)) and _point_inside_manifold(acc, p0 + min(eps, 0.4 * L) * a):
                s["h0"] = float(s["h0"]) - eps
            if (not _point_inside_manifold(acc, p1 + eps * a)) and _point_inside_manifold(acc, p1 - min(eps, 0.4 * L) * a):
                s["h1"] = float(s["h1"]) + eps
        return s

    if t == "extrusion":
        o = np.asarray(s["origin"], dtype=np.float64)
        u = np.asarray(s["u"], dtype=np.float64)
        v = np.asarray(s["v"], dtype=np.float64)
        w = np.asarray(s["w"], dtype=np.float64)
        w /= max(float(np.linalg.norm(w)), 1e-12)
        L = float(s["depth"])
        if L <= 1e-9:
            return s
        poly = np.asarray(s["poly"], dtype=np.float64)
        # Interior probe point (centroid; fallback to mean of vertices)
        c2 = poly.mean(0)
        p0 = o + c2[0] * u + c2[1] * v
        p1 = p0 + L * w
        shift = min(eps, 0.25 * L)
        if op == "add":
            if _point_inside_manifold(acc, p0 - shift * w):
                s["origin"] = (o - shift * w).tolist()
                s["depth"] = L + shift
                o = np.asarray(s["origin"], dtype=np.float64)
                L = float(s["depth"])
            if _point_inside_manifold(acc, p1 + shift * w):
                s["depth"] = L + shift
        else:  # sub
            in_shift = min(eps, 0.4 * L)
            if (not _point_inside_manifold(acc, p0 - eps * w)) and _point_inside_manifold(acc, p0 + in_shift * w):
                s["origin"] = (o - eps * w).tolist()
                s["depth"] = L + eps
                L = float(s["depth"])
            if (not _point_inside_manifold(acc, p1 + eps * w)) and _point_inside_manifold(acc, p1 - in_shift * w):
                s["depth"] = L + eps
        return s

    if t == "box":
        c = np.asarray(s["c"], dtype=np.float64)
        R = np.asarray(s["R"], dtype=np.float64)
        half = np.asarray(s["half"], dtype=np.float64)
        if op == "sub":
            for k in range(3):
                ax = R[:, k]
                for sg in (-1.0, 1.0):
                    pf = c + sg * half[k] * ax
                    if (not _point_inside_manifold(acc, pf + sg * eps * ax)) and _point_inside_manifold(acc, pf - sg * min(eps, 0.4 * half[k]) * ax):
                        half[k] += 0.5 * eps
                        c = c + 0.5 * sg * eps * ax
            s["c"] = c.tolist()
            s["half"] = half.tolist()
        return s

    return s


# ---------------------------------------------------------------- full program emission

def manifold_to_vf(m: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = m.to_mesh64() if hasattr(m, "to_mesh64") else m.to_mesh()
    V = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].copy()
    F = np.asarray(mesh.tri_verts, dtype=np.int64).copy()
    return V, F


def emit_open_planar_proxy(spec: dict[str, Any], alloc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate an open (zero-thickness) planar proxy using manifold3d.triangulate."""
    o = np.asarray(spec["origin"], dtype=np.float64)
    u = np.asarray(spec["u"], dtype=np.float64)
    v = np.asarray(spec["v"], dtype=np.float64)
    n = np.asarray(spec["n"], dtype=np.float64)
    prof = alloc.get("prof") or analyze_profile_2d(np.asarray(spec["poly"], dtype=np.float64))
    pts2 = sample_profile_2d(prof, chord_tol=alloc.get("chord_tol"), n_circle=alloc.get("segments"))
    u_rh, v_rh, _, flipped = _right_handed_basis(u, v, n)
    if flipped:
        pts2 = np.column_stack([pts2[:, 0], -pts2[:, 1]])
    pts2 = _ensure_ccw(pts2)
    rings = [pts2]
    for hole in spec.get("holes", []):
        h2 = np.asarray(hole, dtype=np.float64)
        if flipped:
            h2 = np.column_stack([h2[:, 0], -h2[:, 1]])
        if _signed_area_2d(h2) > 0:
            h2 = h2[::-1].copy()
        rings.append(h2)
    tris = np.asarray(m3d.triangulate(rings), dtype=np.int64)
    all2 = np.vstack(rings)
    V = o[None, :] + all2[:, 0:1] * u_rh[None, :] + all2[:, 1:2] * v_rh[None, :]
    return V, tris


def _mirror_manifold_across_plane(m: m3d.Manifold, p0: np.ndarray, n: np.ndarray) -> m3d.Manifold:
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    p0 = np.asarray(p0, dtype=np.float64)
    # Translate plane to origin -> mirror across n -> translate back
    t_neg = tuple(float(-x) for x in p0)
    t_pos = tuple(float(x) for x in p0)
    return m.translate(t_neg).mirror(tuple(float(x) for x in n)).translate(t_pos)


def emit_program(
    terms: list[dict[str, Any]],
    budget: int | str,
    h: float | None = None,
    diag: float | None = None,
    symmetry: dict[str, Any] | None = None,
    simplify_rel: float = 1e-4,
    contact_adjust: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Emit a watertight triangle mesh (V, F) and metadata dict from an accepted program.

    Args:
        terms: list of dicts with keys 'op' ('add'|'sub') and 'spec' (term dict).
        budget: int target triangles or 'min' ('as few as the program needs').
        h: input characteristic edge length (used for profile fitting & Boolean contact overlap).
        diag: input bounding box diagonal (for chord-error scaling & simplify tolerance).
        symmetry: optional {'point': [3], 'normal': [3]} global mirror plane -> emit half + mirror.
        simplify_rel: tiny manifold simplify epsilon relative to diag to clean collinear seam slivers.
    """
    t0 = time.time()
    if not terms:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), {"tris": 0, "empty": True, "seconds": 0.0}

    # Pre-analyze extrusion profiles once so refinement iterations don't refit curves
    prepared = []
    for term in terms:
        t_copy = dict(term)
        spec = term["spec"]
        if spec["type"] in ("extrusion", "planar_proxy") and "_prof" not in t_copy:
            t_copy["_prof"] = analyze_profile_2d(np.asarray(spec["poly"], dtype=np.float64), h)
        prepared.append(t_copy)

    # Estimate diag if omitted
    if diag is None or diag <= 0:
        # Rough estimate from first term
        s0 = prepared[0]["spec"]
        if s0["type"] == "box":
            diag = float(2.0 * np.linalg.norm(s0["half"]))
        elif s0["type"] == "sphere":
            diag = 2.0 * float(s0["r"])
        elif s0["type"] in ("cyl", "cone"):
            diag = float(max(abs(s0["h1"] - s0["h0"]), 2.0 * s0.get("r", 0.5)))
        elif "_prof" in prepared[0]:
            diag = max(float(prepared[0]["_prof"]["diam"]), float(s0.get("depth", 1.0)))
        else:
            diag = 1.0
    h_eff = float(h) if (h is not None and h > 0) else 0.008 * diag

    is_min_mode = isinstance(budget, str) and budget.lower() == "min"
    num_budget = None if is_min_mode else max(12, int(budget))
    # When mirroring across a global symmetry plane, half-mesh gets half the budget
    eff_budget: int | str = budget
    if symmetry is not None and not is_min_mode:
        eff_budget = max(12, int(num_budget // 2))

    # Build with up to 2 budget-correction passes if Boolean seams push tris above budget
    cur_budget = eff_budget
    best_res = None
    for attempt in range(3):
        allocs, alloc_summary = allocate_budget(prepared, cur_budget, h=h_eff, diag=diag)
        acc: m3d.Manifold | None = None
        open_patches: list[tuple[np.ndarray, np.ndarray]] = []
        term_reports = []
        # Prototype cache for instanced terms (4b repetition)
        proto_cache: dict[str, m3d.Manifold] = {}

        for idx, (term, alloc) in enumerate(zip(prepared, allocs)):
            op = term.get("op", "add")
            spec = term["spec"]
            if spec["type"] == "planar_proxy" and float(spec.get("thickness", 0.0)) <= 1e-12:
                vp, fp = emit_open_planar_proxy(spec, alloc)
                if len(fp) > 0:
                    open_patches.append((vp, fp))
                term_reports.append({"term": idx, "type": "planar_proxy_open", "op": op, "tris": len(fp)})
                continue

            proto_id = term.get("proto_id")
            if proto_id is not None and proto_id in proto_cache and "instance_xform" in term:
                M = np.asarray(term["instance_xform"], dtype=np.float64)[:3, :4]
                tm = proto_cache[proto_id].transform(M)
            else:
                adj_spec = _adjust_contact_spec(spec, op, acc, h_eff) if contact_adjust else spec
                tm = build_term_manifold(adj_spec, alloc)
                if tm is None or tm.is_empty():
                    term_reports.append({"term": idx, "type": spec["type"], "op": op, "skipped": True})
                    continue
                if proto_id is not None and proto_id not in proto_cache and "proto_spec" in term:
                    # Cache base prototype at origin for later instances
                    pm = build_term_manifold(term["proto_spec"], alloc)
                    if pm is not None and not pm.is_empty():
                        proto_cache[proto_id] = pm

            n_tri_t = int(tm.num_tri())
            if acc is None:
                if op == "add":
                    acc = tm
            else:
                acc = (acc + tm) if op == "add" else (acc - tm)

            rep = {"term": idx, "type": spec["type"], "op": op, "term_tris": n_tri_t}
            if "segments" in alloc and alloc["segments"] is not None:
                rep["segments"] = alloc["segments"]
            if "chord_tol" in alloc and alloc["chord_tol"] is not None:
                rep["chord_tol"] = round(float(alloc["chord_tol"]), 6)
            if alloc.get("prof") is not None:
                rep["profile_kind"] = alloc["prof"]["kind"]
            term_reports.append(rep)

        if acc is not None and not acc.is_empty():
            if symmetry is not None:
                p0 = np.asarray(symmetry["point"], dtype=np.float64)
                n_sym = np.asarray(symmetry["normal"], dtype=np.float64)
                n_sym /= max(float(np.linalg.norm(n_sym)), 1e-12)
                off = float(p0 @ n_sym)
                half = acc.trim_by_plane(tuple(float(x) for x in n_sym), off)
                if not half.is_empty():
                    mir = _mirror_manifold_across_plane(half, p0, n_sym)
                    sym_m = half + mir
                    if not sym_m.is_empty() and sym_m.status() == m3d.Error.NoError:
                        acc = sym_m
            if simplify_rel > 0:
                simp = acc.simplify(simplify_rel * diag)
                if not simp.is_empty() and simp.status() == m3d.Error.NoError:
                    acc = simp

        V_acc, F_acc = manifold_to_vf(acc) if (acc is not None and not acc.is_empty()) else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        # Append any open planar proxies
        if open_patches:
            Vs = [V_acc] if len(V_acc) else []
            Fs = [F_acc] if len(F_acc) else []
            v_off = len(V_acc)
            for vp, fp in open_patches:
                Vs.append(vp)
                Fs.append(fp + v_off)
                v_off += len(vp)
            V_out = np.vstack(Vs)
            F_out = np.vstack(Fs)
        else:
            V_out, F_out = V_acc, F_acc

        n_tris = int(len(F_out))
        status_str = str(acc.status()) if (acc is not None and not acc.is_empty()) else "open_only"
        info = {
            "budget": budget,
            "tris": n_tris,
            "verts": int(len(V_out)),
            "watertight": bool(acc is not None and not acc.is_empty() and not open_patches and acc.status() == m3d.Error.NoError),
            "manifold_status": status_str,
            "volume": float(acc.volume()) if (acc is not None and not acc.is_empty()) else 0.0,
            "surface_area": float(acc.surface_area()) if (acc is not None and not acc.is_empty()) else 0.0,
            "symmetry_applied": symmetry is not None,
            "alloc_summary": alloc_summary,
            "terms": term_reports,
            "attempts": attempt + 1,
            "seconds": round(time.time() - t0, 4),
        }
        best_res = (V_out, F_out, info)

        # Check if within budget or cannot shrink curved budget further
        if is_min_mode or num_budget is None:
            break
        if n_tris <= int(math.ceil(num_budget * 1.03)):
            break
        # Try shrinking curved allocation for next attempt
        fixed_t = alloc_summary["fixed_tris"] * (2 if symmetry is not None else 1)
        if n_tris <= fixed_t + 8:
            break
        scale = 0.82 * max(1, num_budget - fixed_t) / max(1, n_tris - fixed_t)
        next_b = max(12, int(round((eff_budget if isinstance(eff_budget, int) else num_budget) * scale)))
        if next_b >= (cur_budget if isinstance(cur_budget, int) else num_budget):
            break
        cur_budget = next_b

    assert best_res is not None
    return best_res


# ---------------------------------------------------------------- clean ground-truth design builder (synthetic set)

def build_clean_design(gt: dict[str, Any], cyl_segs: int = 128, sph_segs: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Generate the noiseless, unrounded CLEAN DESIGN mesh for any object in gen_testset.py."""
    name = gt["name"]
    R = np.asarray(gt["R"], dtype=np.float64)

    if gt.get("program_exact", False) and gt.get("program"):
        # Build exact analytical CSG from gt["program"] at high curve resolution
        acc: m3d.Manifold | None = None
        for t in gt["program"]:
            spec = dict(t["solid"])
            st = spec["type"]
            if st == "box":
                alloc: dict[str, Any] = {"kind": "fixed"}
            elif st in ("cyl", "cone"):
                alloc = {"kind": st, "segments": cyl_segs}
            elif st == "sphere":
                alloc = {"kind": "sphere", "segments": sph_segs}
            elif st == "extrusion":
                poly = np.asarray(spec["poly"], dtype=np.float64)
                prof = {"kind": "polygon", "verts": _ensure_ccw(poly), "diam": float(np.linalg.norm(poly.max(0) - poly.min(0))), "n_lines": len(poly), "arcs": []}
                alloc = {"kind": "fixed", "prof": prof}
            else:
                alloc = {}
            # For blind_pocket, extend the subtract box slightly above top face so CSG punch-through is clean
            if name == "blind_pocket" and t["op"] == "sub" and st == "box":
                c = np.asarray(spec["c"], dtype=np.float64)
                Rm = np.asarray(spec["R"], dtype=np.float64)
                half = np.asarray(spec["half"], dtype=np.float64)
                # Local +z axis of pocket is column 2 of Rm
                ax_z = Rm[:, 2]
                half[2] += 0.05
                c = c + 0.05 * ax_z
                spec["c"] = c.tolist()
                spec["half"] = half.tolist()
            m = build_term_manifold(spec, alloc)
            if m is None:
                continue
            acc = m if acc is None else ((acc + m) if t["op"] == "add" else (acc - m))
        assert acc is not None and not acc.is_empty()
        return manifold_to_vf(acc)

    if name == "taper_hex":
        # Exact tapered hexagonal frustum (r_bot=0.6, r_top=0.54, z in [-0.5, 0.5])
        import gen_testset as G
        h_half, r_bot, r_top = 0.5, 0.6, 0.54
        sc = r_top / r_bot
        cs = m3d.CrossSection([_ensure_ccw(G.HEX)])
        frust = m3d.Manifold.extrude(cs, 2.0 * h_half, scale_top=(sc, sc)).translate((0.0, 0.0, -h_half))
        frust = frust.transform(_mat3x4(R, np.zeros(3)))
        return manifold_to_vf(frust)

    # Non-analytic smooth SDFs (fillet_box, stone, stone2): high-res noiseless, unblurred surface nets
    import gen_testset as G
    from common import signed_volume, surface_nets
    obj = G.OBJECTS[name]()
    n = 181
    h = (G.HI - G.LO) / (n - 1)
    x = np.linspace(G.LO, G.HI, n)
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    f = obj["sdf"](grid @ R).astype(np.float64)
    V, F = surface_nets(f, np.array([G.LO] * 3), h)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, F


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit watertight mesh from a found structure program JSON.")
    ap.add_argument("prog_json", help="program_search.py output JSON")
    ap.add_argument("--budget", default="min", help="triangle budget (int or 'min')")
    ap.add_argument("-o", "--out", required=True, help="output .obj path")
    ap.add_argument("--all-terms", action="store_true", help="ignore accepted_terms filter")
    ap.add_argument("--report", help="optional JSON report path")
    a = ap.parse_args()

    prog = json.loads(Path(a.prog_json).read_text())
    terms = prog.get("program", [])
    if not a.all_terms and "accepted_terms" in prog:
        acc_idx = set(prog["accepted_terms"])
        terms = [t for i, t in enumerate(terms) if i in acc_idx]

    budget: int | str = "min" if str(a.budget).lower() == "min" else int(a.budget)
    h = prog.get("h")
    V, F, info = emit_program(terms, budget=budget, h=h)
    if len(F) > 0:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        save_obj(a.out, V, F)
    if a.report:
        Path(a.report).write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
