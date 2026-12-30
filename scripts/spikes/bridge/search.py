"""ILP & combinatorial pattern search, parity repair, and simplicity decline gates.

Pure NumPy + SciPy (`scipy.optimize.milp`) — zero external dependencies beyond the repo base venv.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from patterns import (
    PatchMesh,
    analyze_patch_topology,
    embed_disc_tutte,
    gen_annulus_equal,
    gen_annulus_reduced,
    gen_circle_cap_grid,
    gen_circle_in_grid,
    gen_grid_4,
    gen_hex_6_2pole,
    gen_lens_2,
    gen_pent_5_0,
    gen_quad_4_1,
    gen_quad_4_diamond,
    gen_reduce_2_to_1_tri,
    gen_reduce_3_to_1,
    gen_reduce_4_to_2,
    gen_reduce_5_to_3,
    gen_tri_3_0,
    gen_tri_3_collar,
    glue_two_discs_along_side,
    mirror_disc_patch,
    pad_side,
    pillow_disc,
    rotate_disc_patch,
    wrap_collar,
    _populate_pole_metadata,
)


# ---------------------------------------------------------------------------
# Simplicity / Decline Gate
# ---------------------------------------------------------------------------

@dataclass
class GapSimplicityReport:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    route_fallback: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


def assess_gap_simplicity(
    *,
    topology_kind: str,
    side_counts: list[int],
    genus: int = 0,
    n_boundary_loops: int = 1,
    area_share: float = 0.05,
    normal_spread_deg: float = 15.0,
    total_abs_gauss_curv: float = 0.0,
    max_area_share: float = 0.45,
    max_normal_spread_deg: float = 115.0,
    max_abs_gauss_curv: float = 2.2 * math.pi,
    max_disc_sides: int = 6,
    max_disc_perimeter: int = 160,
    max_annulus_ratio: float = 8.0,
) -> GapSimplicityReport:
    """Decide whether gap G is simple enough for pattern bridging or must go to voxel/decimate glue."""
    reasons: list[str] = []

    if genus > 0:
        reasons.append(f"non_zero_genus(g={genus})")
    if n_boundary_loops <= 0 or n_boundary_loops > 2:
        reasons.append(f"unsupported_boundary_loops(b={n_boundary_loops})")
    if area_share > max_area_share:
        reasons.append(f"gap_too_large(area_share={area_share:.3f}>{max_area_share})")

    if topology_kind == "disc":
        k = len(side_counts)
        if k < 2 or k > max_disc_sides:
            reasons.append(f"unsupported_disc_sides(k={k},allowed=2..{max_disc_sides})")
        if any(n < 1 for n in side_counts):
            reasons.append(f"non_positive_side_count({side_counts})")
        perim = sum(side_counts)
        if k == 2 and perim < 3:
            reasons.append(f"degenerate_digon(perim={perim})")
        if perim > max_disc_perimeter:
            reasons.append(f"perimeter_too_large(perim={perim}>{max_disc_perimeter})")
        if normal_spread_deg > max_normal_spread_deg:
            reasons.append(f"too_curved_disc(normal_spread={normal_spread_deg:.1f}deg>{max_normal_spread_deg})")
        if total_abs_gauss_curv > max_abs_gauss_curv:
            reasons.append(f"high_gauss_curvature(|K|={total_abs_gauss_curv:.2f}>{max_abs_gauss_curv:.2f})")

    elif topology_kind in ("annulus", "circle_in_grid"):
        if topology_kind == "annulus":
            if len(side_counts) != 2 or min(side_counts) < 3:
                reasons.append(f"invalid_annulus_counts({side_counts})")
            else:
                ratio = max(side_counts) / max(min(side_counts), 1)
                if ratio > max_annulus_ratio:
                    reasons.append(f"extreme_annulus_ratio({ratio:.2f}>{max_annulus_ratio})")
        else:
            if len(side_counts) != 5 or min(side_counts[:4]) < 1 or side_counts[4] < 4:
                reasons.append(f"invalid_circle_in_grid_counts({side_counts})")
            else:
                n_out, n_in = sum(side_counts[:4]), side_counts[4]
                ratio = max(n_out, n_in) / max(min(n_out, n_in), 1)
                if ratio > max_annulus_ratio:
                    reasons.append(f"extreme_circle_grid_ratio({ratio:.2f}>{max_annulus_ratio})")
        # Annulus bands naturally wrap 360 deg around limbs/necks/bosses; gate on Gauss curvature & meridional spread
        if total_abs_gauss_curv > max_abs_gauss_curv * 1.5:
            reasons.append(f"high_gauss_curvature_annulus(|K|={total_abs_gauss_curv:.2f})")
    else:
        reasons.append(f"unknown_topology_kind({topology_kind})")

    accepted = len(reasons) == 0
    return GapSimplicityReport(
        accepted=accepted,
        reasons=reasons,
        route_fallback=None if accepted else "voxel_or_decimate_glue",
        metrics={
            "topology_kind": topology_kind,
            "side_counts": list(side_counts),
            "genus": genus,
            "n_boundary_loops": n_boundary_loops,
            "area_share": round(float(area_share), 4),
            "normal_spread_deg": round(float(normal_spread_deg), 2),
            "total_abs_gauss_curv": round(float(total_abs_gauss_curv), 4),
        },
    )


# ---------------------------------------------------------------------------
# Theoretical lower bounds on total poles (interior + welded boundary defects)
# ---------------------------------------------------------------------------

def theoretical_min_poles_disc(side_counts: list[int], allow_val6: bool = False) -> int:
    """Exact combinatorial lower bound on total irregular vertices (val != 4 when welded) for an even k-gon."""
    k = len(side_counts)
    assert sum(side_counts) % 2 == 0
    if k == 2:
        return 2
    if k == 3:
        s = sorted(side_counts)
        if s[2] <= s[0] + s[1]:
            return 1
        return 3  # mandatory U-turn adds at least one (val-3, val-5) pair
    if k == 4:
        if side_counts[0] == side_counts[2] and side_counts[1] == side_counts[3]:
            return 0
        return 2
    if k == 5:
        return 1
    if k == 6:
        return 1 if allow_val6 else 2
    raise ValueError(f"Unsupported k={k}")


# ---------------------------------------------------------------------------
# Candidate scoring: minimize irregular vertices first, then distortion
# ---------------------------------------------------------------------------

def score_patch_candidate(
    patch: PatchMesh,
    target_aspect: float = 1.0,
) -> tuple[int, int, int, int, int, float]:
    """Lexicographic key (smaller is better):
      (n_tris, n_degenerate_2d, has_val6_plus, n_total_poles_welded, n_boundary_defects, distortion).
    """
    info = analyze_patch_topology(patch)
    max_val = max((val for _, val in info["interior_poles"]), default=4)
    has_high_pole = 1 if max_val >= 6 else 0
    n_degen = info["n_flipped_2d"] + (1 if info["min_sj_2d"] <= 1e-4 else 0)
    distortion = (
        100.0 * n_degen
        + (1.0 - info["mean_sj_2d"])
        + 0.40 * (1.0 - info["min_sj_2d"])
        + 0.0005 * info["faces"]
    )
    return (
        info["tris"],
        n_degen,
        has_high_pole,
        info["n_total_poles_welded"],
        info["n_boundary_defects"],
        round(float(distortion), 6),
    )


# ---------------------------------------------------------------------------
# ILP Helpers (scipy.optimize.milp / HiGHS)
# ---------------------------------------------------------------------------

def _solve_pent_5_0_ilp(n: list[int]) -> tuple[list[int], list[int]] | None:
    """Solve exact ILP for pent_5_0 + padding:
       s_{(i-1)%5} + s_{(i+1)%5} + p_{(i-1)%5} + p_{(i+1)%5} = n_i,  s_i >= 1, p_i >= 0.
    Minimizes total padding sum(p_i) + 0.05 * sum(s_i) to keep meshes compact and regular.
    """
    # Variables: [s0..s4, p0..p4] (10 integers)
    A = np.zeros((5, 10), dtype=np.float64)
    for i in range(5):
        im = (i - 1) % 5
        ip = (i + 1) % 5
        A[i, im] = 1.0
        A[i, ip] = 1.0
        A[i, 5 + im] = 1.0
        A[i, 5 + ip] = 1.0
    b = np.asarray(n, dtype=np.float64)
    c = np.array([0.05] * 5 + [1.0] * 5, dtype=np.float64)
    lb = np.array([1.0] * 5 + [0.0] * 5, dtype=np.float64)
    ub = np.full(10, float(sum(n)), dtype=np.float64)
    res = milp(
        c=c,
        integrality=np.ones(10, dtype=np.int8),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, b, b),
    )
    if not res.success or res.x is None:
        return None
    x = np.round(res.x).astype(int)
    if not np.allclose(A @ x, b, atol=1e-6):
        return None
    return x[:5].tolist(), x[5:].tolist()


def _solve_hex_6_ilp(n: list[int], allow_val6: bool = False) -> tuple[list[int], list[int]] | None:
    """Solve exact ILP for hex_6_2pole (w>=1) or hex_6_1pole (w==0) + padding p0..p5 >= 0.

    Vars: [x1, x2, x4, x5, y0, y3, w, p0, p1, p2, p3, p4, p5] (13 integers).
    Equations:
      n0 = x5 + w + x1 + p5 + p1
      n1 = y0 + x2     + p0 + p2
      n2 = x1 + y3     + p1 + p3
      n3 = x2 + w + x4 + p2 + p4
      n4 = y3 + x5     + p3 + p5
      n5 = x4 + y0     + p4 + p0
    """
    A = np.zeros((6, 13), dtype=np.float64)
    # x1=0, x2=1, x4=2, x5=3, y0=4, y3=5, w=6, p0..p5 = 7..12
    A[0, [3, 6, 0, 12, 8]] = 1.0
    A[1, [4, 1, 7, 9]] = 1.0
    A[2, [0, 5, 8, 10]] = 1.0
    A[3, [1, 6, 2, 9, 11]] = 1.0
    A[4, [5, 3, 10, 12]] = 1.0
    A[5, [2, 4, 11, 7]] = 1.0

    b = np.asarray(n, dtype=np.float64)
    # Prefer minimal padding, balanced spokes, compact w
    c = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.15] + [1.0] * 6, dtype=np.float64)
    lb = np.array([1, 1, 1, 1, 1, 1, 0 if allow_val6 else 1] + [0] * 6, dtype=np.float64)
    ub = np.full(13, float(sum(n)), dtype=np.float64)
    if allow_val6:
        ub[6] = 0.0
    res = milp(
        c=c,
        integrality=np.ones(13, dtype=np.int8),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, b, b),
    )
    if not res.success or res.x is None:
        return None
    x = np.round(res.x).astype(int)
    if not np.allclose(A @ x, b, atol=1e-6):
        return None
    return x[:7].tolist(), x[7:].tolist()


def _solve_quad_diamond_exact(n: list[int], require_interior_poles: bool = False) -> tuple[list[int], list[int]] | None:
    """Exact O(1) closed-form solution to the quad_4_diamond(aL, aR, t1, t2, h) + padding equations:
      n0 - n2 = t1 + t2,  n1 - n3 = t1 - t2  =>  t1 = (da + db)/2, t2 = (da - db)/2
      n1 = t1 + h + p0 + p2,  n2 = aL + aR + p1 + p3.
    """
    da = n[0] - n[2]
    db = n[1] - n[3]
    if da <= 0 or (da + db) % 2 != 0:
        return None
    t1 = (da + db) // 2
    t2 = (da - db) // 2
    if t1 < 1 or t2 < 1:
        return None
    rem_h = n[1] - t1
    p0 = 1 if require_interior_poles else 0
    h = rem_h - p0
    if h < 1:
        return None
    # Split n2 = aL + aR as evenly as possible (keep p1=p3=0 to minimize faces & distortion)
    aL = n[2] // 2
    aR = n[2] - aL
    if aL + aR < 1:
        return None
    return [aL, aR, t1, t2, h], [p0, 0, 0, 0]


def _apply_pads(patch: PatchMesh, pads: list[int]) -> PatchMesh:
    p = patch
    for s_idx, cnt in enumerate(pads):
        if cnt > 0:
            p = pad_side(p, s_idx, cnt)
    return p


# ---------------------------------------------------------------------------
# Complete Even-Perimeter Disc Search (k = 2..6)
# ---------------------------------------------------------------------------

def _search_disc_even(side_counts: list[int]) -> PatchMesh:
    """Search pattern vocabulary + ILP for any even-perimeter k-sided patch (2 <= k <= 6)."""
    return _search_disc_even_cached(tuple(int(x) for x in side_counts))


@functools.lru_cache(maxsize=4096)
def _search_disc_even_cached(side_counts_t: tuple[int, ...]) -> PatchMesh:
    side_counts = list(side_counts_t)
    k = len(side_counts)
    assert 2 <= k <= 6 and sum(side_counts) % 2 == 0 and all(v >= 1 for v in side_counts)

    candidates: list[PatchMesh] = []

    if k == 2:
        candidates.append(gen_lens_2(side_counts[0], side_counts[1]))

    elif k == 3:
        n0, n1, n2 = side_counts
        x = (n0 + n1 - n2) // 2
        y = (n1 + n2 - n0) // 2
        z = (n2 + n0 - n1) // 2
        if x >= 1 and y >= 1 and z >= 1:
            candidates.append(gen_tri_3_0(x, y, z))
        else:
            # Find rotation putting max side at index 0
            rot = int(np.argmax(side_counts))
            rn = [side_counts[(i + rot) % 3] for i in range(3)]
            p = gen_tri_3_collar(rn[0], rn[1], rn[2])
            if rot > 0:
                p = rotate_disc_patch(p, (3 - rot) % 3)
            candidates.append(p)
            # Also try padding side 0 by 1 layer (pushes bottom val-3 pole strictly interior if n1,n2>=2)
            if rn[1] >= 2 and rn[2] >= 2 and rn[0] >= (rn[1] - 1) + (rn[2] - 1):
                p2 = gen_tri_3_collar(rn[0], rn[1] - 1, rn[2] - 1)
                p2 = pad_side(p2, 0, 1)
                if rot > 0:
                    p2 = rotate_disc_patch(p2, (3 - rot) % 3)
                candidates.append(p2)
            # Also try pillowing to eliminate any 180-deg flat boundary quad on razor-straight sides
            candidates.append(pillow_disc(p))

    elif k == 4:
        n0, n1, n2, n3 = side_counts
        if n0 == n2 and n1 == n3:
            candidates.append(gen_grid_4(n0, n1))
        else:
            # Try all 4 rotations x 2 mirror states so both n3>=n1 and n1>=n3 are covered completely!
            for mirrored in (False, True):
                # Mirroring reverses side order while keeping side 0 at index 0:
                # m_counts[i] = side_counts[(-i) % 4]
                base_n = [side_counts[(-i) % 4] for i in range(4)] if mirrored else list(side_counts)
                for rot in range(4):
                    rn = [base_n[(i + rot) % 4] for i in range(4)]
                    inv_rot = (4 - rot) % 4

                    def _unmap(p_in: PatchMesh) -> PatchMesh:
                        q = rotate_disc_patch(p_in, inv_rot)
                        if mirrored:
                            q = mirror_disc_patch(q)
                        return q

                    # 1. Generalized 2-to-1 step-down (quad_4_1): rn0 - rn2 == rn3 - rn1 == d >= 1
                    da = rn[0] - rn[2]
                    db = rn[3] - rn[1]
                    if da > 0 and da == db:
                        p = gen_quad_4_1(rn[2], rn[1], da)
                        candidates.append(_unmap(p))
                        # Push val-5 corner strictly interior by padding right (1) and top (2)
                        if rn[2] >= 2 and rn[1] >= 2:
                            p_in = gen_quad_4_1(rn[2] - 1, rn[1] - 1, da)
                            p_in = pad_side(p_in, 1, 1)
                            p_in = pad_side(p_in, 2, 1)
                            candidates.append(_unmap(p_in))

                    # 2. Generalized diamond reducer (only 2 poles! covers 4-to-2, 3-to-1, 5-to-3)
                    if rn[0] > rn[2]:
                        for req_int in (True, False):
                            sol = _solve_quad_diamond_exact(rn, require_interior_poles=req_int)
                            if sol is not None:
                                (aL, aR, t1, t2, h), pads = sol
                                p = gen_quad_4_diamond(aL, aR, t1, t2, h)
                                p = _apply_pads(p, pads)
                                if rn[0] == 4 and rn[2] == 2 and rn[1] == rn[3]:
                                    p.pattern_name = "reduce_4_to_2"
                                elif rn[0] == 3 and rn[2] == 1 and rn[1] == rn[3]:
                                    p.pattern_name = "reduce_3_to_1_minpole"
                                elif rn[0] == 5 and rn[2] == 3 and rn[1] == rn[3]:
                                    p.pattern_name = "reduce_5_to_3_minpole"
                                candidates.append(_unmap(p))

                    # 3. Collar wrap (guaranteed 100% feasible whenever rn0 > rn2 and rn3 >= rn1)
                    if da > db >= 0 and (da - db) % 2 == 0:
                        t_layers = (da - db) // 2
                        if db == 0:
                            core = gen_grid_4(rn[2], rn[1])
                            p = wrap_collar(core, exclude_side=0, layers=t_layers)
                            if rn[0] == 3 and rn[2] == 1 and rn[1] == rn[3]:
                                p.pattern_name = "reduce_3_to_1"
                            elif rn[0] == 4 and rn[2] == 2 and rn[1] == rn[3]:
                                p = gen_reduce_4_to_2(height=rn[1], symmetric_h1=True)
                            elif rn[0] == 5 and rn[2] == 3 and rn[1] == rn[3]:
                                p = gen_reduce_5_to_3(height=rn[1], minpole=False)
                            else:
                                p.pattern_name = "quad_4_collar"
                        else:
                            core = gen_quad_4_1(rn[2], rn[1], db)
                            p = wrap_collar(core, exclude_side=0, layers=t_layers)
                            p.pattern_name = "quad_4_collar"
                        candidates.append(_unmap(p))

    elif k == 5:
        # 1. ILP for 1-pole pent_5_0 + padding (theoretical optimum = 1 pole!)
        sol = _solve_pent_5_0_ilp(side_counts)
        if sol is not None:
            s_vals, pads = sol
            p = gen_pent_5_0(*s_vals)
            p = _apply_pads(p, pads)
            candidates.append(p)

        # 2. If ILP had no 1-pole solution (or to compare distortion), try corner-to-opposite-side split into two 4-gons!
        # Guaranteed 100% feasible for every even 5-gon (at least one side has len >= 2).
        if not candidates:
            for rot in range(5):
                rn = [side_counts[(i + rot) % 5] for i in range(5)]
                inv_rot = (5 - rot) % 5
                if rn[2] < 2:
                    continue
                # Split side 2 into a + b = rn[2], chord m from corner c0 to split point on side 2:
                # Piece 1: (rn[0], rn[1], a, m), Piece 2: (m, b, rn[3], rn[4])
                # Choose a close to rn[0] (or balanced) and m matching rn[1]/rn[3]/rn[4] with valid parity
                a_cands = sorted({max(1, min(rn[2] - 1, rn[0])), max(1, rn[2] // 2), max(1, rn[2] - rn[4])})
                for a in a_cands:
                    b = rn[2] - a
                    if a < 1 or b < 1:
                        continue
                    par = (rn[0] + rn[1] + a) % 2
                    m_base = max(1, int(round(0.5 * (rn[1] + rn[3]))))
                    m_cands = sorted({m for m in (m_base - 1, m_base, m_base + 1, rn[1], rn[3], 1, 2) if m >= 1 and m % 2 == par})
                    for m in m_cands[:2]:
                        p1 = _search_disc_even([rn[0], rn[1], a, m])
                        p2 = _search_disc_even([m, b, rn[3], rn[4]])
                        # Glue p1 side 3 (m) with p2 side 0 (m)!
                        # Check CCW boundary of glued patch:
                        # s0 = p1.s0 (rn0), s1 = p1.s1 (rn1), s2 = p1.s2 (a) + p2.s1 (b), s3 = p2.s2 (rn3), s4 = p2.s3 (rn4)
                        glued = glue_two_discs_along_side(
                            p1, 3, p2, 0,
                            [(1, 0), (1, 1), [(1, 2), (2, 1)], (2, 2), (2, 3)],
                            "pent_5_split",
                            {"rot": rot, "a": a, "b": b, "m": m},
                        )
                        candidates.append(rotate_disc_patch(glued, inv_rot))
                        if glued.n_total_poles_welded <= 3 and analyze_patch_topology(glued)["min_sj_2d"] > 0.15:
                            break

    elif k == 6:
        # 1. ILP for 2-pole hex_6_2pole + padding across 3 distinct rotations (theoretical min = 2 val-5 poles!)
        for rot in range(3):
            rn = [side_counts[(i + rot) % 6] for i in range(6)]
            inv_rot = (6 - rot) % 6
            sol2 = _solve_hex_6_ilp(rn, allow_val6=False)
            if sol2 is not None:
                v7, pads = sol2
                p = gen_hex_6_2pole(*v7)
                p = _apply_pads(p, pads)
                candidates.append(rotate_disc_patch(p, inv_rot))

        # 2. If 2-pole ILP not feasible, also try 1-pole val-6 ILP and opposite-corner split into two 4-gons!
        if not candidates:
            sol1 = _solve_hex_6_ilp(side_counts, allow_val6=True)
            if sol1 is not None:
                v7, pads = sol1
                p = gen_hex_6_2pole(*v7)
                p = _apply_pads(p, pads)
                candidates.append(p)

            # Guaranteed 100% complete fallback: split corner c0 -> c3 across all 3 diagonals!
            for rot in range(3):
                rn = [side_counts[(i + rot) % 6] for i in range(6)]
                inv_rot = (6 - rot) % 6
                par = (rn[0] + rn[1] + rn[2]) % 2
                m_est = max(1, int(round(0.5 * (rn[1] + rn[4]))))
                m_cands = sorted({m for m in (m_est - 1, m_est, m_est + 1, rn[1], rn[4], 1, 2) if m >= 1 and m % 2 == par})
                for m in m_cands[:2]:
                    p1 = _search_disc_even([rn[0], rn[1], rn[2], m])
                    p2 = _search_disc_even([m, rn[3], rn[4], rn[5]])
                    glued = glue_two_discs_along_side(
                        p1, 3, p2, 0,
                        [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3)],
                        "hex_6_split",
                        {"rot": rot, "m": m},
                    )
                    candidates.append(rotate_disc_patch(glued, inv_rot))
                    if glued.n_total_poles_welded <= 4 and analyze_patch_topology(glued)["min_sj_2d"] > 0.15:
                        break

    assert candidates, f"No pattern found for even side_counts={side_counts}"
    best = min(candidates, key=score_patch_candidate)
    # If the best candidate still has a 180-deg straight-boundary quad (e.g. digon/tri tip), check pillowed version
    if analyze_patch_topology(best)["min_sj_2d"] <= 1e-4:
        p_pil = pillow_disc(best)
        if score_patch_candidate(p_pil) < score_patch_candidate(best):
            best = p_pil
    assert best.side_counts == list(side_counts), f"Side count mismatch: {best.side_counts} != {side_counts}"
    return best


# ---------------------------------------------------------------------------
# Odd-Parity Repair (Exact 1 Triangle + Optimal Neighbor +1 Request)
# ---------------------------------------------------------------------------

def _attach_parity_tri_corner_snip(side_counts: list[int], corner_idx: int) -> PatchMesh | None:
    """Solve an odd-perimeter k-gon by placing ONE non-degenerate triangle at corner ``corner_idx``."""
    k = len(side_counts)
    s_prev = (corner_idx - 1) % k
    s_cur = corner_idx

    # Trivial 3-edge cases: (1, 1, 1) or (2, 1)
    if sum(side_counts) == 3:
        if k == 3:
            uv = embed_disc_tutte(3, [[0, 1, 2]], [[0, 1], [1, 2], [2, 0]])
            return _populate_pole_metadata(
                PatchMesh(uv=uv, faces=[[0, 1, 2]], side_chains=[[0, 1], [1, 2], [2, 0]],
                          topology_kind="disc", pattern_name="parity_single_tri",
                          params={"side_counts": list(side_counts)})
            )
        if k == 2:
            chains = [[0, 1, 2], [2, 0]] if side_counts[0] == 2 else [[0, 1], [1, 2, 0]]
            uv = embed_disc_tutte(3, [[0, 1, 2]], chains)
            return _populate_pole_metadata(
                PatchMesh(uv=uv, faces=[[0, 1, 2]], side_chains=chains,
                          topology_kind="disc", pattern_name="parity_single_tri",
                          params={"side_counts": list(side_counts)})
            )

    # Strategy A: 1-row padded triangle wedge on side s_cur if s_cur>=2 and adjacent sides >=2
    if k >= 3 and side_counts[s_cur] >= 2 and side_counts[s_prev] >= 2 and side_counts[(s_cur + 1) % k] >= 2:
        inner_n = list(side_counts)
        inner_n[s_cur] -= 1
        inner_n[s_prev] -= 1
        inner_n[(s_cur + 1) % k] -= 1
        if sum(inner_n) % 2 == 0 and all(v >= 1 for v in inner_n):
            core = _search_disc_even(inner_n)
            n_v = len(core.uv)
            faces = [list(f) for f in core.faces]
            chains = [list(ch) for ch in core.side_chains]
            ch = chains[s_cur]  # length m + 1 where m = inner_n[s_cur] >= 1
            m = len(ch) - 1
            new_ch = list(range(n_v, n_v + m + 2))  # m + 2 verts => m + 1 = side_counts[s_cur] edges!
            n_v += m + 2
            for j in range(m):
                faces.append([new_ch[j], new_ch[j + 1], ch[j + 1], ch[j]])
            # Single clean right-angled corner triangle at the end!
            faces.append([new_ch[m], new_ch[m + 1], ch[m]])
            chains[s_prev] = chains[s_prev] + [new_ch[0]]
            chains[(s_cur + 1) % k] = [new_ch[m + 1]] + chains[(s_cur + 1) % k]
            chains[s_cur] = new_ch
            uv = embed_disc_tutte(n_v, faces, chains)
            p = PatchMesh(
                uv=uv, faces=faces, side_chains=chains, topology_kind="disc",
                pattern_name=f"{core.pattern_name}+tri_pad",
                params={"core_pattern": core.pattern_name, "parity_side": s_cur, "method": "tri_pad"},
            )
            return _populate_pole_metadata(p)

    # Strategy B: Snip corner_idx when side[s_cur] >= 2 and side[s_prev] == 1
    if side_counts[s_cur] >= 2 and side_counts[s_prev] == 1:
        inner_n = list(side_counts)
        inner_n[s_cur] -= 1
        if k == 2 and sum(inner_n) < 4:
            return None
        core = _search_disc_even(inner_n)
        n_v = len(core.uv)
        faces = [list(f) for f in core.faces]
        chains = [list(ch) for ch in core.side_chains]
        # Core edge on s_prev is [u_prev, v1] (length 1). Insert new corner vertex c_new!
        u_prev = chains[s_prev][0]
        v1 = chains[s_prev][1]
        assert v1 == chains[s_cur][0]
        c_new = n_v
        n_v += 1
        # Core face has u_prev -> v1, so triangle [u_prev, c_new, v1] has v1 -> u_prev (exact opposite!)
        faces.append([u_prev, c_new, v1])
        chains[s_prev] = [u_prev, c_new]
        chains[s_cur] = [c_new] + chains[s_cur]
        uv = embed_disc_tutte(n_v, faces, chains)
        p = PatchMesh(
            uv=uv, faces=faces, side_chains=chains, topology_kind="disc",
            pattern_name=f"{core.pattern_name}+tri_corner",
            params={"core_pattern": core.pattern_name, "parity_corner": corner_idx, "method": "tri_corner"},
        )
        return _populate_pole_metadata(p)

    # Strategy C: Snip corner_idx when BOTH side[s_prev] == 1 and side[s_cur] == 1 and k >= 4 (reduces k -> k-1!)
    if k >= 4 and side_counts[s_prev] == 1 and side_counts[s_cur] == 1:
        # Collapse sides (s_prev, s_cur) into a single diagonal edge of length 1 -> (k-1)-gon!
        # Preserve cyclic order: replace s_prev and s_cur with one side of length 1
        rem_n: list[int] = []
        side_map: list[int] = []
        for idx in range(k):
            s = (corner_idx + 1 + idx) % k
            if s == s_prev or s == s_cur:
                continue
            rem_n.append(side_counts[s])
            side_map.append(s)
        rem_n.append(1)  # the diagonal edge from c_{corner-1} to c_{corner+1}
        core = _search_disc_even(rem_n)
        n_v = len(core.uv)
        faces = [list(f) for f in core.faces]
        diag_ch = core.side_chains[-1]  # [u_prev, u_next]
        u_prev, u_next = diag_ch[0], diag_ch[1]
        c_new = n_v
        n_v += 1
        faces.append([u_prev, c_new, u_next])
        chains = [[] for _ in range(k)]
        for i_m, orig_s in enumerate(side_map):
            chains[orig_s] = list(core.side_chains[i_m])
        chains[s_prev] = [u_prev, c_new]
        chains[s_cur] = [c_new, u_next]
        uv = embed_disc_tutte(n_v, faces, chains)
        p = PatchMesh(
            uv=uv, faces=faces, side_chains=chains, topology_kind="disc",
            pattern_name=f"{core.pattern_name}+tri_ear",
            params={"core_pattern": core.pattern_name, "parity_corner": corner_idx, "method": "tri_ear"},
        )
        return _populate_pole_metadata(p)

    # Strategy D (k == 2 general odd n0 + n1 >= 5): pad side with n_other >= 3
    if k == 2 and side_counts[s_cur] >= 2:
        inner_n = list(side_counts)
        inner_n[s_cur] -= 1
        if sum(inner_n) >= 4:
            core = _search_disc_even(inner_n)
            n_v = len(core.uv)
            faces = [list(f) for f in core.faces]
            chains = [list(ch) for ch in core.side_chains]
            # Attach triangle on first edge of s_cur (on unit circle -> strictly convex non-collinear!)
            u, v = chains[s_cur][0], chains[s_cur][1]
            c_new = n_v
            n_v += 1
            faces.append([u, c_new, v])
            chains[s_cur] = [u, c_new] + chains[s_cur][1:]
            uv = embed_disc_tutte(n_v, faces, chains)
            p = PatchMesh(
                uv=uv, faces=faces, side_chains=chains, topology_kind="disc",
                pattern_name=f"{core.pattern_name}+tri_arc",
                params={"core_pattern": core.pattern_name, "parity_side": s_cur, "method": "tri_arc"},
            )
            return _populate_pole_metadata(p)

    return None


def compute_best_neighbor_parity_request(
    topology_kind: str,
    side_counts: list[int],
) -> dict[str, Any]:
    """Recommend which neighbor loop/side should add +1 (or -1) edge to make the gap 100% all-quad."""
    best_req: dict[str, Any] | None = None
    best_score: tuple | None = None

    if topology_kind == "disc":
        for s in range(len(side_counts)):
            for delta in (+1, -1):
                cand_n = list(side_counts)
                cand_n[s] += delta
                if cand_n[s] < 1 or (len(cand_n) == 2 and sum(cand_n) < 4):
                    continue
                patch = _search_disc_even(cand_n)
                sc = score_patch_candidate(patch)
                # Prefer +1 slightly over -1 on tie (safer to refine neighbor loop than coarsen)
                tie_sc = sc + (0 if delta > 0 else 1,)
                if best_score is None or tie_sc < best_score:
                    best_score = tie_sc
                    best_req = {
                        "side_index": s,
                        "delta_edges": delta,
                        "new_side_counts": cand_n,
                        "resulting_pattern": patch.pattern_name,
                        "resulting_poles": patch.n_total_poles_welded,
                    }
    elif topology_kind == "annulus":
        n_out, n_in = side_counts
        for loop_idx, loop_name in ((0, "outer"), (1, "inner")):
            for delta in (+1, -1):
                cn = [n_out, n_in]
                cn[loop_idx] += delta
                if min(cn) < 3:
                    continue
                patch = gen_annulus_reduced(cn[0], cn[1], target_rings=2, prefer_minpole=True)
                sc = score_patch_candidate(patch)
                tie_sc = sc + (0 if delta > 0 else 1,)
                if best_score is None or tie_sc < best_score:
                    best_score = tie_sc
                    best_req = {
                        "loop": loop_name,
                        "loop_index": loop_idx,
                        "delta_edges": delta,
                        "new_counts": cn,
                        "resulting_pattern": patch.pattern_name,
                        "resulting_poles": patch.n_total_poles_welded,
                    }
    elif topology_kind == "circle_in_grid":
        for s in range(5):
            for delta in (+1, -1):
                cn = list(side_counts)
                cn[s] += delta
                if (s < 4 and cn[s] < 1) or (s == 4 and cn[4] < 4):
                    continue
                patch = gen_circle_in_grid(tuple(cn[:4]), cn[4])
                sc = score_patch_candidate(patch)
                tie_sc = sc + (0 if delta > 0 else 1,)
                if best_score is None or tie_sc < best_score:
                    best_score = tie_sc
                    best_req = {
                        "side_index": s,
                        "target": "inner_circle" if s == 4 else f"frame_side_{s}",
                        "delta_edges": delta,
                        "new_counts": cn,
                        "resulting_pattern": patch.pattern_name,
                        "resulting_poles": patch.n_total_poles_welded,
                    }

    assert best_req is not None
    return best_req


# ---------------------------------------------------------------------------
# Unified Bridge Pattern Search API
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    accepted: bool
    patch: PatchMesh | None
    simplicity: GapSimplicityReport
    parity_status: str  # "even_all_quad" | "odd_1_tri" | "declined"
    neighbor_request: dict[str, Any] | None = None
    score: tuple | None = None
    theoretical_min_poles: int | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def search_bridge_pattern(
    topology_kind: str,
    side_counts: list[int],
    *,
    target_rings: int = 2,
    genus: int = 0,
    n_boundary_loops: int | None = None,
    area_share: float = 0.05,
    normal_spread_deg: float = 15.0,
    total_abs_gauss_curv: float = 0.0,
    allow_parity_triangle: bool = True,
) -> SearchResult:
    """Top-level bridge pattern solver: gate simplicity -> search ILP/vocabulary -> parity repair."""
    if n_boundary_loops is None:
        n_boundary_loops = 1 if topology_kind == "disc" else 2

    simp = assess_gap_simplicity(
        topology_kind=topology_kind,
        side_counts=side_counts,
        genus=genus,
        n_boundary_loops=n_boundary_loops,
        area_share=area_share,
        normal_spread_deg=normal_spread_deg,
        total_abs_gauss_curv=total_abs_gauss_curv,
    )
    if not simp.accepted:
        return SearchResult(
            accepted=False,
            patch=None,
            simplicity=simp,
            parity_status="declined",
            diagnostics={"decline_reasons": simp.reasons, "fallback": simp.route_fallback},
        )

    if topology_kind == "disc":
        perim = sum(side_counts)
        if perim % 2 == 0:
            patch = _search_disc_even(side_counts)
            sc = score_patch_candidate(patch)
            tmin = theoretical_min_poles_disc(side_counts)
            return SearchResult(
                accepted=True,
                patch=patch,
                simplicity=simp,
                parity_status="even_all_quad",
                score=sc,
                theoretical_min_poles=tmin,
                diagnostics=analyze_patch_topology(patch),
            )
        else:
            req = compute_best_neighbor_parity_request("disc", side_counts)
            if not allow_parity_triangle:
                return SearchResult(
                    accepted=False,
                    patch=None,
                    simplicity=simp,
                    parity_status="odd_needs_neighbor",
                    neighbor_request=req,
                )
            cands: list[PatchMesh] = []
            for ci in range(len(side_counts)):
                p = _attach_parity_tri_corner_snip(side_counts, ci)
                if p is not None and p.side_counts == list(side_counts):
                    cands.append(p)
            assert cands, f"Odd parity repair failed for {side_counts}"
            best = min(cands, key=score_patch_candidate)
            if analyze_patch_topology(best)["min_sj_2d"] <= 1e-4:
                p_pil = pillow_disc(best)
                if score_patch_candidate(p_pil) < score_patch_candidate(best):
                    best = p_pil
            sc = score_patch_candidate(best)
            return SearchResult(
                accepted=True,
                patch=best,
                simplicity=simp,
                parity_status="odd_1_tri",
                neighbor_request=req,
                score=sc,
                diagnostics=analyze_patch_topology(best),
            )

    if topology_kind == "annulus":
        n_out, n_in = side_counts
        odd = abs(n_out - n_in) % 2 == 1
        req = compute_best_neighbor_parity_request("annulus", side_counts) if odd else None
        if odd and not allow_parity_triangle:
            return SearchResult(
                accepted=False,
                patch=None,
                simplicity=simp,
                parity_status="odd_needs_neighbor",
                neighbor_request=req,
            )
        cands = []
        ring_opts = sorted({max(1, target_rings - 1), target_rings, target_rings + 1})
        for r in ring_opts:
            for pref_mp in (True, False):
                cands.append(gen_annulus_reduced(n_out, n_in, target_rings=r, prefer_minpole=pref_mp))
        best = min(cands, key=score_patch_candidate)
        sc = score_patch_candidate(best)
        return SearchResult(
            accepted=True,
            patch=best,
            simplicity=simp,
            parity_status="odd_1_tri" if odd else "even_all_quad",
            neighbor_request=req,
            score=sc,
            theoretical_min_poles=0 if n_out == n_in else (abs(n_out - n_in) // 2) * 2,
            diagnostics=analyze_patch_topology(best),
        )

    if topology_kind == "circle_in_grid":
        frame = tuple(side_counts[:4])
        n_c = side_counts[4]
        odd = abs(sum(frame) - n_c) % 2 == 1
        req = compute_best_neighbor_parity_request("circle_in_grid", side_counts) if odd else None
        if odd and not allow_parity_triangle:
            return SearchResult(
                accepted=False,
                patch=None,
                simplicity=simp,
                parity_status="odd_needs_neighbor",
                neighbor_request=req,
            )
        best = gen_circle_in_grid(frame, n_c, support_rings=max(1, target_rings - 1))
        sc = score_patch_candidate(best)
        return SearchResult(
            accepted=True,
            patch=best,
            simplicity=simp,
            parity_status="odd_1_tri" if odd else "even_all_quad",
            neighbor_request=req,
            score=sc,
            theoretical_min_poles=0 if sum(frame) == n_c else (abs(sum(frame) - n_c) // 2) * 2,
            diagnostics=analyze_patch_topology(best),
        )

    raise ValueError(f"Unsupported topology_kind={topology_kind}")
