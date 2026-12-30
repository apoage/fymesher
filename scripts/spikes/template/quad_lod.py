"""Topology-preserving symmetric quad-chord (dual-loop) LOD decimator.

Removes complete quad strips (dual loops / chords) from a pure-quad artist mesh while:
  - keeping 100% pure quads (zero triangles, zero n-gons),
  - maintaining edge-manifoldness, consistent orientation, and interior valence >= 3,
  - preserving bilateral X-symmetry by collapsing mirrored chord pairs together,
  - preserving semantic feature loops (eyes, mouth, nose, joints) via protection weights,
  - recording a coarse-to-fine vertex lineage so LOD0/LOD1/LOD2 deform together: exact (nested) only for the two
    procedural primitives; for the organic templates it is a nearest-vertex map (a coarse vertex can sit up to
    several LOD2 edge lengths from its representative, see docs/research/TEMPLATE_LIBRARY_v0.md).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from common import compute_face_normals_areas


@dataclass
class QuadLodLevel:
    name: str
    V: np.ndarray              # (N, 3) float64
    Q: np.ndarray              # (M, 4) int32
    # For each coarse vertex i, list of fine-mesh (LOD_hi) vertex indices merged into it
    fine_groups: list[list[int]]
    # Representative fine vertex index closest to each coarse vertex
    rep_fine_idx: np.ndarray   # (N,) int32


def _build_edge_to_quads(Q: np.ndarray, alive_q: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    e2q: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for qi in np.flatnonzero(alive_q):
        q = Q[qi]
        for ei in range(4):
            a, b = int(q[ei]), int(q[(ei + 1) % 4])
            key = (a, b) if a < b else (b, a)
            e2q[key].append((int(qi), ei))
    return e2q


def _extract_simple_chords(
    Q: np.ndarray,
    alive_q: np.ndarray,
) -> list[tuple[list[int], list[tuple[int, int]]]]:
    """Extract all simple dual chords: list of (quad_indices, transverse_edges_oriented_a_to_b).

    Every transverse edge (a_i, b_i) is oriented consistently along the strip so rail A = {a_i}
    and rail B = {b_i} are the two sides of the quad strip.
    """
    e2q = _build_edge_to_quads(Q, alive_q)
    visited_e: set[tuple[int, int]] = set()
    chords: list[tuple[list[int], list[tuple[int, int]]]] = []

    def step_through(qi: int, a: int, b: int) -> tuple[int, int]:
        """Given entry directed edge (a, b) of quad qi, return opposite directed edge (a_next, b_next)
        preserving rail sides (a_next adjacent to a, b_next adjacent to b)."""
        q = [int(x) for x in Q[qi]]
        ia = q.index(a)
        ib = q.index(b)
        if (ia + 1) % 4 == ib:
            # quad is [a, b, b_next, a_next]
            return q[(ia + 3) % 4], q[(ia + 2) % 4]
        else:
            # quad is [b, a, a_next, b_next]
            return q[(ia + 1) % 4], q[(ia + 2) % 4]

    for start_key in list(e2q.keys()):
        if start_key in visited_e:
            continue
        inc0 = e2q[start_key]
        if len(inc0) == 0 or len(inc0) > 2:
            visited_e.add(start_key)
            continue
        a0, b0 = start_key

        def walk_dir(first_qi: int, a: int, b: int) -> tuple[list[int], list[tuple[int, int]], str]:
            qs: list[int] = []
            es: list[tuple[int, int]] = []
            seen_q: set[int] = set()
            cur_qi = first_qi
            ca, cb = a, b
            while True:
                if cur_qi in seen_q:
                    return qs, es, "invalid"
                seen_q.add(cur_qi)
                qs.append(cur_qi)
                na, nb = step_through(cur_qi, ca, cb)
                nkey = (na, nb) if na < nb else (nb, na)
                if nkey == start_key:
                    # Closed loop! Check orientation consistency (no Mobius twist)
                    if na == a0 and nb == b0 and len(qs) >= 3:
                        return qs, es, "closed"
                    return qs, es, "invalid"
                es.append((na, nb))
                inc = e2q.get(nkey, [])
                if len(inc) == 1:
                    # Exited cleanly at a genuine mesh boundary edge
                    return qs, es, "boundary"
                if len(inc) != 2:
                    return qs, es, "invalid"
                nxt_q = inc[0][0] if inc[1][0] == cur_qi else inc[1][0]
                cur_qi = nxt_q
                ca, cb = na, nb

        qs1, es1, st1 = walk_dir(inc0[0][0], a0, b0)
        if st1 == "closed":
            all_q = qs1
            all_e = [(a0, b0)] + es1
        elif st1 == "boundary":
            if len(inc0) == 1:
                all_q = qs1
                all_e = [(a0, b0)] + es1
            else:
                qs2, es2, st2 = walk_dir(inc0[1][0], a0, b0)
                if st2 != "boundary":
                    for u, v in es1 + es2 + [(a0, b0)]:
                        visited_e.add((u, v) if u < v else (v, u))
                    continue
                all_q = qs2[::-1] + qs1
                all_e = es2[::-1] + [(a0, b0)] + es1
        else:
            for u, v in es1 + [(a0, b0)]:
                visited_e.add((u, v) if u < v else (v, u))
            continue

        for u, v in all_e:
            visited_e.add((u, v) if u < v else (v, u))

        # Check simplicity: unique quads, disjoint rails, unique vertices per rail
        if len(all_q) != len(set(all_q)):
            continue
        rail_a = [u for u, _ in all_e]
        rail_b = [v for _, v in all_e]
        if len(rail_a) != len(set(rail_a)) or len(rail_b) != len(set(rail_b)):
            continue
        if set(rail_a) & set(rail_b):
            continue
        chords.append((all_q, all_e))

    return chords


def _can_collapse_chord_set(
    V: np.ndarray,
    Q: np.ndarray,
    alive_q: np.ndarray,
    chord_quads: set[int],
    pairs: list[tuple[int, int]],
    protected_verts: set[int],
    boundary_verts: set[int],
    midline_verts: set[int],
    v_to_q: dict[int, set[int]],
    fn_cur: np.ndarray,
) -> tuple[bool, dict[int, int], dict[int, np.ndarray]]:
    """Verify exact manifold, pure-quad, non-flip, valence>=3 safety for collapsing `pairs`."""
    # Map each merged vertex to canonical survivor using union-find
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    # Check protection rules: never merge two distinct protected feature vertices across a non-feature strip
    for a, b in pairs:
        if a in protected_verts and b in protected_verts:
            return False, {}, {}
        # Never merge boundary vertex with another distinct boundary vertex unless it's a boundary edge itself
        # (merging across a tiny opening like an eyelid slit would pinch it shut)
        if a in boundary_verts and b in boundary_verts:
            # Check whether (a, b) is actually a boundary edge of the mesh? If not, forbid!
            # Actually a transverse edge of a chord starting at boundary IS a boundary edge!
            # Wait: allow boundary-edge collapse (shrinks boundary loop cleanly) ONLY if not protected.
            pass
        ra, rb = find(a), find(b)
        if ra != rb:
            # Keep protected / midline / boundary vertex as survivor key
            if rb in protected_verts or (rb in midline_verts and ra not in midline_verts):
                ra, rb = rb, ra
            parent[rb] = ra

    # Collect groups of merged vertices -> new vertex position
    groups: dict[int, list[int]] = defaultdict(list)
    touched_verts: set[int] = set()
    for a, b in pairs:
        touched_verts.add(a)
        touched_verts.add(b)
    for v in touched_verts:
        groups[find(v)].append(v)

    # Disallow chaining > 2 vertices except symmetric midline merges (<= 3)
    for root, members in groups.items():
        if len(members) > 3:
            return False, {}, {}

    new_pos: dict[int, np.ndarray] = {}
    vmap: dict[int, int] = {}
    for root, members in groups.items():
        for m in members:
            vmap[m] = root
        prot_m = [m for m in members if m in protected_verts]
        mid_m = [m for m in members if m in midline_verts]
        bnd_m = [m for m in members if m in boundary_verts]
        if prot_m:
            pos = V[prot_m].mean(axis=0)
        elif mid_m:
            pos = V[mid_m].mean(axis=0)
            pos[0] = 0.0
        elif bnd_m:
            pos = V[bnd_m].mean(axis=0)
        else:
            pos = V[members].mean(axis=0)
        # If symmetric pair merged across x=0, enforce x=0
        if len(members) == 2 and V[members[0], 0] * V[members[1], 0] < -1e-6:
            pos[0] = 0.0
        new_pos[root] = pos

    # Gather all surviving quads incident to any touched vertex
    affected_q: set[int] = set()
    for v in touched_verts:
        for qi in v_to_q.get(v, ()):
            if alive_q[qi] and qi not in chord_quads:
                affected_q.add(qi)

    # Also collect 1-ring of affected edges to check manifoldness & duplicate quads
    new_edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    seen_quad_keys: set[tuple[int, int, int, int]] = set()
    # We must also count unaffected quads sharing an edge with affected quads
    edge_check_quads: set[int] = set(affected_q)
    for qi in affected_q:
        for v in Q[qi]:
            for qj in v_to_q.get(int(v), ()):
                if alive_q[qj] and qj not in chord_quads:
                    edge_check_quads.add(qj)

    vert_valence: dict[int, set[int]] = defaultdict(set)
    for qi in edge_check_quads:
        q = Q[qi]
        nq = [vmap.get(int(x), int(x)) for x in q]
        # Pure-quad check: all 4 vertices must remain distinct!
        if len(set(nq)) != 4:
            return False, {}, {}
        qkey = tuple(sorted(nq))
        if qkey in seen_quad_keys:
            return False, {}, {}
        seen_quad_keys.add(qkey)
        for ei in range(4):
            u, w = nq[ei], nq[(ei + 1) % 4]
            ek = (u, w) if u < w else (w, u)
            new_edge_counts[ek] += 1
            if new_edge_counts[ek] > 2:
                return False, {}, {}
            vert_valence[u].add(w)
            vert_valence[w].add(u)

        # Geometric sanity on affected quads: no normal flip or near-zero area
        if qi in affected_q:
            pts = np.array([new_pos.get(x, V[x]) for x in nq], dtype=np.float64)
            c = np.cross(pts[2] - pts[0], pts[3] - pts[1])
            cl = float(np.linalg.norm(c))
            if cl < 1e-10:
                return False, {}, {}
            if float(np.dot(c / cl, fn_cur[qi])) < 0.25:
                return False, {}, {}
            # Check convex / non-bowtie quad corners (all 4 corner triangle normals agree)
            for k in range(4):
                p0, p1, p2 = pts[k], pts[(k + 1) % 4], pts[(k + 2) % 4]
                cc = np.cross(p1 - p0, p2 - p0)
                ccl = float(np.linalg.norm(cc))
                if ccl < 1e-11 or float(np.dot(cc / ccl, fn_cur[qi])) < 0.05:
                    return False, {}, {}

    # Check interior valence >= 3 on all new survivor vertices
    for root in groups:
        if root not in boundary_verts and len(vert_valence[root]) < 3:
            return False, {}, {}

    return True, vmap, new_pos


def decimate_quad_chords(
    V_in: np.ndarray,
    Q_in: np.ndarray,
    target_quads_ladder: list[int],
    *,
    protected_verts: Iterable[int] = (),
    feature_priority_verts: Iterable[int] = (),
    symmetric_x: bool = True,
    max_rounds: int = 400,
) -> list[QuadLodLevel]:
    """Build a multi-LOD pure-quad ladder by greedy symmetric dual-chord collapse.

    `target_quads_ladder` should be sorted descending (e.g. [11144, 3000, 1000]).
    Returns QuadLodLevel objects ordered from finest to coarsest matching the ladder.
    """
    V = V_in.astype(np.float64).copy()
    Q = Q_in.astype(np.int32).copy()
    n_v0 = len(V)
    alive_q = np.ones(len(Q), dtype=bool)
    fine_groups: list[list[int]] = [[i] for i in range(n_v0)]

    prot_set = set(int(i) for i in protected_verts)
    feat_set = set(int(i) for i in feature_priority_verts)

    # Identify initial boundary & X-midline vertices
    e2q0 = _build_edge_to_quads(Q, alive_q)
    boundary_verts: set[int] = set()
    for (a, b), inc in e2q0.items():
        if len(inc) == 1:
            boundary_verts.add(a)
            boundary_verts.add(b)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    midline_verts = {i for i in range(n_v0) if abs(V[i, 0]) < 1e-3 * diag}

    # Build mutable vertex -> incident quads map
    v_to_q: dict[int, set[int]] = defaultdict(set)
    for qi, q in enumerate(Q):
        for v in q:
            v_to_q[int(v)].add(qi)

    fn_cur, _ = compute_face_normals_areas(V, Q)

    targets = sorted(target_quads_ladder, reverse=True)
    results: list[QuadLodLevel] = []

    def snapshot(name: str) -> QuadLodLevel:
        q_idx = np.flatnonzero(alive_q)
        Q_sub = Q[q_idx]
        used = np.unique(Q_sub)
        remap = np.full(len(V), -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        V_out = V[used].copy()
        Q_out = remap[Q_sub].astype(np.int32)
        groups_out = [list(fine_groups[int(u)]) for u in used]
        reps = np.empty(len(used), dtype=np.int32)
        for ci, grp in enumerate(groups_out):
            d2 = np.sum((V_in[grp] - V_out[ci]) ** 2, axis=1)
            reps[ci] = grp[int(np.argmin(d2))]
        return QuadLodLevel(name=name, V=V_out, Q=Q_out, fine_groups=groups_out, rep_fine_idx=reps)

    t_idx = 0
    while t_idx < len(targets) and int(alive_q.sum()) <= targets[t_idx]:
        results.append(snapshot(f"lod_{len(targets) - 1 - t_idx}"))
        t_idx += 1

    # Greedy dual-chord collapse rounds
    round_no = 0
    while t_idx < len(targets) and round_no < max_rounds:
        round_no += 1
        chords = _extract_simple_chords(Q, alive_q)
        if not chords:
            break

        # Score each chord & pair with its X-mirror if symmetric_x
        centroids = []
        costs = []
        for qs, es in chords:
            arr_e = np.array(es, dtype=np.int32)
            mids = 0.5 * (V[arr_e[:, 0]] + V[arr_e[:, 1]])
            lens = np.linalg.norm(V[arr_e[:, 0]] - V[arr_e[:, 1]], axis=1)
            # Curvature proxy along the strip: mean angle between adjacent quad normals along the strip
            if len(qs) >= 2:
                dots = np.sum(fn_cur[qs[:-1]] * fn_cur[qs[1:]], axis=1)
                bend = float(np.mean(1.0 - np.clip(dots, -1.0, 1.0)))
            else:
                bend = 0.0
            # Penalize chords that touch feature-priority vertices (eyes, lips, nose, joints)
            feat_hits = sum(1 for a, b in es if a in feat_set or b in feat_set)
            feat_frac = feat_hits / max(len(es), 1)
            # Prefer collapsing short/thin strips first, balancing smoothness and feature preservation
            mean_len = float(np.mean(lens))
            max_len = float(np.max(lens))
            cost = (mean_len ** 1.35) * (1.0 + 0.35 * (max_len / max(mean_len, 1e-9))) * (1.0 + 1.5 * bend) * (1.0 + 2.0 * feat_frac)
            centroids.append(mids.mean(axis=0))
            costs.append(cost)

        centroids_arr = np.asarray(centroids, dtype=np.float64)
        # Find symmetric partner chord for each chord
        paired_used: set[int] = set()
        candidates: list[tuple[float, list[int]]] = []
        if symmetric_x and len(chords) > 1:
            tree = cKDTree(centroids_arr)
            for ci in range(len(chords)):
                if ci in paired_used:
                    continue
                c_ref = centroids_arr[ci].copy()
                c_ref[0] = -c_ref[0]
                d, cj = tree.query(c_ref)
                cj = int(cj)
                if cj == ci or abs(centroids_arr[ci, 0]) < 0.01 * diag:
                    # Self-symmetric midline chord
                    paired_used.add(ci)
                    candidates.append((costs[ci], [ci]))
                elif cj not in paired_used and d < 0.04 * diag and abs(len(chords[ci][0]) - len(chords[cj][0])) <= 2:
                    paired_used.add(ci)
                    paired_used.add(cj)
                    candidates.append((0.5 * (costs[ci] + costs[cj]), [ci, cj]))
                else:
                    paired_used.add(ci)
                    candidates.append((costs[ci] * 1.15, [ci]))
        else:
            candidates = [(costs[ci], [ci]) for ci in range(len(chords))]

        candidates.sort(key=lambda x: x[0])

        collapsed_any = False
        # Collapse disjoint cheap candidates per chord-extraction pass (never reuse stale vertex IDs)
        pass_collapsed = 0
        dirty_verts: set[int] = set()
        for _, c_idxs in candidates:
            if t_idx >= len(targets):
                break
            cur_q = int(alive_q.sum())
            if cur_q <= targets[t_idx]:
                results.append(snapshot(f"lod_{len(targets) - 1 - t_idx}"))
                t_idx += 1
                continue
            qs_set: set[int] = set()
            pairs: list[tuple[int, int]] = []
            cand_verts: set[int] = set()
            valid_still = True
            for ci in c_idxs:
                qs, es = chords[ci]
                if any(not alive_q[q] for q in qs):
                    valid_still = False
                    break
                for a, b in es:
                    if a in dirty_verts or b in dirty_verts:
                        valid_still = False
                        break
                    cand_verts.add(a)
                    cand_verts.add(b)
                if not valid_still:
                    break
                qs_set.update(qs)
                pairs.extend(es)
            if not valid_still:
                continue
            # Also require 1-ring around candidate vertices to be untouched this pass
            if any(int(v) in dirty_verts for qi in qs_set for v in Q[qi]):
                continue
            # Don't drastically overshoot target if a huge chord would drop below 70% of target
            if cur_q - len(qs_set) < int(0.65 * targets[t_idx]) and cur_q < int(1.3 * targets[t_idx]):
                continue
            ok, vmap, new_pos = _can_collapse_chord_set(
                V, Q, alive_q, qs_set, pairs, prot_set, boundary_verts, midline_verts, v_to_q, fn_cur
            )
            if not ok:
                continue

            # Apply collapse
            for qi in qs_set:
                alive_q[qi] = False
                for v in Q[qi]:
                    dirty_verts.add(int(v))
                    v_to_q[int(v)].discard(qi)

            affected_q: set[int] = set()
            for old_v, root in vmap.items():
                dirty_verts.add(old_v)
                dirty_verts.add(root)
                if old_v == root:
                    continue
                fine_groups[root].extend(fine_groups[old_v])
                fine_groups[old_v] = []
                if old_v in prot_set:
                    prot_set.add(root)
                if old_v in feat_set:
                    feat_set.add(root)
                if old_v in boundary_verts:
                    boundary_verts.add(root)
                if old_v in midline_verts:
                    midline_verts.add(root)
                for qi in list(v_to_q[old_v]):
                    if alive_q[qi]:
                        Q[qi][Q[qi] == old_v] = root
                        v_to_q[root].add(qi)
                        affected_q.add(qi)
                v_to_q[old_v].clear()

            for root, pos in new_pos.items():
                V[root] = pos
                for qi in v_to_q[root]:
                    if alive_q[qi]:
                        affected_q.add(qi)

            if affected_q:
                aq = np.fromiter(affected_q, dtype=np.int32)
                for v in Q[aq].ravel():
                    dirty_verts.add(int(v))
                fn_a, _ = compute_face_normals_areas(V, Q[aq])
                fn_cur[aq] = fn_a

            collapsed_any = True
            pass_collapsed += 1
            while t_idx < len(targets) and int(alive_q.sum()) <= targets[t_idx]:
                results.append(snapshot(f"lod_{len(targets) - 1 - t_idx}"))
                t_idx += 1
            if pass_collapsed >= 12:
                break

        if not collapsed_any:
            break

    # Emit any remaining target levels with whatever coarsest valid quad mesh was reached
    while t_idx < len(targets):
        results.append(snapshot(f"lod_{len(targets) - 1 - t_idx}"))
        t_idx += 1

    # Return ordered coarsest -> finest: LOD0, LOD1, LOD2
    results.reverse()
    for i, lv in enumerate(results):
        lv.name = f"LOD{i}"
    return results
