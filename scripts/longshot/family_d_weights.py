#!/usr/bin/env python3
"""Family D long-shot prototypes:
- L15: Probabilistic plane quadrics QEM (Trettner & Kobbelt EG 2020, Numba JIT)
- L16: Mesh-saliency weights (Lee, Varshney, Jacobs SIGGRAPH 2005 multi-scale DoG mean curvature -> QEM face_weights)
- L17: Thickness-aware weights (Shape Diameter Function via Open3D cone ray-casting -> QEM face_weights)
- L18: Cavity / accessibility weights (router recipe recipes/longshot/l18_cavity_accessibility.json)
- L19: Nanite-style cluster DAG cut using meshoptimizer SIMPLIFY_LOCK_BORDER

Re-runnable standalone CLI; writes only under --out.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import meshoptimizer
import numba
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    build_o3d_scene,
    decimate_with_weights,
    face_normals_and_areas,
    load_welded_mesh,
    mesh_bbox_diag,
    run_fymesher,
    weld_exact_ordered,
    write_obj,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ L15: Probabilistic Quadrics (Numba)

@numba.njit(cache=False)
def _heap_push(h_cost, h_a, h_b, h_va, h_vb, size, cost, a, b, va, vb):
    i = size
    h_cost[i] = cost
    h_a[i] = a
    h_b[i] = b
    h_va[i] = va
    h_vb[i] = vb
    while i > 0:
        p = (i - 1) >> 1
        if h_cost[p] <= h_cost[i]:
            break
        h_cost[p], h_cost[i] = h_cost[i], h_cost[p]
        h_a[p], h_a[i] = h_a[i], h_a[p]
        h_b[p], h_b[i] = h_b[i], h_b[p]
        h_va[p], h_va[i] = h_va[i], h_va[p]
        h_vb[p], h_vb[i] = h_vb[i], h_vb[p]
        i = p
    return size + 1


@numba.njit(cache=False)
def _heap_pop(h_cost, h_a, h_b, h_va, h_vb, size):
    c0, a0, b0, va0, vb0 = h_cost[0], h_a[0], h_b[0], h_va[0], h_vb[0]
    size -= 1
    if size > 0:
        h_cost[0] = h_cost[size]
        h_a[0] = h_a[size]
        h_b[0] = h_b[size]
        h_va[0] = h_va[size]
        h_vb[0] = h_vb[size]
        i = 0
        while True:
            l = (i << 1) + 1
            r = l + 1
            s = i
            if l < size and h_cost[l] < h_cost[s]:
                s = l
            if r < size and h_cost[r] < h_cost[s]:
                s = r
            if s == i:
                break
            h_cost[s], h_cost[i] = h_cost[i], h_cost[s]
            h_a[s], h_a[i] = h_a[i], h_a[s]
            h_b[s], h_b[i] = h_b[i], h_b[s]
            h_va[s], h_va[i] = h_va[i], h_va[s]
            h_vb[s], h_vb[i] = h_vb[i], h_vb[s]
            i = s
    return c0, a0, b0, va0, vb0, size


@numba.njit(cache=False)
def _q_eval(q, x, y, z):
    # q = [a00, a01, a02, a11, a12, a22, b0, b1, b2, c] for x^T A x - 2 b^T x + c
    return (
        q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + q[3] * y * y
        + 2.0 * q[4] * y * z
        + q[5] * z * z
        - 2.0 * (q[6] * x + q[7] * y + q[8] * z)
        + q[9]
    )


@numba.njit(cache=False)
def _q_solve(q):
    m00, m01, m02 = q[0], q[1], q[2]
    m11, m12, m22 = q[3], q[4], q[5]
    r0, r1, r2 = q[6], q[7], q[8]
    c00 = m11 * m22 - m12 * m12
    c01 = -(m01 * m22 - m12 * m02)
    c02 = m01 * m12 - m11 * m02
    det = m00 * c00 + m01 * c01 + m02 * c02
    tr = abs(m00 + m11 + m22)
    if tr < 1e-30 or abs(det) < 1e-12 * tr * tr * tr:
        return False, 0.0, 0.0, 0.0
    c11 = m00 * m22 - m02 * m02
    c12 = -(m00 * m12 - m01 * m02)
    c22 = m00 * m11 - m01 * m01
    inv = 1.0 / det
    x = (c00 * r0 + c01 * r1 + c02 * r2) * inv
    y = (c01 * r0 + c11 * r1 + c12 * r2) * inv
    z = (c02 * r0 + c12 * r1 + c22 * r2) * inv
    return True, x, y, z


@numba.njit(cache=False)
def _place_prob_edge(Q, pos, is_bnd, a, b, half_edge_only):
    q = Q[a] + Q[b]
    ax, ay, az = pos[a, 0], pos[a, 1], pos[a, 2]
    bx, by, bz = pos[b, 0], pos[b, 1], pos[b, 2]
    if half_edge_only:
        ca = _q_eval(q, ax, ay, az)
        cb = _q_eval(q, bx, by, bz)
        if is_bnd[a] and not is_bnd[b]:
            return max(ca, 0.0), ax, ay, az
        if is_bnd[b] and not is_bnd[a]:
            return max(cb, 0.0), bx, by, bz
        if ca <= cb:
            return max(ca, 0.0), ax, ay, az
        return max(cb, 0.0), bx, by, bz

    if is_bnd[a] and not is_bnd[b]:
        return max(_q_eval(q, ax, ay, az), 0.0), ax, ay, az
    if is_bnd[b] and not is_bnd[a]:
        return max(_q_eval(q, bx, by, bz), 0.0), bx, by, bz

    best_c = 1e300
    best_x, best_y, best_z = ax, ay, az
    ok, ox, oy, oz = _q_solve(q)
    if ok:
        mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
        elen = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
        dmid = math.sqrt((ox - mx) ** 2 + (oy - my) ** 2 + (oz - mz) ** 2)
        if dmid <= 2.0 * elen + 1e-12:
            c = _q_eval(q, ox, oy, oz)
            if c < best_c:
                best_c, best_x, best_y, best_z = c, ox, oy, oz
    for k in range(3):
        if k == 0:
            tx, ty, tz = ax, ay, az
        elif k == 1:
            tx, ty, tz = bx, by, bz
        else:
            tx, ty, tz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
        c = _q_eval(q, tx, ty, tz)
        if c < best_c:
            best_c, best_x, best_y, best_z = c, tx, ty, tz
    return max(best_c, 0.0), best_x, best_y, best_z


@numba.njit(cache=False)
def _qem_numba_core(
    V_in: np.ndarray,
    F_in: np.ndarray,
    target_faces: int,
    sigma_p: float,
    sigma_n: float,
    crease_cos: float,
    crease_weight: float,
    half_edge_only: bool,
):
    """Fast Numba QEM supporting Trettner-Kobbelt probabilistic plane quadrics (sigma_p, sigma_n) and half-edge mode."""
    nv = V_in.shape[0]
    nf = F_in.shape[0]
    pos = V_in.copy()
    tris = F_in.copy()
    falive = np.ones(nf, dtype=np.uint8)
    valive = np.ones(nv, dtype=np.uint8)
    ver = np.zeros(nv, dtype=np.int32)

    # Linked-list vertex -> face incidences (dynamic, zero allocations in loop)
    head = np.full(nv, -1, dtype=np.int32)
    nxt = np.full(3 * nf, -1, dtype=np.int32)
    f_of = np.empty(3 * nf, dtype=np.int32)
    slot = 0
    for fi in range(nf):
        for k in range(3):
            v = tris[fi, k]
            f_of[slot] = fi
            nxt[slot] = head[v]
            head[v] = slot
            slot += 1

    # Compute probabilistic plane quadrics (Trettner & Kobbelt EG 2020):
    # Q(x) = x^T A x - 2 b^T x + c, weighted by face area
    Q = np.zeros((nv, 10), dtype=np.float64)
    sp2 = sigma_p * sigma_p
    sn2 = sigma_n * sigma_n
    fn = np.zeros((nf, 3), dtype=np.float64)
    for fi in range(nf):
        i0, i1, i2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
        e1x = pos[i1, 0] - pos[i0, 0]
        e1y = pos[i1, 1] - pos[i0, 1]
        e1z = pos[i1, 2] - pos[i0, 2]
        e2x = pos[i2, 0] - pos[i0, 0]
        e2y = pos[i2, 1] - pos[i0, 1]
        e2z = pos[i2, 2] - pos[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen <= 1e-30:
            continue
        area = 0.5 * nlen
        nx /= nlen
        ny /= nlen
        nz /= nlen
        fn[fi, 0], fn[fi, 1], fn[fi, 2] = nx, ny, nz
        # Centroid p
        px = (pos[i0, 0] + pos[i1, 0] + pos[i2, 0]) / 3.0
        py = (pos[i0, 1] + pos[i1, 1] + pos[i2, 1]) / 3.0
        pz = (pos[i0, 2] + pos[i1, 2] + pos[i2, 2]) / 3.0
        np_dot = nx * px + ny * py + nz * pz
        p2 = px * px + py * py + pz * pz
        # Probabilistic plane quadric (Trettner & Kobbelt 2020):
        # A = n n^T + sn2 * I
        # b = (n.p) n + sn2 * p
        # c = (n.p)^2 + sn2 * ||p||^2 + sp2 * (1 + 3*sn2)
        q0 = area * (nx * nx + sn2)
        q1 = area * (nx * ny)
        q2 = area * (nx * nz)
        q3 = area * (ny * ny + sn2)
        q4 = area * (ny * nz)
        q5 = area * (nz * nz + sn2)
        q6 = area * (np_dot * nx + sn2 * px)
        q7 = area * (np_dot * ny + sn2 * py)
        q8 = area * (np_dot * nz + sn2 * pz)
        q9 = area * (np_dot * np_dot + sn2 * p2 + sp2 * (1.0 + 3.0 * sn2))
        for k in range(3):
            v = tris[fi, k]
            Q[v, 0] += q0
            Q[v, 1] += q1
            Q[v, 2] += q2
            Q[v, 3] += q3
            Q[v, 4] += q4
            Q[v, 5] += q5
            Q[v, 6] += q6
            Q[v, 7] += q7
            Q[v, 8] += q8
            Q[v, 9] += q9

    # Collect unique edges via sorted edge keys & add boundary/crease planes
    n_he = 3 * nf
    ekeys = np.empty(n_he, dtype=np.int64)
    efaces = np.empty(n_he, dtype=np.int32)
    for fi in range(nf):
        for k in range(3):
            a = tris[fi, k]
            b = tris[fi, (k + 1) % 3]
            if a > b:
                a, b = b, a
            ekeys[3 * fi + k] = (np.int64(a) << 32) | np.int64(b)
            efaces[3 * fi + k] = fi
    order = np.argsort(ekeys)

    is_bnd = np.zeros(nv, dtype=np.uint8)
    # Count unique edges and add constraint planes
    cap = max(n_he * 4, 1024)
    h_cost = np.empty(cap, dtype=np.float64)
    h_a = np.empty(cap, dtype=np.int32)
    h_b = np.empty(cap, dtype=np.int32)
    h_va = np.empty(cap, dtype=np.int32)
    h_vb = np.empty(cap, dtype=np.int32)
    h_size = 0

    idx = 0
    while idx < n_he:
        k0 = ekeys[order[idx]]
        end = idx + 1
        while end < n_he and ekeys[order[end]] == k0:
            end += 1
        cnt = end - idx
        a = np.int32(k0 >> 32)
        b = np.int32(k0 & 0xFFFFFFFF)
        edx = pos[b, 0] - pos[a, 0]
        edy = pos[b, 1] - pos[a, 1]
        edz = pos[b, 2] - pos[a, 2]
        elen2 = edx * edx + edy * edy + edz * edz
        if cnt == 1:
            is_bnd[a] = 1
            is_bnd[b] = 1
            f0 = efaces[order[idx]]
            cx = edy * fn[f0, 2] - edz * fn[f0, 1]
            cy = edz * fn[f0, 0] - edx * fn[f0, 2]
            cz = edx * fn[f0, 1] - edy * fn[f0, 0]
            cl = math.sqrt(cx * cx + cy * cy + cz * cz)
            if cl > 1e-30:
                cx /= cl
                cy /= cl
                cz /= cl
                w = crease_weight * elen2
                dp = cx * pos[a, 0] + cy * pos[a, 1] + cz * pos[a, 2]
                for v in (a, b):
                    Q[v, 0] += w * cx * cx
                    Q[v, 1] += w * cx * cy
                    Q[v, 2] += w * cx * cz
                    Q[v, 3] += w * cy * cy
                    Q[v, 4] += w * cy * cz
                    Q[v, 5] += w * cz * cz
                    Q[v, 6] += w * dp * cx
                    Q[v, 7] += w * dp * cy
                    Q[v, 8] += w * dp * cz
                    Q[v, 9] += w * dp * dp
        elif cnt == 2:
            f0 = efaces[order[idx]]
            f1 = efaces[order[idx + 1]]
            dotn = fn[f0, 0] * fn[f1, 0] + fn[f0, 1] * fn[f1, 1] + fn[f0, 2] * fn[f1, 2]
            if dotn < crease_cos:
                for ff in (f0, f1):
                    cx = edy * fn[ff, 2] - edz * fn[ff, 1]
                    cy = edz * fn[ff, 0] - edx * fn[ff, 2]
                    cz = edx * fn[ff, 1] - edy * fn[ff, 0]
                    cl = math.sqrt(cx * cx + cy * cy + cz * cz)
                    if cl > 1e-30:
                        cx /= cl
                        cy /= cl
                        cz /= cl
                        w = crease_weight * elen2
                        dp = cx * pos[a, 0] + cy * pos[a, 1] + cz * pos[a, 2]
                        for v in (a, b):
                            Q[v, 0] += w * cx * cx
                            Q[v, 1] += w * cx * cy
                            Q[v, 2] += w * cx * cz
                            Q[v, 3] += w * cy * cy
                            Q[v, 4] += w * cy * cz
                            Q[v, 5] += w * cz * cz
                            Q[v, 6] += w * dp * cx
                            Q[v, 7] += w * dp * cy
                            Q[v, 8] += w * dp * cz
                            Q[v, 9] += w * dp * dp
        idx = end

    # Initial heap push of all unique edges
    idx = 0
    while idx < n_he:
        k0 = ekeys[order[idx]]
        end = idx + 1
        while end < n_he and ekeys[order[end]] == k0:
            end += 1
        a = np.int32(k0 >> 32)
        b = np.int32(k0 & 0xFFFFFFFF)
        c, _, _, _ = _place_prob_edge(Q, pos, is_bnd, a, b, half_edge_only)
        h_size = _heap_push(h_cost, h_a, h_b, h_va, h_vb, h_size, c, a, b, 0, 0)
        idx = end

    faces_left = nf
    cos_turn = math.cos(math.radians(60.0))
    # Scratch buffers for neighbor checks
    nb_a = np.empty(256, dtype=np.int32)
    nb_b = np.empty(256, dtype=np.int32)

    while faces_left > target_faces and h_size > 0:
        c, a, b, va, vb, h_size = _heap_pop(h_cost, h_a, h_b, h_va, h_vb, h_size)
        if valive[a] == 0 or valive[b] == 0 or ver[a] != va or ver[b] != vb:
            continue

        # Collect 1-ring neighbors of a and b + shared faces count (link condition)
        na = 0
        shared_f = 0
        cur = head[a]
        while cur != -1:
            fi = f_of[cur]
            if falive[fi] != 0:
                t0, t1, t2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
                if t0 == b or t1 == b or t2 == b:
                    shared_f += 1
                for u in (t0, t1, t2):
                    if u != a and u != b:
                        dup = False
                        for j in range(na):
                            if nb_a[j] == u:
                                dup = True
                                break
                        if not dup and na < 256:
                            nb_a[na] = u
                            na += 1
            cur = nxt[cur]
        if shared_f == 0 or na >= 256:
            continue

        nb = 0
        cur = head[b]
        while cur != -1:
            fi = f_of[cur]
            if falive[fi] != 0:
                t0, t1, t2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
                for u in (t0, t1, t2):
                    if u != a and u != b:
                        dup = False
                        for j in range(nb):
                            if nb_b[j] == u:
                                dup = True
                                break
                        if not dup and nb < 256:
                            nb_b[nb] = u
                            nb += 1
            cur = nxt[cur]
        if nb >= 256:
            continue

        # Link condition: common neighbors == shared faces
        common = 0
        for i in range(na):
            u = nb_a[i]
            for j in range(nb):
                if nb_b[j] == u:
                    common += 1
                    break
        if common != shared_f:
            continue
        # Don't collapse two boundary vertices if edge isn't boundary (shared_f >= 2)
        if is_bnd[a] != 0 and is_bnd[b] != 0 and shared_f >= 2:
            continue

        _, nx, ny, nz = _place_prob_edge(Q, pos, is_bnd, a, b, half_edge_only)

        # Normal-flip check on all surviving incident faces of a and b
        bad = False
        for end_v in (a, b):
            cur = head[end_v]
            while cur != -1:
                fi = f_of[cur]
                if falive[fi] != 0:
                    t0, t1, t2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
                    if not ((t0 == a or t1 == a or t2 == a) and (t0 == b or t1 == b or t2 == b)):
                        # Old normal
                        ax0, ay0, az0 = pos[t0, 0], pos[t0, 1], pos[t0, 2]
                        ax1, ay1, az1 = pos[t1, 0], pos[t1, 1], pos[t1, 2]
                        ax2, ay2, az2 = pos[t2, 0], pos[t2, 1], pos[t2, 2]
                        ox = (ay1 - ay0) * (az2 - az0) - (az1 - az0) * (ay2 - ay0)
                        oy = (az1 - az0) * (ax2 - ax0) - (ax1 - ax0) * (az2 - az0)
                        oz = (ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)
                        ol = math.sqrt(ox * ox + oy * oy + oz * oz)
                        # New positions
                        if t0 == a or t0 == b:
                            ax0, ay0, az0 = nx, ny, nz
                        if t1 == a or t1 == b:
                            ax1, ay1, az1 = nx, ny, nz
                        if t2 == a or t2 == b:
                            ax2, ay2, az2 = nx, ny, nz
                        nnx = (ay1 - ay0) * (az2 - az0) - (az1 - az0) * (ay2 - ay0)
                        nny = (az1 - az0) * (ax2 - ax0) - (ax1 - ax0) * (az2 - az0)
                        nnz = (ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)
                        nl = math.sqrt(nnx * nnx + nny * nny + nnz * nnz)
                        if nl <= 1e-18:
                            bad = True
                            break
                        if ol > 1e-18 and (ox * nnx + oy * nny + oz * nnz) < cos_turn * ol * nl:
                            bad = True
                            break
                cur = nxt[cur]
            if bad:
                break
        if bad:
            continue

        # Execute collapse: merge b into a
        pos[a, 0], pos[a, 1], pos[a, 2] = nx, ny, nz
        for m in range(10):
            Q[a, m] += Q[b, m]
        if is_bnd[b] != 0:
            is_bnd[a] = 1
        valive[b] = 0
        ver[a] += 1
        ver[b] += 1

        # Update faces of b -> a, kill shared faces, splice b's list into a
        cur = head[b]
        while cur != -1:
            next_c = nxt[cur]
            fi = f_of[cur]
            if falive[fi] != 0:
                t0, t1, t2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
                if t0 == a or t1 == a or t2 == a:
                    falive[fi] = 0
                    faces_left -= 1
                else:
                    if t0 == b:
                        tris[fi, 0] = a
                    elif t1 == b:
                        tris[fi, 1] = a
                    elif t2 == b:
                        tris[fi, 2] = a
                    nxt[cur] = head[a]
                    head[a] = cur
            cur = next_c
        head[b] = -1

        # Re-push updated edges incident to a
        cur = head[a]
        na = 0
        while cur != -1:
            fi = f_of[cur]
            if falive[fi] != 0:
                for k in range(3):
                    u = tris[fi, k]
                    if u != a and valive[u] != 0:
                        dup = False
                        for j in range(na):
                            if nb_a[j] == u:
                                dup = True
                                break
                        if not dup and na < 256:
                            nb_a[na] = u
                            na += 1
            cur = nxt[cur]
        for i in range(na):
            u = nb_a[i]
            e0, e1 = (a, u) if a < u else (u, a)
            if h_size >= cap - 1:
                break
            cc, _, _, _ = _place_prob_edge(Q, pos, is_bnd, e0, e1, half_edge_only)
            h_size = _heap_push(h_cost, h_a, h_b, h_va, h_vb, h_size, cc, e0, e1, ver[e0], ver[e1])

    # Compact surviving vertices and faces
    vmap = np.full(nv, -1, dtype=np.int32)
    out_v = np.empty((nv, 3), dtype=np.float64)
    out_nv = 0
    out_f = np.empty((faces_left + 16, 3), dtype=np.int32)
    out_nf = 0
    for fi in range(nf):
        if falive[fi] == 0:
            continue
        t0, t1, t2 = tris[fi, 0], tris[fi, 1], tris[fi, 2]
        if t0 == t1 or t1 == t2 or t0 == t2:
            continue
        for k in range(3):
            v = tris[fi, k]
            if vmap[v] == -1:
                vmap[v] = out_nv
                out_v[out_nv, 0] = pos[v, 0]
                out_v[out_nv, 1] = pos[v, 1]
                out_v[out_nv, 2] = pos[v, 2]
                out_nv += 1
        out_f[out_nf, 0] = vmap[t0]
        out_f[out_nf, 1] = vmap[t1]
        out_f[out_nf, 2] = vmap[t2]
        out_nf += 1
    return out_v[:out_nv], out_f[:out_nf]


def run_l15(mesh_path: Path, budget: int, out_dir: Path, *, sigma_p_rel: float = 0.001, sigma_n: float = 0.05) -> dict[str, Any]:
    """L15: Probabilistic plane quadrics (Trettner & Kobbelt EG 2020)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    diag = max(mesh_bbox_diag(V), 1e-12)
    sigma_p = sigma_p_rel * diag
    Vo, Fo = _qem_numba_core(
        V,
        F,
        int(budget),
        float(sigma_p),
        float(sigma_n),
        math.cos(math.radians(35.0)),
        100.0,
        False,
    )
    cand = write_obj(out_dir / "candidate.obj", Vo, Fo)
    return {
        "arm": "l15_prob_quadrics",
        "rc": 0 if len(Fo) > 0 else 1,
        "candidate": str(cand) if len(Fo) > 0 else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": None,
        "sigma_p_rel": sigma_p_rel,
        "sigma_n": sigma_n,
        "tris": int(len(Fo)),
        "error": "" if len(Fo) > 0 else "empty output",
    }


def _mean_curvature_per_vertex(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Cotangent-weighted discrete mean curvature magnitude per vertex."""
    nv = len(V)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0
    # Cotangents at corners 0, 1, 2
    def cot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        cr = np.linalg.norm(np.cross(a, b), axis=1)
        dt = np.sum(a * b, axis=1)
        return np.clip(dt / np.maximum(cr, 1e-18), -100.0, 100.0)

    c0 = cot(v1 - v0, v2 - v0)
    c1 = cot(v2 - v1, v0 - v1)
    c2 = cot(v0 - v2, v1 - v2)
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    lap = np.zeros((nv, 3), dtype=np.float64)
    v_area = np.zeros(nv, dtype=np.float64)
    for (ia, ib, w) in ((F[:, 1], F[:, 2], c0), (F[:, 2], F[:, 0], c1), (F[:, 0], F[:, 1], c2)):
        d = w[:, None] * (V[ib] - V[ia])
        np.add.at(lap, ia, d)
        np.add.at(lap, ib, -d)
    for k in range(3):
        np.add.at(v_area, F[:, k], area / 3.0)
    H = 0.5 * np.linalg.norm(lap, axis=1) / np.maximum(v_area, 1e-18)
    # Clip extreme outliers (e.g., sharp spikes)
    p99 = float(np.percentile(H, 99)) if len(H) > 0 else 1.0
    return np.clip(H, 0.0, max(p99, 1e-12))


def run_l16(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path) -> dict[str, Any]:
    """L16: Mesh-saliency weights (Lee, Varshney, Jacobs SIGGRAPH 2005 multi-scale DoG curvature -> QEM)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    nv = len(V)
    diag = max(mesh_bbox_diag(V), 1e-12)
    H = _mean_curvature_per_vertex(V, F)

    # Multi-scale Gaussian smoothing of mean curvature via k-NN approximation (fast & exact up to 150k verts)
    eps = 0.003 * diag
    scales = [2 * eps, 3 * eps, 4 * eps, 5 * eps, 6 * eps]
    k_nn = min(32, max(8, nv - 1))
    tree = cKDTree(V)
    dists, idxs = tree.query(V, k=k_nn, workers=2)
    dists2 = dists * dists
    H_nbr = H[idxs]  # (nv, k_nn)

    def gauss_smooth(sig: float) -> np.ndarray:
        w = np.exp(-0.5 * dists2 / max(sig * sig, 1e-24))
        return np.sum(w * H_nbr, axis=1) / np.maximum(np.sum(w, axis=1), 1e-18)

    sal_total = np.zeros(nv, dtype=np.float64)
    for sig in scales:
        g1 = gauss_smooth(sig)
        g2 = gauss_smooth(2.0 * sig)
        s = np.abs(g1 - g2)
        s_max = float(np.max(s))
        if s_max > 1e-18:
            s_norm = s / s_max
            # Itti-Koch / Lee-Varshney nonlinear suppression factor (M - m_bar)^2
            # Local maxima average approximated by upper-quartile mean
            m_bar = float(np.mean(s_norm[s_norm >= np.percentile(s_norm, 75)]))
            factor = (1.0 - m_bar) ** 2
            sal_total += factor * s_norm

    s_mean = float(np.mean(sal_total)) if len(sal_total) else 1.0
    v_sal = sal_total / max(s_mean, 1e-12)
    # Map per-vertex saliency to per-face QEM weight in [0.25, 4.0] (smooth so non-salient areas don't explode)
    f_sal = (v_sal[F[:, 0]] + v_sal[F[:, 1]] + v_sal[F[:, 2]]) / 3.0
    fw = np.clip(0.25 + 1.5 * f_sal, 0.25, 4.0)

    cand = out_dir / "candidate.glb"
    res_q = decimate_with_weights(
        fymesher_bin,
        V,
        F,
        budget,
        cand,
        out_dir / "work",
        face_weights=fw,
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l16_mesh_saliency",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def run_l17(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, rays_per_face: int = 8) -> dict[str, Any]:
    """L17: Thickness-aware weights via Shape Diameter Function (inward cone ray-casts -> boost thin faces)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    nf = len(F)
    diag = max(mesh_bbox_diag(V), 1e-12)
    fn, fa = face_normals_and_areas(V, F)
    fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
    total_area = float(np.sum(fa))
    target_edge = math.sqrt(4.0 * max(total_area, 1e-18) / (math.sqrt(3.0) * max(budget, 1)))

    # Build orthonormal tangent frame per face for inward cone (half-angle 45 deg)
    ref = np.where(np.abs(fn[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
    t1 = np.cross(ref, fn)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-18)
    t2 = np.cross(fn, t1)

    # Deterministic cone ray offsets (1 center + ring of rays_per_face-1 at 35 deg)
    cone_vecs = [(0.0, 0.0, -1.0)]
    n_ring = max(1, rays_per_face - 1)
    ang = math.radians(35.0)
    sa, ca = math.sin(ang), math.cos(ang)
    for k in range(n_ring):
        phi = 2.0 * math.pi * k / n_ring
        cone_vecs.append((sa * math.cos(phi), sa * math.sin(phi), -ca))

    scene = build_o3d_scene(V, F)
    eps = 1e-4 * diag
    sdf_samples = np.full((nf, len(cone_vecs)), np.nan, dtype=np.float32)
    orig = (fc - eps * fn).astype(np.float32)
    chunk = 100_000
    for r_idx, (cx, cy, cz) in enumerate(cone_vecs):
        rdir = (cx * t1 + cy * t2 + cz * fn).astype(np.float32)
        for s in range(0, nf, chunk):
            e = min(nf, s + chunk)
            rays = np.ascontiguousarray(np.concatenate([orig[s:e], rdir[s:e]], axis=1), dtype=np.float32)
            ans = scene.cast_rays(o3d.core.Tensor(rays))
            t_hit = ans["t_hit"].numpy()
            n_hit = ans["primitive_normals"].numpy()
            # Valid opposite-wall hit: finite distance & opposite-facing normal (dot < 0.1)
            dot_n = np.sum(n_hit * fn[s:e].astype(np.float32), axis=1)
            ok = np.isfinite(t_hit) & (t_hit > eps) & (dot_n < 0.1)
            sdf_samples[s:e, r_idx] = np.where(ok, t_hit, np.nan)

    # Local diameter = median of valid cone ray hits; faces with no inward hits (open thin sheets!) get sdf = 0 -> treated as thin!
    with np.errstate(all="ignore"):
        sdf = np.nanmedian(sdf_samples, axis=1)
    # If >50% of faces have NaN (open sheet), thinness is driven by boundary proximity / sheet thickness = 0
    sdf = np.where(np.isfinite(sdf), sdf, 0.0)
    thr = 2.0 * target_edge
    # Raise weight smoothly up to 8.0 for faces thinner than 2 * target_edge
    thin_ratio = np.clip((thr - sdf) / max(thr, 1e-12), 0.0, 1.0)
    fw = 1.0 + 7.0 * (thin_ratio ** 2)

    cand = out_dir / "candidate.glb"
    res_q = decimate_with_weights(
        fymesher_bin,
        V,
        F,
        budget,
        cand,
        out_dir / "work",
        face_weights=fw,
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l17_sdf_thickness",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "thin_face_share": float(np.mean(sdf < thr)),
        "target_edge": target_edge,
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def run_l18(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path) -> dict[str, Any]:
    """L18: Cavity / accessibility weights via router recipe recipes/longshot/l18_cavity_accessibility.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = REPO_ROOT / "recipes" / "longshot" / "l18_cavity_accessibility.json"
    run_dir = out_dir / "router_out"
    res = run_fymesher(
        fymesher_bin,
        ["run", str(recipe), str(mesh_path), "-o", str(run_dir), "--set", f"budget.tris={int(budget)}"],
        time_file=out_dir / "arm.time",
    )
    cand = run_dir / "out.glb"
    return {
        "arm": "l18_cavity_ao",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


# ------------------------------------------------------------------------------------------------ L19: Cluster DAG (meshoptimizer)

def _partition_faces_spatial(V: np.ndarray, F: np.ndarray, face_indices: np.ndarray, max_tris: int = 128) -> list[np.ndarray]:
    """Recursive principal-axis inertial bisection into compact meshlets of <= max_tris."""
    if len(face_indices) <= max_tris:
        return [face_indices]
    fc = (V[F[face_indices, 0]] + V[F[face_indices, 1]] + V[F[face_indices, 2]]) / 3.0
    centered = fc - np.mean(fc, axis=0)
    # Split along longest bbox axis (fast, deterministic, compact clusters)
    ext = centered.max(axis=0) - centered.min(axis=0)
    axis = int(np.argmax(ext))
    order = np.argsort(fc[:, axis], kind="mergesort")
    mid = len(order) // 2
    left = face_indices[order[:mid]]
    right = face_indices[order[mid:]]
    return _partition_faces_spatial(V, F, left, max_tris) + _partition_faces_spatial(V, F, right, max_tris)


def _simplify_meshlet_group(V32: np.ndarray, group_faces: np.ndarray, target_ratio: float = 0.5) -> tuple[np.ndarray, float]:
    """Simplify a cluster group with meshoptimizer SIMPLIFY_LOCK_BORDER (matching clusterlod.h)."""
    # Extract local vertex buffer for this group
    uniq_v, inv = np.unique(group_faces.ravel(), return_inverse=True)
    local_idx = inv.astype(np.uint32)
    local_v = np.ascontiguousarray(V32[uniq_v], dtype=np.float32)
    target_idx = max(3, int(round((len(group_faces) * target_ratio))) * 3)
    target_idx = min(target_idx, len(local_idx))
    dst = np.empty_like(local_idx)
    res_err = np.zeros(1, dtype=np.float32)
    out_cnt = meshoptimizer.simplify(
        dst,
        local_idx,
        local_v,
        target_index_count=target_idx,
        target_error=1.0,
        options=meshoptimizer.SIMPLIFY_LOCK_BORDER,
        result_error=res_err,
    )
    if out_cnt < 3:
        return group_faces, 1e6
    out_local = dst[:out_cnt].reshape(-1, 3)
    out_global = uniq_v[out_local].astype(np.int32)
    return out_global, float(res_err[0])


def run_l19(mesh_path: Path, budget: int, out_dir: Path, *, max_meshlet_tris: int = 128) -> dict[str, Any]:
    """L19: Nanite-style Cluster DAG built bottom-up with meshoptimizer SIMPLIFY_LOCK_BORDER, cut at target budget."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    V32 = np.ascontiguousarray(V, dtype=np.float32)

    # Level 0 leaf meshlets
    leaf_idx_lists = _partition_faces_spatial(V, F, np.arange(len(F), dtype=np.int32), max_tris=max_meshlet_tris)
    # Each node: {id, faces (M,3), error, parent_error, centroid}
    nodes: list[dict[str, Any]] = []
    cur_level: list[int] = []
    for fidx in leaf_idx_lists:
        fs = F[fidx]
        cent = np.mean(V[fs.ravel()], axis=0)
        nid = len(nodes)
        nodes.append({"id": nid, "faces": fs, "error": 0.0, "parent_error": float("inf"), "centroid": cent})
        cur_level.append(nid)

    # Build DAG bottom-up until <= 2 nodes or no progress
    for _lvl in range(12):
        if len(cur_level) <= 2:
            break
        # Group current-level meshlets into spatially compact groups of 4 (adjacent via shared vertices / nearest centroid)
        v_to_nodes: dict[int, list[int]] = {}
        for nid in cur_level:
            for v in np.unique(nodes[nid]["faces"].ravel()):
                v_to_nodes.setdefault(int(v), []).append(nid)
        # Shared-vertex adjacency weights
        adj_w: dict[int, dict[int, int]] = {nid: {} for nid in cur_level}
        for nlist in v_to_nodes.values():
            if len(nlist) > 1 and len(nlist) <= 8:
                for i in range(len(nlist)):
                    a = nlist[i]
                    for j in range(i + 1, len(nlist)):
                        b = nlist[j]
                        adj_w[a][b] = adj_w[a].get(b, 0) + 1
                        adj_w[b][a] = adj_w[b].get(a, 0) + 1

        used: set[int] = set()
        groups: list[list[int]] = []
        # Deterministic greedy grouping of size 4 maximizing shared boundary vertices
        for nid in cur_level:
            if nid in used:
                continue
            grp = [nid]
            used.add(nid)
            while len(grp) < 4:
                best_nb = -1
                best_score = -1
                for g in grp:
                    for nb, w in adj_w[g].items():
                        if nb not in used and w > best_score:
                            best_score = w
                            best_nb = nb
                if best_nb == -1:
                    break
                grp.append(best_nb)
                used.add(best_nb)
            groups.append(grp)

        next_level: list[int] = []
        total_before = sum(len(nodes[n]["faces"]) for n in cur_level)
        total_after = 0
        for grp in groups:
            g_faces = np.concatenate([nodes[n]["faces"] for n in grp], axis=0)
            if len(grp) == 1 and len(g_faces) <= max_meshlet_tris // 2:
                # Too small to reduce further; carry upward unchanged
                next_level.append(grp[0])
                total_after += len(g_faces)
                continue
            simp_faces, step_err = _simplify_meshlet_group(V32, g_faces, target_ratio=0.5)
            # If borders completely locked simplification (no reduction), stop refining this group
            if len(simp_faces) >= int(0.95 * len(g_faces)):
                next_level.extend(grp)
                total_after += len(g_faces)
                continue
            group_err = max(nodes[n]["error"] for n in grp) + max(step_err, 1e-7)
            for n in grp:
                nodes[n]["parent_error"] = group_err
            # Split simplified group into ~2 parent meshlets
            sub_lists = _partition_faces_spatial(V, simp_faces, np.arange(len(simp_faces), dtype=np.int32), max_tris=max_meshlet_tris)
            for sidx in sub_lists:
                sfs = simp_faces[sidx]
                cent = np.mean(V[sfs.ravel()], axis=0)
                pid = len(nodes)
                nodes.append({"id": pid, "faces": sfs, "error": group_err, "parent_error": float("inf"), "centroid": cent})
                next_level.append(pid)
            total_after += len(simp_faces)
        if total_after >= int(0.95 * total_before):
            break
        cur_level = next_level

    # Cut DAG: for threshold tau, select all nodes with error <= tau < parent_error
    all_errs = sorted({n["error"] for n in nodes} | {n["parent_error"] for n in nodes if math.isfinite(n["parent_error"])})
    best_cut_faces = None
    best_diff = 10 ** 9
    best_tau = 0.0
    for tau in all_errs:
        sel = [n["faces"] for n in nodes if n["error"] <= tau < n["parent_error"]]
        if not sel:
            continue
        cnt = sum(len(s) for s in sel)
        # Prefer closest to budget (slight penalty for exceeding budget)
        diff = abs(cnt - budget) + (0.2 * max(0, cnt - budget))
        if diff < best_diff:
            best_diff = diff
            best_cut_faces = sel
            best_tau = tau

    if not best_cut_faces:
        return {"arm": "l19_cluster_dag", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "empty DAG cut"}

    F_cut = np.concatenate(best_cut_faces, axis=0)
    # Compact used vertices
    uniq_v, inv = np.unique(F_cut.ravel(), return_inverse=True)
    Vo = V[uniq_v]
    Fo = inv.reshape(-1, 3).astype(np.int32)
    cand = write_obj(out_dir / "candidate.obj", Vo, Fo)
    return {
        "arm": "l19_cluster_dag",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": None,
        "dag_nodes": len(nodes),
        "cut_tau": float(best_tau),
        "tris": int(len(Fo)),
        "error": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=["l15", "l16", "l17", "l18", "l19"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    inp = Path(args.input)
    if args.recipe == "l15":
        r = run_l15(inp, args.budget, out)
    elif args.recipe == "l16":
        r = run_l16(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l17":
        r = run_l17(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l18":
        r = run_l18(args.fymesher, inp, args.budget, out)
    else:
        r = run_l19(inp, args.budget, out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
