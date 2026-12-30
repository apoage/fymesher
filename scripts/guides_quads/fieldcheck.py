#!/usr/bin/env python3
"""FYM-G1q stages 'cross field' and 'integer / parametrisation' of the greedy route A, from a FYM_DEBUG_DIR dump
(work.glb, pf_o_q_n.f64, edges_a_b_dx_dy.i64, snap.u8, scale.txt: the LAST ladder rung the run tried).

Per guide ring (work vertices within 0.5 x the mean work edge of the ring and line-snapped = the guide's edge path):
- field_err_deg: mean angle between the vertex's 4-RoSy direction and the ring tangent (mod 90 deg; 0 = aligned).
- iso_share: share of the ring's work edges whose integer translation (dx, dy) across the edge has a zero component
  PERPENDICULAR to the ring (the two ends lie on the same lattice iso-line: what an exact alignment constraint in the
  sense of Bommes et al. 2009 enforces); 1 - iso_share = the share of ring edges where the iso-line steps off the ring.
- perp_sum: sum of the perpendicular integer steps around the ring (the net number of iso-lines the ring crosses).
Usage: fieldcheck.py <debug-dir> <guides.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

import loops as LP


def main(d: Path, gpath: Path) -> dict:
    m = trimesh.load(d / "work.glb", process=False, force="mesh")
    V = np.asarray(m.vertices, float)
    n = len(V)
    a = np.fromfile(d / "pf_o_q_n.f64", dtype="<f8").reshape(3, n, 3)
    o, q, nn = a[0], a[1], a[2]
    E = np.fromfile(d / "edges_a_b_dx_dy.i64", dtype="<i8").reshape(-1, 4)
    snap = np.fromfile(d / "snap.u8", dtype=np.uint8)
    s = float((d / "scale.txt").read_text())
    he = float(np.linalg.norm(V[m.edges_unique[:, 0]] - V[m.edges_unique[:, 1]], axis=1).mean())
    out = {}
    for g in LP.read_guide_loops(gpath):
        C = LP.resample(g["points"], True, s / 8)
        dv, tv, L = LP.closest_on_polyline(V, C, True)
        on = (dv <= 0.5 * he) & (snap == 1)
        idx = np.where(on)[0]
        # tangent at each vertex
        j = np.clip(np.searchsorted(np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1))]), tv) - 1, 0, len(C) - 1)
        T = np.roll(C, -1, axis=0)[j] - C[j]
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-300
        err = []
        for i in idx:
            qi = q[i] / (np.linalg.norm(q[i]) + 1e-300)
            c = abs(float(np.dot(qi, T[i])))
            ang = np.degrees(np.arccos(min(1.0, c)))
            err.append(min(ang, 90 - ang))
        sel = on[E[:, 0]] & on[E[:, 1]]
        zero, tot, psum = 0, 0, 0
        for ea, eb, dx, dy in E[sel]:
            e = V[eb] - V[ea]
            e /= np.linalg.norm(e) + 1e-300
            qa = q[ea] / (np.linalg.norm(q[ea]) + 1e-300)
            pa = np.cross(nn[ea], qa)
            # the component along the axis more perpendicular to the edge is the step across the iso-line
            perp = dy if abs(np.dot(e, qa)) >= abs(np.dot(e, pa)) else dx
            tot += 1
            zero += int(perp == 0)
            psum += int(perp) * (1 if tv[eb] >= tv[ea] else -1)
        out[g["id"]] = {"work_verts_on_ring": int(len(idx)), "field_err_deg": round(float(np.mean(err)), 2) if err else None,
                        "ring_work_edges": tot, "iso_share": round(zero / tot, 3) if tot else None, "perp_sum": int(psum),
                        "len_over_s": round(L / s, 2)}
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
