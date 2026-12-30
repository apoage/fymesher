"""FYM-TQ4 design A: rule-card checklist on one polygon mesh (numpy only; mesh-only rules).

score = 1 - sum(w_i * v_i) / sum(w_i); every v_i in [0,1] is a plain count / share / mean divided by a
fixed scale (rulecards_tq4_weights.json). The report lists every rule's measured value, so a score is
always explainable as 'these rules were violated by this much'. Rules needing detected landmarks or
feature curves (loops around rings, flow along features) are NOT in this file: that is design A's
second half (see the design doc); this file is the part computable from the candidate alone.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .mesh_io import PolyMeshData

WEIGHTS = json.loads((Path(__file__).with_name("rulecards_tq4_weights.json")).read_text())["rules"]


def _corner_angles(mesh: PolyMeshData):
    """Per-face list of interior corner angles (radians)."""
    V = mesh.V
    out = []
    for f in mesh.faces:
        P = V[f]
        a = np.roll(P, -1, 0) - P
        b = np.roll(P, 1, 0) - P
        na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
        c = np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, 1e-300)
        out.append(np.arccos(np.clip(c, -1, 1)))
    return out


def _loops(mesh: PolyMeshData):
    """Trace quad edge loops (opposite-edge walks). Returns (closed_edges, quad_loop_edges)."""
    faces = mesh.faces
    ef = mesh.edge_faces
    seen = set()
    closed = 0
    total = 0
    for fi, f in enumerate(faces):
        if len(f) != 4:
            continue
        for k in (0, 1):                      # the two edge directions of this quad
            e0 = tuple(sorted((f[k], f[(k + 1) % 4])))
            if e0 in seen:
                continue
            # walk both ways from the edge pair {e_k, e_{k+2}}; loop = chain of 'ladder rungs'
            chain = [e0]
            seen.add(e0)
            is_closed = False
            cur_f, cur_e = fi, e0
            # direction 1: cross the quad to the opposite edge, then step to the neighbour quad
            while True:
                q = faces[cur_f]
                i = None
                for j in range(4):
                    if tuple(sorted((q[j], q[(j + 1) % 4]))) == cur_e:
                        i = j; break
                opp = tuple(sorted((q[(i + 2) % 4], q[(i + 3) % 4])))
                if opp == e0:
                    is_closed = True; break
                seen.add(opp); chain.append(opp)
                nxt = [g for g in ef.get(opp, []) if g != cur_f]
                if len(nxt) != 1 or len(faces[nxt[0]]) != 4 or len(ef[opp]) != 2:
                    break
                cur_f, cur_e = nxt[0], opp
                if len(chain) > 4 * len(faces) + 8:
                    break
            total += len(chain)
            if is_closed:
                closed += len(chain)
    return closed, total


def check(mesh: PolyMeshData) -> dict:
    """Return {'score', 'violations': {rule: v}, 'measured': {rule: x}} for one mesh."""
    n_f = len(mesh.faces)
    n_v = len(mesh.V)
    if n_f == 0:
        return dict(score=0.0, violations={}, measured={})
    ar = np.array([len(f) for f in mesh.faces])
    quads = int((ar == 4).sum())
    val = np.array([len(a) for a in mesh.vert_adj])
    onq = np.zeros(n_v, bool)
    for f in mesh.faces:
        if len(f) == 4:
            onq[f] = True
    interior = np.ones(n_v, bool)
    for b in mesh.bnd_verts:
        interior[b] = False
    allq = np.ones(n_v, bool)
    for i, vf in enumerate(mesh.vert_faces):
        if any(len(mesh.faces[g]) != 4 for g in vf):
            allq[i] = False
    irregular = interior & ~((val == 4) & allq)
    m = {}
    m["R1_irregular_share"] = float(irregular.sum() / max(interior.sum(), 1))
    qv = onq & interior
    m["R2_high_valence_doublet"] = float((qv & ((val >= 6) | (val <= 2))).sum() / max(qv.sum(), 1))
    m["R3_nonquad_share"] = float((ar != 4).mean())
    m["R4_ngon_share"] = float((ar > 4).mean())
    ang = _corner_angles(mesh)
    qa = [a for f, a in zip(mesh.faces, ang) if len(f) == 4]
    m["R5_quad_squareness"] = float(np.mean([np.mean(np.abs(a - np.pi / 2)) / (np.pi / 4) for a in qa])) if qa else 1.0
    nonpl = []
    for f in mesh.faces:
        if len(f) != 4:
            continue
        P = mesh.V[f]
        n = np.cross(P[2] - P[0], P[3] - P[1])
        nn = np.linalg.norm(n)
        el = np.mean(np.linalg.norm(P - np.roll(P, -1, 0), axis=1))
        nonpl.append(abs(np.dot(P[1] - P[0], n)) / nn / max(el, 1e-300) if nn > 0 else 1.0)
    m["R6_quad_nonplanarity"] = float(np.mean(nonpl)) if nonpl else 1.0
    defect = np.full(n_v, 2 * np.pi)
    for f, a in zip(mesh.faces, ang):
        defect[f] -= a
    absd = np.abs(defect)
    idx = np.where(irregular)[0]
    if len(idx) == 0:
        m["R7_poles_on_curvature"] = 0.0
    else:
        thr = np.quantile(absd[interior], 0.75) if interior.any() else 0.0
        m["R7_poles_on_curvature"] = float((absd[idx] > thr).mean())
    closed, total = _loops(mesh)
    n_int_edges = sum(1 for e, fs in mesh.edge_faces.items() if len(fs) == 2)
    m["R8_open_loop_share"] = float(1.0 - closed / max(n_int_edges, 1))
    m["R9_doublet_share"] = float(((val == 2) & interior).sum() / max(n_v, 1))
    viol, wsum, acc = {}, 0.0, 0.0
    for k, cfg in WEIGHTS.items():
        v = min(1.0, m[k] / cfg["scale"])
        viol[k] = round(v, 5)
        wsum += cfg["weight"]; acc += cfg["weight"] * v
    return dict(score=round(1.0 - acc / wsum, 5), violations=viol, measured={k: round(x, 6) for k, x in m.items()})
