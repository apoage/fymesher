#!/usr/bin/env python3
"""FYM-GM2 step 2: what changed in the input the quad arm sees (raw vs consolidated), python side.

Usage: input_change.py <raw mesh> <consolidated mesh>   (numpy + trimesh; meshes <= 400k faces)
Prints one JSON line: per side faces / components / Euler / boundary edges / share of edges with dihedral > 35 deg
(the quad arm's default `feature_angle`), and for the consolidated mesh the NEW edges (an end point that is not a raw
vertex: zipper / union cuts / seal fills) with their dihedral histogram.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import trimesh

BINS = [0, 15, 35, 60, 90, 180]


def load(p):
    s = trimesh.load(p, force="mesh", process=False)
    m = trimesh.Trimesh(s.vertices, s.faces, process=False)
    m.merge_vertices(digits_vertex=6)
    return m


def dihedral(m):
    adj = m.face_adjacency
    ang = np.degrees(m.face_adjacency_angles)
    return adj, ang, m.face_adjacency_edges


def side(m):
    e = m.edges_sorted
    _, c = np.unique(e, axis=0, return_counts=True)
    adj, ang, ed = dihedral(m)
    return m, {"faces": int(len(m.faces)), "components": int(len(m.split(only_watertight=False))), "euler": int(m.euler_number),
               "boundary_edges": int((c == 1).sum()), "nonmanifold_edges": int((c > 2).sum()),
               "share_dihedral_gt35": round(float((ang > 35).mean()), 4)}, ang, ed


def main() -> int:
    raw, con = load(sys.argv[1]), load(sys.argv[2])
    _, r, _, _ = side(raw)
    _, c, ang, ed = side(con)
    key = lambda v: np.round(v, 6)
    rawset = {tuple(x) for x in key(raw.vertices)}
    new_v = np.array([tuple(x) not in rawset for x in key(con.vertices)])
    new_e = new_v[ed].any(1)
    h_all = np.histogram(ang, BINS)[0]
    h_new = np.histogram(ang[new_e], BINS)[0]
    c["new_vertices"] = int(new_v.sum())
    c["new_edges"] = int(new_e.sum())
    c["new_edge_dihedral_hist"] = {f"{a}-{b}": int(n) for a, b, n in zip(BINS, BINS[1:], h_new)}
    c["all_edge_dihedral_share"] = {f"{a}-{b}": round(float(n) / max(1, len(ang)), 4) for a, b, n in zip(BINS, BINS[1:], h_all)}
    c["new_edges_gt35"] = int((ang[new_e] > 35).sum())
    print(json.dumps({"raw": r, "con": c}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
