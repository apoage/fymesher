#!/usr/bin/env python3
"""FYM-GM2: per-component genus of a mesh: g_i = (2 - chi_i - b_i) / 2 (b_i = boundary loops). numpy + trimesh, <= 400k faces.
Usage: genus_parts.py <mesh>  -> one JSON line {components, genus_total, per component [faces, chi, loops, genus] (largest 12)}."""
import json
import sys
from collections import defaultdict

import numpy as np
import trimesh

s = trimesh.load(sys.argv[1], force="mesh", process=False)
m = trimesh.Trimesh(s.vertices, s.faces, process=False)
m.merge_vertices(digits_vertex=6)
lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
rows = []
for c in np.unique(lab):
    F = m.faces[lab == c]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    V = len(np.unique(F))
    chi = V - len(ue) + len(F)
    b = ue[cnt == 1]
    adj = defaultdict(list)
    for a, bb in b:
        adj[a].append(bb)
        adj[bb].append(a)
    seen, loops = set(), 0
    for v in adj:
        if v in seen:
            continue
        loops += 1
        st = [v]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            st += adj[x]
    rows.append([int(len(F)), int(chi), loops, (2 - chi - loops) / 2])
rows.sort(key=lambda r: -r[0])
print(json.dumps({"components": len(rows), "genus_total": sum(r[3] for r in rows), "parts": rows[:12]}))
