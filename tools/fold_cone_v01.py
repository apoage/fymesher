"""Folds and cones of a barrel working mesh (HIGH frame, Y up), the rework-1 S1b gate numbers.
fold = interior edge with dihedral (angle between the face normals) > 150 deg; cone = vertex with |angle defect| > 60 deg
(also > 30). Regions as tools/sing_regions_v01.py: rim (within 0.045 m of y = +-0.50, r > 0.30), lid (same band,
r <= 0.30), body. Prints JSON. Loads the mesh raw (no weld: the view of `fymesher field --weld=-1`, pinch-split
vertices stay apart); --weld welds exact duplicates first. python -I fold_cone_v01.py <mesh.glb> [--weld] [--dump cones.json]"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import glb_np  # noqa: E402

V, F = glb_np.load(sys.argv[1])
if "--weld" in sys.argv:
    _, inv = np.unique(V, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
else:
    inv = np.arange(len(V))
F = inv[F]
Vu = np.zeros((inv.max() + 1, 3))
Vu[inv] = V
V = Vu
nv = len(V)
ang = np.zeros(nv)
for k in range(3):
    a, b, c = V[F[:, k]], V[F[:, (k + 1) % 3]], V[F[:, (k + 2) % 3]]
    u, w = b - a, c - a
    cs = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300)
    np.add.at(ang, F[:, k], np.arccos(np.clip(cs, -1, 1)))
# boundary vertices: skip in the cone count (their defect is pi - angle sum)
E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
fid = np.tile(np.arange(len(F)), 3)
key = E[:, 0].astype(np.int64) * nv + E[:, 1]
o = np.argsort(key, kind="stable")
key, fid, E = key[o], fid[o], E[o]
uk, st, cnt = np.unique(key, return_index=True, return_counts=True)
bnd_v = np.zeros(nv, bool)
bnd_v[E[st[cnt == 1]].ravel()] = True
N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
two = st[cnt == 2]
d = np.degrees(np.arccos(np.clip((N[fid[two]] * N[fid[two + 1]]).sum(1), -1, 1)))
fold_e = E[two[d > 150]]
K = np.degrees(np.abs(2 * np.pi - ang))
K[bnd_v] = 0
y, r = V[:, 1], np.hypot(V[:, 0], V[:, 2])
end = (np.abs(y - 0.5) < 0.045) | (np.abs(y + 0.5) < 0.045)
reg = np.where(end & (r > 0.30), "rim", np.where(end, "lid", "body"))
fm = V[fold_e].mean(1) if len(fold_e) else np.zeros((0, 3))
fy, fr_ = fm[:, 1], np.hypot(fm[:, 0], fm[:, 2])
fend = (np.abs(fy - 0.5) < 0.045) | (np.abs(fy + 0.5) < 0.045)
freg = np.where(fend & (fr_ > 0.30), "rim", np.where(fend, "lid", "body"))
out = {"faces": int(len(F)), "verts": nv, "boundary_edges": int((cnt == 1).sum()), "euler": int(nv - len(uk) + len(F)),
       "folds_gt150": int(len(fold_e)), "max_dihedral": float(d.max()) if len(d) else 0.0,
       "regions": {g: {"verts": int((reg == g).sum()), "cones_gt30": int(((reg == g) & (K > 30)).sum()),
                       "cones_gt60": int(((reg == g) & (K > 60)).sum()), "folds": int((freg == g).sum())}
                   for g in ("rim", "lid", "body")}}
print(json.dumps(out))
if "--dump" in sys.argv:
    i = np.nonzero(K > 60)[0]
    json.dump({"cones": [{"p": V[j].tolist(), "K": float(K[j]), "region": str(reg[j])} for j in i],
               "folds": [{"p": V[e].mean(0).tolist()} for e in fold_e]}, open(sys.argv[sys.argv.index("--dump") + 1], "w"))
