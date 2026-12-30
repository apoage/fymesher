"""Vertex angle-defect and fold counts per barrel region (HIGH frame, Y up), for a GLB (welded exactly first).
python -I geom_noise_v01.py <mesh.glb>"""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import glb_np  # noqa: E402
V, F = glb_np.load(sys.argv[1])
_, inv = np.unique(V, axis=0, return_inverse=True)
F = inv.reshape(-1)[F]
nv = F.max() + 1
Vw = np.zeros((nv, 3)); Vw[F.ravel()] = V[np.arange(len(V))][np.repeat(np.arange(len(F)), 3) * 0 + 0] if False else 0
Vu = np.zeros((nv, 3))
Vu[inv.reshape(-1)] = V
V = Vu
ang = np.zeros(nv)
for k in range(3):
    a, b, c = V[F[:, k]], V[F[:, (k + 1) % 3]], V[F[:, (k + 2) % 3]]
    u, w = b - a, c - a
    cs = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300)
    np.add.at(ang, F[:, k], np.arccos(np.clip(cs, -1, 1)))
K = np.degrees(np.abs(2 * np.pi - ang))
y, r = V[:, 1], np.hypot(V[:, 0], V[:, 2])
end = (np.abs(y - 0.5) < 0.045) | (np.abs(y + 0.5) < 0.045)
rim = end & (r > 0.30)
for nm, m in [("rim", rim), ("lid", end & ~rim), ("body", ~end)]:
    print(nm, "verts", int(m.sum()), "|K|>30", int((K[m] > 30).sum()), ">60", int((K[m] > 60).sum()))
