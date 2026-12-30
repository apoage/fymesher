"""Where are the largest distances between a reference surface and a candidate (both GLB)? Dense area samples of both
(KD-tree nearest sample: the distance is approximate, within about the sample spacing). Prints the top clusters both
ways (position, distance in mm). A diagnostic for the M4 rework (which rim / cap / hoop a Hausdorff comes from).

usage: python3 -I tools/worst_loc_v01.py <reference.glb> <candidate.glb> [samples=200000]
"""
import sys, os
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402


def sample(V, F, n, rng):
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    f = rng.choice(len(F), n, p=a / a.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return V[F[f, 0]] * (1 - s)[:, None] + V[F[f, 1]] * (s * (1 - r2))[:, None] + V[F[f, 2]] * (s * r2)[:, None]


def top(P, d, k=6, sep=0.05):
    out = []
    for i in np.argsort(-d):
        if all(np.linalg.norm(P[i] - P[j]) > sep for j, _ in out):
            out.append((i, d[i]))
        if len(out) >= k:
            break
    return [(np.round(P[i], 3).tolist(), round(1000 * x, 1)) for i, x in out]


def main():
    ref, cand = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
    rng = np.random.default_rng(7)
    Vr, Fr = glb_np.load(ref)
    Vc, Fc = glb_np.load(cand)
    Pr, Pc = sample(Vr, Fr, n, rng), sample(Vc, Fc, n, rng)
    dr, _ = cKDTree(Pc).query(Pr)
    dc, _ = cKDTree(Pr).query(Pc)
    print("ref->cand max %.1f mm, top:" % (1000 * dr.max()), top(Pr, dr))
    print("cand->ref max %.1f mm, top:" % (1000 * dc.max()), top(Pc, dc))


if __name__ == "__main__":
    main()
