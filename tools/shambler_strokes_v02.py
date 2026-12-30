"""Shambler flow strokes v02 (FYMESHER-M4 rework-1, V-FYMESHER-M4 MUST-4): smooth strokes from ray hits on the cleaned
HIGH instead of v01's slice picks (33-80 deg mean turns, 137-170 deg hairpins from ragged cloth / fringes).

Each stroke is a family of parallel rays (one per height y, step 5 mm) cast from outside along one axis onto the mesh;
the first hit's depth along the ray, as a function of y, is cleaned (hits more than `--reject` from the running median
of 7 dropped: fringes, cloth tips) and smoothed (Gaussian, sigma 3 samples), then sampled every 10 mm. The other two
coordinates are the ray's. Right-side strokes are cast; left-side ones are their mirror images (x -> -x), as the
guides' symmetry block asks. Exact loops, symmetry and meta are copied from v01.

usage: python3 -I tools/shambler_strokes_v02.py <clean.glb> <guides v01.json> <out guides v02.json> <out report.json>
"""
import json, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402

# (id, axis of the ray (0 x, 2 z), sign of the ray's origin side, fixed coordinate (the third), y range)
STROKES = [
    # front of the right shin / thigh up to the shorts' hem: rays along -z from the front, x = 0.12
    ("leg_front_r", 2, +1, 0.12, (-0.42, -0.20)),
    # outer side of the right arm: rays along -x from the right, z = 0.015
    ("arm_outer_r", 0, +1, 0.015, (0.00, 0.14)),
    # torso front and back centre lines (on the mirror plane x = 0)
    ("torso_front", 2, +1, 0.0, (-0.06, 0.26)),
    ("torso_back", 2, -1, 0.0, (-0.06, 0.26)),
]


def ray_hits(V, F, orig, d):
    """First hit distance of a ray (Moller-Trumbore over all triangles), or None."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = np.einsum('ij,ij->i', e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = orig - v0
    u = np.einsum('ij,ij->i', s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum('ij,ij->i', e2, q) * inv
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return float(t[m].min()) if m.any() else None


def turns(P):
    """Turn angles (deg) at the inner points of a polyline."""
    a = P[1:-1] - P[:-2]
    b = P[2:] - P[1:-1]
    c = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def main():
    glb, gin, gout, rout = sys.argv[1:5]
    reject = 0.015
    V, F = glb_np.load(glb)
    # only triangles near each stroke's slab are tested (speed)
    g = json.load(open(gin))
    old = {s['id']: np.array(s['points']) for s in g['strokes']}
    rep = {"source": glb, "v01": gin, "reject_m": reject, "strokes": {}}
    out_strokes = []
    for sid, ax, sign, fixed, (y0, y1) in STROKES:
        other = 0 if ax == 2 else 2  # the fixed coordinate's axis
        ys = np.arange(y0, y1 + 1e-9, 0.005)
        cen = V[F].mean(axis=1)
        slab = F[(np.abs(cen[:, other] - fixed) < 0.03) & (cen[:, 1] > y0 - 0.03) & (cen[:, 1] < y1 + 0.03)]
        depth = []
        for y in ys:
            o = np.zeros(3)
            o[1] = y
            o[other] = fixed
            o[ax] = sign * 1.0
            d = np.zeros(3)
            d[ax] = -sign
            t = ray_hits(V, slab, o, d)
            depth.append(np.nan if t is None else sign * (1.0 - t))
        depth = np.array(depth)
        raw_ok = ~np.isnan(depth)
        med = np.array([np.nanmedian(depth[max(0, i - 3):i + 4]) for i in range(len(ys))])
        keep = raw_ok & (np.abs(depth - med) <= reject)
        yk, dk = ys[keep], depth[keep]
        # Gaussian smoothing over the kept samples (sigma 3 samples), then resample every 10 mm
        w = np.exp(-0.5 * ((yk[:, None] - yk[None, :]) / (3 * 0.005)) ** 2)
        ds = (w @ dk) / w.sum(axis=1)
        yo = np.arange(yk[0], yk[-1] + 1e-9, 0.01)
        do = np.interp(yo, yk, ds)
        P = np.zeros((len(yo), 3))
        P[:, 1] = yo
        P[:, other] = fixed
        P[:, ax] = do
        tv = turns(P)
        rep["strokes"][sid] = {
            "rays": int(len(ys)), "hits": int(raw_ok.sum()), "kept": int(keep.sum()),
            "points": int(len(P)), "turn_mean_deg": float(tv.mean()), "turn_max_deg": float(tv.max()),
            "v01_turn_mean_deg": float(turns(old[sid]).mean()) if sid in old and len(old[sid]) > 2 else None,
            "v01_turn_max_deg": float(turns(old[sid]).max()) if sid in old and len(old[sid]) > 2 else None,
        }
        st = {"id": sid, "kind": "flow", "points": [[round(float(x), 5) for x in p] for p in P]}
        out_strokes.append(st)
        if sid.endswith("_r"):
            m = P.copy()
            m[:, 0] = -m[:, 0]
            out_strokes.append({"id": sid[:-2] + "_l", "kind": "flow", "points": [[round(float(x), 5) for x in p] for p in m]})
            rep["strokes"][sid[:-2] + "_l"] = dict(rep["strokes"][sid], mirror_of=sid)
            ol = old.get(sid[:-2] + "_l")
            if ol is not None and len(ol) > 2:
                rep["strokes"][sid[:-2] + "_l"]["v01_turn_mean_deg"] = float(turns(ol).mean())
                rep["strokes"][sid[:-2] + "_l"]["v01_turn_max_deg"] = float(turns(ol).max())
    g2 = dict(g)
    g2["strokes"] = out_strokes
    g2["meta"] = dict(g.get("meta", {}))
    g2["meta"]["author"] = (g["meta"].get("author", "") + " | v02 (FYMESHER-M4 rework-1): flow strokes re-made by "
                            "tools/shambler_strokes_v02.py (ray hits on the cleaned HIGH, outliers > 15 mm from the running "
                            "median dropped, Gaussian-smoothed); loops / symmetry unchanged")
    json.dump(g2, open(gout, "w"), indent=1)
    json.dump(rep, open(rout, "w"), indent=1)
    for k, v in rep["strokes"].items():
        print(k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
