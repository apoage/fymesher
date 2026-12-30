#!/usr/bin/env python3
"""FYM-H1 measurement (a)/(d): cut holes into synthetic closed surfaces, seal them with `fymesher clean` in each
`fill` mode, and measure the fill against the removed true surface.

Usage: synth_holes.py --cli <fymesher> --out <dir> [--cases a|d] [--modes minimal,refine,fair]
Writes <out>/meshes/*.obj, <out>/runs/*, <out>/synth_holes.csv. Deterministic (fixed seeds).
Distance = from points sampled on the fill faces (and the fill vertices) to a dense sample of the removed faces
(scipy cKDTree, approximate query eps = 1 %, at most 30,000 fill points; the sample spacing is reported as the
resolution floor), divided by the bounding-box diagonal.
"""
import argparse, csv, json, math, os, subprocess, sys, time
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def icosphere(sub):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def shape(name, sub):
    if name == "sphere":
        return icosphere(sub)
    if name == "blob":
        v, f = icosphere(sub)
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        r = 1.0 + 0.22 * np.sin(3 * x + 0.5) * np.sin(2 * y) + 0.15 * np.cos(4 * z)
        return v * r[:, None], f
    if name == "torus":
        nb, nm = (256, 96) if sub <= 6 else (512, 192)
        m = trimesh.creation.torus(major_radius=1.0, minor_radius=0.4, major_sections=nb, minor_sections=nm)
        return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    raise SystemExit(f"unknown shape {name}")


def cut(v, f, radii, seed):
    """Remove the faces whose centroid lies within radius r of a centre vertex; centres far apart. Returns
    (kept faces, removed faces, hole id per removed face)."""
    rng = np.random.RandomState(seed)
    cen = v[f].mean(axis=1)
    hole = np.full(len(f), -1)
    centres = []
    for h, r in enumerate(radii):
        for _ in range(10000):
            c = v[rng.randint(len(v))]
            if all(np.linalg.norm(c - c2) > r + r2 + 0.08 for c2, r2 in centres):
                break
        else:
            raise SystemExit("could not place holes")
        centres.append((c, r))
        sel = (np.linalg.norm(cen - c, axis=1) < r) & (hole < 0)
        hole[sel] = h
    return f[hole < 0], f[hole >= 0], hole[hole >= 0]


def write_obj(path, v, f):
    with open(path, "w") as fh:
        fh.write("".join(f"v {a:.17g} {b:.17g} {c:.17g}\n" for a, b, c in v))
        fh.write("".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in f))


def read_obj(path):
    vs, fs = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                fs.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(vs, float), np.array(fs, np.int64).reshape(-1, 3)


def sample_tris(v, f, spacing, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.ceil(area / (spacing * spacing) * 2.0)).astype(int)
    idx = np.repeat(np.arange(len(f)), n)
    u, w = rng.rand(len(idx)), rng.rand(len(idx))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + w[:, None] * (c[idx] - a[idx]), idx


def loop_sizes(kept, removed, hole, nholes):
    """boundary edges of the cut mesh per hole (an edge of a removed face that a kept face also has)."""
    ke = set()
    for t in kept:
        for k in range(3):
            ke.add((min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3])))
    per = [set() for _ in range(nholes)]
    for t, h in zip(removed, hole):
        for k in range(3):
            e = (min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))
            if e in ke:
                per[h].add(e)
    return [len(s) for s in per]


def fill_mask(v, kept, ov, of):
    """output faces that are not input faces (vertex positions matched on a 1e-6 grid), vectorised."""
    g = np.round(np.concatenate([v, ov]) * 1e6).astype(np.int64)
    _, vid = np.unique(g, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    ki = np.sort(vid[kept], axis=1)
    oi = np.sort(vid[len(v) + of], axis=1)
    big = np.int64(vid.max() + 1)
    kk = (ki[:, 0] * big + ki[:, 1]) * big + ki[:, 2]
    ok = (oi[:, 0] * big + oi[:, 1]) * big + oi[:, 2]
    return ~np.isin(ok, kk)


def fill_quality(v, f):
    if len(f) == 0:
        return float("nan"), float("nan")
    p = v[f]
    angs, lens = [], []
    for k in range(3):
        a, b, c = p[:, k], p[:, (k + 1) % 3], p[:, (k + 2) % 3]
        e1, e2 = b - a, c - a
        l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
        cs = np.clip((e1 * e2).sum(1) / np.maximum(l1 * l2, 1e-300), -1, 1)
        angs.append(np.degrees(np.arccos(cs)))
        lens.append(l1)
    angs, lens = np.concatenate(angs), np.concatenate(lens)
    return float(angs.min()), float(lens.std() / max(lens.mean(), 1e-300))


CASES_A = [
    # (shape, subdiv, radii, seed)  radii in mesh units; sizes chosen so the loops span ~8 .. ~500 edges
    ("sphere", 7, [0.9], 1),
    ("sphere", 7, [0.12, 0.25, 0.35, 0.5], 2),
    ("sphere", 7, [0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18], 3),
    ("torus", 7, [0.5], 4),
    ("torus", 7, [0.08, 0.15, 0.25, 0.3], 5),
    ("torus", 7, [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13], 6),
    ("blob", 7, [0.8], 7),
    ("blob", 7, [0.12, 0.25, 0.35, 0.5], 8),
    ("blob", 7, [0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18], 9),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="a")
    ap.add_argument("--modes", default="minimal,refine,fair")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/meshes", exist_ok=True)
    os.makedirs(f"{a.out}/runs", exist_ok=True)
    modes = a.modes.split(",")
    rows = []
    if a.cases == "a":
        cases = CASES_A
    else:  # (d): a ~1.3 M-face sphere with 200 small holes
        rng = np.random.RandomState(11)
        cases = [("sphere", 8, list(np.round(rng.uniform(0.02, 0.06, 200), 4)), 12)]
    for shp, sub, radii, seed in cases:
        name = f"{shp}_s{sub}_h{len(radii)}"
        v, f = shape(shp, sub)
        kept, removed, hole = cut(v, f, radii, seed)
        sizes = loop_sizes(kept, removed, hole, len(radii))
        inp = f"{a.out}/meshes/{name}.obj"
        write_obj(inp, v, kept)
        diag = float(np.linalg.norm(v.max(0) - v.min(0)))
        spacing = 0.0005 * diag if a.cases == "a" else 0.0015 * diag
        truth, tidx = sample_tris(v, removed, spacing, np.random.RandomState(seed))
        tree = cKDTree(truth)
        th = hole[tidx]
        for mode in modes:
            outp = f"{a.out}/runs/{name}_{mode}.obj"
            rep = f"{a.out}/runs/{name}_{mode}.json"
            for p in (outp, rep):
                if os.path.exists(p):
                    os.remove(p)
            cmd = ["/usr/bin/time", "-v", "timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", a.cli, "clean", inp,
                   "-o", outp, "--report", rep, "--params", json.dumps({"fill": mode})]
            t0 = time.time()
            pr = subprocess.run(cmd, capture_output=True, text=True)
            secs = time.time() - t0
            rss = next((int(l.split()[-1]) for l in pr.stderr.splitlines() if "Maximum resident" in l), -1)
            if pr.returncode != 0:
                print(name, mode, "rc", pr.returncode, pr.stderr[-2000:], file=sys.stderr)
                rows.append(dict(case=name, mode=mode, rc=pr.returncode))
                continue
            r = json.load(open(rep))
            ov, of = read_obj(outp)
            fill = fill_mask(v, kept, ov, of)
            ff = of[fill]
            pts, _ = sample_tris(ov, ff, spacing * 2, np.random.RandomState(1)) if len(ff) else (np.zeros((0, 3)), None)
            pts = np.concatenate([pts, ov[np.unique(ff)]]) if len(ff) else pts
            if len(pts) > 30000:  # deterministic subsample; approximate query (distances within 1 %)
                pts = pts[np.random.RandomState(2).choice(len(pts), 30000, replace=False)]
            d, j = tree.query(pts, eps=0.01, workers=4) if len(pts) else (np.zeros(0), np.zeros(0, int))
            d = d / diag
            row = dict(case=name, mode=mode, rc=0, holes=len(radii), loop_edges_min=min(sizes), loop_edges_max=max(sizes),
                       loop_edges_sum=sum(sizes), boundary_edges_final=r["summary"]["boundary_edges_final"],
                       fill_faces=int(fill.sum()), dist_mean=float(d.mean()) if len(d) else float("nan"),
                       dist_max=float(d.max()) if len(d) else float("nan"),
                       min_angle_deg=fill_quality(ov, ff)[0], edge_cv=fill_quality(ov, ff)[1],
                       seconds=round(secs, 2), peak_rss_mb=round(rss / 1024, 1), resolution_floor=spacing / diag / 2)
            # per loop-size bucket (small <= 32 edges < medium <= 128 < big)
            hid = th[j] if len(d) else np.zeros(0, int)
            for bname, lo, hi in (("small", 0, 32), ("medium", 33, 128), ("big", 129, 10 ** 9)):
                hs = [h for h, s in enumerate(sizes) if lo <= s <= hi]
                m = np.isin(hid, hs)
                row[f"dist_mean_{bname}"] = float(d[m].mean()) if m.any() else ""
            rows.append(row)
            print(json.dumps(row), flush=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(f"{a.out}/synth_holes_{a.cases}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
