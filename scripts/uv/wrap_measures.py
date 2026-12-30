#!/usr/bin/env python3
"""FYM-UV6: the 'proper wrap' measures of one compare run (scripts/uv/compare/run_compare.py output), added to its rows.

Usage: wrap_measures.py <inputs-dir> <run-dir> <vis-dir>
Reads <run-dir>/rows.json and the stored UVs <run-dir>/uv/<mesh>__<arm>.npz, the input <inputs-dir>/<mesh>.glb and
the per-face visibility <vis-dir>/<mesh>.json (`fymesher visibility --scores`, 64 sphere directions); writes the
fields below into every row (rows.json rewritten). Direction of 'better' in brackets (registered before the runs):

- top5_share: surface area in the 5 largest UV islands / total area [higher]
- seam_ratio (uv_metrics): seam length / total edge length [lower]
- visible_seam_share: seam length x max(visibility of the edge's faces) / seam length [lower]
- crease_seam_share: seam length on crease edges (dihedral >= 30 degrees) / seam length [higher]; `crease_share`
  = crease edge length / total edge length of the model (the measure only means something where creases exist)
Seams = uv_metrics.uv_islands 'cut' edges (interior edges whose UVs disagree on the two sides).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_metrics import uv_islands  # noqa: E402

CREASE_DEG = 30.0


def measures(V: np.ndarray, F: np.ndarray, UV: np.ndarray, vis: np.ndarray) -> dict:
    UV = np.asarray(UV, float).reshape(len(F), 3, 2)
    isl = uv_islands(F, UV)
    E, key, cut, lab = isl["edges"], isl["key"], isl["cut"], isl["label"]
    elen = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a3 = 0.5 * np.linalg.norm(n, axis=1)
    nn = n / np.maximum(2.0 * a3, 1e-300)[:, None]
    # per edge: the faces using it (key per half-edge h = 3 f + k)
    fa = np.arange(3 * len(F)) // 3
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    crease = np.zeros(len(E), bool)
    fvis = np.zeros(len(E))
    for s, e in zip(starts, ends):
        fs = fa[order[s:e]]
        fvis[ks[s]] = float(np.max(vis[fs]))
        if e - s == 2:
            c = float(np.clip(np.dot(nn[fs[0]], nn[fs[1]]), -1.0, 1.0))
            crease[ks[s]] = np.degrees(np.arccos(c)) >= CREASE_DEG and a3[fs[0]] > 0 and a3[fs[1]] > 0
    seam_len = float(elen[cut].sum())
    isl_area = np.sort(np.bincount(lab, weights=a3))[::-1]
    return {
        "top5_share": float(isl_area[:5].sum() / max(a3.sum(), 1e-300)),
        "visible_seam_share": float((elen * fvis)[cut].sum() / seam_len) if seam_len > 0 else 0.0,
        "crease_seam_share": float(elen[cut & crease].sum() / seam_len) if seam_len > 0 else 0.0,
        "crease_share": float(elen[crease].sum() / max(elen.sum(), 1e-300)),
        "seam_length_rel": float(seam_len / max(elen.sum(), 1e-300)),
    }


def main() -> int:
    inp, run, visd = map(Path, sys.argv[1:4])
    rows = json.loads((run / "rows.json").read_text())
    cache: dict = {}
    for r in rows:  # bounded: one row per (mesh, arm)
        f = run / "uv" / f"{r['mesh']}__{r['arm']}.npz"
        if not f.exists():
            continue
        if r["mesh"] not in cache:
            m = trimesh.load(inp / f"{r['mesh']}.glb", force="mesh", process=False)
            vis = np.asarray(json.loads((visd / f"{r['mesh']}.json").read_text())["score"], float)
            cache = {r["mesh"]: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), vis)}
        V, F, vis = cache[r["mesh"]]
        r.update(measures(V, F, np.load(f)["uv"], vis))
    (run / "rows.json").write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
