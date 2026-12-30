#!/usr/bin/env python3
"""FYM-FS8 scorer: FS6's scorer (fs6_score.py, unchanged numbers) + the FS8 measurements per level.

    python fs8_score.py <variant dir> <run dir> --cli BIN [--budgets 300,1500,6000]

Adds to <run dir>/fs8_score.json:
- face: drawn yes / no, closed quad loops around eyes / mouth (FS4's counter, terms/loops_measure.py) and the share of
  the nose / jaw / brow strokes on output edges (program.json level 'face', measured at the output by scene_face.py);
- box_faces: per TRUE box part (cube, bevel_cube) and its term: the output polygons on the term's planar faces (all
  vertices within 0.2 % of the diagonal of a face plane, centroid inside its planar extent): quad share, max aspect
  ratio (quads: longest / shortest side; triangles: longest side / its altitude), max normal deviation from the face
  plane (deg); the bevel's strip count (program.json box_grid);
- part_dist: `fymesher dist` per TRUE part between the input's part crop (its labelled triangles) and the output's
  crop (output triangles whose centroid's nearest input triangle has that label); mean and p99 both ways, relative
  to the scene diagonal (a crop's open seam edge makes the one-sided numbers at the seams larger: compare runs, not
  absolute values);
- double_walls_by_part: FS5's double-wall faces split by the nearest TRUE part (the input's own head region has
  them by construction: eye sockets, lips, nostrils; the union seams should have none).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs6_score as F6  # noqa: E402
import scene_score as S  # noqa: E402
from scene_common import PARTS, read_obj, triangulate  # noqa: E402

PLANE_TOL = 0.002


def _poly_stats(V: np.ndarray, f: list[int]) -> tuple[float, np.ndarray]:
    P = V[f]
    e = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    n = np.zeros(3)
    for i in range(len(P)):                      # Newell normal
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    area = 0.5 * float(np.linalg.norm(n))
    if len(f) == 4:
        asp = float(e.max() / max(e.min(), 1e-30))
    else:
        L = float(e.max())
        asp = L / max(2 * area / max(L, 1e-30), 1e-30)
    return asp, n / max(np.linalg.norm(n), 1e-30)


def box_faces(V: np.ndarray, F: list[list[int]], params: dict, diag: float, spacing: float | None = None) -> dict:
    """Polygons on the box term's planar faces (see the module doc). With `spacing` (the lattice cell), also split
    into the CUT BAND (a vertex within one cell of a cut vertex: a vertex shared by a polygon on the box surface and
    one off it) and the INTERIOR (the rest): the brief allows triangles only in the band."""
    sys.path.insert(0, str(HERE.parent))
    from terms.primitives import edge_class_box_sdf, rounded_box_sdf
    c, R, half = (np.asarray(params[k], float) for k in ("c", "R", "half"))
    rv = float(params.get("bevel_v", 0.0))
    ax = int(params.get("bevel_axis", 2))
    tol = PLANE_TOL * diag
    PL = (V - c) @ R
    sdf = edge_class_box_sdf(PL, half, ax, rv) if rv > 0 else rounded_box_sdf(PL, half, 0.0)
    on_v = np.abs(sdf) <= tol
    on_poly = np.array([bool(on_v[f].all()) for f in F])
    used_on, used_off = np.zeros(len(V), bool), np.zeros(len(V), bool)
    for f, o in zip(F, on_poly):
        (used_on if o else used_off)[f] = True
    cut = np.flatnonzero(used_on & used_off)
    band_v = np.zeros(len(V), bool)
    if spacing and len(cut):
        nb = cKDTree(V).query_ball_point(V[cut], spacing)
        band_v[np.unique(np.concatenate([np.asarray(x, int) for x in nb]))] = True
    rows = []
    for f in F:
        P = PL[f]
        for i in range(3):
            for sg in (-1.0, 1.0):
                if np.all(np.abs(P[:, i] - sg * half[i]) <= tol):
                    o = [j for j in range(3) if j != i]
                    lim = half.copy()
                    if rv > 0 and i != ax:
                        lim[[j for j in o if j != ax]] -= rv
                    cen = P.mean(0)
                    if np.all(np.abs(cen[o]) <= lim[o] + tol):
                        asp, n = _poly_stats(PL, f)
                        dev = float(np.degrees(np.arccos(min(1.0, abs(n[i])))))
                        rows.append((len(f), asp, dev, i, sg, bool(band_v[f].any())))
    if not rows:
        return {"polygons": 0}
    nv = np.array([r[0] for r in rows])
    asp = np.array([r[1] for r in rows])
    dev = np.array([r[2] for r in rows])
    band = np.array([r[5] for r in rows])
    out = {"polygons": int(len(rows)), "quad_share": round(float((nv == 4).mean()), 4),
           "max_aspect_quads": round(float(asp[nv == 4].max()), 3) if (nv == 4).any() else None,
           "max_aspect_tris": round(float(asp[nv == 3].max()), 3) if (nv == 3).any() else None,
           "p95_aspect": round(float(np.percentile(asp, 95)), 3),
           "max_normal_dev_deg": round(float(dev.max()), 4), "faces_hit": len({(r[3], r[4]) for r in rows})}
    if spacing:
        it = ~band
        out["cut_band"] = {"polygons": int(band.sum()), "tris": int((band & (nv == 3)).sum()),
                           "max_normal_dev_deg": round(float(dev[band].max()), 4) if band.any() else None}
        out["interior"] = {"polygons": int(it.sum()), "tris": int((it & (nv == 3)).sum()),
                           "quad_share": round(float((nv[it] == 4).mean()), 4) if it.any() else None,
                           "max_aspect": round(float(asp[it].max()), 3) if it.any() else None,
                           "max_normal_dev_deg": round(float(dev[it].max()), 4) if it.any() else None}
    return out


def _write_obj(path: Path, V: np.ndarray, T: np.ndarray) -> None:
    used, inv = np.unique(T, return_inverse=True)
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V[used]))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in inv.reshape(-1, 3)))


def part_dist(cli: str, work: Path, Vi, Ti, lab, V, T, tr_in, diag: float, samples: int = 50000) -> dict:
    """Per TRUE part: `fymesher dist` input crop vs output crop (see the module doc)."""
    import subprocess
    work.mkdir(parents=True, exist_ok=True)
    _, j = tr_in.query(V[T].mean(1))
    lo = lab[j]
    out = {}
    for i, name in enumerate(PARTS):
        mi, mo = lab == i, lo == i
        if mi.sum() < 4 or mo.sum() < 4:
            out[name] = {"status": "empty crop"}
            continue
        ri, ro = work / f"in_{name}.obj", work / f"out_{name}.obj"
        _write_obj(ri, Vi, Ti[mi])
        _write_obj(ro, V, T[mo])
        r = subprocess.run(["timeout", "-s", "KILL", "600", cli, "dist", str(ri), str(ro), "--samples", str(samples)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            out[name] = {"status": f"rc {r.returncode}"}
            continue
        j = json.loads(r.stdout)
        flat = {}

        def walk(d, pre=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, pre + k + ".")
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    flat[pre + k] = v
        walk(j)
        out[name] = {k: round(v / diag, 7) for k, v in flat.items()
                     if any(t in k.lower() for t in ("mean", "p99", "hausdorff", "max"))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--budgets", default="300,1500,6000")
    ap.add_argument("--reuse-fs6", action="store_true", help="fs6_score.json of this run exists: do not re-score")
    a = ap.parse_args(argv)
    if not (a.reuse_fs6 and (a.run / "fs6_score.json").is_file()):
        F6.main([str(a.vdir), str(a.run), "--cli", a.cli, "--budgets", a.budgets])
    s6 = json.loads((a.run / "fs6_score.json").read_text())
    prog = json.loads((a.run / "program.json").read_text())
    terms = (prog.get("scene") or {}).get("terms", [])
    lv_doc = {str(lv.get("level")): lv for lv in prog.get("levels", [])}
    Vi, Fi = read_obj(a.vdir / "input.obj")
    Ti = triangulate(Fi)
    lab = np.load(a.vdir / "labels.npz")["labels"].astype(int)
    tr_in = cKDTree(Vi[Ti].mean(1))
    diag = float(np.linalg.norm(Vi.max(0) - Vi.min(0)))
    out = {"variant": a.vdir.name, "run": a.run.name, "levels": {}}
    for b in [x for x in a.budgets.split(",")]:
        m = a.run / f"level_{b}.obj"
        if not m.is_file():
            continue
        V, F = read_obj(m)
        lv = lv_doc.get(b, {})
        row: dict = {"face": {"drawn": (lv.get("face") or {}).get("drawn"),
                              **((lv.get("face") or {}).get("loops_measured") or {})},
                     "box_grid": lv.get("box_grid"), "box_faces": {}}
        for part in ("cube", "bevel_cube"):
            tid = s6["parts"]["parts"][part].get("term")
            if tid is None or not s6["parts"]["parts"][part].get("found") or terms[tid]["family"] != "box":
                continue
            sp = ((lv.get("box_grid") or {}).get(str(tid)) or {}).get("spacing")
            row["box_faces"][part] = {"term": tid, **box_faces(V, F, terms[tid]["params"], diag, sp)}
        row["part_dist"] = part_dist(a.cli, a.run / "part_dist" / b, Vi, Ti, lab, V, triangulate(F), tr_in, diag)
        dw = S.double_walls(V, F, return_mask=True)
        _, j = tr_in.query(dw["tri_centroids"])
        lp = lab[j]
        row["double_walls_by_part"] = {PARTS[i]: int((dw["tri_bad"] & (lp == i)).sum()) for i in range(len(PARTS))
                                       if (dw["tri_bad"] & (lp == i)).any()}
        row["double_walls_outside_head"] = int((dw["tri_bad"] & (lp != PARTS.index("head"))).sum())
        out["levels"][b] = row
    (a.run / "fs8_score.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps({b: {"loops": r["face"].get("loops"), "dw_out_head": r["double_walls_outside_head"],
                          "box": {p: (v.get("quad_share"), v.get("max_normal_dev_deg")) for p, v in r["box_faces"].items()}}
                      for b, r in out["levels"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
