#!/usr/bin/env python3
"""FYM-FS6 scorer: one function-search run on the owner scene against the acceptance line (FS5 hand-back section 6).

    python fs6_score.py <variant dir> <run dir> --cli BIN [--budgets 300,1500,6000] [--out score.json]

<variant dir>: input.obj, gt.json, labels.npz, parts/ (FS5 build). <run dir>: a `run.py --levels ...` output
(program.json, level_<b>.obj, and with --split parts: scene_parts.npz).
Per GT part: the claiming term (region IoU over the input triangles, area weighted; labels = FS5's nearest true part)
and its parameter errors (scene_score.param_errors). Per level: scene_score stats (components, watertight, T-junctions,
double walls, quad share) + `fymesher bench-score` (silhouette IoU, mean_vis / diag) + budget within 2 %.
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
import scene_score as S  # noqa: E402
from scene_common import PARTS, face_areas, read_obj, triangulate  # noqa: E402

FOUND_IOU = 0.5
PASS = {"iou": 0.9, "param": 0.03, "budget_band": 0.02}


def _rot_z_deg(R: np.ndarray) -> float:
    """Rotation about z of a box frame (any axis order / sign): the smallest angle of a horizontal axis to x, mod 90."""
    R = np.asarray(R, float)
    best = 90.0
    for i in range(3):
        a = R[:, i]
        if abs(a[2]) > 0.5:
            continue
        ang = float(np.degrees(np.arctan2(a[1], a[0]))) % 90.0
        best = min(best, ang)
    return best


def term_as_gt(family: str, p: dict, part: str) -> tuple[str, dict] | None:
    """Map a term's params onto scene_score.param_errors' keys; None when the family has no rule."""
    if family == "box" or (family == "deformed" and p.get("kind", "box") == "box"):
        half = p.get("half") or p.get("half_extents")
        c = p.get("c") or p.get("centre")
        if half is None or c is None:
            return None
        bevel = p.get("bevel_v", p.get("bevel", p.get("r", 0.0)))
        return ("box_with_bevel" if part == "bevel_cube" else "box"), {"half_extents": half, "centre": c,
                                                                      "bevel_r": float(bevel or 0.0)}
    if family == "sphere":
        return "sphere", {"radius": p["r"], "centre": p["c"]}
    if family in ("cylinder", "cone", "ellcyl") or (family == "deformed" and p.get("kind") == "cyl"):
        if family == "ellcyl":
            r = 0.5 * (p["a"] + p["b"])
            hgt = 2 * p["hz"]
            c = p["c"]
        elif family == "deformed":
            return None
        else:
            r = 0.5 * (p["r0"] + p["r1"])
            hgt = p["h1"] - p["h0"]
            c = list(np.asarray(p["c"]) + 0.5 * (p["h0"] + p["h1"]) * np.asarray(p["axis"]))
        return "cylinder", {"radius": r, "height": hgt, "centre": c}
    return None


def score_parts(vdir: Path, run: Path) -> dict:
    gt = json.loads((vdir / "gt.json").read_text())
    Vi, Fi = read_obj(vdir / "input.obj")
    Ti = triangulate(Fi)
    lab = np.load(vdir / "labels.npz")["labels"].astype(int)
    w = face_areas(Vi, Ti)
    prog = json.loads((run / "program.json").read_text())
    sp = run / "scene_parts.npz"
    if sp.is_file():
        d = np.load(sp)
        _, j = cKDTree(d["centroids"]).query(Vi[Ti].mean(1))
        pred = d["owner"][j].astype(int)
        terms = (prog.get("scene") or {}).get("terms", [])
    else:  # FS1b engine: nothing claimed per face unless a region was accepted (FS5: never on the fused scene)
        pred = np.full(len(Ti), -1)
        terms = []
    pred = np.where(pred >= 0, pred, -1)
    best = S.best_iou_per_part(pred, lab, w)
    out = {}
    for pi, part in enumerate(PARTS):
        b = best.get(part, {"iou": 0.0, "region": None})
        row = {"iou": b["iou"], "term": b["region"]}
        if b["region"] is not None and b["region"] < len(terms):
            t = terms[b["region"]]
            row["family"] = t["family"]
            row["math"] = t["math"]
            if part != "soup" and part != "head":
                m = term_as_gt(t["family"], t["params"], part)
                if m is not None:
                    try:
                        row["param_err"] = S.param_errors(m[0], m[1], gt["parts"][part])
                    except (KeyError, ValueError) as e:
                        row["param_err_error"] = str(e)
                    if t["family"] == "box" and "R" in t["params"]:
                        rz = _rot_z_deg(t["params"]["R"])
                        tz = float(gt["parts"][part].get("rotation_deg_z", 0.0)) % 90.0
                        row["rot_z_err_deg"] = round(min(abs(rz - tz), 90 - abs(rz - tz)), 3)
        row["found"] = bool(part not in ("soup",) and row["iou"] >= FOUND_IOU)
        out[part] = row
    soup_claimed = out["soup"]["iou"] if out["soup"]["term"] is not None else 0.0
    found = [p for p in PARTS if p != "soup" and out[p]["found"]]
    errs = [v for p in found for k, v in (out[p].get("param_err") or {}).items()
            if k.endswith("_rel") and k != "centre_rel"]
    return {"parts": out, "found": found, "n_found": len(found),
            "iou_min_found": min((out[p]["iou"] for p in found), default=0.0),
            "iou_min_all5": min(out[p]["iou"] for p in PARTS if p != "soup"),
            "param_err_max": round(max(errs), 4) if errs else None,
            "soup_claimed_iou": soup_claimed, "soup_declined": bool(soup_claimed < 0.2),
            "explained": (prog.get("scene") or {}).get("explained_area_share",
                                                       (prog.get("decision") or {}).get("explained_visible_share"))}


def score_level(vdir: Path, mesh: Path, cli: str, budget: int) -> dict:
    import subprocess
    st = S.cmd_stats(mesh, vdir)
    # bench-score under the caller's 10 GB cap (run_arms.score_mesh asks 12 GB, which a 10 GB parent cannot grant)
    r = subprocess.run(["timeout", "-s", "KILL", "600", "prlimit", "--as=9000000000", cli, "bench-score",
                        str(vdir / "input.obj"), str(mesh), "--samples", "100000"], capture_output=True, text=True)
    if r.returncode == 0:
        b = json.loads(r.stdout)
        m = b.get("metrics") or {}
        dg = float(b.get("d") or 1.0)
        st["bench"] = {"status": b.get("status"), "mean_vis_rel": round(float(m.get("mean_vis", np.nan)) / dg, 6),
                       "haus_vis_rel": round(float(m.get("haus_vis", np.nan)) / dg, 5),
                       "sil_iou_mean": m.get("sil_iou_mean"), "sil_iou_min": m.get("sil_iou_min"),
                       "normal_dev_vis_deg": m.get("normal_dev_vis_deg")}
    else:
        st["bench"] = {"status": f"exit {r.returncode}", "stderr": r.stderr[-300:]}
    n = st.get("triangles") or st.get("tris")
    if n is None:
        V, F = read_obj(mesh)
        n = int(len(triangulate(F)))
    st["tris_out"] = int(n)
    st["budget"] = budget
    st["budget_within_2pct"] = bool(budget * (1 - PASS["budget_band"]) <= n <= budget)
    return st


def part_topology(vdir: Path, mesh: Path) -> dict:
    """Step 7: per TRUE part (FS5 labels, independent of the search), the output polygons nearest to it and their quad
    share (output polygon centroid -> nearest input triangle -> its label)."""
    Vi, Fi = read_obj(vdir / "input.obj")
    Ti = triangulate(Fi)
    lab = np.load(vdir / "labels.npz")["labels"].astype(int)
    Vo, Fo = read_obj(mesh)
    cen = np.array([Vo[np.asarray(f)].mean(0) for f in Fo])
    _, j = cKDTree(Vi[Ti].mean(1)).query(cen)
    lo = lab[j]
    nv = np.array([len(f) for f in Fo])
    out = {}
    for pi, part in enumerate(PARTS):
        m = lo == pi
        if m.any():
            out[part] = {"faces": int(m.sum()), "quad_share": round(float((nv[m] == 4).mean()), 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--budgets", default="300,1500,6000")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = {"variant": a.vdir.name, "run": str(a.run.name), "parts": score_parts(a.vdir, a.run), "levels": {}}
    prog = json.loads((a.run / "program.json").read_text())
    lv_doc = {str(lv.get("level")): lv for lv in prog.get("levels", [])}
    for b in [int(x) for x in a.budgets.split(",")]:
        m = a.run / f"level_{b}.obj"
        if not m.is_file():
            res["levels"][str(b)] = {"status": (lv_doc.get(str(b)) or {}).get("status", "missing"), "mesh": None}
            continue
        res["levels"][str(b)] = score_level(a.vdir, m, a.cli, b)
        res["levels"][str(b)]["per_part"] = part_topology(a.vdir, m)
    (a.out or (a.run / "fs6_score.json")).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
    p = res["parts"]
    print(json.dumps({"found": p["n_found"], "iou_min_all5": p["iou_min_all5"], "param_err_max": p["param_err_max"],
                      "soup_declined": p["soup_declined"],
                      "levels": {k: [v.get("tris_out"), v.get("components"), v.get("watertight"),
                                     (v.get("bench") or {}).get("sil_iou_mean")] for k, v in res["levels"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
