"""FYM-FS13 detection metrics on the synthetic props (FS13_PREREG.md pass line 1).

    python3 synth_eval.py --dir DIR_FROM_synth_props [--out eval.json]

Runs `region_partial.propose` exactly as `run.py --regions partial` does (same h rule as terms_engine.analyse) and
compares the ACCEPTED regions with the ground truth: a ground-truth primitive (kind plane / cylinder / cone / sphere,
>= MIN_AREA_SHARE of the area) is FOUND when the accepted regions of the same kind that lie >= 50 % on it cover >= 50 %
of its faces; an accepted region is CORRECT when >= 50 % of its faces lie on a primitive of its kind. Parameter errors
(axis angle, radius / half-angle) are taken from the largest-overlap region of each found primitive.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import region_partial as RP  # noqa: E402
import terms as T  # noqa: E402
from fym_io import load_any_mesh  # noqa: E402
from terms_engine import H_DIAG_DIV  # noqa: E402

NAMES = ("signpost", "lamp_post", "table", "mug", "bottle", "blob_with_rod")


def axis_err_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b)))))


def evaluate(d: Path, name: str) -> dict:
    V, F = load_any_mesh(d / f"{name}.obj", weld=True)
    tr = json.loads((d / f"{name}.truth.json").read_text())
    lab = np.asarray(tr["face_label"])
    if len(lab) != len(F):
        raise SystemExit(f"{name}: face count changed by the weld ({len(lab)} -> {len(F)})")
    e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2)
    h = min(float(np.median(e)), float(np.linalg.norm(V.max(0) - V.min(0))) / H_DIAG_DIV)
    t0 = time.time()
    props = RP.propose(V, F, h, T.ACCEPT_LOSS, T.MDL_COVER_H, T.W_NRM)
    sec = time.time() - t0
    prims = tr["primitives"]
    gt = [p for p in prims if p["area_share"] >= RP.MIN_AREA_SHARE]
    acc = [p for p in props if p["accepted"]]
    rows_gt, correct = [], 0
    for p in acc:
        on = lab[p["faces"]]
        kinds = np.array([prims[i]["kind"] if i >= 0 else "free" for i in on])
        if (kinds == p["kind"]).mean() >= 0.5:
            correct += 1
    for g in gt:
        gf = lab == g["id"]
        cov = np.zeros(len(F), bool)
        best, best_ov = None, 0
        for p in acc:
            if p["kind"] != g["kind"]:
                continue
            ov = int(gf[p["faces"]].sum())
            if ov >= 0.5 * len(p["faces"]):
                cov[p["faces"]] = True
                if ov > best_ov:
                    best, best_ov = p, ov
        share = float((cov & gf).sum() / max(gf.sum(), 1))
        row = {"id": g["id"], "kind": g["kind"], "area_share": round(g["area_share"], 4), "covered": round(share, 3),
               "found": share >= 0.5}
        if best is not None and g["kind"] in ("cylinder", "cone"):
            row["axis_err_deg"] = round(axis_err_deg(best["params"]["axis"], g["params"]["axis"]), 3)
            if g["kind"] == "cylinder":
                row["radius_err"] = round(abs(best["params"]["radius"] - g["params"]["radius"]) / g["params"]["radius"], 4)
            else:
                row["half_angle_err_deg"] = round(math.degrees(abs(best["params"]["half_angle"]
                                                                   - g["params"]["half_angle"])), 3)
        if best is not None and g["kind"] == "plane":
            row["normal_err_deg"] = round(axis_err_deg(best["params"]["normal"], g["params"]["normal"]), 3)
        if best is not None and g["kind"] == "sphere":
            row["radius_err"] = round(abs(best["params"]["radius"] - g["params"]["radius"]) / g["params"]["radius"], 4)
        rows_gt.append(row)
    return {"name": name, "faces": len(F), "seconds": round(sec, 1), "gt": rows_gt, "accepted": len(acc),
            "accepted_correct": correct, "proposals": len(props),
            "accepted_kinds": [p["kind"] for p in acc]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--names", default=",".join(NAMES))
    a = ap.parse_args(argv)
    res = [evaluate(a.dir, n) for n in a.names.split(",")]
    n_gt = sum(len(r["gt"]) for r in res)
    n_found = sum(sum(g["found"] for g in r["gt"]) for r in res)
    n_acc = sum(r["accepted"] for r in res)
    n_cor = sum(r["accepted_correct"] for r in res)
    ax = [g["axis_err_deg"] for r in res for g in r["gt"] if "axis_err_deg" in g]
    rad = [g["radius_err"] for r in res for g in r["gt"] if "radius_err" in g and g["kind"] == "cylinder"]
    summ = {"recall": n_found / max(n_gt, 1), "precision": n_cor / max(n_acc, 1), "gt": n_gt, "found": n_found,
            "accepted": n_acc, "correct": n_cor, "axis_err_deg_max": max(ax) if ax else None,
            "cyl_radius_err_max": max(rad) if rad else None}
    doc = {"summary": summ, "props": res}
    if a.out:
        a.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps(summ))
    for r in res:
        print(r["name"], r["faces"], f"{r['seconds']}s", "acc", r["accepted"], "correct", r["accepted_correct"],
              [(g["kind"], g["covered"], g.get("axis_err_deg"), g.get("radius_err")) for g in r["gt"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
