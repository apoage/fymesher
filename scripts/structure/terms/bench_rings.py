#!/usr/bin/env python3
"""FYM-FS4 step 3 evidence: rings as guides on the 7 models of the rings study (K1 / K2).

Per model: (1) rings found by the `rings` term vs the K1 pre-run ground truth (scripts/spikes/rings/landmarks_gt.py,
match within 0.075 x bbox diagonal, the K1 rule); (2) `fymesher quad --budgets B` on the term's work mesh without
guides, and with the term's guides.json at the level B for purpose general and deforming; closed quad loops around
each landmark counted on lod0_quads_v01.obj (terms/loops_measure.py); `guide-check` loops kept from the quad report.

Needs the rings spike's dependencies (libigl, rtree, embreex: not in the repo venv; run with a venv that has them)
and a fymesher CLI.  python3 bench_rings.py --fymesher BIN --out DIR [--models a,b] [--budget 5000]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import terms as T  # noqa: E402
import terms.loops_measure as LM  # noqa: E402
import terms.rings as TR  # noqa: E402
import terms.template as TT  # noqa: E402
from terms._spikes import load  # noqa: E402

MODELS = ("synth_face", "lincoln_mask", "helen_bust", "nerdy_bear", "armadillo", "spar3d_fox", "crane_spot")
MATCH_TOL = 0.075


def match(det: list[dict], gt: list[dict], centre: np.ndarray, diag: float) -> dict:
    pairs = []
    for gi, g in enumerate(gt):
        gp = np.asarray(g["pos_world"], float)
        for di, d in enumerate(det):
            e = float(np.linalg.norm(np.asarray(d["pos_world"], float) - gp)) / diag
            if e <= MATCH_TOL:
                pairs.append((e, gi, di))
    used_g, used_d, errs = set(), set(), []
    for e, gi, di in sorted(pairs):
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        errs.append(e)
    return {"gt": len(gt), "det": len(det), "found": len(used_g), "spurious": len(det) - len(used_d),
            "missed": [gt[i]["name"] for i in range(len(gt)) if i not in used_g],
            "mean_err": round(float(np.mean(errs)), 4) if errs else None}


def run_quad(cli: Path, mesh: Path, out: Path, budget: int, guides: Path | None) -> dict:
    cmd = [str(cli), "quad", str(mesh), "--out", str(out), "--budgets", str(budget)]
    if guides is not None:
        cmd += ["--guides", str(guides)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return {"rc": r.returncode, "seconds": round(time.perf_counter() - t0, 1), "stderr": r.stderr.strip()[-200:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fymesher", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--budget", type=int, default=5000)
    a = ap.parse_args()
    m = load("rings", ("common", "landmarks_gt", "synth_face"))
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in [x for x in a.models.split(",") if x][:7]:
        t0 = time.perf_counter()
        if name == "synth_face":
            V, F, gt_doc = m["synth_face"].build_synthetic_face(subdivisions=5)
            md = m["common"].make_mesh_data(np.asarray(V, float), np.asarray(F, np.int64))
            gt = gt_doc["landmarks"]
        else:
            md = m["common"].load_clean_mesh(m["common"].PUBLIC_MODELS[name]["path"], keep_largest_component=True)
            gt = []
            for lm_name, kind, xyz, s_ax, s_sgn, r_norm, pair in m["landmarks_gt"].PRE_RUN_LABELS[name]:
                vi = m["landmarks_gt"].snap_label_to_surface(md.Vn, xyz, s_ax, s_sgn)
                gt.append({"name": lm_name, "kind": kind, "pos_world": md.V[vi].tolist()})
        reg = T.Region(md.V, md.F, None, 0.0, {"fymesher": str(a.fymesher)})
        fam = TR.RingsTerm()
        cands = fam.propose(reg)
        det = reg._cache["rings"]
        row = {"model": name, "faces": int(len(md.F)), "accepted": det["accepted"],
               "decline": det.get("decline_reasons"), "work": det.get("work"),
               "found_vs_gt": match(det.get("landmarks", []), gt, md.center, md.diag),
               "terms": len(cands), "detect_seconds": round(time.perf_counter() - t0, 1)}
        if cands:
            work = a.out / name
            work.mkdir(exist_ok=True)
            Vw, Fw, _ = TR._work_mesh(md.V, md.F, a.fymesher)
            wmesh = work / "work.obj"
            with open(wmesh, "w") as f:
                f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in Vw))
                f.write("".join(f"f {p + 1} {q + 1} {r + 1}\n" for p, q, r in Fw))
            wreg = T.Region(Vw, Fw, None, 0.0, {})
            lvl = T.Level.for_budget(a.budget, wreg.area, wreg.diag)
            fits = [fam.fit(c, reg) for c in cands]
            feats = []
            for ft in fits:
                feats += fam.emit(ft.params, lvl).features
            arms = {}
            for arm in ("none", "general", "deforming"):
                gp = None
                if arm != "none":
                    ems = [fam.emit(ft.params, lvl, arm) for ft in fits]
                    g = {"version": 1, "loops": [lp for e in ems for lp in e.loops],
                         "strokes": [s for e in ems for s in e.strokes]}
                    gp = work / f"guides_{arm}.json"
                    gp.write_text(json.dumps(g))
                    vr = subprocess.run([str(a.fymesher), "validate-guides", str(gp)], capture_output=True, text=True)
                    arms[f"{arm}_validate_rc"] = vr.returncode
                    arms[f"{arm}_loops_in_guides"] = len(g["loops"])
                    arms[f"{arm}_exact"] = sum(1 for lp in g["loops"] if lp["keep"] == "exact")
                qo = work / f"quad_{arm}"
                q = run_quad(a.fymesher, wmesh, qo, a.budget, gp)
                res = {"rc": q["rc"], "seconds": q["seconds"]}
                qobj = qo / "lod0_quads_v01.obj"
                if q["rc"] == 0 and qobj.is_file():
                    Vq, Fq = LM.read_poly_obj(qobj)
                    cnt = LM.count_feature_loops(Vq, Fq, feats)
                    res.update(quads=sum(1 for f in Fq if len(f) == 4), faces=len(Fq),
                               loops_total=int(sum(cnt.values())), landmarks_with_loop=int(sum(1 for v in cnt.values() if v >= 1)),
                               landmarks_with_2=int(sum(1 for v in cnt.values() if v >= 2)), per_landmark=cnt)
                    gc = qo / "lod0_guides_check_v01.json"
                    if gc.is_file():
                        gd = json.loads(gc.read_text())
                        res["guide_check"] = {k: gd.get(k) for k in ("loops_exist", "loops_total", "loops_kept",
                                                                     "pass", "loops") if k in gd and not isinstance(gd.get(k), list)}
                else:
                    res["stderr"] = q["stderr"]
                arms[arm] = res
            row["quad"] = arms
            row["level_resolution"] = lvl.resolution
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("model", "accepted", "found_vs_gt", "terms", "seconds")}), flush=True)
        (a.out / "rings_bench.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
