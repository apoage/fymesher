#!/usr/bin/env python3
"""FYM-FS2 step 5: measure UV quality on function-arm output directories (tools/make_inputs.py).

    python3 scripts/structure_uv/tools/bench.py --cases DIR [DIR...] --out OUTDIR --fymesher-bin CLI [--no-blender]

Arms per object: ours UV0 (readable, stacked), ours UV1 (unique, packed), Blender Smart UV 66 deg, and Blender Cube
Projection (largest term a box / extrusion) or Cylinder Projection (largest term a cylinder / cone / revolve). One
Blender process per (object, arm), under the machine-wide lease. Every arm is scored by metrics.uv_metrics.
Pillar 6 extras for ours: reuse recall / precision vs the program's instancing (ground truth where the object has one),
distortion on primitive faces (max per-island L2 over islands of box faces, caps, cylinder / cone / extrusion sides,
frustum bands), seam length vs Smart UV, visible explained share. Writes OUTDIR/metrics.csv, results.json and one
sheet per object (OUTDIR/<set>_<name>_sheet.jpg).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(HERE.parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from structure_uv import charts as CH  # noqa: E402
from structure_uv import uv_metrics as MT  # noqa: E402
from structure_uv import pipeline as PL  # noqa: E402
from structure_uv import residual as RS  # noqa: E402
from structure_uv import terms as TM  # noqa: E402
from structure_uv import unwrap as UW  # noqa: E402

SCALARS = ("islands", "seam_len", "seam_len_rel", "stretch_L2", "stretch_Linf", "density_cv", "flips", "mirrored_islands",
           "degenerate_3d", "overlap_share", "packing", "straight_share", "out_of_unit")
PRIMITIVE = ("box:", "cylinder:", "cone:", "extrude:")


def gt_terms_for(d: Path, bundle: dict) -> list[dict] | None:
    """Ground-truth program as normalised terms (set A: the truth itself; set B: gen_testset gt.json)."""
    if isinstance(bundle.get("program"), dict):
        t, _ = TM.terms_from_bundle(bundle)
        return t
    g = d / "gt.json"
    if g.exists():
        gt = json.loads(g.read_text())
        out = []
        for k, t in enumerate(gt.get("program", [])):
            spec = t.get("solid", t.get("spec"))
            nt = TM.from_spike_spec(k, t["op"], spec) if spec else None
            if nt is not None:
                nt["id"] = len(out)
                out.append(nt)
        return out
    return None


def gt_groups(terms: list[dict]) -> list[list[int]]:
    """The program's own instancing: terms with the same type, op and parameters (boxes: sorted half extents)."""
    def key(t):
        p = t["p"]
        if t["type"] == "box":
            return ("box", t["op"], tuple(np.round(sorted(p["half"]), 6)))
        if t["type"] in ("cylinder",):
            return ("cyl", t["op"], round(p["r"], 6), round(p["z1"] - p["z0"], 6))
        if t["type"] == "cone":
            return ("cone", t["op"], round(p["r0"], 6), round(p["r1"], 6), round(p["z1"] - p["z0"], 6))
        if t["type"] == "sphere":
            return ("sph", t["op"], round(p["r"], 6))
        return (t["type"], t["op"], json.dumps(np.round(np.asarray(p.get("loops", p.get("profile", [])), float), 6).tolist()))
    g: dict = {}
    for t in terms:
        g.setdefault(key(t), []).append(t["id"])
    return [v for v in g.values()]


def reuse(V, F, res, gt_t, diag) -> dict:
    """Recall: area share of the visible faces of GT copies (non-first members of a GT instance group) that ours put on
    the same UV0 chart group as their GT prototype. Precision: of the faces ours stacked (non-first members of our
    groups), the area share whose GT term is a GT instance of the prototype's GT term."""
    _, A = CH.face_normals(V, F)
    TM.group_instances(gt_t, unique=True)
    gown, _ = CH.classify(V, F, gt_t, diag)
    gg = gt_groups(gt_t)
    ggid = {tid: i for i, g in enumerate(gg) for tid in g}
    first = {g[0] for g in gg}
    our = res["owner"]
    ogid = {tid: i for i, g in enumerate(res["groups"]) for tid in g}
    # our group(s) of each GT term: majority our owner over its faces
    gt_to_our = {}
    for t in gt_t:
        fi = np.nonzero((gown == t["id"]) & (our >= 0))[0]
        if len(fi):
            vals, cnt = np.unique(our[fi], return_counts=True)
            gt_to_our[t["id"]] = int(vals[np.argmax(cnt)])
    copy_faces = np.array([g >= 0 and len(gg[ggid[g]]) > 1 and g not in first for g in gown])
    hit = np.zeros(len(F), bool)
    for f in np.nonzero(copy_faces)[0]:
        proto = gg[ggid[int(gown[f])]][0]
        o = int(our[f])
        if o >= 0 and proto in gt_to_our and ogid[o] == ogid[gt_to_our[proto]] and o != gt_to_our[proto]:
            hit[f] = True
    ca = float(A[copy_faces].sum())
    rec = float(A[hit].sum() / ca) if ca > 0 else None
    stacked = np.array([o >= 0 and len(res["groups"][ogid[int(o)]]) > 1 and res["groups"][ogid[int(o)]][0] != o for o in our])
    good = np.zeros(len(F), bool)
    for f in np.nonzero(stacked)[0]:
        o = int(our[f])
        proto_our = res["groups"][ogid[o]][0]
        gp = [k for k, v in gt_to_our.items() if v == proto_our]
        if gown[f] >= 0 and gp and ggid[int(gown[f])] == ggid[gp[0]]:
            good[f] = True
    sa = float(A[stacked].sum())
    prec = float(A[good].sum() / sa) if sa > 0 else None
    return {"gt_instance_groups": [g for g in gg if len(g) > 1], "reuse_recall": rec, "reuse_precision": prec,
            "copy_area_share": ca / float(A.sum())}


def labels_for(res, uv, per_island: bool = False) -> list:
    out = []
    if per_island:
        isl = res["island1"]
        for i in range(int(isl.max()) + 1):
            fi = np.nonzero(isl == i)[0]
            o = int(res["owner"][fi[0]])
            if o < 0:
                continue
            P = uv[fi].reshape(-1, 2)
            out.append((f"T{o}", 0.5 * (P.min(0) + P.max(0))))
        return out
    for gi, g in enumerate(res["groups"]):
        fi = np.nonzero(np.isin(res["owner"], g))[0]
        if not len(fi):
            continue
        P = uv[fi].reshape(-1, 2)
        c = 0.5 * (P.min(0) + P.max(0))
        t = res["terms"][g[0]]
        txt = f"T{g[0]} {t['type']}" + (f" x{len(g)}" if len(g) > 1 else "")
        out.append((txt, c))
    return out


def run_case(d: Path, set_name: str, out: Path, cli: str | None, use_blender: bool) -> list[dict]:
    t0 = time.time()
    mp, pp = UW.find_inputs(d)
    V, F = PL.load_mesh(mp)
    bundle = json.loads(pp.read_text())
    terms, tinfo = TM.terms_from_bundle(bundle)
    vis, vsrc = PL.visibility(V, F, cli)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    res = PL.unwrap(V, F, terms, vis, residual_backend="auto" if use_blender else "planar")
    _, A = CH.face_normals(V, F)
    st = res["structured"]
    vis_share = float((A * vis)[st].sum() / max((A * vis).sum(), 1e-300))
    base = {"set": set_name, "name": d.name, "faces": len(F), "terms": len(terms), "term_types": "+".join(sorted({t["type"] for t in terms})),
            "groups_multi": sum(1 for g in res["groups"] if len(g) > 1), "explained_area": res["report"]["explained_area_share"],
            "explained_visible": vis_share, "residual_backend": res["report"]["residual_backend"], "visibility": vsrc,
            "program_source": tinfo["source"]}
    ikey = np.where(st, res["owner"], -1)
    rows = []
    grp_face = np.array([res["groups"].index(next(g for g in res["groups"] if o in g)) if o >= 0 else -1 for o in res["owner"]])
    arms = {"ours_uv0": (res["uv0"], res["stack_key"], res["copy_idx"]), "ours_uv1": (res["uv1"], None, None)}
    blender_err = {}
    if use_blender and RS.blender_bin():
        main_t = None
        if terms:
            areas = [float(A[res["owner"] == t["id"]].sum()) for t in terms]
            main_t = terms[int(np.argmax(areas))]["type"]
        modes = ["smart"] + (["cube"] if main_t in ("box", "extrude") else ["cylinder"] if main_t in ("cylinder", "cone", "revolve") else [])
        for mode in modes:
            try:
                arms[f"blender_{mode}"] = (RS.run_blender_uv(V, F, mode), None, None)
            except RuntimeError as e:
                blender_err[mode] = str(e)[-300:]
    gt_t = gt_terms_for(d, bundle)
    reuse_info = reuse(V, F, res, gt_t, diag) if gt_t else {"reuse_recall": None, "reuse_precision": None}
    if gt_t is None and tinfo.get("explicit_groups"):
        # real multipart: the program's own instancing = the repetition groups the arm found
        exp = [t.get("explicit_group") for t in terms]
        eg: dict = {}
        for t, e in zip(terms, exp):
            if e is not None:
                eg.setdefault(e, []).append(t["id"])
        copies = [tid for g in eg.values() for tid in g[1:]]
        ogid = {tid: i for i, g in enumerate(res["groups"]) for tid in g}
        hits = [tid for g in eg.values() for tid in g[1:] if ogid[tid] == ogid[g[0]]]
        ca = sum(float(A[res["owner"] == t].sum()) for t in copies)
        ha = sum(float(A[res["owner"] == t].sum()) for t in hits)
        reuse_info = {"reuse_recall": (ha / ca) if ca > 0 else None, "reuse_precision": None, "explicit_groups": list(eg.values())}
    metrics_by_arm = {}
    for arm, (uv, sk, ci) in arms.items():
        m = MT.uv_metrics(V, F, uv, sk, ci, island_key=ikey if arm.startswith("ours") else None)
        metrics_by_arm[arm] = m
        row = dict(base)
        row["arm"] = arm
        for k in SCALARS:
            row[k] = m[k]
        if arm == "ours_uv0":
            # distortion on primitive faces: islands whose faces are all on developable / planar patches
            isl = m["island_of_face"]
            cls_ok = np.zeros(len(F), bool)
            for f in np.nonzero(st)[0]:
                t = terms[int(res["owner"][f])]
                key = str(res["patch"][f])
                cls_ok[f] = t["type"] in ("box", "cylinder", "cone", "extrude") or CH.revolve_frustum_run(t, key) or t["type"] == "planar"
            prim = [i for i in range(m["islands"]) if cls_ok[isl == i].all()]
            row["dist_prim_max"] = max([m["island_L2"][i] for i in prim], default=None)
            row["prim_islands"] = len(prim)
            row.update({k: reuse_info.get(k) for k in ("reuse_recall", "reuse_precision")})
        rows.append(row)
    sm = metrics_by_arm.get("blender_smart")
    for r in rows:
        r["seam_vs_smart"] = (r["seam_len"] / sm["seam_len"]) if sm and sm["seam_len"] > 0 else None
        r["seconds_case"] = round(time.time() - t0, 1)
    # sheet: ours UV0, ours UV1, Smart UV
    try:
        from structure_uv import uv_sheets as SH  # noqa: PLC0415
        srow = []
        for arm, nm in (("ours_uv0", "ours UV0 (readable, stacked)"), ("ours_uv1", "ours UV1 (unique, packed)"), ("blender_smart", "Blender Smart UV 66")):
            if arm not in arms:
                continue
            m = metrics_by_arm[arm]
            cap = (f"{nm}: islands {m['islands']}  seam {m['seam_len_rel']:.2f}  L2 {m['stretch_L2']:.3f}  Linf {m['stretch_Linf']:.2f}  "
                   f"pack {m['packing']:.2f}  straight {m['straight_share']:.2f}  flips {m['flips']}  overlap {m['overlap_share']:.4f}")
            srow.append({"name": nm, "uv": arms[arm][0], "group": grp_face if arm.startswith("ours") else np.full(len(F), -1),
                         "labels": labels_for(res, arms[arm][0], arm == "ours_uv1") if arm.startswith("ours") else [], "caption": cap})
        sp = out / f"{set_name}_{d.name}_sheet.jpg"
        nb = SH.compose(srow, V, F, sp, f"{set_name}/{d.name}: {len(terms)} terms, {base['groups_multi']} stacked groups, "
                        f"explained visible {vis_share:.2f} (colour = term)")
        for r in rows:
            r["sheet"] = sp.name
            r["sheet_bytes"] = nb
    except Exception as e:  # noqa: BLE001
        for r in rows:
            r["sheet_error"] = f"{type(e).__name__}: {e}"
    for r in rows:
        r["blender_errors"] = json.dumps(blender_err) if blender_err else ""
    rep = {k: v for k, v in res["report"].items()}
    rep["reuse"] = reuse_info
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / f"{set_name}_{d.name}_uv_report.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True, help="set dirs (each holding one dir per object); name=dir to label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher-bin", default=None)
    ap.add_argument("--no-blender", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cli = PL.find_cli(a.fymesher_bin)
    allrows = []
    only = {x for x in a.only.split(",") if x}
    for spec in a.cases:
        name, _, p = spec.partition("=")
        sd = Path(p or name)
        set_name = name if p else sd.name
        for d in sorted(x for x in sd.iterdir() if x.is_dir()):
            if only and d.name not in only:
                continue
            try:
                rows = run_case(d, set_name, out, cli, not a.no_blender)
            except Exception as e:  # noqa: BLE001
                rows = [{"set": set_name, "name": d.name, "arm": "ERROR", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}]
            for r in rows:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("trace",)}), flush=True)
            allrows += rows
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys and k != "trace":
                keys.append(k)
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    (out / "results.json").write_text(json.dumps(allrows, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
