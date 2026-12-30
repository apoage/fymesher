#!/usr/bin/env python3
"""FYM-FS3 benchmark of the term-library families (measurement, not a gate).

    recover   <gt_dir> <out_dir> --family F     fit every GT object x degradation; recovery + loss + time (rows.json)
    ladder    <gt_dir> <out_dir> --family F     the level ladder from ONE fit (deg n1) vs fymesher decimate / voxel at
                                                equal triangle count, all scored by `fymesher bench-score` against the
                                                input (and against the clean design n0)
    real      <mesh> <out_dir> --family F       search on a real mesh (whole mesh = one region, or --components:
                                                each connected component a region); explained share + ladder
Every case writes its own JSON (resumable: an existing JSON is reused). Hard per-case bounds: one process, no threads
beyond numpy's, fymesher runs under `timeout -s KILL 900 prlimit --as=12e9`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _fs3_core as core  # noqa: E402

CLI = os.environ.get("FYMESHER_BIN", "fymesher")


def run_cli(args, timeout=900):
    cmd = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", CLI] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def bench_score(ref, cand, design=None, samples=100000):
    args = ["bench-score", ref, cand, "--samples", samples] + (["--design", design] if design else [])
    rc, so, se = run_cli(args)
    if rc != 0:
        return {"status": f"exit {rc}", "err": se.strip().splitlines()[-1:] if se else []}
    j = json.loads(so)
    m, d = j["metrics"], j["d"]
    return {"status": j["status"], "tris": j.get("tris_out"), "mean_vis": m["mean_vis"] / d, "haus_vis": m["haus_vis"] / d,
            "sil_iou_min": m["sil_iou_min"], "normal_dev_vis_deg": m["normal_dev_vis_deg"], "watertight": m["watertight"],
            "manifold": m["manifold"]}


def jdump(path, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))


def case_list(gt, family):
    d = Path(gt) / family
    return sorted(p.stem for p in d.glob("*.json"))


def score(mod, family, p, truth, reg):
    if family == "curves":
        import deformed as D
        return mod.param_errors(p, [s["points"] for s in D.guides(truth["solid"])["strokes"]], reg["diag"])
    if family == "repeat":
        return mod.param_errors(p, truth, reg["diag"])
    return mod.param_errors(p, truth)


def recover(gt, out, family, degs=("n0", "n1", "n2")):
    mod = importlib.import_module(family)
    od = Path(out) / family / "recover"
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in case_list(gt, family):
        truth = json.loads((Path(gt) / family / f"{name}.json").read_text())["program"]
        for deg in degs:
            f = od / f"{name}_{deg}.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
                continue
            V, F = core.load_mesh(Path(gt) / family / f"{name}_{deg}.obj")
            reg = core.make_region(V, F)
            t = time.time()
            p, loss = mod.search(reg)
            dt = time.time() - t
            err = score(mod, family, p, truth, reg)
            row = {"family": family, "name": name, "deg": deg, "seconds": dt, "params": p, "describe": mod.describe(p),
                   "loss": {k: v for k, v in loss.items() if k != "sil_views"}, "err": err,
                   "recovered": mod.recovered(err), "accepted": loss["accepted"]}
            jdump(f, row)
            rows.append(row)
            print(family, name, deg, f"{dt:.1f}s", "rec" if row["recovered"] else "NOT", "acc" if row["accepted"] else "rej",
                  {k: (round(v, 4) if isinstance(v, float) else v) for k, v in err.items()}, flush=True)
    jdump(od.parent / "recover_rows.json", rows)
    return rows


def ladder_for(mod, p, ref, design, od, tag, levels=range(core.N_LEVELS), res_scale=None):
    rows = []
    for L in levels:
        (V, F), g = mod.emit(p, L) if res_scale is None else mod.emit(p, L, res=core.LEVEL_RES[L] * res_scale)
        ob = od / f"{tag}_L{L}.obj"
        core.save_obj(ob, V, F)
        if g:
            jdump(od / f"{tag}_L{L}_guides.json", g)
        T = len(F)
        row = {"level": L, "tris": T, "term": bench_score(ref, ob, design)}
        for arm in ("decimate", "voxel"):
            oa = od / f"{tag}_L{L}_{arm}.obj"
            if arm == "decimate":
                rc, so, se = run_cli(["decimate", ref, "-o", oa, "--target-faces", max(T, 4)])
            else:
                rc, so, se = run_cli(["voxel", ref, "-o", oa, "--faces", max(T, 4)])
            row[arm] = bench_score(ref, oa, design) if rc == 0 else {"status": f"exit {rc}",
                                                                     "err": se.strip().splitlines()[-1:]}
        rows.append(row)
        print(tag, L, T, {k: (row[k].get("mean_vis"), row[k].get("tris"), row[k].get("sil_iou_min")) for k in
                          ("term", "decimate", "voxel")}, flush=True)
    return rows


def ladder(gt, out, family, deg="n1"):
    mod = importlib.import_module(family)
    od = Path(out) / family / "ladder"
    od.mkdir(parents=True, exist_ok=True)
    allrows = []
    for name in case_list(gt, family):
        f = od / f"{name}_{deg}.json"
        if f.exists():
            allrows.append(json.loads(f.read_text()))
            continue
        rf = Path(out) / family / "recover" / f"{name}_{deg}.json"
        p = json.loads(rf.read_text())["params"]
        ref = Path(gt) / family / f"{name}_{deg}.obj"
        design = Path(gt) / family / f"{name}_n0.obj"
        rows = ladder_for(mod, p, ref, design, od, f"{name}_{deg}")
        res = {"family": family, "name": name, "deg": deg, "rows": rows}
        jdump(f, res)
        allrows.append(res)
    jdump(od.parent / "ladder_rows.json", allrows)
    return allrows


def sheet(path, panels, labels, res=260):
    """One PNG row: each panel (V, F, wire, guide polylines) rendered from the same view and scale."""
    allV = np.concatenate([p[0] for p in panels if p[0] is not None and len(p[0])])
    center = (allV.min(0) + allV.max(0)) / 2
    half = 0.6 * float(np.ptp(allV, axis=0).max())
    imgs = []
    for (V, F, wire, segs), lab in zip(panels, labels):
        if V is None or not len(F):
            V, F = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        im = core.render(V, F, res=res, center=center, half=half, wire=wire, segments=segs)
        _label(im, lab)
        imgs.append(im)
    core.write_png(path, np.concatenate(imgs, 1))


_FONT = {}


def _label(im, text):
    """A bar with a tick per character would be unreadable; draw the text as 3x5 pixel glyphs (digits, letters)."""
    glyphs = {
        "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
        "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
        "8": "111101111101111", "9": "111101111001111", " ": "000000000000000", "-": "000000111000000",
        ".": "000000000000010", "=": "000111000111000", "t": "010111010010011", ":": "000010000010000",
        "/": "001001010100100", "_": "000000000000111",
    }
    alpha = {c: g for c, g in zip("abcdefghijklmnopqrsuvwxyz",
             ["010101111101101", "110101110101110", "011100100100011", "110101101101110", "111100110100111",
              "111100110100100", "011100101101011", "101101111101101", "111010010010111", "001001001101010",
              "101101110101101", "100100100100111", "101111111101101", "110101101101101", "010101101101010",
              "110101110100100", "010101101111011", "110101110101101", "011100010001110", "101101101101111",
              "101101101101010", "101101111111101", "101101010101101", "101101010010010", "111001010100111"])}
    glyphs.update(alpha)
    x = 4
    for ch in text.lower()[:60]:
        g = glyphs.get(ch, glyphs[" "])
        for k, bit in enumerate(g):
            if bit == "1":
                yy, xx = 4 + 2 * (k // 3), x + 2 * (k % 3)
                im[yy:yy + 2, xx:xx + 2] = (0, 0, 160)
        x += 8


def sheets(gt, out, family, deg="n1", levels=(0, 2, 4)):
    mod = importlib.import_module(family)
    od = Path(out) / family / "sheets"
    od.mkdir(parents=True, exist_ok=True)
    made = []
    for name in case_list(gt, family):
        rf = Path(out) / family / "recover" / f"{name}_{deg}.json"
        if not rf.exists():
            continue
        p = json.loads(rf.read_text())["params"]
        V, F = core.load_mesh(Path(gt) / family / f"{name}_{deg}.obj")
        panels = [(V, F, False, None)]
        labels = [f"{name} {deg} input"]
        m, g = mod.emit(p, 0)
        segs = [s["points"] for s in (g or {}).get("strokes", [])] + [l["points"] + l["points"][:1] for l in (g or {}).get("loops", [])][:40]
        if m is None:
            panels.append((V, F, False, segs))
        else:
            panels.append((m[0], m[1], False, segs))
        labels.append("found function")
        for L in levels:
            m, g = mod.emit(p, L)
            if m is None:
                panels.append((V, F, False, [s["points"] for s in g["strokes"]]))
                labels.append(f"l{L} {len(g['strokes'])} curves")
            else:
                panels.append((m[0], m[1], True, None))
                labels.append(f"l{L} {len(m[1])} t")
        f = od / f"{name}_{deg}.png"
        sheet(f, panels, labels)
        made.append(str(f))
        print(f, flush=True)
    return made


def real(mesh, out, family, name, max_comps=10, min_area=0.015, ladder_levels=(1, 2, 3, 4)):
    """One real model: solid families search per connected component (largest first, >= min_area of the total, at
    most max_comps); curves / repeat search the whole mesh. Writes <out>/<family>/real/<name>.json (+ ladder OBJs of
    the explained components vs fymesher decimate / voxel at equal triangle count, scored against those components)."""
    mod = importlib.import_module(family)
    od = Path(out) / family / "real"
    od.mkdir(parents=True, exist_ok=True)
    f = od / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    V, F = core.load_mesh(mesh)
    V, F = core.merge_vertices(V, F, 1e-7 * float(np.linalg.norm(np.ptp(V, axis=0))))
    total = float(core.face_areas(V, F).sum())
    t0 = time.time()
    row = {"family": family, "name": name, "mesh": Path(mesh).name, "faces": int(len(F))}
    if family in ("curves", "repeat"):
        reg = core.make_region(V, F)
        p, loss = mod.search(reg)
        row.update({"describe": mod.describe(p), "loss": {k: v for k, v in loss.items() if k != "sil_views"},
                    "params_file": f"{name}_params.json"})
        jdump(od / f"{name}_params.json", p)
        if family == "curves":
            acc = [c for c in p["curves"] if c["accepted"]]
            row["accepted_terms"] = len(acc)
            row["levels"] = [len(mod.emit(p, L)[1]["strokes"]) for L in range(core.N_LEVELS)]
            jdump(od / f"{name}_L0_guides.json", mod.emit(p, 0)[1])
        else:
            row["accepted_terms"] = loss["n_repeat_terms"]
            row["explained_area"] = loss["explained_area"]
            row["levels"] = [len(mod.emit(p, L)[0][1]) for L in range(core.N_LEVELS)]
    else:
        import repeat as R
        comps = R.components(V, F)
        comps = sorted(comps, key=lambda c: -float(core.face_areas(*c).sum()))
        parts, expl, emitted = [], 0.0, []
        for i, (Vc, Fc) in enumerate(comps[:max_comps]):
            a = float(core.face_areas(Vc, Fc).sum())
            if a < min_area * total or len(Fc) < 8:
                continue
            reg = core.make_region(Vc, Fc, n=15000)
            try:
                p, loss = mod.search(reg)
            except Exception as e:  # a failed fit is a non-explained part, reported
                parts.append({"comp": i, "area_share": a / total, "error": repr(e)[:200]})
                continue
            acc = bool(loss["accepted"])
            parts.append({"comp": i, "area_share": a / total, "faces": int(len(Fc)), "accepted": acc,
                          "describe": mod.describe(p), "loss": {k: v for k, v in loss.items() if k != "sil_views"},
                          "params": p})
            if acc:
                expl += a / total
                emitted.append((p, Vc, Fc))
            print(name, i, f"{a / total:.3f}", "ACC" if acc else "rej", mod.describe(p)[:100], flush=True)
        row["parts"] = parts
        row["accepted_terms"] = sum(1 for q in parts if q.get("accepted"))
        row["explained_area"] = expl
        if emitted:
            Vr, Fr = core.concat([(Vc, Fc) for _, Vc, Fc in emitted])
            ref = od / f"{name}_explained_ref.obj"
            core.save_obj(ref, Vr, Fr)
            lad = []
            for L in ladder_levels:
                Vm, Fm = core.concat([mod.emit(p, L, res=core.LEVEL_RES[L] * float(np.linalg.norm(np.ptp(V, axis=0))))[0]
                                      for p, _, _ in emitted])
                ob = od / f"{name}_L{L}.obj"
                core.save_obj(ob, Vm, Fm)
                T = len(Fm)
                r = {"level": L, "tris": T, "term": bench_score(ref, ob)}
                for arm in ("decimate", "voxel"):
                    oa = od / f"{name}_L{L}_{arm}.obj"
                    args = (["decimate", ref, "-o", oa, "--target-faces", max(T, 4)] if arm == "decimate"
                            else ["voxel", ref, "-o", oa, "--faces", max(T, 4)])
                    rc, so, se = run_cli(args)
                    r[arm] = bench_score(ref, oa) if rc == 0 else {"status": f"exit {rc}"}
                lad.append(r)
            row["ladder"] = lad
    row["seconds"] = time.time() - t0
    jdump(f, row)
    print(name, family, "accepted", row["accepted_terms"], "explained", row.get("explained_area"), flush=True)
    return row


BL_SCRIPT = HERE.parent.parent / "spikes" / "structure" / "blender_baseline.py"


def blender_decimate(ref, out_obj, budget, workdir):
    """ONE model, ONE setting per Blender process (rule 1 of _IMPL_RULES.md), through the machine-wide lease; the
    structure spike's headless worker (Blender 'Collapse' decimate, identity axes)."""
    jobs = Path(workdir) / (Path(out_obj).stem + "_job.json")
    rep = Path(workdir) / (Path(out_obj).stem + "_rep.json")
    jobs.write_text(json.dumps([{"arm": "bl_collapse", "input": str(ref), "output": str(out_obj), "budget": int(budget)}]))
    cmd = ["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "900", "prlimit", "--as=10000000000", "blender",
           "-b", "--factory-startup", "-P", str(BL_SCRIPT), "--", str(jobs), str(rep)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode


def blender_ladder(gt, out, family, levels=(1, 2, 3, 4), deg="n1"):
    od = Path(out) / family / "ladder"
    for name in case_list(gt, family):
        f = od / f"{name}_{deg}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        ref = Path(gt) / family / f"{name}_{deg}.obj"
        design = Path(gt) / family / f"{name}_n0.obj"
        changed = False
        for row in res["rows"]:
            if row["level"] not in levels or "blender" in row:
                continue
            ob = od / f"{name}_{deg}_L{row['level']}_blender.obj"
            rc = blender_decimate(ref, ob, max(row["tris"], 4), od)
            row["blender"] = bench_score(ref, ob, design) if rc == 0 and ob.exists() else {"status": f"exit {rc}"}
            changed = True
            print(name, row["level"], row["tris"], row["blender"].get("mean_vis"), row["blender"].get("tris"), flush=True)
            jdump(f, res)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["recover", "ladder", "sheets", "real", "blender"])
    ap.add_argument("gt", help="GT dir (recover / ladder / sheets) or the real mesh (real)")
    ap.add_argument("out")
    ap.add_argument("--family", required=True)
    ap.add_argument("--name", help="real: the model name for the output files")
    a = ap.parse_args(argv)
    if a.cmd == "real":
        real(a.gt, a.out, a.family, a.name or Path(a.gt).stem)
        return 0
    if a.cmd == "recover":
        recover(a.gt, a.out, a.family)
    elif a.cmd == "sheets":
        sheets(a.gt, a.out, a.family)
    elif a.cmd == "blender":
        blender_ladder(a.gt, a.out, a.family)
    else:
        ladder(a.gt, a.out, a.family)
    return 0


if __name__ == "__main__":
    sys.exit(main())
