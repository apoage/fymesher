#!/usr/bin/env python3
"""FYM-DG3: default of `clean.t210` `keep_inner_parts` on the pre-registered sets (FYM-DG3 hand-back section 4).

Per model: `clean <in>` (off) and `clean <in> --params '{"keep_inner_parts": true}'` (on), `diagnose` of each output,
`dist <in> <out>`. Sequential, every process under a timeout and a 12 GB address-space cap.

  python3 scripts/diagnose/dg3_eval.py --bin <fymesher> --bench ~/.cache/fymesher-bench --fixtures <dg2_fixtures.py out> \
      --work <dir> --out <json> [--table <md>]
"""
import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dg2_eval import resolve  # noqa: E402  (same id -> file rule as FYM-DG2)

GEN = ["arena-hi3dgen-ornate-harp", "arena-instantmesh-nerdy-bear", "arena-trellis-sweatshirt", "arena-trellis2-bowl",
       "arena-triposg-fox", "arena-triposg-monarch-butterfly", "arena-triposr-baby-penguin", "arena-unique3d-cat",
       "step1x3d-texture-example-000", "double_shell_00__gen", "plate_pockets_01__gen", "metaballs_00__gen", "sphere_00__gen",
       "cup_00__gen", "torus_00__gen", "chamfer_block_00__gen", "bent_tube_00__gen", "blind_pocket_box_03__gen",
       "blob_box_03__gen", "bolted_rock_04__gen", "bone_00__gen", "bottle_03__gen", "box_bosses_06__gen", "branch_04__gen"]
PROPS = ["synth-lamp-bulb", "synth-bottle-liquid", "synth-barrel-hoops", "synth-prop-head-eyeballs", "synth-prop-stacked-crates",
         "synth-cad-housing-screws", "kenney-firetruck", "kenney-garbage-truck", "kenney-kart-oobi", "kenney-washer-dryer",
         "khr-boombox", "khr-flight-helmet", "khr-lantern", "khr-toy-car", "khr-water-bottle", "ph-camera-01", "ph-wooden-crate-01",
         "t10k-49038-cube-in-sphere", "khr-barn-lamp", "khr-cesium-milk-truck", "khr-glass-vase-flowers", "khr-traffic-cone",
         "ph-wine-barrel-01", "obja-electrical-box-free-383a23"]
TIE_DB = 1.0


def cap():
    resource.setrlimit(resource.RLIMIT_AS, (12_000_000_000, 12_000_000_000))


def sh(args, timeout=900):
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, preexec_fn=cap, stdin=subprocess.DEVNULL)
    return r, time.time() - t0


def diag(binp, mesh):
    r, _ = sh([binp, "diagnose", str(mesh)])
    if r.returncode != 0:
        return {"rc": r.returncode}
    d = json.loads(r.stdout)
    rs = d.get("route_signals") or {}
    return {"rc": 0, "faces": d["mesh"]["faces"], "watertight": d["verdict"]["watertight"], "dw_share": d["double_walls"]["area_share"],
            "ds_share": rs.get("double_shell_area_share"), "inner_parts": rs.get("inner_parts"), "components": d["components"]["count"]}


def dist(binp, a, b):
    r, _ = sh([binp, "dist", str(a), str(b), "--samples", "100000"])
    if r.returncode != 0:
        return None
    d = json.loads(r.stdout)["distance"]
    return 0.5 * (d["ref_to_cand"]["mean"] + d["cand_to_ref"]["mean"])


def one(binp, mid, group, path, work):
    row = {"id": mid, "group": group, "path_found": path is not None}
    if path is None:
        return row
    row["in"] = diag(binp, path)
    for arm, params in (("off", None), ("on", '{"keep_inner_parts": true}')):
        out = work / f"{mid}__{arm}.glb"
        rep = work / f"{mid}__{arm}.json"
        args = [binp, "clean", str(path), "-o", str(out), "--report", str(rep)]
        if params:
            args += ["--params", params]
        r, secs = sh(args)
        a = {"rc": r.returncode, "seconds": round(secs, 2)}
        if out.exists() and r.returncode in (0, 3):
            cr = json.loads(rep.read_text())
            a["faces_out"] = cr.get("tris_out")
            a["inner_parts_kept"] = cr.get("inner_parts_kept")
            a["out"] = diag(binp, out)
            a["dist"] = dist(binp, path, out)
        else:
            a["stderr"] = r.stderr[-400:]
        row[arm] = a
    off, on = row["off"], row["on"]
    if off.get("dist") and on.get("dist") and off["dist"] > 0 and on["dist"] > 0:
        row["db"] = round(20 * math.log10(on["dist"] / off["dist"]), 3)
    elif off.get("dist") == 0 and on.get("dist") == 0:
        row["db"] = 0.0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, ids in (("G", GEN), ("P", PROPS)):
        for mid in ids[:24]:
            rows.append(one(a.bin, mid, group, resolve(mid, Path(a.bench), Path(a.fixtures)), work))
            Path(a.out).write_text(json.dumps(rows, indent=1))
            print(mid, rows[-1].get("db"), flush=True)
    if a.table:
        Path(a.table).write_text(table(rows))


def fmt(x, n=4):
    return "-" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else str(x))


def table(rows):
    h = ("| set | id | faces in | inner in | faces out off / on | kept (comps / faces) | wt off / on | out dw share off / on | "
         "out ds off / on | out inner off / on | dist off / on | dB | verdict |\n|" + "---|" * 13 + "\n")
    s = h
    for r in rows:
        if not r.get("path_found"):
            s += f"| {r['group']} | {r['id']} | not found |" + " |" * 11 + "\n"
            continue
        off, on, i = r["off"], r["on"], r["in"]
        oo, no = off.get("out", {}), on.get("out", {})
        k = on.get("inner_parts_kept") or {}
        db = r.get("db")
        worse_dw = (no.get("dw_share") or 0) > (oo.get("dw_share") or 0) + 1e-9
        v = "-" if db is None else ("L" if db > TIE_DB else ("W" if db < -TIE_DB else "T"))
        s += (f"| {r['group']} | {r['id']} | {i.get('faces')} | {i.get('inner_parts')} | {off.get('faces_out')} / {on.get('faces_out')} | "
              f"{k.get('components', '-')} / {k.get('faces', '-')} | {oo.get('watertight')} / {no.get('watertight')} | "
              f"{fmt(oo.get('dw_share'))} / {fmt(no.get('dw_share'))}{' HIGHER' if worse_dw else ''} | {fmt(oo.get('ds_share'))} / {fmt(no.get('ds_share'))} | "
              f"{oo.get('inner_parts')} / {no.get('inner_parts')} | {fmt(off.get('dist'))} / {fmt(on.get('dist'))} | {fmt(db)} | {v} |\n")
    return s


if __name__ == "__main__":
    main()
