#!/usr/bin/env python3
"""FYM-A12 measurement: keep-UV decimation on many-piece meshes, three arms per (model, budget), one run at a time.

Arms
  P1  `run recipes/attrs/game_multipart_attrs.json --attributes --set budget.tris=B` (this lane's opt-in recipe)
  P1h P1 + `--set decimate.part_fallback=hull` (stage c, hull / box stand-ins)
  S1  single-mesh attribute path: clean.t210 (weld 1e-7, no repairs) + decimate.qem {attributes: {seam_mode: free}}
      (lane A11's F1 recipe) with `--attributes`
  G0  `run builtin:game-multipart --set budget.tris=B` (positions only, no attributes)
  S2  (FYM-A13) P1 + `--set clean.cut_sheets=true` (the sheets of one welded piece become parts)
  S2u (FYM-A13) S2 + `--set decimate.stall_guard={"until_budget":true}` (the error bound reports, the run goes on)
  O1  (FYM-A14) `run recipes/attrs/game_outer_skin_attrs.json --attributes --set budget.tris=B --set
      skin.diagnose_floor=true` (S2 + the outer skin of the closed parts after the hidden cull)
  O2  (FYM-A14) O1 with recipes/attrs/game_outer_skin_crumbs_first_attrs.json (crumb cull before the skin)
Per run: rc, seconds, faces, budget reached, pieces kept / dropped / proxied (P1), UV flips + opened seams (P1, S1),
position-welded open edges of the written mesh + its edge-connected components, and `bench-score` (input vs output:
mean_vis, sil_iou_mean). Every fymesher call: `timeout -s KILL 900 prlimit --as=12000000000`.

Usage: a12_measure.py --bin CLI --work DIR --csv OUT.csv MODEL.glb[:B1,B2,B3] ...
       (no budgets: 5 %, 2 %, 1 % of the input faces, at least 50)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

RECIPE_P1 = ROOT / "recipes" / "attrs" / "game_multipart_attrs.json"
RECIPE_O1 = ROOT / "recipes" / "attrs" / "game_outer_skin_attrs.json"
RECIPE_O2 = ROOT / "recipes" / "attrs" / "game_outer_skin_crumbs_first_attrs.json"
CLEAN = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
         "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
         "seal": False, "passes": 1}
LIMIT = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]
COLS = ["model", "faces_in", "budget", "arm", "rc", "seconds", "faces", "reached", "pieces_in", "hidden_dropped",
        "crumbs_dropped", "parts_dropped", "proxied", "pieces_out", "uv_flips", "opened_seams", "open_edges_welded",
        "components_out", "mean_vis", "sil_iou_mean", "stopped", "skin_merged", "skin_failed_pairs",
        "skin_faces_dropped", "skin_area_dropped_share", "skin_uv_area_freed", "skin_new_seam_edges",
        "skin_open_kept", "skin_open_inside", "sheets_before", "sheets_after", "genus_before", "genus_after",
        "sheet_floor_before", "sheet_floor_after", "note"]


def load_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions + triangles of EVERY primitive of every mesh of a fymesher GLB (one primitive per material; no node
    transforms are written), concatenated."""
    import struct
    b = path.read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    js = json.loads(b[20:20 + jl])
    bin_ = b[20 + jl + 8:]
    acc, bv = js["accessors"], js["bufferViews"]

    def arr(i: int, dt, w: int) -> np.ndarray:
        a = acc[i]
        v = bv[a["bufferView"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        x = np.frombuffer(bin_, dt, a["count"] * w, o)
        return x.reshape(-1, w) if w > 1 else x
    Vs, Fs, off = [], [], 0
    for mesh in js["meshes"]:
        for p in mesh["primitives"]:
            V = arr(p["attributes"]["POSITION"], np.float32, 3).astype(np.float64)
            dt = {5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[acc[p["indices"]]["componentType"]]
            F = arr(p["indices"], dt, 1).astype(np.int64).reshape(-1, 3) + off
            Vs.append(V)
            Fs.append(F)
            off += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def welded_topology(glb: Path) -> tuple[int, int]:
    """(open edges, edge-connected components) of the written mesh with bit-identical positions merged."""
    V, F = load_glb(glb)
    _, inv = np.unique(np.ascontiguousarray(V, np.float32), axis=0, return_inverse=True)
    F = inv.reshape(-1)[np.asarray(F, dtype=np.int64)]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F) == 0:
        return 0, 0
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, ids, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    open_edges = int((cnt == 1).sum())
    # components over faces sharing an edge (union-find over edge ids, bounded by the face count)
    nf = len(F)
    parent = np.arange(nf)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for k, e in enumerate(ids.reshape(-1)):
        f = k % nf
        if e in first:
            a, b = find(first[e]), find(f)
            if a != b:
                parent[max(a, b)] = min(a, b)
        else:
            first[e] = f
    comps = len({find(f) for f in range(nf)})
    return open_edges, comps


def faces_of(glb: Path) -> int:
    _, F = load_glb(glb)
    return int(len(F))


def input_faces(cli: str, model: Path) -> int:
    """Faces of the input (any format the CLI reads; `info` welds, faces are not changed by that)."""
    r = subprocess.run(LIMIT + [cli, "info", str(model)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return int(json.loads(r.stdout)["quality"]["faces"])


def run(cmd: list[str], log: Path) -> tuple[int, float, str]:
    t0 = time.monotonic()
    r = subprocess.run(LIMIT + cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    dt = time.monotonic() - t0
    log.write_text(f"$ {' '.join(cmd)}\nrc={r.returncode}\n--- stderr\n{r.stderr[-4000:]}\n", encoding="utf-8")
    return r.returncode, dt, r.stdout


def one(cli: str, model: Path, budget: int, arm: str, work: Path) -> dict:
    d = work / f"{model.stem}_{budget}_{arm}"
    out = d / "run"
    d.mkdir(parents=True, exist_ok=True)
    row = {"model": f"{model.parent.name}/{model.stem}", "budget": budget, "arm": arm}
    if arm in ("O1", "O2"):
        cmd = [cli, "run", str(RECIPE_O1 if arm == "O1" else RECIPE_O2), str(model), "-o", str(out), "--attributes", "--set", f"budget.tris={budget}",
               "--set", "skin.diagnose_floor=true"]
    elif arm in ("P1", "P1h", "S2", "S2u"):
        cmd = [cli, "run", str(RECIPE_P1), str(model), "-o", str(out), "--attributes", "--set", f"budget.tris={budget}"]
        if arm == "P1h":
            cmd += ["--set", "decimate.part_fallback=hull"]
        if arm in ("S2", "S2u"):
            cmd += ["--set", "clean.cut_sheets=true"]
        if arm == "S2u":
            cmd += ["--set", 'decimate.stall_guard={"until_budget":true}']
    elif arm == "S1":
        rec = d / "recipe.json"
        rec.write_text(json.dumps({"recipe": 1, "id": "a12_s1", "load": {"weld": {"mode": "raw"}}, "steps": [
            {"do": "run", "id": "clean", "module": "clean.t210", "params": CLEAN},
            {"do": "run", "id": "decimate", "module": "decimate.qem",
             "params": {"target_faces": budget, "attributes": {"seam_mode": "free"}}},
            {"do": "save", "id": "save", "path": "out.glb"}]}), encoding="utf-8")
        cmd = [cli, "run", str(rec), str(model), "-o", str(out), "--attributes"]
    else:
        cmd = [cli, "run", "builtin:game-multipart", str(model), "-o", str(out), "--set", f"budget.tris={budget}"]
    rc, dt, stdout = run(cmd, d / "run.log")
    row.update(rc=rc, seconds=round(dt, 1))
    glb = out / "out.glb"
    if rc not in (0, 4) or not glb.is_file():  # FYM-BH1v: 4 = written over budget
        row["note"] = (d / "run.log").read_text(encoding="utf-8")[-200:].replace("\n", " ")
        return row
    rep = json.loads(stdout) if stdout.strip() else {}
    (d / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    row["faces"] = faces_of(glb)
    row["reached"] = int(row["faces"] <= budget)
    if arm in ("P1", "P1h", "S2", "S2u", "O1", "O2"):
        mp = rep.get("multipart", [])
        by = {m["module"]: m for m in mp}
        row["pieces_in"] = by.get("cull.hidden_components", {}).get("report", {}).get("components_in")
        row["hidden_dropped"] = by.get("cull.hidden_components", {}).get("dropped", {}).get("components_dropped")
        row["crumbs_dropped"] = by.get("cull.crumbs", {}).get("dropped", {}).get("components_dropped")
        a = by.get("decimate.qem_multipart", {}).get("attributes", {})
        row["parts_dropped"] = a.get("parts_dropped", {}).get("components_dropped")
        row["proxied"] = a.get("proxies")
        row["uv_flips"] = a.get("uv_flips_out")
        row["opened_seams"] = a.get("opened_seams")
        row["pieces_out"] = by.get("decimate.qem_multipart", {}).get("report", {}).get("components_out")
        row["stopped"] = by.get("decimate.qem_multipart", {}).get("report", {}).get("stopped")
        for sk in rep.get("skin_outer", [])[:1]:
            at = sk.get("attributes", {})
            row.update(skin_merged=sk.get("merged"), skin_failed_pairs=sk.get("failed_pairs"),
                       skin_faces_dropped=at.get("input_faces_dropped"),
                       skin_area_dropped_share=at.get("area_dropped_share"), skin_uv_area_freed=at.get("uv_area_freed"),
                       skin_new_seam_edges=at.get("new_seam_edges"), skin_open_kept=at.get("open_components_kept"),
                       skin_open_inside=at.get("open_components_inside_union"))
            fi, fo = sk.get("floor_in") or {}, sk.get("floor_out") or {}
            row.update(sheets_before=fi.get("sheets"), sheets_after=fo.get("sheets"),
                       genus_before=fi.get("sheet_genus_sum"), genus_after=fo.get("sheet_genus_sum"),
                       sheet_floor_before=fi.get("sheet_floor_faces"), sheet_floor_after=fo.get("sheet_floor_faces"))
    elif arm == "S1":
        dec = (rep.get("decimate") or [{}])[0]
        at = dec.get("attributes") or {}
        row["uv_flips"] = at.get("uv_flips_out")
        row["opened_seams"] = at.get("opened_seams")
        row["stopped"] = dec.get("stopped")
    else:
        for st in rep.get("steps", []):
            if st.get("module") == "decimate.qem_multipart":
                row["stopped"] = (st.get("report") or {}).get("detail", {}).get("stopped")
    row["open_edges_welded"], row["components_out"] = welded_topology(glb)
    rc2, _, s2 = run([cli, "bench-score", str(model), str(glb), "--samples", "100000"], d / "score.log")
    if rc2 == 0:
        m = json.loads(s2).get("metrics", {})
        row["mean_vis"] = m.get("mean_vis")
        row["sil_iou_mean"] = m.get("sil_iou_mean")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--arms", default="P1,P1h,S1,G0")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.models[:40]:
        path, _, bs = spec.partition(":")
        model = Path(path)
        fin = input_faces(a.bin, model)
        budgets = [int(x) for x in bs.split(",")] if bs else [max(50, round(fin * p)) for p in (0.05, 0.02, 0.01)]
        for b in budgets[:5]:
            for arm in a.arms.split(",")[:6]:
                r = one(a.bin, model, b, arm, work)
                r["faces_in"] = fin
                rows.append(r)
                print(json.dumps(r), flush=True)
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
