#!/usr/bin/env python3
"""FYM-GM3: before / after table of the generated-mesh consolidation recipe on the pre-registered FYM-R6 set
(positives = FYM-DG2's 17 + FYM-R6's 8 synthetic generated models; negatives = FYM-R6's 53 deliberate multi-part
props with the recipe FORCED on them; GEN1 reported apart).

    python3 scripts/consolidate/gm3_eval.py run --bin <cli> --bench <bench dir> --fixtures <dir> \
        --recipe-a <old recipe json> --recipe-b <new recipe json> --out <dir> [--only id,id]
    python3 scripts/consolidate/gm3_eval.py table --out <dir>

Per model: `run <recipe> <in> -o <dir>` for A and B (one process at a time, `timeout -s KILL` + `prlimit --as`),
`diagnose` of the input and of each output (route_signals: double-shell area share, inner parts, cavities; mesh
watertight / components / faces), `bench-score <in> <out>` (visible-weighted mean / Hausdorff distance), the
`skin.self_shell` step's report of run B. Every loop is over the fixed id list (bounded). The ids are the FYM-R6
lists (its hand-back, section 1), copied here because that lane's scripts are not on main.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

NEG = ["t10k-134705-napier-deltic-engine", "t10k-55352-planetary-gears", "t10k-86593-coverslip-holder",
       "t10k-42035-cord-spool", "t10k-81221-nautilus-gear", "cavity_block_00__clean", "flange_00__clean",
       "synth-cad-housing-screws", "gso-razer-blackwidow-ultimate-2014-mechanica",
       "gso-reef-star-cushion-flipflops-size-8-black", "gso-tag-dishtowel-green", "si-apollo11-cm-exterior",
       "si-shuttle-discovery", "ph-anthurium-botany-01", "khr-barn-lamp", "khr-lantern", "khr-toy-car",
       "khr-chair-damask", "ph-drill-press-01", "ph-portable-generator", "obja-gas-stove-056ccf",
       "stacked_boxes_00__clean", "synth-prop-head-eyeballs", "synth-prop-stacked-crates",
       "synth-bottle-liquid", "synth-lamp-bulb", "synth-barrel-hoops", "h1b_weld_collapse_1comp",
       "h1c_weld_collapse_2comp", "h2a_10k_uniform_crumbs", "p3b_open_vessel_pedestal",
       "kenney-firetruck", "kenney-garbage-truck", "kenney-kart-oobi", "kenney-washer-dryer", "khr-boombox",
       "khr-flight-helmet", "khr-water-bottle", "ph-camera-01", "ph-wooden-crate-01", "t10k-49038-cube-in-sphere",
       "t10k-87674-mccormick-tractor", "khr-cesium-milk-truck", "t10k-116060-croco-bike",
       "t10k-79093-northern-warrior", "t10k-444166-poseable-hand", "crane-snakeboard",
       "obja-electrical-box-free-383a23", "ph-rusted-wheel-rim-01", "khr-glass-vase-flowers", "khr-traffic-cone",
       "ph-wine-barrel-01", "khr-sunglasses"]
POS = ["arena-hi3dgen-ornate-harp", "arena-instantmesh-nerdy-bear", "arena-trellis-sweatshirt",
       "arena-trellis2-baseball-hat", "arena-trellis2-bowl", "arena-triposg-fox", "arena-triposg-monarch-butterfly",
       "arena-triposr-baby-penguin", "arena-unique3d-cat", "step1x3d-texture-example-000", "double_shell_00__gen",
       "plate_pockets_01__gen", "metaballs_00__gen", "sphere_00__gen", "cup_00__gen", "torus_00__gen",
       "chamfer_block_00__gen", "bent_tube_00__gen", "blind_pocket_box_03__gen", "blob_box_03__gen",
       "bolted_rock_04__gen", "bone_00__gen", "bottle_03__gen", "box_bosses_06__gen", "branch_04__gen"]
GEN1 = ["arena-3dtopia-xl-sweatshirt", "arena-hi3dgen-bowl", "arena-sf3d-tshirt", "arena-spar3d-fox",
        "arena-trellis-bowl", "unirig-tripo-carrot", "arena-unilat3d-tshirt"]
LOSS_DB = 1.0


def resolve(mid: str, bench: Path, fixtures: Path) -> Path | None:
    for c in (fixtures / f"{mid}.obj", bench / "synthetic" / "meshes" / f"{mid}.glb", bench / "converted" / f"{mid}.obj"):
        if c.is_file():
            return c
    for ext in ("glb", "gltf", "obj", "ply", "stl"):
        r = sorted(glob.glob(str(bench / "raw" / mid / f"*.{ext}")))
        if r:
            return Path(r[0])
    return None


def cli(bin_: str, *args: str, timeout: int = 900) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", bin_, *args],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def diag(bin_: str, mesh: Path) -> dict:
    rc, out, err, wall = cli(bin_, "diagnose", str(mesh))
    if rc != 0:
        return {"rc": rc, "error": err.strip()[-300:]}
    d = json.loads(out)
    rs = d.get("route_signals") or {}
    me = d.get("mesh") or {}
    comps = d.get("components") or {}
    return {"rc": 0, "seconds": round(wall, 2), "ds": rs.get("double_shell_area_share"), "inner_parts": rs.get("inner_parts"),
            "cavities": rs.get("cavities"), "faces": me.get("faces"), "watertight": (d.get("verdict") or {}).get("watertight"),
            "components": comps.get("count")}


def score(bin_: str, ref: Path, cand: Path) -> dict:
    rc, out, err, _ = cli(bin_, "bench-score", str(ref), str(cand))
    if rc != 0:
        return {"rc": rc}
    d = json.loads(out)
    m = d.get("metrics") or {}
    return {"rc": 0, "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"), "status": d.get("status")}


def hidden(bin_: str, mesh: Path) -> float | None:
    """Hidden area share (visibility score 0, default 64 directions) of a mesh: what a surviving double wall leaves."""
    rc, out, _, _ = cli(bin_, "visibility", str(mesh))
    if rc != 0:
        return None
    for h in (json.loads(out).get("hidden_share") or {}).get("hidden") or []:
        if h.get("threshold") == 0.0:
            return h.get("area_share")
    return None


def phase_vis(a) -> int:
    res_p = a.out / "rows.json"
    rows = json.loads(res_p.read_text())
    for k, (mid, row) in enumerate(sorted(rows.items())):  # bounded: the rows written by `run`
        p = resolve(mid, a.bench, a.fixtures)
        if p is not None and "hid" not in (row.get("in") or {"hid": 0}):
            row["in"]["hid"] = hidden(a.bin, p)
        for arm in ("A", "B"):
            r = row.get(arm) or {}
            if r.get("mesh") and "hid" not in r:
                r["hid"] = hidden(a.bin, Path(r["mesh"]))
        res_p.write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
        print(f"[{k + 1}/{len(rows)}] {mid}: vis done", flush=True)
    return 0


def run_recipe(bin_: str, recipe: Path, mesh: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rc, _, err, wall = cli(bin_, "run", str(recipe), str(mesh), "-o", str(out))
    row = {"rc": rc, "seconds": round(wall, 2)}
    rj = out / "run.json"
    if rj.is_file():
        d = json.loads(rj.read_text())
        for s in d.get("steps", []):
            r = s.get("report") or {}
            if r.get("module") == "skin.self_shell":
                row["self_shell"] = {k: (r.get("detail") or {}).get(k) for k in
                                     ("components_changed", "faces_removed", "bridge_faces", "hidden_thin_faces", "thin_self_faces", "refused",
                                      "seconds_layers", "seconds_visibility")}
    if rc not in (0, 3):
        row["error"] = err.strip()[-300:]
    cons = out / "consolidated.glb"
    row["mesh"] = str(cons) if cons.is_file() else None
    row["sha"] = hashlib.sha256(cons.read_bytes()).hexdigest()[:16] if cons.is_file() else None
    return row


def phase_run(a) -> int:
    ids = [("POS", m) for m in POS] + [("NEG", m) for m in NEG] + [("GEN1", m) for m in GEN1]
    if a.only:
        keep = set(a.only.split(","))
        ids = [x for x in ids if x[1] in keep]
    res_p = a.out / "rows.json"
    rows = json.loads(res_p.read_text()) if res_p.is_file() else {}
    for k, (label, mid) in enumerate(ids):  # bounded: the fixed list
        if mid in rows and all(x in rows[mid] for x in a.arms) and not a.redo:
            continue
        p = resolve(mid, a.bench, a.fixtures)
        row = rows.get(mid) or {"id": mid, "label": label, "path_found": p is not None}
        if p is not None:
            if "in" not in row:
                row["in"] = diag(a.bin, p)
            for arm, rec in (("A", a.recipe_a), ("B", a.recipe_b)):
                if arm not in a.arms or (arm in row and not a.redo):
                    continue
                r = run_recipe(a.bin, rec, p, a.out / "runs" / mid / arm)
                if r.get("mesh"):
                    r["diag"] = diag(a.bin, Path(r["mesh"]))
                    r["score"] = score(a.bin, p, Path(r["mesh"]))
                row[arm] = r
        rows[mid] = row
        res_p.write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
        print(f"[{k + 1}/{len(ids)}] {mid}: done", flush=True)
    return 0


def db(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return 20 * math.log10(b / a)


def f(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "Y" if x else "N"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def phase_table(a) -> int:
    rows = json.loads((a.out / "rows.json").read_text())
    lines = []
    for label in ("POS", "NEG", "GEN1"):
        lines.append(f"\n### {label}\n")
        lines.append("| id | in comps / wt / ds / hid | A comps / wt / ds / hid / faces / s | B comps / wt / ds / hid / faces / s | mean_vis A / B (dB) | haus_vis A / B | B changed vs A | self_shell changed / removed / refused |")
        lines.append("|---|---|---|---|---|---|---|---|")
        n = changed = wt_lost = inner_lost = loss = wall_lost = 0
        hids: dict[str, list[float]] = {"A": [], "B": []}
        worst_haus = {"A": 0.0, "B": 0.0}
        for mid, r in sorted(rows.items()):
            if r.get("label") != label:
                continue
            n += 1
            i, A, B = r.get("in") or {}, r.get("A") or {}, r.get("B") or {}
            da, dbb = A.get("diag") or {}, B.get("diag") or {}
            sa, sb = A.get("score") or {}, B.get("score") or {}
            ch = A.get("sha") != B.get("sha")
            changed += ch
            d = db(sa.get("mean_vis"), sb.get("mean_vis"))
            if d is not None and d > LOSS_DB:
                loss += 1
            if da.get("watertight") and not dbb.get("watertight"):
                wt_lost += 1
            if (da.get("inner_parts") or 0) > (dbb.get("inner_parts") or 0) or (da.get("components") or 0) > (dbb.get("components") or 0):
                inner_lost += 1
            # a wall lost: B removed faces and its hidden share did not fall (what it took out was visible)
            if ch and (dbb.get("faces") or 0) < (da.get("faces") or 0) and (B.get("hid") or 0) >= (A.get("hid") or 0):
                wall_lost += 1
            for arm, X, sx in (("A", A, sa), ("B", B, sb)):
                if X.get("hid") is not None:
                    hids[arm].append(X["hid"])
                worst_haus[arm] = max(worst_haus[arm], sx.get("haus_vis") or 0.0)
            ss = B.get("self_shell") or {}
            lines.append(f"| {mid} | {f(i.get('components'))} / {f(i.get('watertight'))} / {f(i.get('ds'))} / {f(i.get('hid'), 3)} | "
                         f"{f(da.get('components'))} / {f(da.get('watertight'))} / {f(da.get('ds'))} / {f(A.get('hid'), 3)} / {f(da.get('faces'))} / {f(A.get('seconds'))} | "
                         f"{f(dbb.get('components'))} / {f(dbb.get('watertight'))} / {f(dbb.get('ds'))} / {f(B.get('hid'), 3)} / {f(dbb.get('faces'))} / {f(B.get('seconds'))} | "
                         f"{f(sa.get('mean_vis'))} / {f(sb.get('mean_vis'))} ({f(d, 3)}) | {f(sa.get('haus_vis'))} / {f(sb.get('haus_vis'))} | {f(ch)} | "
                         f"{f(ss.get('components_changed'))} / {f(ss.get('faces_removed'))} / {json.dumps(ss.get('refused'))} |")
        lines.append(f"\n{label}: n {n}, B differs from A {changed}, less watertight {wt_lost}, fewer comps or inner parts {inner_lost}, mean_vis loss > {LOSS_DB} dB {loss}, "
                     f"wall lost {wall_lost}; mean hidden share A {f(sum(hids['A']) / max(1, len(hids['A'])), 3)} "
                     f"B {f(sum(hids['B']) / max(1, len(hids['B'])), 3)}; worst haus_vis A {f(worst_haus['A'])} B {f(worst_haus['B'])}\n")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bin", required=True)
    r.add_argument("--bench", type=Path, required=True)
    r.add_argument("--fixtures", type=Path, required=True)
    r.add_argument("--recipe-a", type=Path, required=True)
    r.add_argument("--recipe-b", type=Path, default=None)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--only", default="")
    r.add_argument("--redo", action="store_true")
    r.add_argument("--arms", default="AB", help="which arms to run now (A, B or AB)")
    v = sub.add_parser("vis", help="add the hidden area share of the input and of both outputs to rows.json")
    v.add_argument("--bin", required=True)
    v.add_argument("--bench", type=Path, required=True)
    v.add_argument("--fixtures", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("table")
    t.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    return {"run": phase_run, "vis": phase_vis, "table": phase_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
