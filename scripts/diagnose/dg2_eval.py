#!/usr/bin/env python3
"""FYM-DG2: evaluate `diagnose`'s route_signals as a classifier on the PRE-REGISTERED set of the FYM-DG2 hand-back
(generated layered models = POS, generated one-shell models = GEN1 (no-op, reported), non-generated multi-part
props with deliberate inner parts = NEG).

    python3 scripts/diagnose/dg2_eval.py --bin FYMESHER --fixtures DIR --out OUT.json [--bench DIR]
    python3 scripts/diagnose/dg2_eval.py --table OUT.json      # tables only, from a finished run

DIR = output of scripts/diagnose/dg2_fixtures.py. One `fymesher diagnose` per model, one at a time, under a
timeout and a 12 GB address-space cap. Split: per group ids sorted, even index = tune, odd = held-out.
Candidate rules (round thresholds, chosen on the TUNE half only): fire iff double_shell_area_share >= T and
inner_parts == 0, T in RULE_T.
"""

import argparse
import glob
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

POS = ["arena-hi3dgen-ornate-harp", "arena-instantmesh-nerdy-bear", "arena-trellis-sweatshirt", "arena-trellis2-baseball-hat",
       "arena-trellis2-bowl", "arena-triposg-fox", "arena-triposg-monarch-butterfly", "arena-triposr-baby-penguin",
       "arena-unique3d-cat", "step1x3d-texture-example-000", "double_shell_00__gen", "plate_pockets_01__gen",
       "metaballs_00__gen", "sphere_00__gen", "cup_00__gen", "torus_00__gen", "chamfer_block_00__gen"]
GEN1 = ["arena-3dtopia-xl-sweatshirt", "arena-hi3dgen-bowl", "arena-sf3d-tshirt", "arena-spar3d-fox", "arena-trellis-bowl",
        "unirig-tripo-carrot", "arena-unilat3d-tshirt"]
NEG = ["khr-barn-lamp", "obja-gas-stove-056ccf", "si-apollo11-cm-exterior", "si-shuttle-discovery", "cavity_block_00__clean",
       "synth-cad-housing-screws", "synth-prop-head-eyeballs", "synth-prop-stacked-crates",
       "synth-bottle-liquid", "synth-lamp-bulb", "synth-barrel-hoops",
       "kenney-firetruck", "kenney-garbage-truck", "kenney-kart-oobi", "kenney-washer-dryer", "khr-boombox", "khr-flight-helmet",
       "khr-lantern", "khr-toy-car", "khr-water-bottle", "ph-camera-01", "ph-wooden-crate-01", "t10k-49038-cube-in-sphere"]
GROUPS = {"POS": POS, "GEN1": GEN1, "NEG": NEG}
RULE_T = [0.05, 0.1, 0.25, 0.5]


def split_of(group, mid):
    ids = sorted(GROUPS[group])
    return "tune" if ids.index(mid) % 2 == 0 else "held_out"


def resolve(mid, bench, fixtures):
    if mid.startswith("synth-"):
        return fixtures / f"{mid}.obj"
    s = bench / "synthetic" / "meshes" / f"{mid}.glb"
    if s.exists():
        return s
    c = bench / "converted" / f"{mid}.obj"
    if c.exists():
        return c
    for ext in ("glb", "gltf", "obj", "ply", "stl"):
        r = sorted(glob.glob(str(bench / "raw" / mid / f"*.{ext}")))
        if r:
            return Path(r[0])
    return None


def cap():
    resource.setrlimit(resource.RLIMIT_AS, (12_000_000_000, 12_000_000_000))


def run(args):
    bench, fixtures = Path(args.bench), Path(args.fixtures)
    rows = []
    for group, ids in GROUPS.items():
        for mid in ids[:100]:
            p = resolve(mid, bench, fixtures)
            row = {"id": mid, "group": group, "split": split_of(group, mid), "path_found": p is not None}
            if p is not None:
                t0 = time.time()
                r = subprocess.run([args.bin, "diagnose", str(p), "--max-list", "100000"], capture_output=True, text=True, timeout=900,
                                   preexec_fn=cap, stdin=subprocess.DEVNULL)
                row["rc"] = r.returncode
                row["wall_s"] = round(time.time() - t0, 3)
                if r.returncode == 0:
                    d = json.loads(r.stdout)
                    row.update(faces=d["mesh"]["faces"], components=d["components"]["count"],
                               route_signals=d["route_signals"], by_verdict=d["layers"]["by_verdict"],
                               layer_seconds=d["seconds"].get("layers"), dw_seconds=d["seconds"].get("double_walls"),
                               double_wall_area_share=d["double_walls"]["area_share"],
                               plan=[s["rule"] for s in d["verdict"]["plan"]], mesh_area=d["mesh"]["area"],
                               seconds_total=d["seconds"].get("total"), layers=d["layers"]["items"])
                else:
                    row["stderr"] = r.stderr[-400:]
            rows.append(row)
            print(mid, group, row.get("rc"), row.get("route_signals"), flush=True)
    Path(args.out).write_text(json.dumps({"rows": rows}, indent=1) + "\n")
    return rows


def fires(row, t):
    s = row.get("route_signals")
    if not s:
        return None
    return s["double_shell_area_share"] >= t and s["inner_parts"] == 0


GRID = {"spread": [1.0, 1.5, 2.0, 3.0], "aligned45": [0.5, 0.6, 0.7], "T": [0.25, 0.5], "K": [2, 3, 5, None]}
CHOSEN = None  # filled by search(): the parameter set the tune half picked


def resignal(row, spread, aligned45, cov=0.8, rel_gap=0.02, ratio=0.5, self_cov=0.5):
    """Recompute route_signals from the layer rows for other verdict thresholds (same rules as diagnose::layers)."""
    off_area = {}
    inner = small = cav = 0
    for x in row.get("layers") or []:
        sp = x["gap_spread"] if x["gap_spread"] is not None else float("inf")
        if x["kind"] == "self":
            if x["coverage_a"] >= self_cov and sp <= spread:
                off_area[x["a"]] = max(off_area.get(x["a"], 0.0), x["coverage_a"] * x["area_a"])
            continue
        off = (x["coverage_b"] >= cov and x["aligned_share_45"] >= aligned45 and sp <= spread
               and x["gap_p50"] <= rel_gap * x["diag_a"] and x["area_ratio"] >= ratio)
        if off:
            off_area[x["a"]] = max(off_area.get(x["a"], 0.0), x["coverage_a"] * x["area_a"])
            off_area[x["b"]] = max(off_area.get(x["b"], 0.0), x["coverage_b"] * x["area_b"])
        elif x["nested_verdict"] == "cavity":
            cav += 1
        elif x["nested_verdict"] == "inner_part":
            if x["small"]:
                small += 1
            else:
                inner += 1
    area = row.get("mesh_area") or 0.0
    return {"double_shell_area_share": min(1.0, sum(off_area.values()) / area) if area > 0 else 0.0,
            "inner_parts": inner, "inner_parts_small": small, "cavities": cav}


def fires_p(sig, T, K):
    if sig["inner_parts"] != 0:
        return False
    return sig["double_shell_area_share"] >= T or (K is not None and sig["cavities"] >= K)


def search(rows):
    """Pick (spread, aligned45, T, K) on the TUNE half: fewest NEG fires, then most POS fires, then the strictest."""
    best = None
    for sp in GRID["spread"]:
        for al in GRID["aligned45"]:
            sigs = {r["id"]: resignal(r, sp, al) for r in rows if r.get("layers") is not None}
            for T in GRID["T"]:
                for K in GRID["K"]:
                    fp = sum(1 for r in rows if r["group"] == "NEG" and r["split"] == "tune" and r["id"] in sigs and fires_p(sigs[r["id"]], T, K))
                    tp = sum(1 for r in rows if r["group"] == "POS" and r["split"] == "tune" and r["id"] in sigs and fires_p(sigs[r["id"]], T, K))
                    key = (fp, -tp, sp, -al, -T, -(K or 99))
                    if best is None or key < best[0]:
                        best = (key, (sp, al, T, K), sigs)
    return best


def search_table(rows):
    key, (sp, al, T, K), sigs = search(rows)
    lines = [f"chosen on TUNE: spread <= {sp}, aligned45 >= {al}, fire iff inner_parts == 0 and (double_shell_area_share >= {T}"
             + (f" or cavities >= {K})" if K else ")")]
    lines.append("| split | POS fired | NEG fired (false fires) | GEN1 fired (no-op) |")
    lines.append("|---|---|---|---|")
    for split in ("tune", "held_out"):
        cells = []
        for g in ("POS", "NEG", "GEN1"):
            rs = [r for r in rows if r["group"] == g and r["split"] == split and r["id"] in sigs]
            cells.append(f"{sum(1 for r in rs if fires_p(sigs[r['id']], T, K))}/{len(rs)}")
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    lines.append("\n| id | group | split | ds_share | inner | inner_small | cavities | fires |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["id"] in sigs:
            s = sigs[r["id"]]
            lines.append(f"| {r['id']} | {r['group']} | {r['split']} | {s['double_shell_area_share']:.4f} | {s['inner_parts']} | "
                         f"{s['inner_parts_small']} | {s['cavities']} | {fires_p(s, T, K)} |")
    # held-out margins: nearest NEG value under each cut, nearest POS value over it
    for split in ("held_out",):
        neg = [sigs[r["id"]] for r in rows if r["group"] == "NEG" and r["split"] == split and r["id"] in sigs]
        pos = [sigs[r["id"]] for r in rows if r["group"] == "POS" and r["split"] == split and r["id"] in sigs]
        nd = [s["double_shell_area_share"] for s in neg if s["inner_parts"] == 0]
        pd = [s["double_shell_area_share"] for s in pos if s["inner_parts"] == 0]
        nc = [s["cavities"] for s in neg if s["inner_parts"] == 0]
        lines.append(f"held-out margins: NEG (inner_parts == 0) max ds_share = {max(nd) if nd else None} vs T = {T}; "
                     f"POS min ds_share among fired-by-ds = {min([x for x in pd if x >= T], default=None)}; NEG max cavities = {max(nc) if nc else None} vs K = {K}")
    return "\n".join(lines)


def table(rows):
    out = []
    best = None
    for t in RULE_T:
        res = {}
        for split in ("tune", "held_out"):
            for g in GROUPS:
                rs = [r for r in rows if r["group"] == g and r["split"] == split and r.get("route_signals")]
                res[(split, g)] = (sum(1 for r in rs if fires(r, t)), len(rs))
        tp, npos = res[("tune", "POS")]
        fp, nneg = res[("tune", "NEG")]
        key = (fp, -tp, t)
        if best is None or key < best[0]:
            best = (key, t)
        out.append((t, res))
    lines = ["| T | split | POS fired | NEG fired (false fires) | GEN1 fired (no-op) |", "|---|---|---|---|---|"]
    for t, res in out:
        for split in ("tune", "held_out"):
            p, n = res[(split, "POS")], res[(split, "NEG")]
            g = res[(split, "GEN1")]
            lines.append(f"| {t} | {split} | {p[0]}/{p[1]} | {n[0]}/{n[1]} | {g[0]}/{g[1]} |")
    t = best[1]
    lines.append(f"\nchosen on tune: T = {t} (fewest tune false fires, then most tune POS fired)")
    for split in ("tune", "held_out"):
        pos = sorted(r["route_signals"]["double_shell_area_share"] for r in rows if r["group"] == "POS" and r["split"] == split and r.get("route_signals") and r["route_signals"]["inner_parts"] == 0)
        neg = sorted(r["route_signals"]["double_shell_area_share"] for r in rows if r["group"] == "NEG" and r["split"] == split and r.get("route_signals") and r["route_signals"]["inner_parts"] == 0)
        below = [x for x in neg if x < t]
        above = [x for x in pos if x >= t]
        lines.append(f"{split}: margin NEG max below T = {max(below) if below else None}, POS min at/above T = {min(above) if above else None}")
    lines.append("\n| id | group | split | faces | comps | ds_share | offset | inner | inner_small | cavities | dw_share | fires@T | plan[0] | layers s | dw s |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r.get("route_signals") or {}
        lines.append(f"| {r['id']} | {r['group']} | {r['split']} | {r.get('faces')} | {r.get('components')} | {s.get('double_shell_area_share')} | "
                     f"{s.get('offset_shells')} | {s.get('inner_parts')} | {s.get('inner_parts_small')} | {s.get('cavities')} | "
                     f"{r.get('double_wall_area_share')} | {fires(r, t)} | {(r.get('plan') or [None])[0]} | {r.get('layer_seconds')} | {r.get('dw_seconds')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--fixtures")
    ap.add_argument("--out")
    ap.add_argument("--bench", default=str(Path.home() / ".cache" / "fymesher-bench"))
    ap.add_argument("--table")
    a = ap.parse_args()
    if a.table:
        rows = json.loads(Path(a.table).read_text())["rows"]
    elif a.bin and a.fixtures and a.out:
        rows = run(a)
    else:
        sys.exit("give --table OUT.json, or --bin --fixtures --out")
    if any(r.get("layers") is not None for r in rows):
        print(search_table(rows))
    else:
        print(table(rows))


if __name__ == "__main__":
    main()
