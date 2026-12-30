#!/usr/bin/env python3
"""FYM-R6: the layers rule (`route.py --consolidate auto --consolidate-rule layers`) against FYM-R5's rule on the
PRE-REGISTERED set of the FYM-R6 hand-back; routed result with the arm off vs auto; the safety net with the arm forced.

    python3 scripts/router/r6_eval.py signals --bin CLI --bench DIR --fixtures DIR --out SIG.json [--only ID ...]
    python3 scripts/router/r6_eval.py routes  --bin CLI --bench DIR --fixtures DIR --work DIR --out ROUTES.json
                                              [--only ID ...] [--modes off,auto]
    python3 scripts/router/r6_eval.py net     --bin CLI --bench DIR --fixtures DIR --work DIR --out NET.json
    python3 scripts/router/r6_eval.py table   --signals SIG.json [--routes ROUTES.json] [--net NET.json]

--fixtures DIR holds the OBJ files of scripts/diagnose/dg2_fixtures.py AND scripts/router/r6_fixtures.py.
Every CLI call: `timeout -s KILL 900 prlimit --as=12000000000`; every route: `timeout -s KILL 3600` (route.py puts its
own limits on its CLI calls). One model at a time; results are written after every model and a model already in OUT
is skipped (resumable). Budget = min(5000, faces // 4) (FYM-R5 / R5v). W / T / L of auto vs off: mean_vis of the
winner against the input, dB = 20 log10(auto / off), tie band 0.2 dB (owner's rule), a loss above 1 dB is reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "diagnose"))
import route  # noqa: E402
from dg2_eval import resolve as dg2_resolve  # noqa: E402

TIE_DB = 0.2
LOSS_DB = 1.0
# ---------------------------------------------------------------- the pre-registered set (FYM-R6 hand-back, section 1)
NEG_R5V = ["t10k-134705-napier-deltic-engine", "t10k-55352-planetary-gears", "t10k-86593-coverslip-holder",
           "t10k-42035-cord-spool", "t10k-81221-nautilus-gear", "cavity_block_00__clean", "flange_00__clean",
           "synth-cad-housing-screws", "gso-razer-blackwidow-ultimate-2014-mechanica",
           "gso-reef-star-cushion-flipflops-size-8-black", "gso-tag-dishtowel-green", "si-apollo11-cm-exterior",
           "si-shuttle-discovery", "ph-anthurium-botany-01", "khr-barn-lamp", "khr-lantern", "khr-toy-car",
           "khr-chair-damask", "ph-drill-press-01", "ph-portable-generator", "obja-gas-stove-056ccf",
           "stacked_boxes_00__clean", "synth-prop-head-eyeballs", "synth-prop-stacked-crates"]
NEG_HOSTILE = ["synth-bottle-liquid", "synth-lamp-bulb", "synth-barrel-hoops", "h1b_weld_collapse_1comp",
               "h1c_weld_collapse_2comp", "h2a_10k_uniform_crumbs", "p3b_open_vessel_pedestal"]
NEG_DG2 = ["kenney-firetruck", "kenney-garbage-truck", "kenney-kart-oobi", "kenney-washer-dryer", "khr-boombox",
           "khr-flight-helmet", "khr-lantern", "khr-toy-car", "khr-water-bottle", "ph-camera-01", "ph-wooden-crate-01",
           "t10k-49038-cube-in-sphere"]
NEG_NEW = ["t10k-87674-mccormick-tractor", "khr-cesium-milk-truck", "t10k-116060-croco-bike",
           "t10k-79093-northern-warrior", "t10k-444166-poseable-hand", "crane-snakeboard",
           "obja-electrical-box-free-383a23", "ph-rusted-wheel-rim-01", "khr-glass-vase-flowers", "khr-traffic-cone",
           "ph-wine-barrel-01", "khr-sunglasses"]
POS_DG2 = ["arena-hi3dgen-ornate-harp", "arena-instantmesh-nerdy-bear", "arena-trellis-sweatshirt",
           "arena-trellis2-baseball-hat", "arena-trellis2-bowl", "arena-triposg-fox", "arena-triposg-monarch-butterfly",
           "arena-triposr-baby-penguin", "arena-unique3d-cat", "step1x3d-texture-example-000", "double_shell_00__gen",
           "plate_pockets_01__gen", "metaballs_00__gen", "sphere_00__gen", "cup_00__gen", "torus_00__gen",
           "chamfer_block_00__gen"]
POS_NEW = ["bent_tube_00__gen", "blind_pocket_box_03__gen", "blob_box_03__gen", "bolted_rock_04__gen", "bone_00__gen",
           "bottle_03__gen", "box_bosses_06__gen", "branch_04__gen"]
GEN1 = ["arena-3dtopia-xl-sweatshirt", "arena-hi3dgen-bowl", "arena-sf3d-tshirt", "arena-spar3d-fox",
        "arena-trellis-bowl", "unirig-tripo-carrot", "arena-unilat3d-tshirt"]
UNLABELLED = ["h2b_sphere_plus_9999_crumbs"]
GROUPS = {"NEG_R5V": NEG_R5V, "NEG_HOSTILE": NEG_HOSTILE, "NEG_DG2": NEG_DG2, "NEG_NEW": NEG_NEW,
          "POS_DG2": POS_DG2, "POS_NEW": POS_NEW, "GEN1": GEN1, "UNLABELLED": UNLABELLED}
# the safety-net runs (arm forced on): every fixture with a deliberate inner part + the R5v WRONG cases
NET_IDS = ["synth-bottle-liquid", "synth-lamp-bulb", "synth-barrel-hoops", "synth-prop-head-eyeballs",
           "synth-prop-stacked-crates", "synth-cad-housing-screws", "p3b_open_vessel_pedestal"]


def models() -> list[tuple[str, str]]:
    """(id, label) once per id; label NEG / POS / GEN1 / UNLABELLED; first group wins for ids in two NEG groups."""
    seen: dict[str, str] = {}
    for g, ids in GROUPS.items():
        for m in ids:
            seen.setdefault(m, g)
    return list(seen.items())


def label_of(group: str) -> str:
    return group.split("_")[0]


def resolve(mid: str, bench: Path, fixtures: Path) -> Path | None:
    f = fixtures / f"{mid}.obj"
    if f.is_file():
        return f
    return dg2_resolve(mid, bench, fixtures)


def cli(bin_: str, *args: str, timeout: int = 900) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", bin_, *args],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def diagnose_signals(bin_: str, mesh: Path) -> dict:
    rc, out, err, wall = cli(bin_, "diagnose", str(mesh))
    row = {"rc": rc, "seconds": round(wall, 3)}
    if rc == 0:
        d = json.loads(out)
        row.update(route.layers_signals(d), faces=(d.get("mesh") or {}).get("faces"),
                   by_verdict=(d.get("layers") or {}).get("by_verdict"))
    else:
        row["error"] = err.strip()[-300:]
    return row


def load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def save(p: Path, d: dict) -> None:
    p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- phase: signals (both rules, same models)
def phase_signals(a) -> int:
    res = load(a.out)
    for mid, group in models():
        if (a.only and mid not in a.only) or mid in res:
            continue
        mesh = resolve(mid, a.bench, a.fixtures)
        row: dict = {"id": mid, "group": group, "label": label_of(group), "path": str(mesh) if mesh else None}
        if mesh is None:
            res[mid] = row
            save(a.out, res)
            continue
        rc, out, err, wall = cli(a.bin, "info", str(mesh))
        row["info_rc"] = rc
        if rc == 0:
            info = json.loads(out)
            row["faces"] = int(info["topology"]["faces"])
            row["components"] = int(info["topology"]["components"])
            be = route.CliBackend(a.bin, a.work / "sig" / mid)
            be._last_info, be._last_info_mesh = info, str(mesh)
            t0 = time.monotonic()
            r5sig, _ = be.measure_consolidation(mesh, {})
            row["r5_seconds"] = round(time.monotonic() - t0, 3)
            r5f, r5t = route.consolidation_fires(r5sig)
            row.update(r5_signals=r5sig, r5_fired=r5f, r5_rules=[r["rule"] for r in r5t if r["holds"]])
        lay = diagnose_signals(a.bin, mesh)
        row["layers"] = lay
        lf, lt = route.consolidation_fires(lay, route.LAYERS_RULES)
        row.update(layers_fired=lf, layers_rules=[r["rule"] for r in lt if r["holds"]])
        res[mid] = row
        print(mid, group, "layers", lf, "r5", row.get("r5_fired"), f"{lay.get('seconds')} s", file=sys.stderr)
        save(a.out, res)
    return 0


# ---------------------------------------------------------------- phase: routes (off vs auto)
def route_once(a, mesh: Path, budget: int, out: Path, mode: str) -> dict:
    t0 = time.monotonic()
    cmd = ["timeout", "-s", "KILL", "3600", sys.executable, str(HERE / "route.py"), "--in", str(mesh), "--budget",
           str(budget), "--out", str(out), "--consolidate", mode, "--want", a.want, "--fymesher", a.bin]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    row: dict = {"rc": p.returncode, "wall_s": round(time.monotonic() - t0, 3)}
    rj = out / "route.json"
    if not rj.is_file():
        row["error"] = p.stderr.strip()[-400:]
        return row
    doc = json.loads(rj.read_text())
    w = doc.get("winner") or {}
    wrow = next((r for r in doc["candidates"] if w and r["arm"] == w.get("arm")), None)
    m = (wrow or {}).get("metrics") or {}
    routed = next(iter(sorted(out.glob("routed.*"))), None)
    if routed is None and doc.get("best_failing"):
        routed = Path(doc["best_failing"]["mesh"])
    cons = doc.get("consolidate") or {}
    cons_row = next((r for r in doc["candidates"] if r.get("family") == "consolidate"), None)
    row.update(status=doc["status"], winner=w.get("arm"), mean_vis=m.get("mean_vis"), haus_vis=m.get("haus_vis"),
               watertight=m.get("watertight"), components_out=m.get("components_out"), tris_out=m.get("tris_out"),
               budget_met=(m.get("tris_out") is not None and m["tris_out"] <= 1.02 * doc["budget"]),
               seconds_route=doc.get("seconds_total"), seconds_signal=cons.get("seconds_signal"),
               fired=cons.get("fired"), verdict=cons.get("verdict"), rule=cons.get("rule"),
               safety_net={k: (cons.get("safety_net") or {}).get(k) for k in
                           ("input_inner_parts", "output_inner_parts", "inner_parts_lost", "seconds")}
               if cons.get("safety_net") else None,
               cons_row=({"status": cons_row.get("status"), "guard_reasons": cons_row.get("guard_reasons"),
                          "mean_vis": (cons_row.get("metrics") or {}).get("mean_vis"),
                          "watertight": (cons_row.get("metrics") or {}).get("watertight"),
                          "components_out": (cons_row.get("metrics") or {}).get("components_out")}
                         if cons_row else None),
               arms_run=[r["arm"] for r in doc["candidates"]],
               routed_sha256=sha(routed) if routed and routed.is_file() else None,
               routed=str(routed) if routed else None)
    return row


def wtl(off: dict, auto: dict) -> tuple[str, float | None]:
    a, b = auto.get("mean_vis"), off.get("mean_vis")
    if a is None or b is None:
        return ("T" if a is None and b is None else ("L" if a is None else "W")), None
    if a <= 0 or b <= 0:
        return ("T" if a == b else ("W" if a < b else "L")), None
    db = 20 * math.log10(a / b)
    return ("W" if db < -TIE_DB else ("L" if db > TIE_DB else "T")), round(db, 4)


def phase_routes(a) -> int:
    sig = load(a.signals) if a.signals else {}
    res = load(a.out)
    modes = a.modes.split(",")
    for mid, group in models():
        if (a.only and mid not in a.only) or mid in res:
            continue
        mesh = resolve(mid, a.bench, a.fixtures)
        faces = (sig.get(mid) or {}).get("faces")
        if mesh is None or not faces:
            continue
        budget = max(4, min(5000, faces // 4))
        cell: dict = {"id": mid, "group": group, "label": label_of(group), "budget": budget, "want": a.want}
        for mode in modes:
            out = a.work / "routes" / f"{mid}_{a.want}_{mode}"
            cell[mode] = route_once(a, mesh, budget, out, mode)
            if cell[mode].get("routed") and (cell[mode].get("fired") or mode == "off"):
                cell[mode]["output_layers"] = diagnose_signals(a.bin, Path(cell[mode]["routed"]))
        if "off" in cell and "auto" in cell:
            v, db = wtl(cell["off"], cell["auto"])
            cell.update(wtl=v, db=db, identical=cell["off"].get("routed_sha256") == cell["auto"].get("routed_sha256"),
                        less_watertight=bool(cell["off"].get("watertight")) and not cell["auto"].get("watertight"))
        res[mid] = cell
        print(mid, group, cell.get("wtl"), cell.get("db"), "identical", cell.get("identical"),
              (cell.get("off") or {}).get("winner"), "->", (cell.get("auto") or {}).get("winner"), file=sys.stderr)
        save(a.out, res)
    return 0


# ---------------------------------------------------------------- phase: safety net (arm forced on)
def phase_net(a) -> int:
    sig = load(a.signals) if a.signals else {}
    res = load(a.out)
    for mid in NET_IDS:
        if mid in res or (a.only and mid not in a.only):
            continue
        mesh = resolve(mid, a.bench, a.fixtures)
        faces = (sig.get(mid) or {}).get("faces")
        if mesh is None or not faces:
            continue
        budget = max(4, min(5000, faces // 4))
        cell = {"id": mid, "budget": budget}
        for mode in ("off", "on"):
            cell[mode] = route_once(a, mesh, budget, a.work / "net" / f"{mid}_{a.want}_{mode}", mode)
        res[mid] = cell
        print(mid, "on:", cell["on"].get("safety_net"), cell["on"].get("winner"), file=sys.stderr)
        save(a.out, res)
    return 0


# ---------------------------------------------------------------- tables
def phase_table(a) -> int:
    sig = load(a.signals)
    lines = ["| set | n | layers fired | R5 rule fired | both | layers only | R5 only |", "|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        rows = [r for r in sig.values() if r["group"] == g and r.get("layers")]
        lf = [r["id"] for r in rows if r.get("layers_fired")]
        rf = [r["id"] for r in rows if r.get("r5_fired")]
        lines.append(f"| {g} | {len(rows)} | {len(lf)} | {len(rf)} | {len(set(lf) & set(rf))} | "
                     f"{', '.join(sorted(set(lf) - set(rf))) or '-'} | {', '.join(sorted(set(rf) - set(lf))) or '-'} |")
    print("\n".join(lines))
    print()
    print("| id | group | faces | comps | ds | inner | inner_small | cav | layers | R5 | diag s | R5 s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(sig.values(), key=lambda r: (r["group"], r["id"])):
        L = r.get("layers") or {}
        print(f"| {r['id']} | {r['group']} | {r.get('faces')} | {r.get('components')} | "
              f"{L.get('double_shell_area_share')} | {L.get('inner_parts')} | {L.get('inner_parts_small')} | "
              f"{L.get('cavities')} | {'FIRE' if r.get('layers_fired') else '-'} | "
              f"{'FIRE' if r.get('r5_fired') else '-'} | {L.get('seconds')} | {r.get('r5_seconds')} |")
    if a.routes:
        rts = load(a.routes)
        print()
        print("| id | group | budget | fired | winner off -> auto | mv off / auto | dB | W/T/L | wt off/auto | "
              "comps off/auto | budget met | out ds off/auto | out inner off/auto | route s off/auto | diag s | identical |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in sorted(rts.values(), key=lambda c: (c["group"], c["id"])):
            o, u = c.get("off") or {}, c.get("auto") or {}
            ol, ul = o.get("output_layers") or {}, u.get("output_layers") or {}
            print(f"| {c['id']} | {c['group']} | {c['budget']} | {u.get('fired')} | {o.get('winner')} -> {u.get('winner')} | "
                  f"{o.get('mean_vis')} / {u.get('mean_vis')} | {c.get('db')} | {c.get('wtl')} | "
                  f"{o.get('watertight')}/{u.get('watertight')} | {o.get('components_out')}/{u.get('components_out')} | "
                  f"{o.get('budget_met')}/{u.get('budget_met')} | {ol.get('double_shell_area_share')}/"
                  f"{ul.get('double_shell_area_share')} | {ol.get('inner_parts')}/{ul.get('inner_parts')} | "
                  f"{o.get('seconds_route')}/{u.get('seconds_route')} | {u.get('seconds_signal')} | {c.get('identical')} |")
    if a.net:
        net = load(a.net)
        print()
        print("| id | winner off | winner on | cons arm status | input inner | cons out inner | inner_parts_lost | cons arm guard reasons |")
        print("|---|---|---|---|---|---|---|---|")
        for c in net.values():
            on = c["on"]
            sn = on.get("safety_net") or {}
            cr = on.get("cons_row") or {}
            print(f"| {c['id']} | {c['off'].get('winner')} | {on.get('winner')} | {cr.get('status')} | "
                  f"{sn.get('input_inner_parts')} | {sn.get('output_inner_parts')} | {sn.get('inner_parts_lost')} | "
                  f"{'; '.join(cr.get('guard_reasons') or [])[:160]} |")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("signals", "routes", "net", "table"))
    ap.add_argument("--bin")
    ap.add_argument("--bench", type=Path, default=Path.home() / ".cache" / "fymesher-bench")
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--signals", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--net", type=Path)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--modes", default="off,auto")
    ap.add_argument("--want", default="tris", choices=("tris", "quads"))
    a = ap.parse_args(argv)
    return {"signals": phase_signals, "routes": phase_routes, "net": phase_net, "table": phase_table}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
