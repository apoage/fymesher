#!/usr/bin/env python3
"""FYM-R7v second-model validation runner for `--wt-preference` and `--consolidate`.

    python3 scripts/router/r7v_eval.py run   --cli CLI --fixtures DIR --work DIR --out OUT.json [--only ID ...]
    python3 scripts/router/r7v_eval.py table --data OUT.json --r6-routes R6.json --r7-summary R7.json [--json SUM.json]

Runs one model at a time (one subprocess at a time, bounded loops, resumable: models already in OUT.json are skipped,
intermediate candidate directories cleaned after extracting route.json + winner sha256 + diagnose reports).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (HERE, HERE.parent / "diagnose", REPO / "scripts" / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import purpose as purpose_mod  # noqa: E402
import r6_eval  # noqa: E402
import r7_eval  # noqa: E402
import r7v_fixtures as fx  # noqa: E402
import route  # noqa: E402

TIE_DB = 0.2
LOSS_DB = 1.0
R6_FALSE_FIRES = (
    "t10k-42035-cord-spool",
    "khr-sunglasses",
    "khr-glass-vase-flowers",
    "t10k-79093-northern-warrior",
)
R6_WIN_DOUBLE_WALLS = (
    "arena-trellis2-bowl",
    "arena-triposg-monarch-butterfly",
    "arena-hi3dgen-bowl",
    "blind_pocket_box_03__gen",
    "cup_00__gen",
)


def load_json(p: Path | None) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p and p.is_file() else {}


def save_json(p: Path, d: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


def sha256_file(p: Path | None) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p and p.is_file() else None


def cli_info(cli_bin: str, mesh: Path) -> dict[str, Any]:
    rc, out, err, wall = r6_eval.cli(cli_bin, "info", str(mesh))
    if rc != 0:
        return {"rc": rc, "seconds": round(wall, 3), "error": err.strip()[-250:]}
    doc = json.loads(out)
    t = doc["topology"]
    return {
        "rc": 0,
        "seconds": round(wall, 3),
        "faces": int(t["faces"]),
        "components": int(t["components"]),
        "closed_manifold": bool(t["closed_manifold"]),
        "boundary_edges": int(t["boundary_edges"]),
        "nonmanifold_edges": int(t["nonmanifold_edges"]),
        "bbox_diag": doc.get("bbox_diag"),
    }


def cli_diagnose(cli_bin: str, mesh: Path) -> dict[str, Any]:
    rc, out, err, wall = r6_eval.cli(cli_bin, "diagnose", str(mesh))
    if rc != 0:
        return {"rc": rc, "seconds": round(wall, 3), "error": err.strip()[-250:]}
    doc = json.loads(out)
    sig = route.layers_signals(doc)
    layers = doc.get("layers") or {}
    items = layers.get("items") if isinstance(layers.get("items"), list) else []
    self_pairs = 0
    cross_offset_pairs = 0
    for pr in items:
        vd = str(pr.get("verdict") or "")
        if vd == "offset_shell":
            if pr.get("kind") == "self" or pr.get("a") == pr.get("b"):
                self_pairs += 1
            else:
                cross_offset_pairs += 1
    return {
        "rc": 0,
        "seconds": round(wall, 3),
        **sig,
        "faces": (doc.get("mesh") or {}).get("faces"),
        "watertight": (doc.get("verdict") or {}).get("watertight"),
        "by_verdict": layers.get("by_verdict"),
        "self_offset_pairs": self_pairs,
        "cross_offset_pairs": cross_offset_pairs,
    }


def parse_guard_margins(guard_reasons: list[str]) -> list[dict[str, Any]]:
    """Parse numeric value, limit, signed excess, and relative exceedance |val - lim| / |lim| for every guard string."""
    out: list[dict[str, Any]] = []
    for g in guard_reasons:
        rec: dict[str, Any] = {"raw": g}
        # Pattern 1: "<name> <val> > input <in> + <delta>"
        m = re.match(r"^([a-z0-9_]+)\s+([0-9.eE+-]+)\s*>\s*input\s+([0-9.eE+-]+)\s*\+\s*([0-9.eE+-]+)", g)
        if m:
            val = float(m.group(2))
            lim = float(m.group(3)) + float(m.group(4))
            rec.update(guard=m.group(1), value=val, op=">", limit=round(lim, 7),
                       rel_margin=round((val - lim) / abs(lim), 4) if lim else None)
            out.append(rec)
            continue
        # Pattern 2: "boundary_edges <val> > <fac> * input <in> + <slack>"
        m = re.match(r"^(boundary_edges)\s+([0-9.eE+-]+)\s*>\s*([0-9.eE+-]+)\s*\*\s*input\s+([0-9.eE+-]+)\s*\+\s*([0-9.eE+-]+)", g)
        if m:
            val = float(m.group(2))
            lim = float(m.group(3)) * float(m.group(4)) + float(m.group(5))
            rec.update(guard=m.group(1), value=val, op=">", limit=round(lim, 4),
                       rel_margin=round((val - lim) / abs(lim), 4) if lim else None)
            out.append(rec)
            continue
        # Pattern 3: "component_coverage <val> < input <in> - <delta>"
        m = re.match(r"^(component_coverage)\s+([0-9.eE+-]+)\s*<\s*input\s+([0-9.eE+-]+)\s*-\s*([0-9.eE+-]+)", g)
        if m:
            val = float(m.group(2))
            lim = float(m.group(3)) - float(m.group(4))
            rec.update(guard=m.group(1), value=val, op="<", limit=round(lim, 6),
                       rel_margin=round((lim - val) / abs(lim), 4) if lim else None)
            out.append(rec)
            continue
        # Pattern 4: "<name> <val> > <fac> * <comp>"
        m = re.match(r"^([a-z0-9_]+)\s+([0-9.eE+-]+)\s*>\s*([0-9.eE+-]+)\s*\*\s*([0-9.eE+-]+)", g)
        if m:
            val = float(m.group(2))
            lim = float(m.group(3)) * float(m.group(4))
            rec.update(guard=m.group(1), value=val, op=">", limit=round(lim, 7),
                       rel_margin=round((val - lim) / abs(lim), 4) if lim else None)
            out.append(rec)
            continue
        # Pattern 5: "<name> <val> (<|>) <lim>"
        m = re.match(r"^([a-z0-9_]+)\s+([0-9.eE+-]+)\s*([<>])\s*([0-9.eE+-]+)", g)
        if m:
            val = float(m.group(2))
            op = m.group(3)
            lim = float(m.group(4))
            diff = (val - lim) if op == ">" else (lim - val)
            rec.update(guard=m.group(1), value=val, op=op, limit=round(lim, 7),
                       rel_margin=round(diff / abs(lim), 4) if lim else None)
            out.append(rec)
            continue
        rec["guard"] = g.split()[0] if g else "unknown"
        rec["rel_margin"] = None
        out.append(rec)
    return out


def run_route_subproc(cli_bin: str, mesh: Path, budget: int, out_dir: Path, extra_args: list[str]) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.monotonic()
    cmd = [
        "timeout", "-s", "KILL", "3600",
        sys.executable, str(HERE / "route.py"),
        "--in", str(mesh),
        "--budget", str(budget),
        "--out", str(out_dir),
        "--want", "tris",
        "--fymesher", cli_bin,
        *extra_args,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall = round(time.monotonic() - t0, 3)
    rj = out_dir / "route.json"
    if not rj.is_file():
        return {"rc": p.returncode, "wall_s": wall, "args": extra_args, "error": p.stderr.strip()[-400:]}
    doc = json.loads(rj.read_text(encoding="utf-8"))
    routed = next(iter(sorted(out_dir.glob("routed.*"))), None)
    best_fail_mesh = Path(doc["best_failing"]["mesh"]) if doc.get("best_failing") else None
    w = doc.get("winner") or {}
    wrow = next((r for r in doc["candidates"] if w and r["arm"] == w.get("arm")), None)
    wm = (wrow or {}).get("metrics") or {}
    cons = doc.get("consolidate") or {}
    cons_row = next((r for r in doc["candidates"] if r.get("family") == "consolidate"), None)
    return {
        "rc": p.returncode,
        "wall_s": wall,
        "args": extra_args,
        "status": doc["status"],
        "seconds_route": round(float(doc.get("seconds_total") or wall), 3),
        "seconds_signal": round(float(cons["seconds_signal"]), 4) if cons.get("seconds_signal") is not None else None,
        "consolidate": {
            "mode": cons.get("mode"),
            "rule": cons.get("rule"),
            "fired": cons.get("fired"),
            "rule_fired": cons.get("rule_fired"),
            "verdict": cons.get("verdict"),
            "safety_net": cons.get("safety_net"),
        },
        "watertight_preference": doc.get("watertight_preference") or cons.get("watertight_preference"),
        "keep_inner_parts": doc.get("keep_inner_parts"),
        "winner": w.get("arm"),
        "mean_vis": wm.get("mean_vis"),
        "haus_vis": wm.get("haus_vis"),
        "watertight": route.is_watertight(wrow) if wrow else None,
        "components_out": wm.get("components_out"),
        "boundary_edges_out": wm.get("boundary_edges"),
        "tris_out": wm.get("tris_out"),
        "budget_met": (wm.get("tris_out") is not None and wm["tris_out"] <= route.BUDGET_TOL * doc["budget"]) if wrow else False,
        "routed_sha256": sha256_file(routed),
        "routed_path": str(routed) if routed else None,
        "best_failing_path": str(best_fail_mesh) if best_fail_mesh and best_fail_mesh.is_file() else None,
        "cons_row": ({
            "arm": cons_row.get("arm"),
            "status": cons_row.get("status"),
            "metrics": cons_row.get("metrics"),
            "guard_reasons": cons_row.get("guard_reasons"),
            "guard_margins": parse_guard_margins(cons_row.get("guard_reasons") or []),
            "inner_parts_lost": cons_row.get("inner_parts_lost"),
        } if cons_row else None),
        "_doc": doc,
    }


def strip_and_diagnose(cli_bin: str, rr: dict[str, Any], in_inner: int | None, out_dir: Path,
                       keep_cand_summary: bool = False) -> dict[str, Any]:
    """Diagnose the routed output (and all non-R7-passing candidates for replay), then remove the heavy work dir."""
    doc = rr.pop("_doc", None)
    rp = Path(rr["routed_path"]) if rr.get("routed_path") else None
    if rp and rp.is_file():
        rr["output_diag"] = cli_diagnose(cli_bin, rp)
        rr["output_info"] = cli_info(cli_bin, rp)
    if doc:
        cand_inner: dict[str, dict[str, Any]] = {}
        for r in doc.get("candidates") or []:
            cp = r.get("candidate_path")
            if not cp or not Path(cp).is_file():
                continue
            non_r7 = [g for g in (r.get("guard_reasons") or []) if g not in r7_eval.R7_REASONS]
            if not non_r7:
                d = cli_diagnose(cli_bin, Path(cp))
                cand_inner[cp] = {
                    "arm": r.get("arm"),
                    "inner_parts": d.get("inner_parts"),
                    "double_shell_area_share": d.get("double_shell_area_share"),
                    "seconds": d.get("seconds"),
                }
        rr["replays"] = {
            cfg: r7_eval.replay(doc, cand_inner, in_inner, *sw)
            for cfg, sw in r7_eval.CONFIGS.items()
        }
        if keep_cand_summary:
            rr["candidates_summary"] = [
                {
                    "arm": r.get("arm"),
                    "family": r.get("family"),
                    "role": r.get("role"),
                    "status": r.get("status"),
                    "watertight": route.is_watertight(r) if r.get("metrics") else None,
                    "boundary_edges": (r.get("metrics") or {}).get("boundary_edges"),
                    "tris_out": (r.get("metrics") or {}).get("tris_out"),
                    "mean_vis": (r.get("metrics") or {}).get("mean_vis"),
                    "haus_vis": (r.get("metrics") or {}).get("haus_vis"),
                    "area_ratio": (r.get("metrics") or {}).get("area_ratio"),
                    "components_out": (r.get("metrics") or {}).get("components_out"),
                    "guard_reasons": r.get("guard_reasons"),
                }
                for r in (doc.get("candidates") or [])
            ]
    rr.pop("routed_path", None)
    rr.pop("best_failing_path", None)
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    return rr


def neg_kind_of(mid: str) -> str:
    for k, ids in fx.NEG_KINDS.items():
        if mid in ids:
            return k
    return "other"


def phase_run(a: argparse.Namespace) -> int:
    data = load_json(a.out)
    data.setdefault("val40", {})
    data.setdefault("atk6", {})
    data.setdefault("item5_fixtures", {})
    data.setdefault("r6_spotcheck", {})

    # 1. Pre-registered 40 models (16 POS_R7V + 24 NEG_R7V)
    val_list = [(m, "POS_R7V", "ds_patches" if m.endswith("ds_patches") else "buried_debris") for m in fx.POS_IDS]
    val_list += [(m, "NEG_R7V", neg_kind_of(m)) for m in fx.NEG_IDS]
    for idx, (mid, grp, subkind) in enumerate(val_list):
        if (a.only and mid not in a.only) or mid in data["val40"]:
            continue
        mesh = fx.resolve_model(mid, a.bench, a.fixtures)
        assert mesh is not None and mesh.is_file(), f"missing {mid}"
        inf = cli_info(a.cli, mesh)
        din = cli_diagnose(a.cli, mesh)
        faces = int(inf["faces"])
        budget = max(4, min(5000, faces // 4))
        fired, trace = route.consolidation_fires(din, route.LAYERS_RULES)
        in_inner = din.get("inner_parts")

        d_off = a.work / f"v_{idx:02d}_off"
        rr_off = run_route_subproc(a.cli, mesh, budget, d_off,
                                   ["--consolidate", "off", "--wt-preference", "absolute", "--keep-inner-parts", "off"])
        strip_and_diagnose(a.cli, rr_off, in_inner, d_off, keep_cand_summary=True)

        # If today's banded WT preference would pick a different arm than absolute on off, run real banded too
        rep_today = (rr_off.get("replays") or {}).get("today") or {}
        rep_abs = (rr_off.get("replays") or {}).get("wt_absolute") or {}
        rr_banded_off = None
        if rep_today.get("winner") != rep_abs.get("winner"):
            d_bo = a.work / f"v_{idx:02d}_boff"
            rr_banded_off = run_route_subproc(
                a.cli, mesh, budget, d_bo,
                ["--consolidate", "off", "--wt-preference", "banded", "--keep-inner-parts", "off"],
            )
            strip_and_diagnose(a.cli, rr_banded_off, in_inner, d_bo, keep_cand_summary=False)

        d_auto = a.work / f"v_{idx:02d}_auto"
        rr_auto = run_route_subproc(a.cli, mesh, budget, d_auto,
                                    ["--consolidate", "auto", "--wt-preference", "absolute", "--keep-inner-parts", "off"])
        strip_and_diagnose(a.cli, rr_auto, in_inner, d_auto, keep_cand_summary=True)

        wtl_v, db_v = r6_eval.wtl(rr_off, rr_auto)
        cell = {
            "id": mid,
            "group": grp,
            "subkind": subkind,
            "path": str(mesh),
            "budget": budget,
            "input_info": inf,
            "input_diag": din,
            "layers_fired": fired,
            "layers_rules_held": [r["rule"] for r in trace if r["holds"]],
            "off_abs": rr_off,
            "off_banded_real": rr_banded_off,
            "auto_abs": rr_auto,
            "auto_vs_off_wtl": wtl_v,
            "auto_vs_off_db": db_v,
            "auto_vs_off_sha_identical": (rr_off.get("routed_sha256") is not None
                                          and rr_off.get("routed_sha256") == rr_auto.get("routed_sha256")),
            "less_watertight_auto_vs_off": bool(rr_off.get("watertight")) and not bool(rr_auto.get("watertight")),
        }
        data["val40"][mid] = cell
        save_json(a.out, data)
        print(f"[{idx + 1}/40] {mid} ({grp}/{subkind}) fired={fired} off={rr_off.get('winner')} "
              f"auto={rr_auto.get('winner')} dB={db_v} ({wtl_v}) "
              f"s={rr_off.get('seconds_route')}->{rr_auto.get('seconds_route')}", file=sys.stderr)

    # 2. Item 2 open-input attack (6 models)
    for idx, mid in enumerate(fx.ATK_IDS):
        if (a.only and mid not in a.only) or mid in data["atk6"]:
            continue
        mesh = fx.resolve_model(mid, a.bench, a.fixtures)
        assert mesh is not None and mesh.is_file(), f"missing {mid}"
        inf = cli_info(a.cli, mesh)
        din = cli_diagnose(a.cli, mesh)
        faces = int(inf["faces"])
        budget = max(4, min(5000, faces // 4))

        runs: dict[str, Any] = {}
        for tag, args in [
            ("banded_off", ["--consolidate", "off", "--wt-preference", "banded"]),
            ("absolute_off", ["--consolidate", "off", "--wt-preference", "absolute"]),
            ("absolute_auto", ["--consolidate", "auto", "--wt-preference", "absolute"]),
        ]:
            d = a.work / f"atk_{idx:02d}_{tag}"
            rr = run_route_subproc(a.cli, mesh, budget, d, args)
            strip_and_diagnose(a.cli, rr, din.get("inner_parts"), d, keep_cand_summary=True)
            runs[tag] = rr

        wtl_off, db_off = r6_eval.wtl(runs["banded_off"], runs["absolute_off"])
        wtl_auto, db_auto = r6_eval.wtl(runs["banded_off"], runs["absolute_auto"])
        data["atk6"][mid] = {
            "id": mid,
            "path": str(mesh),
            "budget": budget,
            "input_info": inf,
            "input_diag": din,
            "runs": runs,
            "abs_off_vs_banded_off": {"wtl": wtl_off, "db": db_off,
                                      "changed": runs["banded_off"].get("winner") != runs["absolute_off"].get("winner")},
            "abs_auto_vs_banded_off": {"wtl": wtl_auto, "db": db_auto,
                                       "changed": runs["banded_off"].get("winner") != runs["absolute_auto"].get("winner")},
        }
        save_json(a.out, data)
        print(f"[ATK {idx + 1}/6] {mid} be_in={inf.get('boundary_edges')} "
              f"banded_off={runs['banded_off'].get('winner')}(wt={runs['banded_off'].get('watertight')}) "
              f"abs_off={runs['absolute_off'].get('winner')}(wt={runs['absolute_off'].get('watertight')}) "
              f"abs_auto={runs['absolute_auto'].get('winner')}(wt={runs['absolute_auto'].get('watertight')})",
              file=sys.stderr)

    # 3. Item 5 fixtures (synth-lamp-bulb, synth-cad-housing-screws)
    for idx, mid in enumerate(("synth-lamp-bulb", "synth-cad-housing-screws")):
        if (a.only and mid not in a.only) or mid in data["item5_fixtures"]:
            continue
        mesh = fx.resolve_model(mid, a.bench, a.fixtures)
        assert mesh is not None and mesh.is_file()
        inf = cli_info(a.cli, mesh)
        din = cli_diagnose(a.cli, mesh)
        budget = max(4, min(5000, int(inf["faces"]) // 4))
        runs = {}
        for tag, args in [
            ("default_off", ["--consolidate", "off", "--wt-preference", "banded", "--keep-inner-parts", "off"]),
            ("keep_on", ["--consolidate", "off", "--wt-preference", "banded", "--keep-inner-parts", "on"]),
            ("abs_auto_off", ["--consolidate", "auto", "--wt-preference", "absolute", "--keep-inner-parts", "off"]),
            ("abs_auto_keep", ["--consolidate", "auto", "--wt-preference", "absolute", "--keep-inner-parts", "on"]),
        ]:
            d = a.work / f"fix_{idx:02d}_{tag}"
            rr = run_route_subproc(a.cli, mesh, budget, d, args)
            strip_and_diagnose(a.cli, rr, din.get("inner_parts"), d, keep_cand_summary=False)
            runs[tag] = rr
        data["item5_fixtures"][mid] = {"id": mid, "budget": budget, "input_info": inf, "input_diag": din, "runs": runs}
        save_json(a.out, data)
        print(f"[FIX {idx + 1}/2] {mid} in_comps={inf['components']} in_inner={din['inner_parts']} "
              f"default={runs['default_off']['winner']}(comps={runs['default_off']['components_out']}, "
              f"inner={(runs['default_off'].get('output_diag') or {}).get('inner_parts')}) "
              f"keep_on={runs['keep_on']['winner']}(comps={runs['keep_on']['components_out']}, "
              f"inner={(runs['keep_on'].get('output_diag') or {}).get('inner_parts')})", file=sys.stderr)

    # 4. Spot-check R6's 4 false fires & double-wall winners on fymesher-770254b (exact margins + layer breakdown)
    spot_ids = list(dict.fromkeys([*R6_FALSE_FIRES, *R6_WIN_DOUBLE_WALLS, "double_shell_00__gen"]))
    for idx, mid in enumerate(spot_ids):
        if (a.only and mid not in a.only) or mid in data["r6_spotcheck"]:
            continue
        mesh = r6_eval.resolve(mid, a.bench, a.fixtures)
        if mesh is None or not mesh.is_file():
            continue
        inf = cli_info(a.cli, mesh)
        din = cli_diagnose(a.cli, mesh)
        budget = max(4, min(5000, int(inf["faces"]) // 4))
        d_auto = a.work / f"r6s_{idx:02d}_auto"
        rr_auto = run_route_subproc(a.cli, mesh, budget, d_auto,
                                    ["--consolidate", "auto", "--wt-preference", "absolute", "--keep-inner-parts", "off"])
        strip_and_diagnose(a.cli, rr_auto, din.get("inner_parts"), d_auto, keep_cand_summary=True)
        data["r6_spotcheck"][mid] = {"id": mid, "budget": budget, "input_info": inf, "input_diag": din, "auto_abs": rr_auto}
        save_json(a.out, data)
        print(f"[R6-SPOT {idx + 1}/{len(spot_ids)}] {mid} winner={rr_auto.get('winner')} "
              f"wt={rr_auto.get('watertight')} out_ds={(rr_auto.get('output_diag') or {}).get('double_shell_area_share')}",
              file=sys.stderr)

    return 0


def summarize(data: dict[str, Any], r6_routes: dict[str, Any], r7_summary: dict[str, Any]) -> dict[str, Any]:
    val40 = data.get("val40") or {}
    pos16 = [c for c in val40.values() if c["group"] == "POS_R7V"]
    neg24 = [c for c in val40.values() if c["group"] == "NEG_R7V"]

    # Item 2: wt-preference absolute vs today (banded) with consolidate=off on our 40
    wt_val40 = {"n": len(val40), "changed": 0, "W": 0, "T": 0, "L": 0, "loss_gt_1db": [], "budget_missed": [],
                "pass_to_none": [], "changed_ids": [], "replay_disagrees": []}
    for c in val40.values():
        reps = (c["off_abs"].get("replays") or {})
        t, n = reps.get("today") or {}, reps.get("wt_absolute") or {}
        if n.get("winner") != c["off_abs"].get("winner"):
            wt_val40["replay_disagrees"].append(c["id"])
        if t.get("winner") == n.get("winner") and t.get("status") == n.get("status"):
            wt_val40["T"] += 1
        else:
            wt_val40["changed"] += 1
            v, db = r7_eval.wtl(t, n)
            wt_val40[v] += 1
            wt_val40["changed_ids"].append({"id": c["id"], "today": t.get("winner"), "abs": n.get("winner"),
                                            "db": db, "wtl": v, "wt_today": t.get("watertight"),
                                            "wt_abs": n.get("watertight")})
            if db is not None and db > LOSS_DB:
                wt_val40["loss_gt_1db"].append((c["id"], db))
            if t.get("status") == "ok" and n.get("status") == "ok" and t.get("budget_met") and not n.get("budget_met"):
                wt_val40["budget_missed"].append(c["id"])
            if t.get("status") == "ok" and n.get("status") != "ok":
                wt_val40["pass_to_none"].append(c["id"])

    # Item 3: consolidate auto (with absolute) vs consolidate off (with absolute) on our 40
    def group_auto_stats(cells: list[dict[str, Any]]) -> dict[str, Any]:
        s: dict[str, Any] = {
            "n": len(cells), "fired": 0, "W": 0, "T": 0, "L": 0, "loss_gt_1db": [], "less_wt": [],
            "budget_missed": [], "pass_to_none": [], "sha_identical": 0, "changed_ids": [], "fired_ids": [],
            "seconds_signal_median": None, "seconds_added_nonfired_median": None, "seconds_added_fired_median": None,
        }
        sig_s, add_nf, add_f = [], [], []
        for c in cells:
            o, u = c["off_abs"], c["auto_abs"]
            fired = bool((u.get("consolidate") or {}).get("fired"))
            if u.get("seconds_signal") is not None:
                sig_s.append(float(u["seconds_signal"]))
            dt = float(u.get("seconds_route") or 0.0) - float(o.get("seconds_route") or 0.0)
            if fired:
                s["fired"] += 1
                s["fired_ids"].append(c["id"])
                add_f.append(round(dt, 3))
            else:
                add_nf.append(round(dt, 3))
            v, db = c["auto_vs_off_wtl"], c["auto_vs_off_db"]
            s[v] += 1
            s["sha_identical"] += int(bool(c["auto_vs_off_sha_identical"]))
            if not c["auto_vs_off_sha_identical"] or o.get("winner") != u.get("winner"):
                s["changed_ids"].append({
                    "id": c["id"], "off": o.get("winner"), "auto": u.get("winner"), "db": db, "wtl": v,
                    "wt_off": o.get("watertight"), "wt_auto": u.get("watertight"),
                    "out_ds_off": (o.get("output_diag") or {}).get("double_shell_area_share"),
                    "out_ds_auto": (u.get("output_diag") or {}).get("double_shell_area_share"),
                    "out_inner_off": (o.get("output_diag") or {}).get("inner_parts"),
                    "out_inner_auto": (u.get("output_diag") or {}).get("inner_parts"),
                })
            if db is not None and db > LOSS_DB:
                s["loss_gt_1db"].append((c["id"], db))
            if c["less_watertight_auto_vs_off"]:
                s["less_wt"].append(c["id"])
            if o.get("status") == "ok" and u.get("status") == "ok" and o.get("budget_met") and not u.get("budget_met"):
                s["budget_missed"].append(c["id"])
            if o.get("status") == "ok" and u.get("status") != "ok":
                s["pass_to_none"].append(c["id"])
        sig_s.sort()
        add_nf.sort()
        add_f.sort()
        s["seconds_signal_median"] = round(sig_s[len(sig_s) // 2], 3) if sig_s else None
        s["seconds_signal_max"] = round(max(sig_s), 3) if sig_s else None
        s["seconds_added_nonfired_median"] = round(add_nf[len(add_nf) // 2], 3) if add_nf else None
        s["seconds_added_fired_median"] = round(add_f[len(add_f) // 2], 3) if add_f else None
        return s

    # False fires on NEG_R7V + R6's 4 false fires
    neg_false_fires = []
    for c in neg24:
        u = c["auto_abs"]
        if (u.get("consolidate") or {}).get("fired"):
            o = c["off_abs"]
            in_d = c["input_diag"]
            out_o = o.get("output_diag") or {}
            out_u = u.get("output_diag") or {}
            cr = u.get("cons_row") or {}
            harm_changed = not c["auto_vs_off_sha_identical"]
            in_ip = int(in_d.get("inner_parts") or 0)
            out_u_ip = int(out_u.get("inner_parts") or 0)
            out_o_ip = int(out_o.get("inner_parts") or 0)
            in_ds = float(in_d.get("double_shell_area_share") or 0.0)
            out_o_ds = float(out_o.get("double_shell_area_share") or 0.0)
            out_u_ds = float(out_u.get("double_shell_area_share") or 0.0)
            neg_false_fires.append({
                "id": c["id"],
                "subkind": c["subkind"],
                "rules_held": c["layers_rules_held"],
                "input_signals": {k: in_d.get(k) for k in route.LAYERS_SIGNAL_KEYS},
                "winner_off": o.get("winner"),
                "winner_auto": u.get("winner"),
                "sha_identical": c["auto_vs_off_sha_identical"],
                "db": c["auto_vs_off_db"],
                "inner_parts_in_off_auto": (in_ip, out_o_ip, out_u_ip),
                "ds_in_off_auto": (in_ds, out_o_ds, out_u_ds),
                "thin_wall_removed": (in_ds >= 0.3 and out_o_ds >= 0.3 and out_u_ds < 0.5 * out_o_ds),
                "harm": harm_changed and (
                    out_u_ip < out_o_ip
                    or (in_ds >= 0.3 and out_o_ds >= 0.3 and out_u_ds < 0.5 * out_o_ds)
                    or (c["auto_vs_off_db"] is not None and c["auto_vs_off_db"] > LOSS_DB)
                    or ((u.get("components_out") or 0) < (o.get("components_out") or 0))
                ),
                "cons_status": cr.get("status"),
                "cons_mean_vis": (cr.get("metrics") or {}).get("mean_vis"),
                "off_mean_vis": o.get("mean_vis"),
                "cons_vs_off_db": (round(20.0 * math.log10(((cr.get("metrics") or {}).get("mean_vis")) / o["mean_vis"]), 3)
                                   if (cr.get("metrics") or {}).get("mean_vis") and o.get("mean_vis") else None),
                "cons_guard_margins": cr.get("guard_margins"),
            })

    r6_ff_margins = []
    for mid in R6_FALSE_FIRES:
        c6 = (r6_routes.get(mid) or {}).get("auto") or {}
        o6 = (r6_routes.get(mid) or {}).get("off") or {}
        cr6 = c6.get("cons_row") or {}
        spot = (data.get("r6_spotcheck") or {}).get(mid) or {}
        sp_cr = ((spot.get("auto_abs") or {}).get("cons_row") or {})
        r6_ff_margins.append({
            "id": mid,
            "r6_9ffeb24": {
                "off_winner": o6.get("winner"),
                "off_mean_vis": o6.get("mean_vis"),
                "cons_mean_vis": cr6.get("mean_vis"),
                "cons_vs_off_db": (round(20.0 * math.log10(cr6["mean_vis"] / o6["mean_vis"]), 3)
                                   if cr6.get("mean_vis") and o6.get("mean_vis") else None),
                "guard_margins": parse_guard_margins(cr6.get("guard_reasons") or []),
            },
            "r7v_770254b": {
                "auto_winner": (spot.get("auto_abs") or {}).get("winner"),
                "cons_mean_vis": (sp_cr.get("metrics") or {}).get("mean_vis"),
                "guard_margins": sp_cr.get("guard_margins"),
            } if spot else None,
        })

    # Item 4: every positive where consolidation won — input vs output double_shell_area_share
    pos_wins_ds = []
    for c in pos16:
        u, o = c["auto_abs"], c["off_abs"]
        if u.get("winner") and "generated_consolidate" in str(u.get("winner")):
            pos_wins_ds.append({
                "id": c["id"],
                "subkind": c["subkind"],
                "off_winner": o.get("winner"),
                "db": c["auto_vs_off_db"],
                "wtl": c["auto_vs_off_wtl"],
                "in_comps": c["input_info"].get("components"),
                "out_comps": u.get("components_out"),
                "in_ds": c["input_diag"].get("double_shell_area_share"),
                "out_ds_off": (o.get("output_diag") or {}).get("double_shell_area_share"),
                "out_ds_auto": (u.get("output_diag") or {}).get("double_shell_area_share"),
                "in_cav": c["input_diag"].get("cavities"),
                "out_cav_auto": (u.get("output_diag") or {}).get("cavities"),
                "out_self_offset_pairs": (u.get("output_diag") or {}).get("self_offset_pairs"),
                "out_cross_offset_pairs": (u.get("output_diag") or {}).get("cross_offset_pairs"),
                "out_by_verdict": (u.get("output_diag") or {}).get("by_verdict"),
            })

    # Item 5: how many of NEG_R7V 24 lose inner parts under TODAY's default router (no consolidation at all)
    neg_inner_default = {
        "n_neg": len(neg24),
        "n_with_input_inner_parts": 0,
        "n_today_ok_with_input_inner_parts": 0,
        "n_today_lost_inner_parts": 0,
        "n_today_no_candidate_with_input_inner_parts": 0,
        "n_today_reduced_components": 0,
        "rows": [],
    }
    for c in neg24:
        in_ip = int(c["input_diag"].get("inner_parts") or 0)
        in_comps = int(c["input_info"].get("components") or 0)
        # Today's default router = consolidate off, wt-preference banded, keep-inner-parts off
        today_rep = ((c["off_abs"].get("replays") or {}).get("today") or {})
        real_today = c.get("off_banded_real") or c["off_abs"]
        out_ip = (real_today.get("output_diag") or {}).get("inner_parts")
        if today_rep.get("winner") != real_today.get("winner"):
            out_ip = today_rep.get("out_inner")
        st = today_rep.get("status")
        out_comps = today_rep.get("components_out")
        lost_ip = bool(in_ip >= 1 and st == "ok" and (not isinstance(out_ip, int) or out_ip < in_ip))
        if in_ip >= 1:
            neg_inner_default["n_with_input_inner_parts"] += 1
            if st == "ok":
                neg_inner_default["n_today_ok_with_input_inner_parts"] += 1
                if lost_ip:
                    neg_inner_default["n_today_lost_inner_parts"] += 1
            else:
                neg_inner_default["n_today_no_candidate_with_input_inner_parts"] += 1
        if st == "ok" and isinstance(out_comps, int) and out_comps < in_comps:
            neg_inner_default["n_today_reduced_components"] += 1
        neg_inner_default["rows"].append({
            "id": c["id"],
            "subkind": c["subkind"],
            "in_comps": in_comps,
            "in_inner": in_ip,
            "today_status": st,
            "today_winner": today_rep.get("winner"),
            "out_comps": out_comps,
            "out_inner": out_ip,
            "inner_parts_lost": lost_ip,
            "keep_on_winner": ((c["off_abs"].get("replays") or {}).get("keep_inner") or {}).get("winner"),
            "keep_on_status": ((c["off_abs"].get("replays") or {}).get("keep_inner") or {}).get("status"),
        })

    return {
        "item2_wt_val40": wt_val40,
        "item2_wt_lanes110": ((r7_summary.get("summary") or {}).get("all") or {}).get("wt_absolute"),
        "item2_atk6": {
            mid: {
                "budget": c["budget"],
                "be_in": c["input_info"].get("boundary_edges"),
                "layers_fired": (c["runs"]["absolute_auto"]["consolidate"] or {}).get("fired"),
                "banded_off": {k: c["runs"]["banded_off"].get(k) for k in ("status", "winner", "watertight", "boundary_edges_out", "mean_vis")},
                "absolute_off": {k: c["runs"]["absolute_off"].get(k) for k in ("status", "winner", "watertight", "boundary_edges_out", "mean_vis", "watertight_preference")},
                "absolute_auto": {k: c["runs"]["absolute_auto"].get(k) for k in ("status", "winner", "watertight", "boundary_edges_out", "mean_vis", "watertight_preference")},
                "passing_wt_candidates_off": [
                    r["arm"] for r in (c["runs"]["absolute_off"].get("candidates_summary") or [])
                    if r.get("watertight") and not [g for g in (r.get("guard_reasons") or []) if g not in r7_eval.R7_REASONS]
                ],
                "all_wt_candidates_off": [
                    {"arm": r["arm"], "mean_vis": r["mean_vis"], "guard_reasons": r["guard_reasons"]}
                    for r in (c["runs"]["absolute_off"].get("candidates_summary") or [])
                    if r.get("watertight")
                ],
                "abs_off_vs_banded_off": c["abs_off_vs_banded_off"],
                "abs_auto_vs_banded_off": c["abs_auto_vs_banded_off"],
            }
            for mid, c in (data.get("atk6") or {}).items()
        },
        "item3_auto_all40": group_auto_stats(list(val40.values())),
        "item3_auto_pos16": group_auto_stats(pos16),
        "item3_auto_neg24": group_auto_stats(neg24),
        "item3_neg_false_fires": neg_false_fires,
        "item3_r6_false_fire_margins": r6_ff_margins,
        "item4_pos_wins_double_wall": pos_wins_ds,
        "item4_r6_spotcheck": {
            mid: {
                "in_ds": c["input_diag"].get("double_shell_area_share"),
                "winner": c["auto_abs"].get("winner"),
                "wt": c["auto_abs"].get("watertight"),
                "out_ds": (c["auto_abs"].get("output_diag") or {}).get("double_shell_area_share"),
                "out_self_offset_pairs": (c["auto_abs"].get("output_diag") or {}).get("self_offset_pairs"),
                "out_cross_offset_pairs": (c["auto_abs"].get("output_diag") or {}).get("cross_offset_pairs"),
                "out_by_verdict": (c["auto_abs"].get("output_diag") or {}).get("by_verdict"),
            }
            for mid, c in (data.get("r6_spotcheck") or {}).items()
        },
        "item5_fixtures": {
            mid: {
                "in_comps": c["input_info"].get("components"),
                "in_inner": c["input_diag"].get("inner_parts"),
                **{
                    tag: {
                        "winner": r.get("winner"),
                        "comps_out": r.get("components_out"),
                        "inner_out": (r.get("output_diag") or {}).get("inner_parts"),
                        "mean_vis": r.get("mean_vis"),
                    }
                    for tag, r in c["runs"].items()
                },
            }
            for mid, c in (data.get("item5_fixtures") or {}).items()
        },
        "item5_neg24_default_inner_loss": neg_inner_default,
    }


def phase_quad_ff(a: argparse.Namespace) -> int:
    """Check --want quads off vs auto on all false-fired deliberate models (R6's 4 + R7v's 4)."""
    out_rows = load_json(a.out)
    ff_ids = [*R6_FALSE_FIRES, "abc-00000050", "ph-modular-metal-gutter", "ph-steel-frame-shelves-01", "crane-inigo-dragon"]
    for idx, mid in enumerate(ff_ids):
        if mid in out_rows:
            continue
        mp = fx.resolve_model(mid, a.bench, a.fixtures) or r6_eval.resolve(mid, a.bench, a.fixtures)
        assert mp is not None and mp.is_file(), f"missing {mid}"
        inf = cli_info(a.cli, mp)
        din = cli_diagnose(a.cli, mp)
        bud = max(16, min(5000, int(inf["faces"]) // 4))
        res: dict[str, Any] = {"faces": inf["faces"], "comps_in": inf["components"], "in_diag": din, "budget": bud}
        for mode in ("off", "auto"):
            od = a.work / f"qff_{idx:02d}_{mode}"
            if od.exists():
                shutil.rmtree(od)
            t0 = time.monotonic()
            p = subprocess.run(["timeout", "-s", "KILL", "900", sys.executable, str(HERE / "route.py"),
                                "--in", str(mp), "--budget", str(bud), "--out", str(od), "--want", "quads",
                                "--consolidate", mode, "--wt-preference", "absolute", "--fymesher", a.cli],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            wall = round(time.monotonic() - t0, 3)
            rj = load_json(od / "route.json")
            routed = next(iter(sorted(od.glob("routed.*"))), None)
            w = (rj.get("winner") or {}).get("arm")
            wrow = next((r for r in (rj.get("candidates") or []) if w and r["arm"] == w), None)
            wm = (wrow or {}).get("metrics") or {}
            crow = next((r for r in (rj.get("candidates") or []) if r.get("family") == "consolidate"), None)
            odiag = cli_diagnose(a.cli, routed) if routed and routed.is_file() else None
            res[mode] = {
                "rc": p.returncode,
                "wall_s": wall,
                "status": rj.get("status"),
                "winner": w,
                "comps_out": wm.get("components_out"),
                "mean_vis": wm.get("mean_vis"),
                "routed_sha256": sha256_file(routed),
                "output_diag": odiag,
                "cons_guards": (crow or {}).get("guard_reasons"),
                "cons_guard_margins": parse_guard_margins((crow or {}).get("guard_reasons") or []),
                "cons_mv": ((crow or {}).get("metrics") or {}).get("mean_vis"),
                "cons_comps": ((crow or {}).get("metrics") or {}).get("components_out"),
            }
            shutil.rmtree(od, ignore_errors=True)
        res["sha_identical"] = (res["off"].get("routed_sha256") is not None
                                and res["off"].get("routed_sha256") == res["auto"].get("routed_sha256"))
        out_rows[mid] = res
        save_json(a.out, out_rows)
        print(f"[QFF {idx + 1}/{len(ff_ids)}] {mid} in_comps={res['comps_in']} "
              f"off={res['off']['winner']}(comps={res['off']['comps_out']}) "
              f"auto={res['auto']['winner']}(comps={res['auto']['comps_out']}) "
              f"cons_guards={res['auto']['cons_guards']}", file=sys.stderr)
    return 0


DET12_IDS = (
    "ph-barrel-03",
    "atk4_garment_open_sleeve",
    "gso-schleich-lion-action-figure__r7v_ds_patches",
    "t10k-44950-mk7-extruder-part__r7v_buried_debris",
    "kenney-ambulance",
    "kenney-dryer",
    "synth-lamp-bulb",
    "synth-cad-housing-screws",
    "khr-lantern",
    "ph-wooden-crate-01",
    "t10k-42035-cord-spool",
    "khr-sunglasses",
)


def _norm_route_doc(obj: Any, out_str: str) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("seconds_total", "seconds_signal"):
                out[k] = "<TIME>"
            elif k == "seconds" and isinstance(v, (int, float)):
                out[k] = "<TIME>"
            elif k == "seconds" and isinstance(v, dict):
                out[k] = {sk: "<TIME>" for sk in v}
            else:
                out[k] = _norm_route_doc(v, out_str)
        return out
    if isinstance(obj, list):
        return [_norm_route_doc(x, out_str) for x in obj]
    if isinstance(obj, str):
        return obj.replace(out_str, "<OUT>")
    return obj


def phase_determinism(a: argparse.Namespace) -> int:
    results = []
    for idx, mid in enumerate(DET12_IDS):
        mp = fx.resolve_model(mid, a.bench, a.fixtures) or r6_eval.resolve(mid, a.bench, a.fixtures)
        assert mp is not None and mp.is_file(), f"missing {mid}"
        inf = cli_info(a.cli, mp)
        bud = max(4, min(5000, int(inf["faces"]) // 4))
        da, db = a.work / f"det_{idx:02d}_a", a.work / f"det_{idx:02d}_b"
        for d in (da, db):
            if d.exists():
                shutil.rmtree(d)
        rca = subprocess.run(["timeout", "-s", "KILL", "900", sys.executable, str(HERE / "route.py"),
                              "--in", str(mp), "--budget", str(bud), "--out", str(da), "--fymesher", a.cli],
                             capture_output=True, text=True, stdin=subprocess.DEVNULL).returncode
        rcb = subprocess.run(["timeout", "-s", "KILL", "900", sys.executable, str(HERE / "route.py"),
                              "--in", str(mp), "--budget", str(bud), "--out", str(db), "--fymesher", a.cli],
                             capture_output=True, text=True, stdin=subprocess.DEVNULL).returncode
        ra = next(iter(sorted(da.glob("routed.*"))), None)
        rb = next(iter(sorted(db.glob("routed.*"))), None)
        sha_a, sha_b = sha256_file(ra), sha256_file(rb)
        doc_a, doc_b = load_json(da / "route.json"), load_json(db / "route.json")
        json_eq = (_norm_route_doc(doc_a, str(da.resolve())) == _norm_route_doc(doc_b, str(db.resolve())))
        bytes_eq = (sha_a is not None and sha_a == sha_b)
        rec = {
            "id": mid,
            "budget": bud,
            "rc_a": rca,
            "rc_b": rcb,
            "winner": (doc_a.get("winner") or {}).get("arm"),
            "wt_verdict": (doc_a.get("watertight_preference") or {}).get("verdict"),
            "sha256": sha_a,
            "bytes_identical": bytes_eq,
            "route_json_identical_minus_timings": json_eq,
        }
        results.append(rec)
        shutil.rmtree(da, ignore_errors=True)
        shutil.rmtree(db, ignore_errors=True)
        print(f"[DET {idx + 1}/12] {mid}: rc={rca}/{rcb} bytes_eq={bytes_eq} json_eq={json_eq} "
              f"wt={rec['wt_verdict']} winner={rec['winner']}", file=sys.stderr)
        assert rca == 0 and rcb == 0 and bytes_eq and json_eq, rec
    save_json(a.out, {"n": len(results), "all_bytes_identical": True, "all_json_identical": True, "rows": results})
    return 0


def phase_table(a: argparse.Namespace) -> int:
    data = load_json(a.data)
    r6_routes = load_json(a.r6_routes)
    r7_summary = load_json(a.r7_summary)
    summ = summarize(data, r6_routes, r7_summary)
    if a.json:
        save_json(a.json, summ)
    print(json.dumps(summ, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("run", "table", "quad-ff", "determinism"))
    ap.add_argument("--cli")
    ap.add_argument("--bench", type=Path, default=Path.home() / ".cache" / "fymesher-bench")
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--r6-routes", type=Path)
    ap.add_argument("--r7-summary", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    return {"run": phase_run, "table": phase_table, "quad-ff": phase_quad_ff, "determinism": phase_determinism}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
