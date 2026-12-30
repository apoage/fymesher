#!/usr/bin/env python3
"""FYM-Q7fv independent validation runner for FYM-Q7f.

Subcommands:
  golden    Verify legacy_v1.json diffs vs main ce2d1b0c (Target 3)
  target1   Run 8 random held-out cells x 2 renumberings + 6 unseen public inputs x 2 runs with cmp (Target 1)
  target2   Rerun squirrel 20000 x 3 renumberings + cleaned buddha 10000 x 1 renumbering (s42, timeout 1500s) (Target 2)
  target4   Verify --params '{"extract":{"oriented_projection":true}}' matches Q7bv tip 46e9e692 bytes on 3 cells (Target 4)

Rules enforced:
  - One subprocess at a time, foreground only, bounded loops.
  - Load check (1-min load <= 24, else sleep 120s up to 30 times) before each batch.
  - Every fymesher call wrapped in `timeout -s KILL <N> prlimit --as=12000000000`.
  - Byte comparisons executed via `cmp -s` + SHA-256 recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "quads_q7bv"))
import eval_q7bv as ev  # noqa: E402

PREREG_Q7FV = HERE / "preregistered_q7fv.json"
SWITCH_JSON = '{"extract":{"oriented_projection":true}}'


def cmp_files(a: Path, b: Path) -> tuple[int, bool]:
    if not a.is_file() or not b.is_file():
        return -1, False
    r = subprocess.run(["cmp", "-s", str(a), str(b)], stdin=subprocess.DEVNULL)
    return r.returncode, (r.returncode == 0)


def diagnose_glb(cli: Path, glb: Path) -> dict[str, Any]:
    if not glb.is_file():
        return {"glb_exists": False}
    rc, out, _, _ = ev.run_cli(cli, ["diagnose", str(glb)], timeout_s=300)
    if rc != 0 or not out.strip():
        return {"diagnose_rc": rc}
    gd = json.loads(out)
    return {
        "diagnose_rc": 0,
        "glb_watertight": bool((gd.get("verdict") or {}).get("watertight")),
        "glb_nm": (gd.get("nonmanifold") or {}).get("edges"),
        "glb_bnd": (gd.get("boundary") or {}).get("edges"),
        "glb_inc": (gd.get("orientation") or {}).get("inconsistent_edges"),
    }


def run_quad_once(
    cli: Path,
    inp: Path,
    out_dir: Path,
    budget: int,
    allow_open: bool,
    extra_params: str | None = None,
    timeout_s: int = 900,
) -> dict[str, Any]:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_args = ["quad", str(inp), "--out", str(out_dir), "--budgets", str(budget)]
    if allow_open:
        q_args.append("--allow-open")
    if extra_params is not None:
        q_args.extend(["--params", extra_params])
    rc, q_out, q_err, wall = ev.run_cli(cli, q_args, timeout_s=timeout_s)
    obj_p = out_dir / "lod0_quads_v01.obj"
    glb_p = out_dir / "lod0_v01.glb"
    rep_p = out_dir / "quad_report.json"
    hint_lines = [ln.strip() for ln in q_err.splitlines() if "quad: hint:" in ln]
    rec: dict[str, Any] = {
        "exit": rc,
        "seconds": round(wall, 3),
        "hint_fired": ev.HINT_SUBSTR in q_err,
        "hint_line": hint_lines[0] if hint_lines else None,
        "obj_sha256": ev.sha256_file(obj_p),
        "glb_sha256": ev.sha256_file(glb_p),
        "report_sha256": ev.sha256_file(rep_p),
    }
    if rep_p.is_file():
        qrep = json.loads(rep_p.read_text(encoding="utf-8"))
        lod0 = (qrep.get("report") or {}).get("lods", [{}])[0]
        rec["oriented_projection_param"] = ((qrep.get("params") or {}).get("extract") or {}).get("oriented_projection")
        rec["quad_share"] = lod0.get("quad_share")
        rec["tris"] = lod0.get("tris")
    rec.update(diagnose_glb(cli, glb_p))
    return rec


def flat_json(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat_json(v, f"{prefix}/{k}" if prefix else k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat_json(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def cmd_golden(args: argparse.Namespace) -> int:
    main_raw = subprocess.check_output(
        ["git", "show", f"{args.main_rev}:crates/fymesher-cli/tests/golden/legacy_v1.json"],
        cwd=REPO,
        text=True,
    )
    q7bv_raw = subprocess.check_output(
        ["git", "show", f"{args.q7bv_rev}:crates/fymesher-cli/tests/golden/legacy_v1.json"],
        cwd=REPO,
        text=True,
    )
    tip_raw = (REPO / "crates/fymesher-cli/tests/golden/legacy_v1.json").read_text(encoding="utf-8")
    fm = flat_json(json.loads(main_raw))
    fb = flat_json(json.loads(q7bv_raw))
    ft = flat_json(json.loads(tip_raw))

    diffs_main = []
    mesh_or_stdout_diffs = []
    for k in sorted(set(fm) | set(ft)):
        if fm.get(k) != ft.get(k):
            diffs_main.append({"path": k, "main": fm.get(k), "tip": ft.get(k)})
            if not (k.endswith("/quad_report.json") or k == "hashes/quad_open/s/stderr"):
                mesh_or_stdout_diffs.append(k)

    diffs_q7bv = [k for k in sorted(set(fb) | set(ft)) if fb.get(k) != ft.get(k)]
    report_count = sum(1 for d in diffs_main if d["path"].endswith("/quad_report.json"))
    stderr_count = sum(1 for d in diffs_main if d["path"].endswith("/stderr"))
    doc = {
        "main_rev": args.main_rev,
        "q7bv_rev": args.q7bv_rev,
        "total_leaf_entries": len(ft),
        "hash_entries": sum(1 for k in ft if k.startswith("hashes/")),
        "changed_vs_main_count": len(diffs_main),
        "changed_vs_main_quad_report_count": report_count,
        "changed_vs_main_stderr_count": stderr_count,
        "changed_vs_main_obj_glb_stdout_count": len(mesh_or_stdout_diffs),
        "changed_vs_main_unexpected_paths": mesh_or_stdout_diffs,
        "changed_vs_q7bv_count": len(diffs_q7bv),
        "changed_vs_main": diffs_main,
    }
    ev.save_json(Path(args.out), doc)
    print(
        f"[golden] vs {args.main_rev}: total_changed={len(diffs_main)} "
        f"(quad_report={report_count}, stderr={stderr_count}, obj/glb/stdout={len(mesh_or_stdout_diffs)}); "
        f"vs {args.q7bv_rev}: {len(diffs_q7bv)}",
        flush=True,
    )
    return 0 if (len(diffs_main) == 25 and len(mesh_or_stdout_diffs) == 0) else 1


def cmd_target1(args: argparse.Namespace) -> int:
    cfg = json.loads(PREREG_Q7FV.read_text(encoding="utf-8"))
    prereg16 = json.loads(ev.PREREG_PATH.read_text(encoding="utf-8"))
    budgets16 = prereg16["protocol"]["budgets_triangles"]
    models16 = prereg16["models"]
    all_cells = [(m, b) for m in models16 for b in budgets16]  # 32 cells

    seed = int(cfg["held_out_sampling"]["seed"])
    rng = np.random.default_rng(seed)
    chosen_idx = sorted(int(i) for i in rng.choice(len(all_cells), size=8, replace=False))
    cand_seeds = cfg["held_out_sampling"]["candidate_renumberings"]
    chosen_plan = []
    for idx in chosen_idx:
        m, b = all_cells[idx]
        s_pair = [int(x) for x in rng.choice(cand_seeds, size=2, replace=False)]
        chosen_plan.append({"cell_index": idx, "id": m["id"], "path": m["path"], "budget": b, "seeds": s_pair})

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    doc: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {
        "sampling_seed": seed,
        "held_out_plan": chosen_plan,
        "held_out_runs": {},
        "new_public_runs": {},
    }
    main_cli = Path(args.main_cli)
    tip_cli = Path(args.tip_cli)

    # Part 1A: 8 random held-out cells x 2 renumberings (same protocol as eval_q7bv table-a: allow_open=False)
    for item in chosen_plan:
        mid = item["id"]
        b = item["budget"]
        src = Path(item["path"]).expanduser()
        V, F = ev.load_raw_exact_dedup(src)
        tmp = work / "t1_heldout"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        for s in item["seeds"]:
            rkey = f"{mid}@{b}/s{s}"
            if rkey in doc["held_out_runs"]:
                continue
            ev.check_load()
            Vp, Fp = ev.permute_mesh(V, F, s)
            ply = tmp / f"perm_{s}.ply"
            ev.write_ascii_ply_f64(ply, Vp, Fp)
            od_m = tmp / "out_main"
            od_t = tmp / "out_tip"
            rm = run_quad_once(main_cli, ply, od_m, b, allow_open=False)
            rt = run_quad_once(tip_cli, ply, od_t, b, allow_open=False)
            obj_rc, obj_eq = cmp_files(od_m / "lod0_quads_v01.obj", od_t / "lod0_quads_v01.obj")
            glb_rc, glb_eq = cmp_files(od_m / "lod0_v01.glb", od_t / "lod0_v01.glb")
            doc["held_out_runs"][rkey] = {
                "model": mid,
                "budget": b,
                "seed": s,
                "main": rm,
                "tip": rt,
                "cmp_obj_rc": obj_rc,
                "cmp_glb_rc": glb_rc,
                "obj_identical": obj_eq,
                "glb_identical": glb_eq,
            }
            ev.save_json(out_p, doc)
            print(
                f"[T1-heldout] {rkey}: main_rc={rm['exit']} tip_rc={rt['exit']} "
                f"cmp_obj={obj_rc} cmp_glb={glb_rc}",
                flush=True,
            )
            shutil.rmtree(od_m, ignore_errors=True)
            shutil.rmtree(od_t, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    # Part 1B: 6 NEW public inputs x 2 runs (seed 0 = raw input file, seed 2026 = exact-f64 PLY vertex permutation)
    for item in cfg["new_public_inputs_6"]:
        mid = item["id"]
        cls = item["class"]
        b = int(item["budget"])
        allow_open = bool(item["allow_open"])
        src = Path(item["path"]).expanduser()
        tmp = work / "t1_new"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        V, F = None, None
        for s in item["renumbering_seeds"]:
            rkey = f"{mid}@{b}/s{s}"
            if rkey in doc["new_public_runs"]:
                continue
            ev.check_load()
            if s == 0:
                inp = src
            else:
                if V is None:
                    V, F = ev.load_raw_exact_dedup(src)
                Vp, Fp = ev.permute_mesh(V, F, int(s))
                inp = tmp / f"perm_{s}.ply"
                ev.write_ascii_ply_f64(inp, Vp, Fp)
            od_m = tmp / "out_main"
            od_t = tmp / "out_tip"
            rm = run_quad_once(main_cli, inp, od_m, b, allow_open=allow_open)
            rt = run_quad_once(tip_cli, inp, od_t, b, allow_open=allow_open)
            obj_rc, obj_eq = cmp_files(od_m / "lod0_quads_v01.obj", od_t / "lod0_quads_v01.obj")
            glb_rc, glb_eq = cmp_files(od_m / "lod0_v01.glb", od_t / "lod0_v01.glb")
            doc["new_public_runs"][rkey] = {
                "model": mid,
                "class": cls,
                "budget": b,
                "seed": s,
                "allow_open": allow_open,
                "main": rm,
                "tip": rt,
                "cmp_obj_rc": obj_rc,
                "cmp_glb_rc": glb_rc,
                "obj_identical": obj_eq,
                "glb_identical": glb_eq,
            }
            ev.save_json(out_p, doc)
            print(
                f"[T1-new:{cls}] {rkey}: main_rc={rm['exit']}(nm={rm.get('glb_nm')}) "
                f"tip_rc={rt['exit']}(nm={rt.get('glb_nm')}) cmp_obj={obj_rc} cmp_glb={glb_rc} "
                f"hint={rt['hint_fired']}",
                flush=True,
            )
            shutil.rmtree(od_m, ignore_errors=True)
            shutil.rmtree(od_t, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def cmd_target2(args: argparse.Namespace) -> int:
    cfg = json.loads(PREREG_Q7FV.read_text(encoding="utf-8"))["exit3_targets"]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    doc: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {
        "squirrel_20000": {},
        "cleaned_buddha_10000": {},
    }
    main_cli = Path(args.main_cli)
    tip_cli = Path(args.tip_cli)

    # 1. squirrel 20000 (3 renumberings: 17, 42, 7)
    sq_cfg = cfg["squirrel_20000"]
    sq_src = Path(sq_cfg["path"]).expanduser()
    V, F = ev.load_raw_exact_dedup(sq_src)
    tmp = work / "t2_squirrel"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for s in sq_cfg["renumbering_seeds"]:
        skey = f"s{s}"
        if skey in doc["squirrel_20000"]:
            continue
        ev.check_load()
        Vp, Fp = ev.permute_mesh(V, F, int(s))
        ply = tmp / f"perm_{s}.ply"
        ev.write_ascii_ply_f64(ply, Vp, Fp)
        od_m = tmp / "out_main"
        od_t = tmp / "out_tip"
        rm = run_quad_once(main_cli, ply, od_m, 20000, allow_open=False, timeout_s=int(sq_cfg["timeout_s"]))
        rt = run_quad_once(tip_cli, ply, od_t, 20000, allow_open=False, timeout_s=int(sq_cfg["timeout_s"]))
        obj_rc, obj_eq = cmp_files(od_m / "lod0_quads_v01.obj", od_t / "lod0_quads_v01.obj")
        glb_rc, glb_eq = cmp_files(od_m / "lod0_v01.glb", od_t / "lod0_v01.glb")
        doc["squirrel_20000"][skey] = {
            "seed": s,
            "main": rm,
            "tip": rt,
            "cmp_obj_rc": obj_rc,
            "cmp_glb_rc": glb_rc,
            "obj_identical": obj_eq,
            "glb_identical": glb_eq,
        }
        ev.save_json(out_p, doc)
        print(
            f"[T2-squirrel@20000] {skey}: main_rc={rm['exit']} main_glb_nm={rm.get('glb_nm')} ({rm['seconds']}s) | "
            f"tip_rc={rt['exit']} tip_glb_nm={rt.get('glb_nm')} ({rt['seconds']}s) | cmp_obj={obj_rc} cmp_glb={glb_rc}",
            flush=True,
        )
        shutil.rmtree(od_m, ignore_errors=True)
        shutil.rmtree(od_t, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)

    # 2. cleaned buddha 10000 (1 renumbering: seed 42, timeout 1500s)
    bd_cfg = cfg["cleaned_buddha_10000"]
    bd_raw = Path(bd_cfg["raw_path"]).expanduser()
    if not bd_raw.is_file():
        bd_raw = Path(bd_cfg["fallback_path"]).expanduser()
    tmp_b = work / "t2_buddha"
    tmp_b.mkdir(parents=True, exist_ok=True)
    bd_clean = tmp_b / "buddha_clean.glb"
    if not bd_clean.is_file():
        ev.check_load()
        c_rc, _, c_err, c_wall = ev.run_cli(
            tip_cli,
            ["clean", str(bd_raw), "-o", str(bd_clean), "--params", bd_cfg["clean_params"]],
            timeout_s=900,
        )
        print(f"[T2-buddha-clean] rc={c_rc} ({c_wall:.1f}s)", flush=True)
        if c_rc != 0:
            raise RuntimeError(f"buddha clean failed rc={c_rc}: {c_err}")
    Vb, Fb = ev.load_raw_exact_dedup(bd_clean)
    for s in bd_cfg["renumbering_seeds"]:
        skey = f"s{s}"
        if skey in doc["cleaned_buddha_10000"]:
            continue
        Vp, Fp = ev.permute_mesh(Vb, Fb, int(s))
        ply = tmp_b / f"perm_{s}.ply"
        ev.write_ascii_ply_f64(ply, Vp, Fp)
        od_t = tmp_b / "out_tip"
        od_m = tmp_b / "out_main"
        ev.check_load()
        rt = run_quad_once(tip_cli, ply, od_t, 10000, allow_open=False, timeout_s=int(bd_cfg["timeout_s"]))
        print(
            f"[T2-buddha@10000] {skey} tip: rc={rt['exit']} glb_nm={rt.get('glb_nm')} ({rt['seconds']}s)",
            flush=True,
        )
        ev.check_load()
        rm = run_quad_once(main_cli, ply, od_m, 10000, allow_open=False, timeout_s=int(bd_cfg["timeout_s"]))
        print(
            f"[T2-buddha@10000] {skey} main: rc={rm['exit']} glb_nm={rm.get('glb_nm')} ({rm['seconds']}s)",
            flush=True,
        )
        obj_rc, obj_eq = cmp_files(od_m / "lod0_quads_v01.obj", od_t / "lod0_quads_v01.obj")
        glb_rc, glb_eq = cmp_files(od_m / "lod0_v01.glb", od_t / "lod0_v01.glb")
        doc["cleaned_buddha_10000"][skey] = {
            "seed": s,
            "main": rm,
            "tip": rt,
            "cmp_obj_rc": obj_rc,
            "cmp_glb_rc": glb_rc,
            "obj_identical": obj_eq,
            "glb_identical": glb_eq,
        }
        ev.save_json(out_p, doc)
        shutil.rmtree(od_m, ignore_errors=True)
        shutil.rmtree(od_t, ignore_errors=True)
    shutil.rmtree(tmp_b, ignore_errors=True)
    return 0


def cmd_target4(args: argparse.Namespace) -> int:
    cells = json.loads(PREREG_Q7FV.read_text(encoding="utf-8"))["switch_targets_3"]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    doc: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"cells": {}}
    q7bv_cli = Path(args.q7bv_cli)
    tip_cli = Path(args.tip_cli)

    for item in cells:
        mid = item["id"]
        b = int(item["budget"])
        s = int(item["seed"])
        allow_open = bool(item["allow_open"])
        ckey = f"{mid}@{b}/s{s}"
        if ckey in doc["cells"]:
            continue
        ev.check_load()
        src = Path(item["path"]).expanduser()
        V, F = ev.load_raw_exact_dedup(src)
        Vp, Fp = ev.permute_mesh(V, F, s)
        tmp = work / "t4_switch"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        ply = tmp / f"perm_{s}.ply"
        ev.write_ascii_ply_f64(ply, Vp, Fp)

        od_bv = tmp / "out_q7bv"
        od_sw = tmp / "out_tip_switch"
        od_df = tmp / "out_tip_default"

        r_bv = run_quad_once(q7bv_cli, ply, od_bv, b, allow_open=allow_open)
        r_sw = run_quad_once(tip_cli, ply, od_sw, b, allow_open=allow_open, extra_params=SWITCH_JSON)
        r_df = run_quad_once(tip_cli, ply, od_df, b, allow_open=allow_open)

        obj_rc, obj_eq = cmp_files(od_bv / "lod0_quads_v01.obj", od_sw / "lod0_quads_v01.obj")
        glb_rc, glb_eq = cmp_files(od_bv / "lod0_v01.glb", od_sw / "lod0_v01.glb")
        _, sw_differs_from_def = cmp_files(od_df / "lod0_quads_v01.obj", od_sw / "lod0_quads_v01.obj")

        doc["cells"][ckey] = {
            "model": mid,
            "budget": b,
            "seed": s,
            "allow_open": allow_open,
            "q7bv_default": r_bv,
            "tip_switch_on": r_sw,
            "tip_default_off": r_df,
            "cmp_q7bv_vs_switch_obj_rc": obj_rc,
            "cmp_q7bv_vs_switch_glb_rc": glb_rc,
            "q7bv_vs_switch_obj_identical": obj_eq,
            "q7bv_vs_switch_glb_identical": glb_eq,
            "switch_differs_from_default": not sw_differs_from_def,
        }
        ev.save_json(out_p, doc)
        print(
            f"[T4-switch] {ckey}: q7bv_rc={r_bv['exit']} sw_rc={r_sw['exit']} "
            f"cmp_obj={obj_rc} cmp_glb={glb_rc} differs_from_default={not sw_differs_from_def}",
            flush=True,
        )
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="sub", required=True)

    p_g = sub.add_parser("golden")
    p_g.add_argument("--main-rev", default="ce2d1b0c")
    p_g.add_argument("--q7bv-rev", default="46e9e692")
    p_g.add_argument("--out", required=True)
    p_g.set_defaults(fn=cmd_golden)

    p_1 = sub.add_parser("target1")
    p_1.add_argument("--main-cli", required=True)
    p_1.add_argument("--tip-cli", required=True)
    p_1.add_argument("--work", required=True)
    p_1.add_argument("--out", required=True)
    p_1.set_defaults(fn=cmd_target1)

    p_2 = sub.add_parser("target2")
    p_2.add_argument("--main-cli", required=True)
    p_2.add_argument("--tip-cli", required=True)
    p_2.add_argument("--work", required=True)
    p_2.add_argument("--out", required=True)
    p_2.set_defaults(fn=cmd_target2)

    p_4 = sub.add_parser("target4")
    p_4.add_argument("--q7bv-cli", required=True)
    p_4.add_argument("--tip-cli", required=True)
    p_4.add_argument("--work", required=True)
    p_4.add_argument("--out", required=True)
    p_4.set_defaults(fn=cmd_target4)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    raise SystemExit(main())
