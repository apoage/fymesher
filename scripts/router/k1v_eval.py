#!/usr/bin/env python3
"""FYM-K1v second-model validation driver (30 fresh pre-registered models + attacks + identity + 2M timing).

    python3 scripts/router/k1v_eval.py eval30  --main-bin CLI --main-route PATH --k1v-bin CLI --k1v-route PATH
                                               --fixtures DIR --work DIR --out OUT.json
    python3 scripts/router/k1v_eval.py attacks --main-bin CLI --main-recipes-dir DIR --k1v-bin CLI
                                               --fixtures DIR --work DIR --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import k1v_fixtures as kfx  # noqa: E402
import route  # noqa: E402

BENCH = Path.home() / ".cache" / "fymesher-bench"


def sha256(p: Path | None) -> str | None:
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cli(bin_: str, *args: str, timeout: int = 900, env_extra: dict[str, str] | None = None
            ) -> tuple[int, str, str, float]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    p = subprocess.run(
        ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", bin_, *map(str, args)],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env,
    )
    return p.returncode, p.stdout, p.stderr, round(time.monotonic() - t0, 4)


def run_route(py_script: Path, bin_: str, mesh: Path, budget: int, out_dir: Path, *extra: str,
              timeout: int = 1800, env_extra: dict[str, str] | None = None) -> tuple[int, str, str, float]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    p = subprocess.run(
        ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=8000000000:12000000000",
         sys.executable, str(py_script), "--in", str(mesh), "--budget", str(budget),
         "--out", str(out_dir), "--want", "tris", "--fymesher", bin_, *map(str, extra)],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env,
    )
    return p.returncode, p.stdout, p.stderr, round(time.monotonic() - t0, 4)


def diag_mesh(k1v_bin: str, mesh: Path | None) -> dict:
    if mesh is None or not mesh.is_file():
        return {"ok": False}
    rc, so, se, dt = run_cli(k1v_bin, "diagnose", str(mesh))
    if rc != 0:
        return {"ok": False, "rc": rc, "err": se.strip()[-200:]}
    d = json.loads(so)
    rs = d.get("route_signals") or {}
    ws = (d.get("verdict") or {}).get("watertight_summary") or {}
    return {
        "ok": True,
        "seconds": dt,
        "faces": ws.get("faces"),
        "components": ws.get("components"),
        "boundary_edges": ws.get("boundary_edges"),
        "nonmanifold_edges": ws.get("nonmanifold_edges"),
        "watertight": bool((d.get("verdict") or {}).get("watertight")),
        "inner_parts": rs.get("inner_parts"),
        "inner_part_components": rs.get("inner_part_components"),
        "inner_part_volume": rs.get("inner_part_volume"),
        "double_shell_area_share": rs.get("double_shell_area_share"),
        "cavities": rs.get("cavities"),
        "gen_shell_rule": bool(
            (rs.get("double_shell_area_share") or 0.0) >= 0.5 or (rs.get("cavities") or 0) >= 3
        ),
    }


def routed_file(out_dir: Path) -> Path | None:
    hits = sorted(out_dir.glob("routed.*"))
    return hits[0] if hits else None


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def save_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def phase_eval30(a: argparse.Namespace) -> int:
    fx = Path(a.fixtures).resolve()
    kfx.build_fixtures(fx, BENCH)
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out_p = Path(a.out).resolve()
    res = load_json(out_p)
    rows = res.setdefault("rows", {})

    assert len(kfx.ALL_30) == 30
    for idx, (mid, kind) in enumerate(kfx.ALL_30, 1):
        if mid in rows and rows[mid].get("done"):
            continue
        mp = kfx.resolve_k1v(mid, BENCH, fx)
        assert mp is not None and mp.is_file(), f"missing model {mid}"
        din = diag_mesh(a.k1v_bin, mp)
        assert din["ok"], f"diagnose failed on {mid}: {din}"
        faces_in = int(din["faces"])
        budget = max(4, min(5000, faces_in // 4))
        mw = work / mid
        mw.mkdir(parents=True, exist_ok=True)

        # 1. Default clean: MAIN vs K1V vs K1V+drop
        c_main = mw / "clean_main.glb"
        c_k1v = mw / "clean_k1v.glb"
        c_drop = mw / "clean_k1v_drop.glb"
        rep_k1v = mw / "clean_k1v_rep.json"
        rc_cm, _, se_cm, t_cm = run_cli(a.main_bin, "clean", str(mp), "-o", str(c_main), "--allow-open")
        rc_ck, _, se_ck, t_ck = run_cli(a.k1v_bin, "clean", str(mp), "-o", str(c_k1v), "--report", str(rep_k1v), "--allow-open")
        rc_cd, _, se_cd, t_cd = run_cli(
            a.k1v_bin, "clean", str(mp), "-o", str(c_drop), "--params", '{"inner_parts":"drop"}', "--allow-open"
        )
        dcm = diag_mesh(a.k1v_bin, c_main) if c_main.is_file() else {"ok": False}
        dck = diag_mesh(a.k1v_bin, c_k1v) if c_k1v.is_file() else {"ok": False}
        rep_doc = load_json(rep_k1v)

        # 2. Default route: MAIN vs K1V
        rm_dir = mw / "route_main"
        rk_dir = mw / "route_k1v"
        rc_rm, _, se_rm, t_rm = run_route(Path(a.main_route), a.main_bin, mp, budget, rm_dir)
        rc_rk, _, se_rk, t_rk = run_route(Path(a.k1v_route), a.k1v_bin, mp, budget, rk_dir)
        rm_mesh = routed_file(rm_dir) if rc_rm == 0 else None
        rk_mesh = routed_file(rk_dir) if rc_rk == 0 else None
        drm = diag_mesh(a.k1v_bin, rm_mesh)
        drk = diag_mesh(a.k1v_bin, rk_mesh)
        rm_doc = load_json(rm_dir / "route.json")
        rk_doc = load_json(rk_dir / "route.json")

        v_in = float(din.get("inner_part_volume") or 0.0)
        n_in = int(din.get("inner_parts") or 0)

        def vol_share(dout: dict) -> float | None:
            if not dout.get("ok"):
                return None
            if n_in == 0:
                return 1.0
            if v_in > 0:
                return round(min(1.0, float(dout.get("inner_part_volume") or 0.0) / v_in), 6)
            return round(min(1.0, float(dout.get("inner_parts") or 0) / n_in), 6)

        mv_m = ((rm_doc.get("winner") or {}).get("mean_vis")) if rc_rm == 0 else None
        mv_k = ((rk_doc.get("winner") or {}).get("mean_vis")) if rc_rk == 0 else None
        db = None
        if isinstance(mv_m, (int, float)) and isinstance(mv_k, (int, float)) and mv_m > 0 and mv_k > 0:
            db = round(20.0 * math.log10(mv_k / mv_m), 4)

        row = {
            "done": True,
            "id": mid,
            "kind": kind,
            "path": str(mp),
            "budget": budget,
            "input": din,
            "clean": {
                "main_rc": rc_cm, "k1v_rc": rc_ck, "drop_rc": rc_cd,
                "main_s": t_cm, "k1v_s": t_ck, "drop_s": t_cd,
                "main_sha": sha256(c_main), "k1v_sha": sha256(c_k1v), "drop_sha": sha256(c_drop),
                "k1v_eq_main": sha256(c_k1v) == sha256(c_main) and sha256(c_main) is not None,
                "drop_eq_main": sha256(c_drop) == sha256(c_main) and sha256(c_main) is not None,
                "main_vol_share": vol_share(dcm),
                "k1v_vol_share": vol_share(dck),
                "main_out": dcm,
                "k1v_out": dck,
                "inner_parts_kept_rep": rep_doc.get("inner_parts_kept"),
            },
            "route": {
                "main_rc": rc_rm, "k1v_rc": rc_rk,
                "main_s": t_rm, "k1v_s": t_rk,
                "main_winner": (rm_doc.get("winner") or {}).get("arm"),
                "k1v_winner": (rk_doc.get("winner") or {}).get("arm"),
                "k1v_outcome": (rk_doc.get("inner_parts") or {}).get("outcome"),
                "k1v_ip_seconds": (rk_doc.get("inner_parts") or {}).get("seconds"),
                "main_tris_out": (rm_doc.get("winner") or {}).get("tris_out"),
                "k1v_tris_out": (rk_doc.get("winner") or {}).get("tris_out"),
                "k1v_budget_met": (
                    ((rk_doc.get("winner") or {}).get("tris_out") or 0) <= int(math.floor(budget * 1.02 + 1e-9))
                ) if rc_rk == 0 else None,
                "main_sha": sha256(rm_mesh), "k1v_sha": sha256(rk_mesh),
                "k1v_eq_main": (sha256(rk_mesh) == sha256(rm_mesh)) if (rc_rm == 0 and rc_rk == 0) else None,
                "main_vol_share": vol_share(drm),
                "k1v_vol_share": vol_share(drk),
                "db_vs_main": db,
                "main_out": drm,
                "k1v_out": drk,
            },
        }
        rows[mid] = row
        save_json(out_p, res)
        print(f"[{idx:2d}/30] {mid:36s} ({kind:10s}) in_inner={n_in} gen_rule={din['gen_shell_rule']} | "
              f"route rc {rc_rm}->{rc_rk} share {row['route']['main_vol_share']}->{row['route']['k1v_vol_share']} | "
              f"clean share {row['clean']['main_vol_share']}->{row['clean']['k1v_vol_share']} drop==main:{row['clean']['drop_eq_main']}",
              flush=True)

    # Summarize
    all_rows = [rows[m] for m, _ in kfx.ALL_30]
    delib = [r for r in all_rows if r["kind"] == "deliberate"]
    gen = [r for r in all_rows if r["kind"] == "generated"]
    single = [r for r in all_rows if r["kind"] == "single_body"]
    no_inner = [r for r in all_rows if (r["input"].get("inner_parts") or 0) == 0]

    res["summary"] = {
        "n_total": len(all_rows),
        "deliberate": {
            "n": len(delib),
            "with_inner_parts": sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1),
            "route_kept_ge_09_main": sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1 and (r["route"]["main_vol_share"] or 0.0) >= 0.9),
            "route_kept_ge_09_k1v": sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1 and (r["route"]["k1v_vol_share"] or 0.0) >= 0.9),
            "route_mean_vol_share_main": round(sum((r["route"]["main_vol_share"] or 0.0) for r in delib if (r["input"].get("inner_parts") or 0) >= 1) / max(1, sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1)), 4),
            "route_mean_vol_share_k1v": round(sum((r["route"]["k1v_vol_share"] or 0.0) for r in delib if (r["input"].get("inner_parts") or 0) >= 1) / max(1, sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1)), 4),
            "clean_kept_ge_09_main": sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1 and (r["clean"]["main_vol_share"] or 0.0) >= 0.9),
            "clean_kept_ge_09_k1v": sum(1 for r in delib if (r["input"].get("inner_parts") or 0) >= 1 and (r["clean"]["k1v_vol_share"] or 0.0) >= 0.9),
            "route_no_cand_main": sum(1 for r in delib if r["route"]["main_rc"] != 0),
            "route_no_cand_k1v": sum(1 for r in delib if r["route"]["k1v_rc"] != 0),
            "gen_shell_false_positives_all_delib": [r["id"] for r in delib if r["input"]["gen_shell_rule"]],
            "gen_shell_false_positives_single": [r["id"] for r in single if r["input"]["gen_shell_rule"]],
        },
        "generated": {
            "n": len(gen),
            "with_nested_inner_parts": [r["id"] for r in gen if (r["input"].get("inner_parts") or 0) >= 1],
            "gen_shell_fired": [r["id"] for r in gen if r["input"]["gen_shell_rule"]],
            "gen_shell_false_negatives_all_gen": [r["id"] for r in gen if not r["input"]["gen_shell_rule"]],
            "gen_shell_false_negatives_with_inner": [r["id"] for r in gen if (r["input"].get("inner_parts") or 0) >= 1 and not r["input"]["gen_shell_rule"]],
        },
        "invariants": {
            "route_budget_missed_k1v": [r["id"] for r in all_rows if r["route"]["k1v_rc"] == 0 and not r["route"]["k1v_budget_met"]],
            "route_watertight_worse": [r["id"] for r in all_rows if r["route"]["main_out"].get("watertight") and not r["route"]["k1v_out"].get("watertight")],
            "clean_watertight_worse": [r["id"] for r in all_rows if r["clean"]["main_out"].get("watertight") and not r["clean"]["k1v_out"].get("watertight")],
            "no_inner_n": len(no_inner),
            "no_inner_clean_byte_identical": sum(1 for r in no_inner if r["clean"]["k1v_eq_main"]),
            "no_inner_route_ok_both": sum(1 for r in no_inner if r["route"]["main_rc"] == 0 and r["route"]["k1v_rc"] == 0),
            "no_inner_route_byte_identical": sum(1 for r in no_inner if r["route"]["k1v_eq_main"] is True),
            "no_inner_route_differ": [r["id"] for r in no_inner if r["route"]["k1v_eq_main"] is False],
            "clean_drop_eq_main_count": sum(1 for r in all_rows if r["clean"]["drop_eq_main"]),
        },
    }
    save_json(out_p, res)
    print("SUMMARY:", json.dumps(res["summary"], indent=1))
    return 0


def phase_attacks(a: argparse.Namespace) -> int:
    fx = Path(a.fixtures).resolve()
    kfx.build_fixtures(fx, BENCH)
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    lamp = fx / "k1v-pendant-lamp-bulb.obj"
    teapot = kfx.resolve_k1v("gso-threshold-porcelain-teapot-white", BENCH, fx)
    assert teapot is not None

    # 1. Contradicting / invalid inputs -> exit 2
    contra = []
    for bad in ('{"inner_parts":"drop","keep_inner_parts":true}',
                '{"inner_parts":"keep","keep_inner_parts":false}',
                '{"inner_parts":"remove"}'):
        rc, _, se, _ = run_cli(a.k1v_bin, "clean", str(lamp), "-o", str(work / "bad_c.glb"), "--params", bad)
        contra.append({"tool": "clean", "input": bad, "rc": rc, "err": se.strip().splitlines()[-1] if se.strip() else ""})
    for extra in (("--inner-parts", "drop", "--keep-inner-parts", "on"),
                  ("--inner-parts", "keep", "--keep-inner-parts", "off"),
                  ("--inner-parts", "remove")):
        rc, _, se, _ = run_route(REPO / "scripts/router/route.py", a.k1v_bin, lamp, 500, work / "bad_r", *extra)
        contra.append({"tool": "route.py", "input": " ".join(extra), "rc": rc, "err": se.strip().splitlines()[-1] if se.strip() else ""})
    for bad_lod in ("remove", "keep,drop", "drop-from:0", "drop-from:5"):
        p = subprocess.run(
            ["timeout", "-s", "KILL", "60", sys.executable, str(REPO / "scripts/lod/make_lods.py"),
             "--in", str(fx / "k1v-textured-lamp-bulb.glb"), "--out", str(work / "bad_l"),
             "--lods", "50,25,10,4", "--inner-parts", bad_lod, "--fymesher", a.k1v_bin],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        contra.append({"tool": "make_lods.py", "input": bad_lod, "rc": p.returncode, "err": p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""})
    out["contradictions"] = contra

    # 2. 6 recipes setting `"inner_parts": "drop"` vs main CLI + main recipe (incl. recipes/attrs/*.json WITH --attributes!)
    mrec_dir = Path(a.main_recipes_dir).resolve()
    lantern_glb = BENCH / "raw" / "khr-lantern" / "Lantern.glb"
    sedan_glb = BENCH / "raw" / "khr-toy-car" / "ToyCar.glb"
    housing_obj = fx / "k1v-housing-core-9bolts.obj"
    wheel_gen = BENCH / "synthetic" / "meshes" / "wheel_02__gen.glb"
    ds_gen = BENCH / "synthetic" / "meshes" / "crate_01__gen.glb"
    rec_cases = [
        ("recipes/attrs/game_multipart_attrs.json", lantern_glb, True, "out.glb"),
        ("recipes/attrs/game_outer_skin_attrs.json", lantern_glb, True, "out.glb"),
        ("recipes/attrs/game_outer_skin_crumbs_first_attrs.json", lantern_glb, True, "out.glb"),
        ("recipes/longshot/l24_clean_drop_hidden_qem.json", housing_obj, False, "out.glb"),
        ("recipes/gallery/generated_consolidate.json", wheel_gen, False, "consolidated.glb"),
        ("recipes/gallery/generated_consolidate_decimate.json", wheel_gen, False, "out.glb"),
        ("recipes/gallery/generated_consolidate_quad.json", wheel_gen, False, "consolidated.glb"),
        ("recipes/gallery/generated_consolidate_quad_noise.json", wheel_gen, False, "quad/lod0_v01.glb"),
    ]
    rec_rows = []
    for idx, (rel, inp_m, use_attrs, out_file) in enumerate(rec_cases):
        om = work / f"rec_main_{idx}"
        ok = work / f"rec_k1v_{idx}"
        for d in (om, ok):
            if d.exists():
                shutil.rmtree(d)
        extra = ("--attributes",) if use_attrs else ()
        rc_m, _, se_m, _ = run_cli(a.main_bin, "run", str(mrec_dir / rel), str(inp_m), "-o", str(om), *extra)
        rc_k, _, se_k, _ = run_cli(a.k1v_bin, "run", str(REPO / rel), str(inp_m), "-o", str(ok), *extra)
        fm, fk = om / out_file, ok / out_file
        if not fm.is_file():
            hits = sorted(om.glob("*.glb")) + sorted(om.glob("*.obj"))
            if hits:
                fm, fk = hits[0], ok / hits[0].name
        rec_rows.append({
            "recipe": rel, "input": inp_m.name, "attributes": use_attrs,
            "main_rc": rc_m, "k1v_rc": rc_k,
            "file": fm.name,
            "byte_identical": rc_m == 0 and rc_k == 0 and fm.is_file() and fk.is_file() and sha256(fm) == sha256(fk),
            "sha": sha256(fk),
            "err": (se_m or se_k).strip()[-200:] if (rc_m != 0 or rc_k != 0) else "",
        })
    out["recipe_drop_identity_6"] = rec_rows

    # 3. Fallback order when every candidate loses all inner parts (napier deltic engine at budget 5000, + engine-block at tight budget)
    napier = BENCH / "converted" / "t10k-134705-napier-deltic-engine.obj"
    fb_dir = work / "fallback_napier"
    rc_fb, _, se_fb, _ = run_route(REPO / "scripts/router/route.py", a.k1v_bin, napier, 3539, fb_dir)
    fb_doc = load_json(fb_dir / "route.json")
    out["fallback_every_candidate_loses"] = {
        "model": "t10k-134705-napier-deltic-engine",
        "rc": rc_fb,
        "status": fb_doc.get("status"),
        "winner": (fb_doc.get("winner") or {}).get("arm"),
        "outcome": (fb_doc.get("inner_parts") or {}).get("outcome"),
        "fallback": (fb_doc.get("inner_parts") or {}).get("fallback"),
        "stderr_warning": "warning: every guard-passing candidate" in se_fb,
    }

    # 4. Router `low_poly` purpose drops inner parts by design
    lp_dir = work / "low_poly_lamp"
    rc_lp, _, _, _ = run_route(REPO / "scripts/router/route.py", a.k1v_bin, lamp, 500, lp_dir, "--purpose", "low_poly")
    lp_doc = load_json(lp_dir / "route.json")
    lp_out = diag_mesh(a.k1v_bin, routed_file(lp_dir))
    out["low_poly_purpose_drops"] = {
        "rc": rc_lp,
        "winner": (lp_doc.get("winner") or {}).get("arm"),
        "policy": (lp_doc.get("inner_parts") or {}).get("policy"),
        "source": (lp_doc.get("inner_parts") or {}).get("source"),
        "outcome": (lp_doc.get("inner_parts") or {}).get("outcome"),
        "interior_dropped_by_design": (lp_doc.get("inner_parts") or {}).get("interior_dropped_by_design"),
        "output_inner_parts": lp_out.get("inner_parts"),
    }

    # 5. Determinism 1 / 4 / 16 threads on 4 models (clean + route)
    det_models = [
        ("k1v-pendant-lamp-bulb", lamp, 600),
        ("k1v-housing-core-9bolts", housing_obj, 800),
        ("kenney-kart-ooli", fx / "kenney-kart-ooli.glb", 676),
        ("crate_01__gen", ds_gen, 2000),
    ]
    det_rows = []
    for mid, mp, bgt in det_models:
        c_shas, r_shas = {}, {}
        for th in (1, 4, 16):
            env_t = {"RAYON_NUM_THREADS": str(th)}
            co = work / f"det_c_{mid}_{th}.glb"
            if co.exists():
                co.unlink()
            rc_c, _, _, _ = run_cli(a.k1v_bin, "clean", str(mp), "-o", str(co), "--allow-open", env_extra=env_t)
            c_shas[str(th)] = sha256(co) if rc_c == 0 else f"rc={rc_c}"
            ro = work / f"det_r_{mid}_{th}"
            rc_r, _, _, _ = run_route(REPO / "scripts/router/route.py", a.k1v_bin, mp, bgt, ro, env_extra=env_t)
            r_shas[str(th)] = sha256(routed_file(ro)) if rc_r == 0 else f"rc={rc_r}"
        det_rows.append({
            "id": mid,
            "clean_equal_1_4_16": len(set(c_shas.values())) == 1,
            "route_equal_1_4_16": len(set(r_shas.values())) == 1,
            "clean_sha": c_shas["4"],
            "route_sha": r_shas["4"],
        })
    out["determinism_1_4_16_threads"] = det_rows

    # 6. 2 M-face input: seconds added by the inner-parts check in clean and per route
    m2_path = work / "lamp_2m.glb"
    kfx.write_2m_lamp_glb(m2_path)
    d2m = diag_mesh(a.k1v_bin, m2_path)
    c2_keep = work / "c2m_keep.glb"
    c2_drop = work / "c2m_drop.glb"
    c2_rep = work / "c2m_rep.json"
    for p in (c2_keep, c2_drop, c2_rep):
        if p.exists():
            p.unlink()
    rc_2k, _, _, t_2k = run_cli(a.k1v_bin, "clean", str(m2_path), "-o", str(c2_keep), "--report", str(c2_rep))
    rc_2d, _, _, t_2d = run_cli(a.k1v_bin, "clean", str(m2_path), "-o", str(c2_drop), "--params", '{"inner_parts":"drop"}')
    c2_rep_doc = load_json(c2_rep)
    r2_keep = work / "r2m_keep"
    r2_drop = work / "r2m_drop"
    rc_r2k, _, _, t_r2k = run_route(REPO / "scripts/router/route.py", a.k1v_bin, m2_path, 50000, r2_keep)
    rc_r2d, _, _, t_r2d = run_route(REPO / "scripts/router/route.py", a.k1v_bin, m2_path, 50000, r2_drop, "--inner-parts", "drop")
    r2k_doc = load_json(r2_keep / "route.json")
    out["timing_2m_faces"] = {
        "faces_in": d2m.get("faces"),
        "clean_keep_rc": rc_2k, "clean_drop_rc": rc_2d,
        "clean_keep_wall_s": t_2k, "clean_drop_wall_s": t_2d,
        "clean_set_aside_check_s": (c2_rep_doc.get("inner_parts_kept") or {}).get("seconds"),
        "route_keep_rc": rc_r2k, "route_drop_rc": rc_r2d,
        "route_keep_wall_s": t_r2k, "route_drop_wall_s": t_r2d,
        "route_inner_parts_check_s": (r2k_doc.get("inner_parts") or {}).get("seconds"),
    }

    # 7. Item 6: 14 default invocations of OTHER commands byte-identical to main
    other_dir = work / "other14"
    if other_dir.exists():
        shutil.rmtree(other_dir)
    other_dir.mkdir(parents=True)
    bat = fx / "kenney-bathtub.obj"
    # Pre-create a second mesh for dist / score / bench-score
    bat_dec_ref = other_dir / "bat_ref_dec.glb"
    run_cli(a.main_bin, "decimate", str(bat), "-o", str(bat_dec_ref), "--target-faces", "200")

    def strip_volatile(d):
        if isinstance(d, dict):
            return {
                k: strip_volatile(v)
                for k, v in d.items()
                if k not in ("seconds", "seconds_total", "load_seconds", "peak_rss_mb", "output", "input",
                             "mesh", "reference", "candidate", "out_dir", "dir", "report_path")
                and not k.endswith("_seconds")
            }
        if isinstance(d, list):
            return [strip_volatile(x) for x in d]
        return d

    other_specs = [
        ("info", ("info", str(bat)), None),
        ("decimate", ("decimate", str(bat), "--target-faces", "300", "-o", "{OUT}/dec.glb"), "dec.glb"),
        ("decimate_teapot", ("decimate", str(teapot), "--target-faces", "2000", "-o", "{OUT}/dec_t.glb"), "dec_t.glb"),
        ("remesh", ("remesh", str(lamp), "--target-faces", "800", "-o", "{OUT}/rem.glb"), "rem.glb"),
        ("voxel", ("voxel", str(bat), "--faces", "400", "-o", "{OUT}/vox.glb"), "vox.glb"),
        ("voxel_lods", ("voxel", str(bat), "--budgets", "400,200", "-o", "{OUT}/vox_lods"), "vox_lods/lod0.glb"),
        ("uv", ("uv", str(bat), "-o", "{OUT}/uv.glb"), "uv.glb"),
        ("quad", ("quad", str(bat), "--budgets", "300", "--out", "{OUT}/quad"), "quad/lod0_quads_v01.obj"),
        ("features", ("features", str(bat)), None),
        ("visibility", ("visibility", str(bat)), None),
        ("dist", ("dist", str(bat), str(bat_dec_ref)), None),
        ("bench-score", ("bench-score", str(bat), str(bat_dec_ref)), None),
        ("score", ("score", str(bat), str(bat_dec_ref)), None),
        ("mirror-asym", ("mirror-asym", str(bat)), None),
        ("run_builtin_decimate", ("run", "builtin:decimate", str(bat), "-o", "{OUT}/rdec", "--set", "decimate.target_faces=300"), "rdec/out.glb"),
    ]
    other_rows = []
    for name, arg_tpl, rel_out in other_specs:
        dm = other_dir / f"m_{name}"
        dk = other_dir / f"k_{name}"
        dm.mkdir(parents=True, exist_ok=True)
        dk.mkdir(parents=True, exist_ok=True)
        am = [s.replace("{OUT}", str(dm)) for s in arg_tpl]
        ak = [s.replace("{OUT}", str(dk)) for s in arg_tpl]
        rc_m, so_m, se_m, _ = run_cli(a.main_bin, *am)
        rc_k, so_k, se_k, _ = run_cli(a.k1v_bin, *ak)
        if rel_out is not None:
            eq = (rc_m == 0 and rc_k == 0 and sha256(dm / rel_out) == sha256(dk / rel_out) and sha256(dk / rel_out) is not None)
        else:
            eq = (rc_m == 0 and rc_k == 0 and strip_volatile(json.loads(so_m)) == strip_volatile(json.loads(so_k)))
        other_rows.append({"cmd": name, "main_rc": rc_m, "k1v_rc": rc_k, "identical": eq,
                           "err": (se_m or se_k).strip()[-160:] if (rc_m != 0 or rc_k != 0) else ""})
    out["other_commands_identity_15"] = other_rows

    # 8. Item 7 panic reproduction on main vs fix on K1v across all 4 generated_consolidate*.json recipes
    meta = BENCH / "synthetic" / "meshes" / "metaballs_00__gen.glb"
    panic_rows = []
    for rname in ("generated_consolidate.json", "generated_consolidate_decimate.json",
                  "generated_consolidate_quad.json", "generated_consolidate_quad_noise.json"):
        pm_dir = work / f"panic_m_{rname}"
        pk_dir = work / f"panic_k_{rname}"
        for d in (pm_dir, pk_dir):
            if d.exists():
                shutil.rmtree(d)
        rc_m, _, se_m, _ = run_cli(a.main_bin, "run", str(mrec_dir / "recipes/gallery" / rname), str(meta), "-o", str(pm_dir))
        rc_k, _, se_k, _ = run_cli(a.k1v_bin, "run", str(REPO / "recipes/gallery" / rname), str(meta), "-o", str(pk_dir))
        panic_rows.append({
            "recipe": rname,
            "main_rc": rc_m,
            "main_err": se_m.strip().splitlines()[-1] if se_m.strip() else "",
            "k1v_rc": rc_k,
            "k1v_err": se_k.strip().splitlines()[-1] if (rc_k != 0 and se_k.strip()) else "",
        })
    out["panic_metaballs_consolidate_4"] = panic_rows

    save_json(Path(a.out).resolve(), out)
    print("ATTACKS DONE:", json.dumps({
        "contradictions_all_rc2": all(x["rc"] == 2 for x in contra),
        "recipes_6_all_identical": all(x["byte_identical"] for x in rec_rows),
        "fallback_rc": out["fallback_every_candidate_loses"]["rc"],
        "low_poly_outcome": out["low_poly_purpose_drops"]["outcome"],
        "det_4_all_equal": all(x["clean_equal_1_4_16"] and x["route_equal_1_4_16"] for x in det_rows),
        "timing_2m": out["timing_2m_faces"],
        "other_15_identical": sum(1 for x in other_rows if x["identical"]),
        "panic_4_fixed": [(x["recipe"], x["main_rc"], x["k1v_rc"]) for x in panic_rows],
    }, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p30 = sub.add_parser("eval30")
    p30.add_argument("--main-bin", required=True)
    p30.add_argument("--main-route", required=True)
    p30.add_argument("--k1v-bin", required=True)
    p30.add_argument("--k1v-route", required=True)
    p30.add_argument("--fixtures", required=True)
    p30.add_argument("--work", required=True)
    p30.add_argument("--out", required=True)

    pat = sub.add_parser("attacks")
    pat.add_argument("--main-bin", required=True)
    pat.add_argument("--main-recipes-dir", required=True)
    pat.add_argument("--k1v-bin", required=True)
    pat.add_argument("--fixtures", required=True)
    pat.add_argument("--work", required=True)
    pat.add_argument("--out", required=True)

    a = ap.parse_args()
    return phase_eval30(a) if a.cmd == "eval30" else phase_attacks(a)


if __name__ == "__main__":
    sys.exit(main())
