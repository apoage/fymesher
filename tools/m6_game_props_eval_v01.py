#!/usr/bin/env python3
"""M6 game evaluation driver (FYMESHER-M6): calls the project's own tools in ~/game_props/tools/asset_bench/
and ~/game_props/tools/prop_pipeline/bin/ (NEVER copied, ~/game_props stays read-only).

Subcommands (resumable; never overwrites or deletes completed outputs):
  prepare-refs  --root OUT [--prop SHORT]     Convert game VC refs into bench-frame GLB + Z-up NPZ.
  gate          --root OUT --bin FYM [--prop] Run game prim.py gate on all arms + refs, and fymesher dist on refs.
  score         --root OUT [--prop SHORT]     Run the project's fixed sharp scorer (score_fix_v01/score_sharp_v01.py).
  prep-bake     --root OUT [--prop SHORT]     Build Z-up NPZs, run the project's xatlas_uv_v03.py, write bl_sharp_remesh bake job.
  bake-cmd      --root OUT --prop SHORT       Run Blender 5.3 with the project's bl_sharp_remesh.py --mode bake through the job runner.
  measure-cmd   --root OUT --prop SHORT       Write render job + run Blender 5.3 with the project's bl_render_atlas.py through the job runner.
"""
import argparse
import json
import os
import runpy
import subprocess
import sys
import time

import numpy as np

FY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(FY_ROOT, "tools"))
import glb_np  # noqa: E402

GAME_PROPS = os.environ.get("FYMESHER_GAME_PROPS_ROOT") or os.path.expanduser("~/game_props")
KP = os.path.join(GAME_PROPS, "assets_staging/shellclean_env_v03/bin/python")
BLENDER = os.environ.get("KR_BLENDER", os.path.expanduser("~/.local/opt/blender/blender-5.3.0-linux-x64/blender"))
SCORE_FIX_DIR = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_fix_v01/score_v01/scripts_v01")
UNSUB_PROP_GEOM = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/unsub_v01/geom_v01")
UNSUB_BATCH_GEOM = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/unsub_v01/batch_unsub_v01/out/geom")
JUDGE_ITEMS = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/judge_v01/batch_judge_v01/in/items")
XATLAS_TOOL = os.path.join(GAME_PROPS, "tools/prop_pipeline/bin/xatlas_uv_v03.py")
BL_SHARP_REMESH = os.path.join(GAME_PROPS, "tools/asset_bench/blender/bl_sharp_remesh.py")
BL_RENDER_ATLAS = os.path.join(GAME_PROPS, "tools/asset_bench/blender/bl_render_atlas.py")
PRIM_PY = os.path.join(GAME_PROPS, "tools/asset_bench/prim.py")
TOOLS_ASSET_BENCH = os.path.join(GAME_PROPS, "tools/asset_bench")

LOD_TEX_PX = [2048, 1024, 512]  # PRIM_BAKE_v01.md: LOD0=2048, LOD1=1024, LOD2=512

PROPS = {
    "barrel": {
        "id": "oil_barrel",
        "class": "moulded",
        "class_sharp_remesh": "hard",
        "render_class": "prop",
        "budgets": [508, 380, 124],
        "clean_high": os.path.expanduser("~/fymesher/out/m1_v02/barrel/clean_v01.glb"),
        "bench_root": os.path.join(GAME_PROPS, "assets_staging/bench_v01/cache"),
        "s1_cache": os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_v01/cache_v02"),
        "vc_primary_label": "VC_v020",
        "vc_primary_npz": [
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v020_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v020_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v020_rL2.npz"),
        ],
        "vc_alt_label": "VC_v010",
        "vc_alt_npz": [
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v010_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v010_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "oil_barrel_g02/VC_v010_rL2.npz"),
        ],
        "vc_prebaked_glb": [
            os.path.join(JUDGE_ITEMS, "oil_barrel/VC_L0.glb"),
            os.path.join(JUDGE_ITEMS, "oil_barrel/VC_L1.glb"),
            os.path.join(JUDGE_ITEMS, "oil_barrel/VC_L2.glb"),
        ],
    },
    "crate": {
        "id": "wooden_crate",
        "class": "hard",
        "class_sharp_remesh": "hard",
        "render_class": "prop",
        "budgets": [264, 188, 96],
        "clean_high": os.path.expanduser("~/fymesher/out/m1_v02/crate/clean_v01.glb"),
        "bench_root": os.path.join(GAME_PROPS, "assets_staging/bench_v01/cache"),
        "s1_cache": os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_v01/cache_v02"),
        "vc_primary_label": "VC_v020",
        "vc_primary_npz": [
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v020_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v020_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v020_rL2.npz"),
        ],
        "vc_alt_label": "VC_v010",
        "vc_alt_npz": [
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v010_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v010_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "wooden_crate_g02/VC_v010_rL2.npz"),
        ],
        "vc_prebaked_glb": [
            os.path.join(JUDGE_ITEMS, "wooden_crate/VC_L0.glb"),
            os.path.join(JUDGE_ITEMS, "wooden_crate/VC_L1.glb"),
            os.path.join(JUDGE_ITEMS, "wooden_crate/VC_L2.glb"),
        ],
    },
    "cooler": {
        "id": "cooler_box",
        "class": "moulded",
        "class_sharp_remesh": "moulded",
        "render_class": "prop",
        "budgets": [598, 390, 180],
        "clean_high": os.path.expanduser("~/fymesher/out/m1_v02/cooler/clean_v01.glb"),
        "bench_root": os.path.join(GAME_PROPS, "assets_staging/bench_v01/cache"),
        "s1_cache": os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_v01/cache_v02"),
        "vc_primary_label": "VC_v020",
        "vc_primary_npz": [
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v020_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v020_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v020_rL2.npz"),
        ],
        "vc_alt_label": "VC_v010",
        "vc_alt_npz": [
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v010_L0.npz"),
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v010_rL1.npz"),
            os.path.join(UNSUB_PROP_GEOM, "cooler_box_g02/VC_v010_rL2.npz"),
        ],
        "vc_prebaked_glb": [
            os.path.join(JUDGE_ITEMS, "cooler_box/VC_L0.glb"),
            os.path.join(JUDGE_ITEMS, "cooler_box/VC_L1.glb"),
            os.path.join(JUDGE_ITEMS, "cooler_box/VC_L2.glb"),
        ],
    },
    "shotgun": {
        "id": "wpn_boat_shotgun_pump",
        "class": "weapon",
        "class_sharp_remesh": "weapon",
        "render_class": "prop",
        "budgets": [3200, 1600, 500],
        "clean_high": os.path.expanduser("~/fymesher/out/m1_v02/shotgun/clean_v01.glb"),
        "bench_root": os.path.join(GAME_PROPS, "assets_staging/mesh_search_v01/cache"),
        "s1_cache": os.path.expanduser("~/fymesher-wt/m3b/out/m3b_gate_v05/run/score_cache_shotgun"),
        "vc_primary_label": "VC_ladder (0.5%/0.5%/1%)",
        "vc_primary_npz": [
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v005_L0.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v005_rL1.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v010_rL2.npz"),
        ],
        "vc_alt_label": "VC_v020",
        "vc_alt_npz": [
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v020_L0.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v020_rL1.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "wpn_boat_shotgun_pump_g02/VC_v020_rL2.npz"),
        ],
        "vc_prebaked_glb": [
            os.path.join(JUDGE_ITEMS, "wpn_boat_shotgun_pump/VC_L0.glb"),
            os.path.join(JUDGE_ITEMS, "wpn_boat_shotgun_pump/VC_L1.glb"),
            os.path.join(JUDGE_ITEMS, "wpn_boat_shotgun_pump/VC_L2.glb"),
        ],
    },
    "shambler": {
        "id": "shambler",
        "class": "character",
        "class_sharp_remesh": "character",
        "render_class": "character",
        "budgets": [5000, 2000, 1000],
        "clean_high": os.path.expanduser("~/fymesher-wt/m4/out/m4_v01/shambler_clean_light/clean_v01.glb"),
        "bench_root": os.path.join(GAME_PROPS, "assets_staging/mesh_search_v01/cache"),
        "s1_cache": os.path.expanduser("~/fymesher-wt/m4/out/m4_gate_v03/run/score_cache_shambler"),
        "vc_primary_label": "VC_ladder (0.5%/0.5%/1%)",
        "vc_primary_npz": [
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v005_L0.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v005_rL1.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v010_rL2.npz"),
        ],
        "vc_alt_label": "VC_v020",
        "vc_alt_npz": [
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v020_L0.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v020_rL1.npz"),
            os.path.join(UNSUB_BATCH_GEOM, "shambler_g02/VC_v020_rL2.npz"),
        ],
        "vc_prebaked_glb": [
            os.path.join(JUDGE_ITEMS, "shambler/VC_L0.glb"),
            os.path.join(JUDGE_ITEMS, "shambler/VC_L1.glb"),
            os.path.join(JUDGE_ITEMS, "shambler/VC_L2.glb"),
        ],
    },
}

FY_ARMS = ("tri_iso", "tri_qem", "quad_a", "quad_guides", "route_b_lod0")


def frame_of(prop_cfg):
    p = os.path.join(prop_cfg["bench_root"], prop_cfg["id"], "bakeref_v01.json")
    return json.load(open(p, encoding="utf-8"))["frame"], p


def zup_to_yup(V):
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1)


def yup_to_zup(V):
    return np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)


def high_glb_to_bench_yup(glb_path, frame):
    V, F = glb_np.load(glb_path)
    V2 = (V - np.asarray(frame["offset"], dtype=np.float64)) * float(frame["scale"])
    return V2, F


def obj_high_to_bench_yup(in_obj, out_obj, frame):
    off = np.asarray(frame["offset"], dtype=np.float64)
    sc = float(frame["scale"])
    with open(in_obj, encoding="utf-8") as fi, open(out_obj, "w", encoding="utf-8") as fo:
        for line in fi:
            if line.startswith("v "):
                pts = [float(x) for x in line.split()[1:4]]
                v = (np.asarray(pts) - off) * sc
                fo.write("v %.9g %.9g %.9g\n" % (v[0], v[1], v[2]))
            else:
                fo.write(line)


def discover_items(root, short):
    """Return ordered list of item dicts for a prop: fymesher arms + game VC refs.
    Each dict: {key, arm, lod, high_glb (or None for refs), bench_glb, zup_npz, quad_obj_high (opt)}."""
    cfg = PROPS[short]
    gdir = os.path.join(root, "geo", short)
    rdir = os.path.join(root, "refs", short)
    bdir = os.path.join(root, "bench_glb", short)
    items = []
    for arm in FY_ARMS:
        adir = os.path.join(gdir, arm)
        if arm == "route_b_lod0":
            raw_glb = os.path.join(adir, "raw/lod0_v01.glb")
            if os.path.isfile(raw_glb):
                raw_obj = os.path.join(adir, "raw/lod0_quads_v01.obj")
                items.append({
                    "key": "fy_route_b_raw_L0",
                    "arm": "route_b_lod0",
                    "lod": 0,
                    "high_glb": raw_glb,
                    "bench_glb": os.path.join(bdir, "fy_route_b_raw_L0.glb"),
                    "zup_npz": os.path.join(root, "bake_in", short, "fy_route_b_raw_L0.npz"),
                    "quad_obj_high": raw_obj if os.path.isfile(raw_obj) else None,
                    "is_ref": False,
                })
            continue
        for L in range(3):
            g = os.path.join(adir, "lod%d_v01.glb" % L)
            if not os.path.isfile(g):
                continue
            qobj = os.path.join(adir, "lod%d_quads_v01.obj" % L)
            items.append({
                "key": "fy_%s_L%d" % (arm, L),
                "arm": arm,
                "lod": L,
                "high_glb": g,
                "bench_glb": os.path.join(bdir, "fy_%s_L%d.glb" % (arm, L)),
                "zup_npz": os.path.join(root, "bake_in", short, "fy_%s_L%d.npz" % (arm, L)),
                "quad_obj_high": qobj if os.path.isfile(qobj) else None,
                "is_ref": False,
            })
    for arm, npz_list in (("ref_vc", cfg["vc_primary_npz"]), ("ref_vc_alt", cfg["vc_alt_npz"])):
        for L, src_npz in enumerate(npz_list):
            if not os.path.isfile(src_npz):
                continue
            items.append({
                "key": "%s_L%d" % (arm, L),
                "arm": arm,
                "lod": L,
                "high_glb": None,
                "bench_glb": os.path.join(rdir, "%s_L%d.glb" % (arm, L)),
                "zup_npz": src_npz,
                "quad_obj_high": None,
                "is_ref": True,
            })
    return items


def selected_props(arg_prop):
    if arg_prop:
        if arg_prop not in PROPS:
            raise SystemExit("unknown prop %s (known: %s)" % (arg_prop, ", ".join(PROPS)))
        return [arg_prop]
    return list(PROPS.keys())


def cmd_prepare_refs(args):
    for short in selected_props(args.prop):
        cfg = PROPS[short]
        frame, _ = frame_of(cfg)
        rdir = os.path.join(args.root, "refs", short)
        bdir = os.path.join(args.root, "bench_glb", short)
        os.makedirs(rdir, exist_ok=True)
        os.makedirs(bdir, exist_ok=True)
        for it in discover_items(args.root, short):
            if it["is_ref"]:
                if not os.path.isfile(it["bench_glb"]):
                    z = np.load(it["zup_npz"])
                    glb_np.save(it["bench_glb"], zup_to_yup(z["V"].astype(np.float64)), z["F"])
                    print("ref glb:", it["bench_glb"], len(z["F"]), "tris", flush=True)
            else:
                if not os.path.isfile(it["bench_glb"]):
                    V2, F = high_glb_to_bench_yup(it["high_glb"], frame)
                    glb_np.save(it["bench_glb"], V2, F)
                    print("fy bench glb:", it["bench_glb"], len(F), "tris", flush=True)


def cmd_gate(args):
    for short in selected_props(args.prop):
        cfg = PROPS[short]
        _, frame_path = frame_of(cfg)
        gout = os.path.join(args.root, "gate", short)
        os.makedirs(gout, exist_ok=True)
        for it in discover_items(args.root, short):
            key = it["key"]
            mesh_for_gate = it["bench_glb"] if it["is_ref"] else it["high_glb"]
            kdir = os.path.join(gout, "kgate_" + key)
            if not os.path.isfile(os.path.join(kdir, "gate.json")):
                # prim.py gate refuses an existing out dir
                if os.path.exists(kdir):
                    kdir = kdir + "_r2"
                r = subprocess.run([KP, "-I", PRIM_PY, "gate", "--mesh", mesh_for_gate, "--out", kdir],
                                   capture_output=True, text=True)
                with open(os.path.join(gout, "kgate_%s.log" % key), "w", encoding="utf-8") as f:
                    f.write(r.stdout + "\n" + r.stderr)
                print("gate", short, key, "rc=%d" % r.returncode, flush=True)
            if it["is_ref"]:
                dj = os.path.join(gout, "dist_%s.json" % key)
                if not os.path.isfile(dj):
                    r = subprocess.run(
                        [args.bin, "dist", cfg["clean_high"], it["bench_glb"],
                         "--samples", "200000", "--cand-bench-frame", frame_path],
                        capture_output=True, text=True)
                    if r.returncode != 0:
                        raise SystemExit("dist failed on %s %s: %s" % (short, key, r.stderr))
                    with open(dj, "w", encoding="utf-8") as f:
                        f.write(r.stdout)
                    print("ref dist", short, key, "ok", flush=True)


def cmd_score(args):
    for short in selected_props(args.prop):
        cfg = PROPS[short]
        sdir = os.path.join(args.root, "score", short)
        os.makedirs(sdir, exist_ok=True)
        out_json = os.path.join(sdir, "score_v01.json")
        if os.path.isfile(out_json):
            print("score", short, "already done:", out_json, flush=True)
            continue
        items = discover_items(args.root, short)
        args_items = ["%s=%s" % (it["key"], it["bench_glb"]) for it in items]
        img_dir = os.path.join(sdir, "imgs")
        os.makedirs(img_dir, exist_ok=True)
        py_snippet = (
            "import sys, runpy; sys.path.insert(0, %r); sys.dont_write_bytecode = True; "
            "import sharp_common_v01 as SC; SC.BENCH = %r; "
            "sys.argv = ['score_sharp_v01.py', %r, %r, %r, %r] + %r; "
            "runpy.run_path(%r, run_name='__main__')"
        ) % (
            SCORE_FIX_DIR,
            cfg["bench_root"],
            cfg["id"],
            cfg["s1_cache"],
            out_json,
            img_dir,
            args_items,
            os.path.join(SCORE_FIX_DIR, "score_sharp_v01.py"),
        )
        t0 = time.time()
        log_path = os.path.join(sdir, "score_v01.log")
        with open(log_path, "w", encoding="utf-8") as lf:
            r = subprocess.run([KP, "-I", "-c", py_snippet], stdout=lf, stderr=subprocess.STDOUT)
        print("score", short, "rc=%d in %.1fs" % (r.returncode, time.time() - t0), flush=True)
        if r.returncode != 0:
            raise SystemExit("score failed on %s (see %s)" % (short, log_path))


def cmd_prep_bake(args):
    for short in selected_props(args.prop):
        cfg = PROPS[short]
        frame, _ = frame_of(cfg)
        in_dir = os.path.join(args.root, "bake_in", short)
        uv_dir = os.path.join(args.root, "uv_xatlas", short)
        bake_out = os.path.join(args.root, "bake_out", short)
        os.makedirs(in_dir, exist_ok=True)
        os.makedirs(uv_dir, exist_ok=True)
        os.makedirs(bake_out, exist_ok=True)

        job_items = []
        uv_log = []
        for it in discover_items(args.root, short):
            key = it["key"]
            L = it["lod"]
            px = LOD_TEX_PX[L]
            if not it["is_ref"]:
                raw_npz = it["zup_npz"]
                if not os.path.isfile(raw_npz):
                    V2, F = high_glb_to_bench_yup(it["high_glb"], frame)
                    Vz = yup_to_zup(V2)
                    np.savez(raw_npz, V=Vz.astype(np.float64), F=F.astype(np.int32))
            else:
                raw_npz = it["zup_npz"]

            # Run the project's xatlas_uv_v03.py (with Smart UV fallback if xatlas refuses or times out)
            xdir = os.path.join(uv_dir, key)
            uv_npz_packed = os.path.join(in_dir, "%s_uv.npz" % key)
            uv_mode = "smart"
            uv_note = ""
            if os.path.isfile(uv_npz_packed):
                uv_mode = "npz"
                uv_note = "cached xatlas"
            else:
                if not os.path.exists(xdir):
                    try:
                        r = subprocess.run(
                            ["python3", "-I", XATLAS_TOOL, raw_npz, xdir, "--tex", str(px)],
                            capture_output=True, text=True, timeout=120,
                        )
                        rc = r.returncode
                        msg = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1:] or [""]
                        uv_note = "rc=%d %s" % (rc, msg[0][:140])
                    except subprocess.TimeoutExpired:
                        rc = 124
                        uv_note = "xatlas timeout 120s -> smart fallback"
                else:
                    rc = 0 if os.path.isfile(os.path.join(xdir, "uv.npz")) else 2
                    uv_note = "existing xdir rc=%d" % rc
                uv_file = os.path.join(xdir, "uv.npz")
                if rc == 0 and os.path.isfile(uv_file):
                    with np.load(raw_npz) as z0, np.load(uv_file) as zu:
                        V0 = z0["V"].astype(np.float64)
                        F0 = z0["F"].astype(np.int32)
                        cuv = zu["corner_uv"].astype(np.float32)
                        uj = os.path.join(xdir, "uv.json")
                        meta = {"uv": json.load(open(uj)) if os.path.isfile(uj) else {"method": "xatlas_v03"}}
                    np.savez(uv_npz_packed, V=V0, F=F0, corner_uv=cuv, meta=json.dumps(meta))
                    uv_mode = "npz"
            uv_log.append({"key": key, "lod": L, "px": px, "uv_mode": uv_mode, "note": uv_note})
            print("prep-bake", short, key, "uv=%s (%s)" % (uv_mode, uv_note), flush=True)
            job_items.append({
                "label": key,
                "npz": uv_npz_packed if uv_mode == "npz" else raw_npz,
                "uv": uv_mode,
                "px": px,
                "out_dir": bake_out,
                "stem": key,
                "asset_name": cfg["id"],
            })

        bakeref_glb = os.path.join(cfg["bench_root"], cfg["id"], "bakeref_v01.glb")
        job_doc = {
            "schema": "sharp_remesh/bake_v01",
            "mode": "bake",
            "asset_id": cfg["id"],
            "tools_dir": TOOLS_ASSET_BENCH,
            "bakeref_glb": bakeref_glb,
            "cage_rel": 0.02,
            "bake_samples": 4,
            "bake_ray_rel": 0.06,
            "threads": None,
            "summary_out": os.path.join(bake_out, "summary.json"),
            "items": job_items,
        }
        job_path = os.path.join(in_dir, "bake_job_v01.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job_doc, f, indent=1)
        with open(os.path.join(in_dir, "uv_log_v01.json"), "w", encoding="utf-8") as f:
            json.dump(uv_log, f, indent=1)
        print("wrote bake job:", job_path, len(job_items), "items", flush=True)


def cmd_bake(args):
    for short in selected_props(args.prop):
        in_dir = os.path.join(args.root, "bake_in", short)
        bake_out = os.path.join(args.root, "bake_out", short)
        summ = os.path.join(bake_out, "summary.json")
        if os.path.isfile(summ):
            print("bake", short, "already done:", summ, flush=True)
            continue
        job_path = os.path.join(in_dir, "bake_job_v01.json")
        log_path = os.path.join(bake_out, "bake_blender.log")
        cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
               "--python", BL_SHARP_REMESH, "--", "--mode", "bake", "--job", job_path]
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        print("bake", short, "rc=%d in %.1fs" % (r.returncode, time.time() - t0), flush=True)
        if not os.path.isfile(summ):
            raise SystemExit("bake failed on %s with no summary.json (see %s)" % (short, log_path))
        sdoc = json.load(open(summ, encoding="utf-8"))
        bad = [x["label"] for x in sdoc.get("items", []) if x.get("error")]
        if bad:
            print("bake WARNING", short, "failed items:", bad, flush=True)


def cmd_measure(args):
    sys.path.insert(0, TOOLS_ASSET_BENCH)
    import contract as C  # noqa: E402
    VIEWS = [[a, 15] for a in range(0, 360, 45)] + [[a, 45] for a in (0, 90, 180, 270)]
    RING = list(range(8))
    ELEVATED = [8, 9, 10, 11]
    WIRE_VIEWS = [0, 2, 4, 6]

    for short in selected_props(args.prop):
        cfg = PROPS[short]
        frame, _ = frame_of(cfg)
        mdir = os.path.join(args.root, "measure", short)
        done_marker = os.path.join(mdir, "_done.json")
        if os.path.isfile(done_marker):
            print("measure", short, "already done:", done_marker, flush=True)
            continue
        os.makedirs(mdir, exist_ok=True)
        bake_out = os.path.join(args.root, "bake_out", short)
        items = discover_items(args.root, short)
        by_arm = {}
        for it in items:
            by_arm.setdefault(it["arm"], {})[it["lod"]] = it

        variants = []
        qdir = os.path.join(mdir, "quads_bench")
        os.makedirs(qdir, exist_ok=True)
        for arm in list(FY_ARMS) + ["ref_vc", "ref_vc_alt"]:
            lmap = by_arm.get(arm)
            if not lmap:
                continue
            lods_paths = []
            quads_paths = []
            lod_indices = sorted(lmap.keys())
            for L in lod_indices:
                it = lmap[L]
                glb = os.path.join(bake_out, "%s.glb" % it["key"])
                if not os.path.isfile(glb):
                    continue
                lods_paths.append(glb)
                if it.get("quad_obj_high") and os.path.isfile(it["quad_obj_high"]):
                    qbench = os.path.join(qdir, "%s_L%d.obj" % (arm, L))
                    if not os.path.isfile(qbench):
                        obj_high_to_bench_yup(it["quad_obj_high"], qbench, frame)
                    quads_paths.append(qbench)
                else:
                    quads_paths.append(None)
            if not lods_paths:
                continue
            variants.append({
                "variant_id": arm,
                "lods": lods_paths,
                "quads": quads_paths,
                "atlas": os.path.join(mdir, "%s_atlas.jpg" % arm),
                "measure": os.path.join(mdir, "%s_measure.json" % arm),
                "montage_dir": None,
            })

        # Also cross-check the project's original pre-baked VC_L0/L1/L2.glb
        pre = [p for p in cfg["vc_prebaked_glb"] if os.path.isfile(p)]
        if len(pre) == 3:
            variants.append({
                "variant_id": "ref_vc_prebaked",
                "lods": pre,
                "quads": [None, None, None],
                "atlas": os.path.join(mdir, "ref_vc_prebaked_atlas.jpg"),
                "measure": os.path.join(mdir, "ref_vc_prebaked_measure.json"),
                "montage_dir": None,
            })

        cache_dir = os.path.join(cfg["bench_root"], cfg["id"])
        pkey = json.load(open(os.path.join(cache_dir, "prep_key_v01.json"), encoding="utf-8"))
        job = {
            "asset_class": cfg["render_class"],
            "ref_npz": os.path.join(cache_dir, "ref_v01.npz"),
            "views_npz": os.path.join(cache_dir, "views_v01.npz"),
            "proxy_glb": os.path.join(cache_dir, "proxy_v01.glb"),
            "views": VIEWS,
            "ring": RING,
            "elevated": ELEVATED,
            "wire_views": WIRE_VIEWS,
            "ref_info": {
                "ref_kind": pkey.get("ref_kind", "high"),
                "ref_sha256": pkey.get("ref_sha256"),
                "proxy_sha256": pkey.get("proxy_sha256"),
                "prep_tag": pkey.get("tag", "v01"),
            },
            "montages": None,
            "ref_montage_dir": None,
            "mask_px": 512,
            "cell_px": C.ATLAS_LAYOUT_V01["cell_px"],
            "tag": "m6_v01",
            "layout": {"w": C.ATLAS_LAYOUT_V01["w"], "h": C.ATLAS_LAYOUT_V01["h"], "cells": C.ATLAS_LAYOUT_V01["cells"]},
            "variants": variants,
        }
        job_path = os.path.join(mdir, "render_job_v01.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job, f, indent=1)
        log_path = os.path.join(mdir, "render_blender.log")
        cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
               "--python", BL_RENDER_ATLAS, "--", job_path]
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        sec = round(time.time() - t0, 1)
        print("measure", short, "rc=%d in %.1fs (%d variants)" % (r.returncode, sec, len(variants)), flush=True)
        if r.returncode != 0:
            raise SystemExit("measure failed on %s (see %s)" % (short, log_path))
        with open(done_marker, "w", encoding="utf-8") as f:
            json.dump({"prop": cfg["id"], "seconds": sec, "variants": [v["variant_id"] for v in variants]}, f, indent=1)


def clean_dup_faces(V, F):
    """Drop degenerate repeated-corner faces and duplicate undirected triangles (Blender validate() precondition,
    matching the project's batch_unsub_v01 bake prep: tools/asset_bench/README.md:379)."""
    deg = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    F1 = F[~deg]
    seen = set()
    keep = []
    for i, f in enumerate(F1.tolist()):
        k = tuple(sorted(f))
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return V, F1[keep]


def cmd_retry_bake_v02(args):
    """Re-bake ONLY items that failed bake_out/<prop>/summary.json due to Blender validate() duplicate faces,
    writing into new folders bake_in_v02 / uv_xatlas_v02 / bake_out_v02 / measure_v02 (no overwrites)."""
    sys.path.insert(0, TOOLS_ASSET_BENCH)
    import contract as C  # noqa: E402
    VIEWS = [[a, 15] for a in range(0, 360, 45)] + [[a, 45] for a in (0, 90, 180, 270)]
    RING, ELEVATED, WIRE_VIEWS = list(range(8)), [8, 9, 10, 11], [0, 2, 4, 6]

    for short in selected_props(args.prop):
        cfg = PROPS[short]
        s1_path = os.path.join(args.root, "bake_out", short, "summary.json")
        if not os.path.isfile(s1_path):
            continue
        s1 = json.load(open(s1_path, encoding="utf-8"))
        failed_keys = [x["label"] for x in s1.get("items", []) if x.get("error")]
        if not failed_keys:
            print("retry-v02", short, "no failed items", flush=True)
            continue
        items_by_key = {it["key"]: it for it in discover_items(args.root, short)}
        in_dir = os.path.join(args.root, "bake_in_v02", short)
        uv_dir = os.path.join(args.root, "uv_xatlas_v02", short)
        bake_out = os.path.join(args.root, "bake_out_v02", short)
        os.makedirs(in_dir, exist_ok=True)
        os.makedirs(uv_dir, exist_ok=True)
        os.makedirs(bake_out, exist_ok=True)

        job_items = []
        uv_log = []
        failed_arms = set()
        for key in failed_keys:
            it = items_by_key[key]
            failed_arms.add(it["arm"])
            L = it["lod"]
            px = LOD_TEX_PX[L]
            with np.load(it["zup_npz"]) as z:
                V0, F0 = z["V"].astype(np.float64), z["F"].astype(np.int32)
            Vc, Fc = clean_dup_faces(V0, F0)
            clean_npz = os.path.join(in_dir, "%s_clean.npz" % key)
            np.savez(clean_npz, V=Vc, F=Fc)
            xdir = os.path.join(uv_dir, key)
            uv_npz_packed = os.path.join(in_dir, "%s_uv.npz" % key)
            uv_mode = "smart"
            uv_note = "dedup %d->%d" % (len(F0), len(Fc))
            if not os.path.isfile(uv_npz_packed):
                if not os.path.exists(xdir):
                    r = subprocess.run(["python3", "-I", XATLAS_TOOL, clean_npz, xdir, "--tex", str(px)],
                                       capture_output=True, text=True, timeout=120)
                    rc = r.returncode
                else:
                    rc = 0 if os.path.isfile(os.path.join(xdir, "uv.npz")) else 2
                uv_file = os.path.join(xdir, "uv.npz")
                if rc == 0 and os.path.isfile(uv_file):
                    with np.load(uv_file) as zu:
                        cuv = zu["corner_uv"].astype(np.float32)
                    uj = os.path.join(xdir, "uv.json")
                    meta = {"uv": json.load(open(uj)) if os.path.isfile(uj) else {"method": "xatlas_v03"},
                            "dedup_faces": [int(len(F0)), int(len(Fc))]}
                    np.savez(uv_npz_packed, V=Vc, F=Fc, corner_uv=cuv, meta=json.dumps(meta))
                    uv_mode = "npz"
            else:
                uv_mode = "npz"
            uv_log.append({"key": key, "lod": L, "px": px, "uv_mode": uv_mode, "note": uv_note})
            print("retry-v02 prep", short, key, uv_mode, uv_note, flush=True)
            job_items.append({
                "label": key, "npz": uv_npz_packed if uv_mode == "npz" else clean_npz,
                "uv": uv_mode, "px": px, "out_dir": bake_out, "stem": key, "asset_name": cfg["id"],
            })

        bakeref_glb = os.path.join(cfg["bench_root"], cfg["id"], "bakeref_v01.glb")
        summ = os.path.join(bake_out, "summary.json")
        job_path = os.path.join(in_dir, "bake_job_v02.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump({
                "schema": "sharp_remesh/bake_v01", "mode": "bake", "asset_id": cfg["id"],
                "tools_dir": TOOLS_ASSET_BENCH, "bakeref_glb": bakeref_glb,
                "cage_rel": 0.02, "bake_samples": 4, "bake_ray_rel": 0.06,
                "threads": None, "summary_out": summ, "items": job_items,
            }, f, indent=1)
        with open(os.path.join(in_dir, "uv_log_v02.json"), "w", encoding="utf-8") as f:
            json.dump(uv_log, f, indent=1)

        if not os.path.isfile(summ):
            log_path = os.path.join(bake_out, "bake_blender.log")
            t0 = time.time()
            with open(log_path, "w", encoding="utf-8") as lf:
                r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                                    "--python", BL_SHARP_REMESH, "--", "--mode", "bake", "--job", job_path],
                                   stdout=lf, stderr=subprocess.STDOUT)
            print("retry-v02 bake", short, "rc=%d in %.1fs" % (r.returncode, time.time() - t0), flush=True)
            if r.returncode != 0:
                raise SystemExit("retry-v02 bake failed on %s (see %s)" % (short, log_path))

        # Measure newly baked arms into measure_v02/<short>/
        mdir = os.path.join(args.root, "measure_v02", short)
        done_m = os.path.join(mdir, "_done.json")
        if os.path.isfile(done_m):
            continue
        os.makedirs(mdir, exist_ok=True)
        by_arm = {}
        for it in discover_items(args.root, short):
            by_arm.setdefault(it["arm"], {})[it["lod"]] = it
        variants = []
        for arm in sorted(failed_arms):
            lmap = by_arm.get(arm, {})
            lods_paths = []
            for L in sorted(lmap.keys()):
                key = lmap[L]["key"]
                p2 = os.path.join(bake_out, "%s.glb" % key)
                p1 = os.path.join(args.root, "bake_out", short, "%s.glb" % key)
                glb = p2 if os.path.isfile(p2) else p1
                if os.path.isfile(glb):
                    lods_paths.append(glb)
            if lods_paths:
                variants.append({
                    "variant_id": arm, "lods": lods_paths, "quads": [None] * len(lods_paths),
                    "atlas": os.path.join(mdir, "%s_atlas.jpg" % arm),
                    "measure": os.path.join(mdir, "%s_measure.json" % arm), "montage_dir": None,
                })
        cache_dir = os.path.join(cfg["bench_root"], cfg["id"])
        pkey = json.load(open(os.path.join(cache_dir, "prep_key_v01.json"), encoding="utf-8"))
        rjob = {
            "asset_class": cfg["render_class"],
            "ref_npz": os.path.join(cache_dir, "ref_v01.npz"),
            "views_npz": os.path.join(cache_dir, "views_v01.npz"),
            "proxy_glb": os.path.join(cache_dir, "proxy_v01.glb"),
            "views": VIEWS, "ring": RING, "elevated": ELEVATED, "wire_views": WIRE_VIEWS,
            "ref_info": {"ref_kind": pkey.get("ref_kind", "high"), "ref_sha256": pkey.get("ref_sha256"),
                         "proxy_sha256": pkey.get("proxy_sha256"), "prep_tag": pkey.get("tag", "v01")},
            "montages": None, "ref_montage_dir": None, "mask_px": 512,
            "cell_px": C.ATLAS_LAYOUT_V01["cell_px"], "tag": "m6_v02",
            "layout": {"w": C.ATLAS_LAYOUT_V01["w"], "h": C.ATLAS_LAYOUT_V01["h"], "cells": C.ATLAS_LAYOUT_V01["cells"]},
            "variants": variants,
        }
        rjob_p = os.path.join(mdir, "render_job_v02.json")
        with open(rjob_p, "w", encoding="utf-8") as f:
            json.dump(rjob, f, indent=1)
        t0 = time.time()
        rlog = os.path.join(mdir, "render_blender.log")
        with open(rlog, "w", encoding="utf-8") as lf:
            r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                                "--python", BL_RENDER_ATLAS, "--", rjob_p], stdout=lf, stderr=subprocess.STDOUT)
        sec = round(time.time() - t0, 1)
        print("retry-v02 measure", short, "rc=%d in %.1fs (%d variants)" % (r.returncode, sec, len(variants)), flush=True)
        if r.returncode != 0:
            raise SystemExit("retry-v02 measure failed on %s (see %s)" % (short, rlog))
        with open(done_m, "w", encoding="utf-8") as f:
            json.dump({"prop": cfg["id"], "seconds": sec, "variants": [v["variant_id"] for v in variants]}, f, indent=1)


def main():
    p = argparse.ArgumentParser(description="M6 game evaluation driver")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare-refs", "score", "prep-bake", "bake-cmd", "measure-cmd", "retry-bake-v02"):
        sp = sub.add_parser(name)
        sp.add_argument("--root", required=True)
        sp.add_argument("--prop", default=None)
    sg = sub.add_parser("gate")
    sg.add_argument("--root", required=True)
    sg.add_argument("--bin", required=True)
    sg.add_argument("--prop", default=None)
    args = p.parse_args()
    {
        "prepare-refs": cmd_prepare_refs,
        "gate": cmd_gate,
        "score": cmd_score,
        "prep-bake": cmd_prep_bake,
        "bake-cmd": cmd_bake,
        "measure-cmd": cmd_measure,
        "retry-bake-v02": cmd_retry_bake_v02,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
