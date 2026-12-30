#!/usr/bin/env python3
"""FYM-M7d: the attribute-preserving arms of the game 5-prop re-bench (original UVs + textures, no game re-bake).

Arms (input = the project's textured `bakeref_v01.glb`, already in the bench frame, read-only):
  A1  `fymesher run <recipe> --attributes`: clean.t210 (weld 1e-7, no repairs) + decimate.qem
      {attributes: {seam_mode: slide}} (defaults: stall guard on, normal_fix repair, normals carry)
  A2  A1 + attributes.normal_weight 0.03
  A3  A1 + attributes.normal_creases "cost"
  L   scripts/lod/make_lods.py --route auto --faces B0,B1,B2 (one call per prop; may pick the bake route)

Subcommands
  run      --root R --prop P --arm A1|A2|A3 --lod L --bin CLI   one fymesher run (bounded), writes geo/<P>/<slug>/L<L>/
  lods     --root R --prop P --bin CLI                          one make_lods.py call, fans the 3 LODs out into geo/
  measure  --root R --prop P [--refcheck]                       colour: bl_render_atlas.py on the output GLB's OWN
                                                                texture (no xatlas, no bake); --refcheck renders the project's
                                                                pre-baked VC_L0..2.glb the same way instead
Geometry scoring reuses tools/m7_run_v01.py (prep-eval / score --skip-a2 --all-items) on the same --root: every
_meta.json here carries `glb` = the welded POSITION-only mesh in the high frame (the frame prep-eval expects).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
import glb_np  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402
import m7_run_v01 as R  # noqa: E402

CLEAN_PARAMS = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
                "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
                "seal": False, "passes": 1}
ARMS: dict[str, tuple[str, dict[str, Any]]] = {
    "A1": ("attr_a1_slide", {"seam_mode": "slide"}),
    "A2": ("attr_a2_nw003", {"seam_mode": "slide", "normal_weight": 0.03}),
    "A3": ("attr_a3_ncost", {"seam_mode": "slide", "normal_creases": "cost"}),
    # FYM-M7e (v04): lane X3b's opt-in seam_mode free (seams welded, junctions priced, not locked)
    "F1": ("attr_f1_free", {"seam_mode": "free"}),
    "F2": ("attr_f2_free_nw003", {"seam_mode": "free", "normal_weight": 0.03}),
    "F3": ("attr_f3_free_nosg", {"seam_mode": "free"}),
}
# decimate.qem params outside `attributes` (stall_guard is a decimate param, docs/API.md 'Error bound stall_guard')
ARM_PARAMS: dict[str, dict[str, Any]] = {"F3": {"stall_guard": False}}
V04_ARMS = ("F1", "F2", "F3")
LOD_SLUG = "lod_auto"
BAKECAND_SLUG = "lod_auto_bakecand"  # info only, not an arm of the oracle
ALL_SLUGS = tuple(s for k, (s, _) in ARMS.items() if k not in V04_ARMS) + (LOD_SLUG, BAKECAND_SLUG)
V04_SLUGS = tuple(ARMS[k][0] for k in V04_ARMS)
LODS_TIMEOUT_S = 9000  # 3 LODs x (route.py 2100 s cap + bake)
BUDGET_TOL = 1.02  # the bench tolerance (m7_table_v01.BUDGET_TOL)


def bakeref_of(short: str) -> Path:
    cfg = EV.PROPS[short]
    return Path(cfg["bench_root"]) / cfg["id"] / "bakeref_v01.glb"


def recipe_for(arm: str, target: int) -> dict[str, Any]:
    slug, attrs = ARMS[arm]
    return {"recipe": 1, "id": f"m7d_{slug}", "load": {"weld": {"mode": "raw"}}, "steps": [
        {"do": "run", "id": "clean", "module": "clean.t210", "params": dict(CLEAN_PARAMS)},
        {"do": "run", "id": "decimate", "module": "decimate.qem",
         "params": {"target_faces": int(target), "attributes": dict(attrs), **ARM_PARAMS.get(arm, {})}},
        {"do": "save", "id": "save", "path": "out.glb"}]}


def weld_positions(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge bit-identical positions (UV / normal seams split vertices in the textured GLB); geometry scoring and
    the game gate see the welded surface, as they do for every other arm."""
    Vu, inv = np.unique(np.ascontiguousarray(V, np.float32), axis=0, return_inverse=True)
    return Vu.astype(np.float64), inv.reshape(-1)[F]


def boundary_edges(F: np.ndarray) -> int:
    """Edges with exactly one incident face on the position-welded mesh (the WATERTIGHT rule's count; faces with a
    repeated vertex index are ignored, as topology_report does)."""
    F = np.asarray(F, dtype=np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F) == 0:
        return 0
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E.sort(axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def input_boundary_edges(root: Path, short: str) -> int:
    """Welded boundary-edge count of the prop's bakeref input, cached under <root>/inputs/ (read-only on the input)."""
    cp = root / "inputs" / f"{short}_boundary.json"
    if cp.is_file():
        return int(json.loads(cp.read_text(encoding="utf-8"))["boundary_edges_in"])
    V, F = glb_np.load(str(bakeref_of(short)))
    _, Fw = weld_positions(V, F)
    n = boundary_edges(Fw)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({"short": short, "faces": int(len(Fw)), "boundary_edges_in": n}), encoding="utf-8")
    return n


def write_cell(out_dir: Path, short: str, slug: str, arm: str, lod: int, attr_glb: Path | None,
               res: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    cfg = EV.PROPS[short]
    budget = int(cfg["budgets"][lod])
    frame, _ = EV.frame_of(cfg)
    tris = mesh_sha = geo_high = None
    if attr_glb is not None and attr_glb.is_file():
        V, F = glb_np.load(str(attr_glb))
        Vw, Fw = weld_positions(V, F)
        tris = int(len(Fw))
        extra = {**extra, "boundary_edges_out": boundary_edges(Fw)}
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(Vw, np.float32).tobytes())
        h.update(np.ascontiguousarray(Fw, np.uint32).tobytes())
        mesh_sha = h.hexdigest()
        # bench frame -> high frame (inverse of EV.high_glb_to_bench_yup), so prep-eval maps it back exactly
        Vh = Vw / float(frame["scale"]) + np.asarray(frame["offset"], dtype=np.float64)
        geo_high = out_dir / "geo_high.glb"
        if geo_high.exists():
            geo_high.unlink()
        glb_np.save(str(geo_high), Vh, Fw)
    doc = {
        "prop": cfg["id"], "short": short, "arm": arm, "slug": slug, "lod": lod, "budget": budget,
        "rc": res.get("rc"), "status": res.get("status"), "wall_s": res.get("wall_s"), "peak_kb": res.get("peak_kb"),
        "tris": tris,
        "at_budget": bool(tris is not None and tris > 0 and tris <= BUDGET_TOL * budget),
        "mesh_sha256": mesh_sha,
        "glb": str(geo_high) if geo_high else None,
        "attr_glb": str(attr_glb) if attr_glb is not None and attr_glb.is_file() else None,
        "stderr_tail": (res.get("stderr") or "")[-400:] if res.get("rc") != 0 else "",
        "cmd": res.get("cmd"),
        **extra,
    }
    (out_dir / "_meta.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    print(f"[{slug}] {short} L{lod}: status={doc['status']} rc={doc['rc']} tris={tris}/{budget} "
          f"wall={doc['wall_s']}s rss={round((doc['peak_kb'] or 0) / 1024)}MB {extra.get('stop', '')}", flush=True)
    return doc


def cmd_run(a: argparse.Namespace) -> int:
    root, short, arm, lod = Path(a.root), a.prop, a.arm, int(a.lod)
    slug = ARMS[arm][0]
    budget = int(EV.PROPS[short]["budgets"][lod])
    out_dir = root / "geo" / short / slug / f"L{lod}"
    if (out_dir / "_meta.json").is_file() and not a.force:
        print(f"[{slug}] {short} L{lod}: cached", flush=True)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = out_dir / "recipe.json"
    rec.write_text(json.dumps(recipe_for(arm, budget), indent=1), encoding="utf-8")
    run_dir = out_dir / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [a.bin, "run", str(rec), str(bakeref_of(short)), "-o", str(run_dir), "--attributes"]
    res = R.run_fym_bounded(cmd, out_dir / "arm.time")
    extra: dict[str, Any] = {}
    attr_glb = None
    if res["rc"] == 0:
        try:
            rep = json.loads(res["stdout"])
            (out_dir / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            dec = rep["decimate"][0]
            at = dec.get("attributes") or {}
            extra = {"faces_in": dec.get("faces_in"), "faces_out": dec.get("faces_out"),
                     "stopped": dec.get("stopped"),
                     "stop": at.get("budget_message") or ("budget reached" if at.get("budget_reached") else ""),
                     "attr_report": {k: at.get(k) for k in (
                         "budget_reached", "budget_message", "seam_mode", "seam_edges_in", "seam_edges_out",
                         "locked_junctions", "uv_flips_out", "opened_seams", "stretch_p95", "normals_opposed_out",
                         "stall_guard", "normal_weight", "normal_creases", "stopped", "seam_edges_shared_in",
                         "seam_edges_shared_out", "boundary_loops_in", "boundary_loops_out", "junction_merges",
                         "refused_seam_place", "flip_fallbacks", "stretch_priced")}}
        except (ValueError, KeyError, IndexError) as e:
            extra = {"report_error": f"{type(e).__name__}: {e}"}
        cand = run_dir / "out.glb"
        if cand.is_file():
            attr_glb = out_dir / "out_attr.glb"
            shutil.copyfile(cand, attr_glb)
            shutil.rmtree(run_dir, ignore_errors=True)
    if arm in V04_ARMS:
        extra["boundary_edges_in"] = input_boundary_edges(root, short)
    write_cell(out_dir, short, slug, f"attr:{arm}", lod, attr_glb, res, extra)
    return 0


def cmd_lods(a: argparse.Namespace) -> int:
    root, short = Path(a.root), a.prop
    budgets = [int(b) for b in EV.PROPS[short]["budgets"]]
    work = root / "lods_runs" / short
    if (work / "lods.json").is_file() and not a.force:
        print(f"[lods] {short}: cached run", flush=True)
    else:
        if work.exists():
            shutil.rmtree(work)
        work.parent.mkdir(parents=True, exist_ok=True)
        # make_lods.py refuses an --out inside a git work tree (out/ is inside the repo): run under $TMPDIR, copy back
        tmp = Path(os.environ["TMPDIR"]) / "lods" / short
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        # every fymesher call inside make_lods / route.py stays bounded (prlimit + timeout); Blender is not capped
        # by prlimit (bake.py leases it)
        wrap = tmp.parent / "fymesher_bounded.sh"
        wrap.write_text("#!/bin/bash\nexec timeout -s KILL %d prlimit --as=%d %s \"$@\"\n"
                        % (R.FYM_TIMEOUT_S, R.FYM_MEM_BYTES, a.bin), encoding="utf-8")
        wrap.chmod(0o755)
        # BLENDER_BIN must be the BARE binary: scripts/bake/bake.py takes the orch-res blender lease itself (a
        # wrapper that leases again deadlocks against the outer lease until bake.py's own timeout fires)
        os.environ.setdefault("BLENDER_BIN", R.BLENDER)
        cmd = [R.PY_VENV, "-B", str(FY_ROOT / "scripts" / "lod" / "make_lods.py"), "--in", str(bakeref_of(short)),
               "--out", str(tmp), "--faces", ",".join(map(str, budgets)), "--route", "auto", "--fymesher", str(wrap)]
        tf = root / "lods_runs" / f"{short}.time"
        t0 = time.monotonic()
        r = subprocess.run(["timeout", "-s", "KILL", str(LODS_TIMEOUT_S), "/usr/bin/time", "-v", "-o", str(tf), *cmd],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        res = {"rc": r.returncode, "status": "ok" if r.returncode == 0 else "error",
               "wall_s": round(time.monotonic() - t0, 2), "peak_kb": R.parse_peak_kb(tf), "cmd": cmd,
               "stdout": r.stdout[-20000:], "stderr": r.stderr[-8000:]}
        work.mkdir(parents=True, exist_ok=True)
        for f in sorted(tmp.glob("LOD*.glb")) + [tmp / "lods.json"]:
            if f.is_file() and f.name != "LOD0.glb":  # LOD0 is a byte copy of the 2 M-tri input
                shutil.copyfile(f, work / f.name)
        (root / "lods_runs" / f"{short}.log").write_text(
            json.dumps({k: res[k] for k in ("rc", "status", "wall_s", "peak_kb", "cmd")}) + "\n--stdout--\n"
            + res["stdout"] + "\n--stderr--\n" + res["stderr"], encoding="utf-8")
        print(f"[lods] {short}: rc={res['rc']} wall={res['wall_s']}s", flush=True)
    log = root / "lods_runs" / f"{short}.log"
    head = json.loads(log.read_text(encoding="utf-8").split("\n", 1)[0]) if log.is_file() else {}
    doc = json.loads((work / "lods.json").read_text(encoding="utf-8")) if (work / "lods.json").is_file() else {}
    lods = [x for x in (doc.get("lods") or []) if x.get("name") != "LOD0"]
    for lod in range(3):
        out_dir = root / "geo" / short / LOD_SLUG / f"L{lod}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ent = lods[lod] if lod < len(lods) else {}
        mesh = work / f"LOD{lod + 1}.glb"
        attr = None
        if mesh.is_file():
            attr = out_dir / "out_attr.glb"
            shutil.copyfile(mesh, attr)
        res = {"rc": head.get("rc"), "status": "ok" if mesh.is_file() else (head.get("status") or "no_mesh"),
               "wall_s": ent.get("seconds"), "peak_kb": head.get("peak_kb"), "cmd": head.get("cmd"),
               "stderr": ""}
        rule = ent.get("rule") or {}
        extra = {"route": ent.get("route"), "rule": rule.get("id"), "reason": rule.get("why"), "lods_entry": ent,
                 "make_lods_wall_s": head.get("wall_s"),
                 "stop": f"route={ent.get('route')} rule={rule.get('id')} missed_pct={ent.get('missed_pct')}"}
        write_cell(out_dir, short, LOD_SLUG, "make_lods:auto", lod, attr, res, extra)
        # info only: the bake candidate make_lods built but did not deliver (rule picked keep-UV)
        bake = ((ent.get("candidates") or {}).get("bake") or {})
        bmesh = Path(bake["mesh"]) if bake.get("ok") and bake.get("mesh") else None
        if ent.get("route") != "bake" and bmesh is not None and bmesh.is_file():
            bdir = root / "geo" / short / BAKECAND_SLUG / f"L{lod}"
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bmesh, bdir / "out_attr.glb")
            write_cell(bdir, short, BAKECAND_SLUG, "make_lods:bake_candidate(info)", lod, bdir / "out_attr.glb", res,
                       {"route": "bake (not delivered)", "stop": f"bake candidate faces={bake.get('faces')} "
                        f"geometry={(bake.get('route') or {}).get('fallback') or 'route.py winner'}"})
    return 0


def _render_job(short: str, variants: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    sys.path.insert(0, EV.TOOLS_ASSET_BENCH)
    import contract as C  # noqa: E402
    cfg = EV.PROPS[short]
    cache_dir = os.path.join(cfg["bench_root"], cfg["id"])
    pkey = json.loads(Path(cache_dir, "prep_key_v01.json").read_text(encoding="utf-8"))
    return {
        "asset_class": cfg["render_class"],
        "ref_npz": os.path.join(cache_dir, "ref_v01.npz"),
        "views_npz": os.path.join(cache_dir, "views_v01.npz"),
        "proxy_glb": os.path.join(cache_dir, "proxy_v01.glb"),
        "views": [[x, 15] for x in range(0, 360, 45)] + [[x, 45] for x in (0, 90, 180, 270)],
        "ring": list(range(8)), "elevated": [8, 9, 10, 11], "wire_views": [0, 2, 4, 6],
        "ref_info": {"ref_kind": pkey.get("ref_kind", "high"), "ref_sha256": pkey.get("ref_sha256"),
                     "proxy_sha256": pkey.get("proxy_sha256"), "prep_tag": pkey.get("tag", "v01")},
        "montages": None, "ref_montage_dir": None, "mask_px": 512,
        "cell_px": C.ATLAS_LAYOUT_V01["cell_px"], "tag": tag,
        "layout": {"w": C.ATLAS_LAYOUT_V01["w"], "h": C.ATLAS_LAYOUT_V01["h"], "cells": C.ATLAS_LAYOUT_V01["cells"]},
        "variants": variants,
    }


def cmd_measure(a: argparse.Namespace) -> int:
    root, short = Path(a.root), a.prop
    mdir = root / "measure" / short
    mdir.mkdir(parents=True, exist_ok=True)
    variants: list[dict[str, Any]] = []
    if a.vc_lod1:
        # contact sheets: the project's pre-baked VC_L1.glb alone, same render job / cameras as our single-LOD variants
        vc1 = EV.PROPS[short]["vc_prebaked_glb"][1]
        if not (mdir / "vc_prebaked_L1_measure.json").is_file() or a.force:
            variants.append({"variant_id": "vc_prebaked_L1", "lods": [vc1], "quads": [None],
                             "atlas": str(mdir / "vc_prebaked_L1_atlas.jpg"),
                             "measure": str(mdir / "vc_prebaked_L1_measure.json"), "montage_dir": None})
    elif a.refcheck:
        pre = [p for p in EV.PROPS[short]["vc_prebaked_glb"] if os.path.isfile(p)]
        if len(pre) != 3:
            raise SystemExit(f"refcheck: {short} has {len(pre)}/3 pre-baked VC GLBs")
        if not (mdir / "refcheck_vc_prebaked_measure.json").is_file() or a.force:
            variants.append({"variant_id": "refcheck_vc_prebaked", "lods": pre, "quads": [None] * 3,
                             "atlas": str(mdir / "refcheck_vc_prebaked_atlas.jpg"),
                             "measure": str(mdir / "refcheck_vc_prebaked_measure.json"), "montage_dir": None})
    else:
        canon = R.load_canon_map(root, short)[1]
        for slug in ALL_SLUGS + V04_SLUGS:
            for lod in range(3):
                mp = root / "geo" / short / slug / f"L{lod}" / "_meta.json"
                if not mp.is_file():
                    continue
                m = json.loads(mp.read_text(encoding="utf-8"))
                key = f"m7_{slug}_L{lod}"
                # the measure file is looked up by the canonical key of the geometry; texture identity is not part
                # of that key, so a duplicate-geometry item with a DIFFERENT texture would be wrong: refuse it
                if canon.get(key, key) != key:
                    # same welded geometry as an already-measured item (e.g. a stalled run identical on L0..L2): the
                    # table reads the canonical item's colour; same input + same recipe gives the same texture
                    continue
                if not m.get("attr_glb") or (mdir / f"{key}_measure.json").is_file():
                    continue
                variants.append({"variant_id": key, "lods": [m["attr_glb"]], "quads": [None],
                                 "atlas": str(mdir / f"{key}_atlas.jpg"),
                                 "measure": str(mdir / f"{key}_measure.json"), "montage_dir": None})
    if not variants:
        print(f"[measure] {short}: nothing to do", flush=True)
        return 0
    # bl_render_atlas.py labels LOD i by position; for a 1-mesh variant the LOD-specific tex_px check is
    # informational only and colour_mad_ratio is computed per mesh (same convention as m7_run_v01 bake-measure)
    tag = "m7d_refcheck" if a.refcheck else ("m7d_v03" if a.tag is None else a.tag)
    jp = mdir / f"render_job_{tag}_{int(time.time())}.json"
    jp.write_text(json.dumps(_render_job(short, variants, tag), indent=1), encoding="utf-8")
    cmd = [R.ORCH_RES, "run", "blender", "--", "timeout", "-s", "KILL", str(R.BLENDER_TIMEOUT_S),
           R.BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", EV.BL_RENDER_ATLAS, "--", str(jp)]
    t0 = time.monotonic()
    with open(jp.with_suffix(".log"), "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[measure] {short} ({len(variants)} variants): rc={r.returncode} in {time.monotonic() - t0:.1f}s",
          flush=True)
    return r.returncode


def _panel(atlas: Path, label: str):
    from PIL import Image, ImageDraw
    im = Image.open(atlas).convert("RGB")
    strip = im.crop((0, 0, 2048, 256)).resize((1024, 128))      # row 1: the 8 colour ring views
    hero = im.crop((1024, 1024, 1536, 1536))                    # the framed colour hero view
    wire = im.crop((0, 768, 1024, 1024)).resize((512, 128))     # row 4: wireframe views
    out = Image.new("RGB", (1024, 128 + 512 + 128 + 40), (20, 20, 20))
    out.paste(strip, (0, 40))
    out.paste(hero, (256, 168))
    out.paste(wire, (256, 680))
    ImageDraw.Draw(out).text((8, 12), label, fill=(255, 255, 255))
    return out


def cmd_sheet(a: argparse.Namespace) -> int:
    """One JPEG per prop: our best v03 arm at LOD1 (fewest strict blockers, then lowest colour MAD) | game VC_L1."""
    from PIL import Image
    root = Path(a.root)
    summ = json.loads((root / "bench_summary_m7_v03.json").read_text(encoding="utf-8"))
    for short in ("barrel", "crate", "cooler", "shotgun", "shambler"):
        cands = [r for r in summ["rows"] if r["short"] == short and r["lod"] == 1 and r["slug"] in ALL_SLUGS[:4]
                 and r.get("tris")]
        cands.sort(key=lambda r: (len(r["eval_ref_vc"]["blockers_strict"]), r.get("colour_mad") or 9.0))
        best = cands[0]
        mdir = root / "measure" / short
        ours = mdir / f"{best['canon_key']}_atlas.jpg"
        game_props = mdir / "vc_prebaked_L1_atlas.jpg"
        ev = best["eval_ref_vc"]
        left = _panel(ours, f"fymesher {best['slug']} LOD1: {best['tris']}/{best['budget']} tris, colour MAD "
                            f"{best.get('colour_mad')}, blockers: {','.join(ev['blockers_strict']) or 'none'}")
        km = json.loads((mdir / "vc_prebaked_L1_measure.json").read_text(encoding="utf-8"))["lods"][0]
        right = _panel(game_props, f"game VC_L1 (pre-baked): {km.get('tris')} tris, colour MAD "
                            f"{round(km['colour_mad_ratio'], 4)}")
        sheet = Image.new("RGB", (2048 + 16, left.height), (0, 0, 0))
        sheet.paste(left, (0, 0))
        sheet.paste(right, (1024 + 16, 0))
        dest = root / f"{short}_sheet_LOD1_v03.jpg"
        for q in (85, 75, 65, 55):
            sheet.save(dest, "JPEG", quality=q)
            if dest.stat().st_size < 600_000:
                break
        print(f"[sheet] {short}: {best['slug']} -> {dest.name} {dest.stat().st_size} B", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--root", required=True)
    s.add_argument("--prop", required=True, choices=sorted(EV.PROPS))
    s.add_argument("--arm", required=True, choices=sorted(ARMS))
    s.add_argument("--lod", required=True, type=int, choices=(0, 1, 2))
    s.add_argument("--bin", required=True)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("lods")
    s.add_argument("--root", required=True)
    s.add_argument("--prop", required=True, choices=sorted(EV.PROPS))
    s.add_argument("--bin", required=True)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("measure")
    s.add_argument("--root", required=True)
    s.add_argument("--prop", required=True, choices=sorted(EV.PROPS))
    s.add_argument("--refcheck", action="store_true")
    s.add_argument("--vc-lod1", action="store_true", help="render the project's VC_L1.glb alone (contact sheets)")
    s.add_argument("--tag", default=None, help="render job tag (default m7d_v03; FYM-M7e uses m7e_v04)")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("sheet")
    s.add_argument("--root", required=True)
    a = ap.parse_args()
    return {"run": cmd_run, "lods": cmd_lods, "measure": cmd_measure, "sheet": cmd_sheet}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
