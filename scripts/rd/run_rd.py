#!/usr/bin/env python3
"""FYM-RD1 rate-distortion harness: every arm's output scored as distortion against TOTAL BITS (mesh + UVs + maps).

    python scripts/rd/run_rd.py --model <id> --step geo|cands|render|score|all --work DIR --fymesher BIN
    python scripts/rd/run_rd.py --step report --work DIR --out out/rd_v01

Steps (each resumable: finished work is skipped; one model per process; Blender one process at a time):
  geo     the arms' meshes at the face grid: a keep-UV decimate (`fymesher run`, the make_lods keep-uv recipe),
          b `fymesher decimate` + Smart UV + `scripts/bake/bake.py` (5-map PBR bake at BAKE_PX),
          c `fymesher quad` LODs (the polygon OBJ) + Smart UV + bake, d `scripts/structure/run.py --decline-exit` + Smart UV + bake
          (exit 10 = an empty cell), e = b's mesh + a height map (scripts/rd/_blender_rd_disp.py, Cycles EMIT bake),
          f = a's mesh with the source base colour sampled per vertex (COLOR_0), no maps;
  cands   per (arm, faces, map side S): the maps resized to S (2x2 box mips of the bake, or a box resize of the source
          maps for arm a), block-encoded and DECODED (scripts/rd/rate.py), the candidate GLB with the decoded maps, and
          the rate record (mesh + maps, R_gpu and R_disk);
  render  scripts/rd/_blender_rd_render.py: 12 views x 3 light rigs of the source and of every candidate;
  score   masked PSNR / FLIP (mean, worst view) per rig, silhouette IoU, `fymesher bench-score` per mesh,
          `scripts/attrs/tex_err.py` on the keep-UV rows;
  report  rows.json, per-model curves_<model>.png (lower convex hull per arm, R_gpu and R_disk), summary.md.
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
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "lod"))
sys.path.insert(0, str(REPO / "scripts" / "bake" / "study"))
import hull  # noqa: E402
import rate  # noqa: E402

BENCH = Path(os.environ.get("RD_BENCH", str(Path.home() / ".cache" / "fymesher-bench" / "raw")))
# the pre-registered set (hand-back, written before the first run); licences from scripts/bench/models.json
MODELS: dict[str, dict[str, Any]] = {
    "khr-water-bottle": {"file": "khr-water-bottle/WaterBottle.glb", "kind": "textured PBR prop", "licence": "CC0-1.0"},
    "khr-lantern": {"file": "khr-lantern/Lantern.glb", "kind": "textured PBR prop", "licence": "CC0-1.0"},
    "khr-boombox": {"file": "khr-boombox/BoomBox.glb", "kind": "textured PBR prop", "licence": "CC0-1.0"},
    "si-helen-keller-bust": {"file": "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", "kind": "dense scan",
                             "licence": "CC0-1.0 (Smithsonian Open Access)"},
    "abc-00000050": {"file": "abc-00000050/00000050_80d90bfdd2e74e709956122a_trimesh_000.obj", "kind": "CAD part",
                     "licence": "MIT (ABC dataset)", "clay": True},
    "arena-trellis-sweatshirt": {"file": "arena-trellis-sweatshirt/a_sweatshirt.glb", "kind": "generated mesh",
                                 "licence": "MIT (3d-arena dataset card)"},
    # FYM-RD2 additions (pre-registered in the RD2 hand-back before the first run); licences from scripts/bench/models.json
    "obja-gas-stove-056ccf": {"file": "obja-gas-stove-056ccf/056ccf898f9e49acb6e3e370deabf184.glb",
                              "kind": "textured PBR prop", "licence": "CC-BY-4.0 (Objaverse / Sketchfab)"},
    "obja-modular-pipes-f43677": {"file": "obja-modular-pipes-f43677/f43677d2d1014669b7c7a9f220d46eb3.glb",
                                  "kind": "textured PBR prop", "licence": "CC-BY-4.0 (Objaverse / Sketchfab)"},
    "si-lincoln-life-mask": {"file": "si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
                             "kind": "dense scan (colour)", "licence": "CC0-1.0 (Smithsonian Open Access)"},
    "stanford-bunny": {"file": "stanford-bunny/bun_zipper.ply", "kind": "dense scan (no colour)",
                       "licence": "Stanford 3D Scanning Repository terms", "clay": True},
    "t10k-42035-cord-spool": {"file": "t10k-42035-cord-spool/42035.stl", "kind": "CAD part",
                              "licence": "CC-BY-SA-3.0 (Thingi10k)", "clay": True, "cad": True},
    "t10k-136023-violin-bracket": {"file": "t10k-136023-violin-bracket/136023.stl", "kind": "CAD part",
                                   "licence": "CC-BY-SA-3.0 (Thingi10k)", "clay": True, "cad": True},
    "arena-triposr-baby-penguin": {"file": "arena-triposr-baby-penguin/a_baby_penguin.glb",
                                   "kind": "generated mesh (vertex colour)", "licence": "MIT (3d-arena dataset card)",
                                   "vcol": True},
    "arena-trellis-bowl": {"file": "arena-trellis-bowl/a_bowl.glb", "kind": "generated mesh",
                           "licence": "MIT (3d-arena dataset card)"},
    "crane-spot": {"file": "crane-spot/spot_triangulated.obj", "kind": "organic character (clay)",
                   "licence": "CC0-1.0", "clay": True},
    "obja-diane-iv-louvre-museum-84dbfc": {"file": "obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb",
                                           "kind": "organic character (statue scan)",
                                           "licence": "CC-BY-4.0 (Objaverse / Sketchfab)"},
}
MODELS["abc-00000050"]["cad"] = True
RD1_MODELS = ("khr-water-bottle", "khr-lantern", "khr-boombox", "si-helen-keller-bust", "abc-00000050",
              "arena-trellis-sweatshirt")
F_GRID = [250, 1000, 4000, 16000]
F_GRID_VCOL = F_GRID + [64000]
S_GRID_FULL = [128, 256, 512, 1024]
# RD2 cut (pre-registered rule: the projection after the first two new models exceeded 8 h): S = 256 is dropped for
# every model still to run; rows at S = 256 that already exist are left out of every RD2 table (one grid for all)
S_GRID = [int(x) for x in os.environ.get("RD_S_GRID", "128,512,1024").split(",")]
BAKE_PX = 1024
BAKE_MARGIN = 16
LADDER_KIB = hull.ladder(64, 8192, 6)
ARMS = {"a": "keep-UV decimate + source maps", "b": "decimate + new UVs + bake", "c": "quad + new UVs + bake",
        "d": "function search + new UVs + bake", "e": "base + height map (+ baked colour)", "f": "vertex colour only"}
CONVERT_RECIPE = {"recipe": 1, "id": "rd_convert_input", "load": {"weld": {"mode": "raw"}},
                  "steps": [{"do": "save", "id": "save", "path": "input.glb"}]}
RENDER_RES = 768
DISP_TRI_CAP = 1_500_000
FLIP_PAD = 48


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def run(cmd: list, timeout: int, cwd: Path | None = None, env: dict | None = None) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env,
                           stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout, r.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return 124, "", "timeout", time.perf_counter() - t0


def fym(cli: str, args: list, timeout: int = 900) -> tuple[int, str, str, float]:
    return run(["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", cli] + args, timeout + 30)


def blender(script: Path, job: dict, job_path: Path, timeout: int = 900) -> tuple[int, str, str, float]:
    job_path.write_text(json.dumps(job, indent=1))
    ud = Path(os.environ.get("TMPDIR", "/tmp")) / "rd_blender_user"
    ud.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(ud), BLENDER_USER_CONFIG=str(ud / "config"),
               BLENDER_USER_SCRIPTS=str(ud / "scripts"))
    cmd = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=10000000000", os.environ.get("BLENDER_BIN", "blender"),
           "-b", "--factory-startup", "-P", script, "--", job_path]
    if shutil.which("orch-res"):
        cmd = ["orch-res", "run", "blender", "--"] + cmd
    return run(cmd, timeout + 3600, env=env)


def jdump(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    tmp.replace(p)


def jload(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------------- geo
def prep_source(model: str, wd: Path, cli: str) -> Path:
    src = BENCH / MODELS[model]["file"]
    out = wd / "src.glb"
    if out.is_file():
        return out
    wd.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".glb":
        shutil.copyfile(src, out)
    elif src.suffix.lower() == ".stl":  # RD2: the CLI does not read STL; exact-duplicate vertices merged (trimesh),
        # no NORMAL attribute (glTF: the renderer computes flat normals, as an STL means)
        import trimesh

        tm = trimesh.load(src, force="mesh", process=True)
        write_plain_glb({"P": np.asarray(tm.vertices, np.float64), "F": np.asarray(tm.faces, np.int64)}, out,
                        normals=False)
    else:
        rec = wd / "convert.json"
        rec.write_text(json.dumps(CONVERT_RECIPE))
        rc, so, se, _ = fym(cli, ["run", rec, src, "-o", wd / "conv", "--attributes"])
        if rc != 0:
            raise SystemExit(f"convert {src.name}: exit {rc}: {se.strip().splitlines()[-1:]}")
        shutil.copyfile(wd / "conv" / "input.glb", out)
    return out


def bake_high(src: Path) -> Path:
    """scripts/bake/bake.py refuses a high without a base-colour texture (exit 2, 'vertex / flat colour baking is not
    implemented'). Such a source (the clay CAD model: no material; the scan: normal + occlusion maps only) is baked
    from a copy whose materials get a 4 x 4 WHITE base-colour texture (glTF's default base colour is white, so the
    look is unchanged; a missing material becomes one white dielectric). Geometry and the other maps are untouched."""
    js, bins = rate.read_glb(src)
    mats = js.get("materials", [])
    if mats and all("baseColorTexture" in m.get("pbrMetallicRoughness", {}) for m in mats):
        return src
    out = src.with_name("src_bake.glb")
    if out.is_file():
        return out
    import io

    import glb_tools
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 255, 255, 255)).save(buf, format="PNG")
    b = bytearray(bins)
    b.extend(b"\0" * (-len(b) % 4))
    js.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": len(b), "byteLength": len(buf.getvalue())})
    b.extend(buf.getvalue())
    js["buffers"] = [{"byteLength": len(b)}]
    js.setdefault("images", []).append({"bufferView": len(js["bufferViews"]) - 1, "mimeType": "image/png"})
    js.setdefault("textures", []).append({"source": len(js["images"]) - 1})
    ti = len(js["textures"]) - 1
    if not mats:
        js["materials"] = [{"name": "rd_white", "pbrMetallicRoughness": {"metallicFactor": 0.0,
                                                                          "roughnessFactor": 0.45}}]
        for m in js["meshes"]:
            for p in m["primitives"]:
                p["material"] = 0
    for m in js["materials"]:
        m.setdefault("pbrMetallicRoughness", {}).setdefault("baseColorTexture", {"index": ti})
    glb_tools.write_glb(out, js, bytes(b))
    return out


def bake(src: Path, low: Path, out: Path, size: int = 0) -> dict:
    """scripts/bake/bake.py (Blender Cycles selected-to-active, 5 maps) with Smart UV at BAKE_PX (or `size`)."""
    if (out / "low_baked.glb").is_file() and (out / "bake_report.json").is_file():
        return {"rc": 0, "cached": True}
    src = bake_high(src)
    rc, so, se, dt = run([sys.executable, REPO / "scripts/bake/bake.py", "--high", src, "--low", low, "--out", out,
                          "--size", size or BAKE_PX, "--unwrap", "smart", "--margin-px", BAKE_MARGIN], 7200)
    return {"rc": rc, "seconds": round(dt, 2), "err": (se.strip().splitlines() or [""])[-1][:300] if rc else ""}


def geo(model: str, wd: Path, cli: str) -> dict:
    import make_lods

    src = prep_source(model, wd, cli)
    faces_in = len(rate.read_mesh(src)["F"])
    state = jload(wd / "geo.json", {}) or {}
    state["faces_in"] = faces_in
    grid = [f for f in F_GRID_VCOL if f < faces_in]
    for F in grid:  # arm a (and its mesh for f)
        key = f"a_{F}"
        if key in state and state[key].get("ok") is not None:
            continue
        d = wd / "geo" / key
        res = make_lods.run_keep_uv(cli, src, F, d)
        state[key] = {"ok": bool(res.get("ok")), "mesh": res.get("mesh"), "faces": res.get("faces"),
                      "seconds": res.get("seconds"), "error": res.get("error")}
        if res.get("ok") and not Path(res["mesh"]).is_file():
            state[key]["ok"] = False
        if not res.get("ok") and (d / "run" / "out.glb").is_file():  # no materials to transplant (clay model)
            state[key].update(ok=True, mesh=str(d / "run" / "out.glb"))
        log(model, key, state[key])
        jdump(wd / "geo.json", state)
    grid = [f for f in F_GRID if f < faces_in]
    for F in grid:  # arm b
        key = f"b_{F}"
        if key in state and state[key].get("ok") is not None:
            continue
        d = wd / "geo" / key
        d.mkdir(parents=True, exist_ok=True)
        rc, so, se, dt = fym(cli, ["decimate", src, "--target-faces", F, "-o", d / "low.glb"])
        st = {"decimate_rc": rc, "decimate_s": round(dt, 2)}
        if rc in (0, 4):  # FYM-BH1 / BH1v: 4 = written over budget (RD curve measures actual triangles)
            st["bake"] = bake(src, d / "low.glb", d / "bake")
        st["ok"] = (d / "bake" / "low_baked.glb").is_file()
        st["mesh"] = str(d / "bake" / "low_baked.glb") if st["ok"] else None
        state[key] = st
        log(model, key, st)
        jdump(wd / "geo.json", state)
    for F in grid:  # arm c: one quad run per budget (a multi-budget run extracts once at the coarsest scale and
        # carries that LOD to the larger budgets: measured on khr-water-bottle, 248 triangles at budgets 250/1000/4000)
        key = f"c_{F}"
        if key in state and state[key].get("ok") is not None:
            continue
        d = wd / "geo" / key
        rc, so, se, dt = fym(cli, ["quad", src, "--out", d / "quad", "--budgets", F, "--allow-open"], 1800)
        low = d / "quad" / "lod0_v01.glb"  # triangulated (glTF has no polygons); the quads are lod0_quads_v01.obj
        quads = d / "quad" / "lod0_quads_v01.obj"  # FYM-Q7: bake the POLYGON mesh, so Smart UV / bake see the quads
        st = {"quad_rc": rc, "quad_s": round(dt, 2), "lod": str(low) if low.is_file() else None,
              "quads_obj": str(quads) if quads.is_file() else None,
              "err": (se.strip().splitlines() or [""])[-1][:300] if rc not in (0, 4) else ""}
        if rc in (0, 4) and low.is_file():
            st["quad_faces"] = len(rate.read_mesh(low)["F"])  # triangle count (the rate counts triangles)
            st["bake"] = bake(src, quads if quads.is_file() else low, d / "bake")
        st["ok"] = (d / "bake" / "low_baked.glb").is_file()
        st["mesh"] = str(d / "bake" / "low_baked.glb") if st["ok"] else None
        state[key] = st
        log(model, key, st)
        jdump(wd / "geo.json", state)
    # arm d: function search (RD2: the terms engine; `--families +brep_patches` on CAD; FYM-FS12's output guard is
    # always on). One ladder run over the whole F grid first; the terms engine declines the WHOLE ladder when one level
    # fails, so a ladder that found a program but declined at some level is re-run one level per run (a level that
    # declines must not decline the others). A ladder whose search found nothing (decision.found false) is a decline at
    # every level (the search is level-independent).
    def fs_run(levels: list[int], d: Path) -> tuple[int, dict, float, str]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        cmd = ["timeout", "-s", "KILL", "960", "prlimit", "--as=8000000000", sys.executable,
               REPO / "scripts/structure/run.py", "--in", src, "--out", d, "--engine", "terms", "--levels",
               ",".join(str(x) for x in levels), "--decline-exit", "--timeout", "900", "--fymesher", cli]
        if MODELS[model].get("cad"):
            cmd += ["--families", "+brep_patches"]
        rc, so, se, dt = run(cmd, 1000)
        return rc, jload(d / "program.json", {}) or {}, dt, (se.strip().splitlines() or [""])[-1][:300]

    todo_d = [F for F in grid if not (f"d_{F}" in state and state[f"d_{F}"].get("ok") is not None)]
    if todo_d:
        lad = wd / "geo" / "d_ladder" / "fs"
        rc, prog, dt, err = fs_run(grid, lad)
        dec = prog.get("decision") or {}
        state["d_ladder"] = {"rc": rc, "seconds": round(dt, 2), "found": dec.get("found"),
                             "declined_level": dec.get("declined_level"), "why": str(dec.get("why", ""))[:300],
                             "explained": dec.get("explained_visible_share"), "err": err if rc not in (0, 10) else ""}
        jdump(wd / "geo.json", state)
    for F in grid:
        key = f"d_{F}"
        if key in state and state[key].get("ok") is not None:
            continue
        lad_st = state["d_ladder"]
        d = wd / "geo" / key
        d.mkdir(parents=True, exist_ok=True)
        if lad_st["rc"] == 0:
            fsdir, rc, dt = wd / "geo" / "d_ladder" / "fs", 0, 0.0
            prog = jload(fsdir / "program.json", {}) or {}
            err = ""
        elif lad_st["rc"] == 10 and lad_st.get("found"):
            fsdir = d / "fs"
            rc, prog, dt, err = fs_run([F], fsdir)
        else:  # nothing found (or the ladder failed): the same answer at every level
            fsdir, rc, dt, err = wd / "geo" / "d_ladder" / "fs", lad_st["rc"], 0.0, lad_st.get("err", "")
            prog = jload(fsdir / "program.json", {}) or {}
        dec = prog.get("decision") or {}
        st = {"rc": rc, "seconds": round(dt, 2), "declined": rc == 10, "engine": "terms",
              "families": "+brep_patches" if MODELS[model].get("cad") else "", "from": "ladder" if fsdir.parent.name ==
              "d_ladder" else "single level", "why": str(dec.get("why", ""))[:300],
              "explained": dec.get("explained_visible_share"),
              "guard": [{k: g.get(k) for k in ("level", "pass", "why")} for g in prog.get("guard") or []],
              "err": err if rc not in (0, 10) else ""}
        low = fsdir / f"level_{F}.obj" if rc == 0 else None
        if low is not None and low.is_file():
            st["fs_mesh"] = low.name
            st["fs_faces"] = sum(1 for ln in low.read_text().splitlines() if ln.startswith("f "))
            st["bake"] = bake(src, low, d / "bake")
        st["ok"] = (d / "bake" / "low_baked.glb").is_file()
        st["mesh"] = str(d / "bake" / "low_baked.glb") if st["ok"] else None
        state[key] = st
        log(model, key, {k: v for k, v in st.items() if k not in ("mesh", "guard")})
        jdump(wd / "geo.json", state)
    for F in grid:  # arm e: height bake on b's baked low mesh (its Smart UV)
        key = f"e_{F}"
        b = state.get(f"b_{F}", {})
        if key in state and state[key].get("ok") is not None:
            continue
        st: dict[str, Any] = {"ok": False}
        if b.get("ok"):
            d = wd / "geo" / key
            d.mkdir(parents=True, exist_ok=True)
            npz = d / "disp.npz"
            rc, so, se, dt = blender(HERE / "_blender_rd_disp.py", {"high": str(src), "low": b["mesh"],
                                                                     "size": BAKE_PX, "out_npz": str(npz)},
                                     d / "job.json")
            st.update(rc=rc, seconds=round(dt, 2))
            if rc == 0 and npz.is_file():
                st.update(height_map(npz, d))
                st["ok"] = True
                st["mesh"] = b["mesh"]
            else:
                st["err"] = (se.strip().splitlines() or [""])[-1][:300]
        state[key] = st
        log(model, key, {k: v for k, v in st.items() if k != "mesh"})
        jdump(wd / "geo.json", state)
    jdump(wd / "geo.json", state)
    return state


def dilate(vals: np.ndarray, mask: np.ndarray, rounds: int) -> np.ndarray:
    """Deterministic 8-neighbour propagation of hit texels into empty texels (the bake.py gutter rule)."""
    v, m = vals.copy(), mask.copy()
    for _ in range(rounds):
        if m.all():
            break
        acc = np.zeros_like(v)
        cnt = np.zeros(m.shape, np.float64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sm = np.roll(np.roll(m, dy, 0), dx, 1)
                sv = np.roll(np.roll(v, dy, 0), dx, 1)
                acc += np.where(sm, sv, 0.0)
                cnt += sm
        new = (~m) & (cnt > 0)
        v[new] = acc[new] / cnt[new]
        m = m | new
    return v


def height_map(npz: Path, d: Path) -> dict:
    """Signed height along the low's smooth normal: h = (P_high - P_low) . N_low per texel; 8-bit, centred at 128."""
    z = np.load(npz)
    ext = z["ext"].astype(np.float64)
    lo = z["lo"].astype(np.float64)
    hp, lp, ln = z["hi_pos"].astype(np.float64), z["lo_pos"].astype(np.float64), z["lo_nrm"].astype(np.float64)
    hit = (hp.max(2) > 0.05) & (lp.max(2) > 0.05)
    Ph = (hp - 0.1) / 0.8 * ext + lo
    Pl = (lp - 0.1) / 0.8 * ext + lo
    N = ln * 2.0 - 1.0
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    h = np.where(hit, ((Ph - Pl) * N).sum(2), 0.0)
    hmax = float(np.abs(h[hit]).max()) if hit.any() else 0.0
    hmax = max(hmax, 1e-9)
    h = dilate(h, hit, BAKE_MARGIN)
    v = np.clip(np.round((h / (2.0 * hmax) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    from PIL import Image

    Image.fromarray(v, "L").save(d / "height.png")
    return {"height_png": str(d / "height.png"), "hmax": hmax, "hit_pct": round(100.0 * float(hit.mean()), 2),
            "cage": float(z["cage"])}


# ------------------------------------------------------------------------------------------------------- refb
REFB_PX = 4 * 1024  # reference (b): 4x the largest map side of the grid


def write_plain_glb(mesh: dict, path: Path, normals: bool = True) -> None:
    """POSITION (+ NORMAL) + u32 indices, no UVs, no material: the source mesh with its layout removed."""
    import glb_tools

    P = mesh["P"].astype(np.float32)
    N = (mesh["N"] if mesh.get("N") is not None else rate.smooth_normals(mesh["P"], mesh["F"])).astype(np.float32)
    I = mesh["F"].astype(np.uint32).ravel()
    b, views = bytearray(), []
    blobs = (P.tobytes(), N.tobytes(), I.tobytes()) if normals else (P.tobytes(), I.tobytes())
    for bl in blobs:
        b.extend(b"\0" * (-len(b) % 4))
        views.append({"buffer": 0, "byteOffset": len(b), "byteLength": len(bl)})
        b.extend(bl)
    js = {"asset": {"version": "2.0", "generator": "fymesher scripts/rd"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(b)}], "bufferViews": views,
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3",
                         "min": P.min(0).tolist(), "max": P.max(0).tolist()},
                        {"bufferView": 1, "componentType": 5126, "count": len(P), "type": "VEC3"},
                        {"bufferView": 2, "componentType": 5125, "count": len(I), "type": "SCALAR"}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}]}
    if not normals:
        js["accessors"] = [js["accessors"][0], dict(js["accessors"][2], bufferView=1)]
        js["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]
    glb_tools.write_glb(path, js, bytes(b))


def refb_alpha_fix(baked: Path) -> dict:
    """bake.py writes ONE material for the whole atlas; when one source material is alphaMode BLEND (the glass of
    obja-gas-stove-056ccf) the whole baked object becomes BLEND and EEVEE draws its opaque panels see-through (measured:
    FLIP 0.47 of the re-baked reference against the source). For the REFERENCE only, such a material is switched to
    MASK at cutoff 0.5 (opaque texels opaque, clear texels cut); arms b-e keep bake.py's output as it is."""
    import glb_tools

    js, bins = rate.read_glb(baked)
    blend = [m for m in js.get("materials", []) if m.get("alphaMode") == "BLEND"]
    if not blend:
        return {"alpha_fix": None}
    for m in blend:
        m["alphaMode"] = "MASK"
        m["alphaCutoff"] = 0.5
    out = baked.with_name("low_baked_mask.glb")
    glb_tools.write_glb(out, js, bins)
    return {"alpha_fix": "BLEND -> MASK 0.5", "mesh": str(out)}


def refb_needed(model: str, src: Path) -> bool:
    """Reference (b) differs from (a) only when the source has a map that is rendered (a layout an arm can inherit):
    clay models render the normal map only; a vertex-colour source has no layout."""
    js, _ = rate.read_glb(src)
    roles = material_roles(js)
    if MODELS[model].get("clay"):
        roles = {k: v for k, v in roles.items() if v == "normal"}
    return bool(roles)


def refb(model: str, wd: Path) -> dict:
    """Reference (b): the source mesh re-parameterised once (Smart UV, as arms b-e) and re-baked from the source at
    REFB_PX with scripts/bake/bake.py; rendered like a candidate (name `refB`) and used as a second ground truth."""
    src = wd / "src.glb"
    st = jload(wd / "refb.json", {}) or {}
    if st.get("ok") and "alpha_fix" not in st:
        st.update(refb_alpha_fix(Path(st["mesh"])))
        jdump(wd / "refb.json", st)
    if st.get("ok") is not None:
        return st
    if not refb_needed(model, src):
        st = {"ok": False, "same_as_a": True, "why": "no rendered map: no layout to inherit, (b) == (a)"}
        jdump(wd / "refb.json", st)
        return st
    d = wd / "refb"
    d.mkdir(parents=True, exist_ok=True)
    write_plain_glb(rate.read_mesh(src), d / "low_nouv.glb")
    st = {"bake": bake(src, d / "low_nouv.glb", d / "bake", REFB_PX), "size": REFB_PX}
    st["ok"] = (d / "bake" / "low_baked.glb").is_file()
    st["mesh"] = str(d / "bake" / "low_baked.glb") if st["ok"] else None
    if st["ok"]:
        st.update(refb_alpha_fix(d / "bake" / "low_baked.glb"))
    log(model, "refb", st)
    jdump(wd / "refb.json", st)
    return st


# ------------------------------------------------------------------------------------------------------- cands
def material_roles(js: dict) -> dict[int, str]:
    """image index -> role, from the glTF material slots (packed ORM counts once, as metalrough)."""
    roles: dict[int, str] = {}
    prio = {"normal": 5, "basecolor": 4, "metalrough": 3, "emissive": 2, "occlusion": 1}

    def src(ti: int) -> int | None:
        t = js["textures"][ti]
        return t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))

    for m in js.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        for role, ref in (("basecolor", pbr.get("baseColorTexture")), ("metalrough", pbr.get("metallicRoughnessTexture")),
                          ("normal", m.get("normalTexture")), ("occlusion", m.get("occlusionTexture")),
                          ("emissive", m.get("emissiveTexture"))):
            if ref is None:
                continue
            s = src(ref["index"])
            if s is None:
                continue
            if s not in roles or prio[role] > prio[roles[s]]:
                if not (roles.get(s) == "metalrough" and role == "occlusion"):
                    roles[s] = role
    return roles


def load_image(js: dict, bins: bytes, ii: int) -> np.ndarray:
    import io

    from PIL import Image

    im = js["images"][ii]
    bv = js["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(bins[o: o + bv["byteLength"]])).convert("RGBA"))


def resize_to(rgba: np.ndarray, S: int) -> np.ndarray:
    """Longest side -> S. A power-of-two downscale is repeated 2x2 box filtering (the mip chain); else a box resize."""
    from PIL import Image

    h, w = rgba.shape[:2]
    scale = S / max(h, w)
    if scale >= 1.0:
        return rgba
    im = Image.fromarray(rgba, "RGBA")
    while max(im.size) >= 2 * S and im.size[0] % 2 == 0 and im.size[1] % 2 == 0:
        im = im.reduce(2)
    if max(im.size) != S:
        im = im.resize((max(1, round(im.size[0] * S / max(im.size))), max(1, round(im.size[1] * S / max(im.size)))),
                       Image.Resampling.BOX)
    return np.asarray(im)


def swap_images(js: dict, bins: bytes, new_png: dict[int, bytes], drop_normal: bool = False) -> tuple[dict, bytes]:
    import copy

    js = copy.deepcopy(js)
    b = bytearray(bins)
    for ii, data in new_png.items():
        b.extend(b"\0" * (-len(b) % 4))
        js["bufferViews"].append({"buffer": 0, "byteOffset": len(b), "byteLength": len(data)})
        b.extend(data)
        js["images"][ii] = {"bufferView": len(js["bufferViews"]) - 1, "mimeType": "image/png",
                            "name": js["images"][ii].get("name", f"img{ii}")}
    if drop_normal:
        for m in js.get("materials", []):
            m.pop("normalTexture", None)
    js["buffers"] = [{"byteLength": len(b)}]
    return js, bytes(b)


_KTX_CACHE: dict[str, int | None] = {}


def maps_rate(js: dict, bins: bytes, S: int, cdir: Path, drop_normal: bool = False) -> tuple[list[dict], dict[int, bytes]]:
    roles = material_roles(js)
    recs, new_png = [], {}
    for ii, role in sorted(roles.items()):
        if drop_normal and role == "normal":
            continue
        img = resize_to(load_image(js, bins, ii), S)
        key = hashlib.sha256(img.tobytes() + role.encode()).hexdigest()
        rec, dec = rate.map_rate(img, role, ktx=False)
        if key not in _KTX_CACHE:
            _KTX_CACHE[key] = rate.ktx2_bytes(img, role, workdir=str(cdir))
        rec["ktx2_bytes"] = _KTX_CACHE[key]
        rec["image"] = ii
        span = img.reshape(-1, 4).max(0).astype(int) - img.reshape(-1, 4).min(0).astype(int)
        if int(span.max()) <= 1:  # a flat map ships as a glTF factor (bake.py's CONST_LSB rule): ~0 bits
            rec.update(constant=True, gpu_bytes=0, png_bytes=0, ktx2_bytes=0)
        recs.append(rec)
        new_png[ii] = rate.png_bytes(dec, "RGBA")
    return recs, new_png


def write_vcol_glb(mesh: dict, colors: np.ndarray, path: Path, factors: dict) -> None:
    """A plain GLB: POSITION, NORMAL, COLOR_0 (RGBA8 normalised), u32 indices, one material without textures."""
    import glb_tools

    P = mesh["P"].astype(np.float32)
    N = (mesh["N"] if mesh.get("N") is not None else rate.smooth_normals(mesh["P"], mesh["F"])).astype(np.float32)
    C = np.clip(np.round(colors * 255), 0, 255).astype(np.uint8)
    I = mesh["F"].astype(np.uint32).ravel()
    blobs = [P.tobytes(), N.tobytes(), C.tobytes(), I.tobytes()]
    views, off, b = [], 0, bytearray()
    for bl in blobs:
        b.extend(b"\0" * (-len(b) % 4))
        views.append({"buffer": 0, "byteOffset": len(b), "byteLength": len(bl)})
        b.extend(bl)
    n = len(P)
    js = {"asset": {"version": "2.0", "generator": "fymesher scripts/rd"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(b)}], "bufferViews": views,
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3",
                         "min": P.min(0).tolist(), "max": P.max(0).tolist()},
                        {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
                        {"bufferView": 2, "componentType": 5121, "normalized": True, "count": n, "type": "VEC4"},
                        {"bufferView": 3, "componentType": 5125, "count": len(I), "type": "SCALAR"}],
          "materials": [{"name": "vcol", "pbrMetallicRoughness": {"metallicFactor": factors.get("metallic", 0.0),
                                                                  "roughnessFactor": factors.get("roughness", 0.5)}}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3,
                                      "material": 0}]}]}
    glb_tools.write_glb(path, js, bytes(b))


def sample_basecolor(src_js: dict, src_bins: bytes, mesh: dict) -> tuple[np.ndarray, dict]:
    """Per-vertex colour = source base-colour texture (bilinear) x factor at the vertex UV (the keep-UV mesh carries the
    source UVs). Also the mean metallic / roughness of the source (the factors the vertex-colour arm ships)."""
    mats = src_js.get("materials", [])
    m0 = mats[0] if mats else {}
    pbr = m0.get("pbrMetallicRoughness", {})
    fac = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), np.float64)
    n = len(mesh["P"])
    col = np.tile(fac, (n, 1))
    roles = material_roles(src_js)
    bc = [ii for ii, r in roles.items() if r == "basecolor"]
    if bc and mesh.get("UV") is not None:
        img = load_image(src_js, src_bins, bc[0]).astype(np.float64) / 255.0
        h, w = img.shape[:2]
        u = np.mod(mesh["UV"][:, 0], 1.0) * w - 0.5
        v = np.mod(mesh["UV"][:, 1], 1.0) * h - 0.5
        x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fx, fy = (u - x0)[:, None], (v - y0)[:, None]

        def px(x, y):
            return img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]

        c = (px(x0, y0) * (1 - fx) * (1 - fy) + px(x0 + 1, y0) * fx * (1 - fy) + px(x0, y0 + 1) * (1 - fx) * fy
             + px(x0 + 1, y0 + 1) * fx * fy)
        col = col * c
    mr = [ii for ii, r in roles.items() if r == "metalrough"]
    factors = {"metallic": float(pbr.get("metallicFactor", 1.0)), "roughness": float(pbr.get("roughnessFactor", 1.0))}
    if mr:
        t = load_image(src_js, src_bins, mr[0]).astype(np.float64) / 255.0
        factors["metallic"] *= float(t[:, :, 2].mean())
        factors["roughness"] *= float(t[:, :, 1].mean())
    if not mats:
        factors = {"metallic": 0.0, "roughness": 0.5}
    return col, factors


def cands(model: str, wd: Path) -> list[dict]:
    import glb_tools

    state = jload(wd / "geo.json", {})
    src = wd / "src.glb"
    sjs, sbins = rate.read_glb(src)
    clay = bool(MODELS[model].get("clay"))
    out: list[dict] = jload(wd / "cands.json", []) or []
    done = {c["name"] for c in out}
    ref_mesh = rate.read_mesh(src)

    def add(c: dict) -> None:
        out.append(c)
        done.add(c["name"])
        jdump(wd / "cands.json", out)

    # the source itself (arm a at the input face count, maps at S): the "no reduction" points
    geoms: list[tuple[str, int, Path, dict]] = []
    geoms.append(("a", state["faces_in"], src, {}))
    for key, st in sorted(state.items()):
        if not isinstance(st, dict) or "_" not in key or not st.get("ok"):
            continue
        arm, F = key.split("_")
        if arm == "a" and int(F) not in F_GRID:
            continue
        geoms.append((arm, int(F), Path(st["mesh"]), st))
    for arm, F, mpath, st in geoms:
        js, bins = rate.read_glb(mpath)
        mesh = rate.read_mesh(mpath)
        sizes = S_GRID if material_roles(js) else [0]
        for S in sizes:
            name = f"{arm}_{F}_{S}"
            if name in done:
                continue
            cdir = wd / "cand" / name
            cdir.mkdir(parents=True, exist_ok=True)
            vc = bool(MODELS[model].get("vcol")) and arm == "a" and mesh.get("C") is not None
            mr = rate.mesh_rate(mesh, uv=mesh.get("UV") is not None, color=vc)
            maps: list[dict] = []
            c: dict[str, Any] = {"name": name, "arm": arm, "faces_target": F, "S": S, "faces": len(mesh["F"])}
            if vc:  # RD2: a vertex-colour source: arm a carries COLOR_0 through the attribute decimate (no maps)
                c.update(vcol=True, factors={"metallic": 0.0, "roughness": 0.5})
            roles = material_roles(js)
            if clay:  # clay models: only the normal map carries information (colour / ORM are not rendered)
                keep = {ii for ii, r in roles.items() if r == "normal"}
            else:
                keep = set(roles)
            if S and roles:
                recs, new_png = maps_rate(js, bins, S, cdir, drop_normal=(arm == "e"))
                maps = [r for r in recs if r["image"] in keep]
                js2, bins2 = swap_images(js, bins, new_png, drop_normal=(arm == "e"))
                glb_tools.write_glb(cdir / "cand.glb", js2, bins2)
                c["path"] = str(cdir / "cand.glb")
            else:
                c["path"] = str(mpath)
            if arm == "e":
                from PIL import Image

                h = np.asarray(Image.open(st["height_png"]).convert("RGBA"))
                h = resize_to(h, S if S else BAKE_PX)
                hrec, hdec = rate.map_rate(h, "height", ktx=True, workdir=str(cdir))
                Image.fromarray(hdec[:, :, 0], "L").save(cdir / "height.png")
                maps.append(hrec)
                side = h.shape[0]
                # tessellation: Simple subdivision to the level whose triangle count is closest to side^2 / 2 (one
                # micro-triangle per two height texels), at most DISP_TRI_CAP rendered triangles
                fb = len(mesh["F"])
                lev = 0
                for L in range(1, 8):
                    tris = 6 * fb * 4 ** (L - 1)  # a triangle -> 3 quads -> 6 triangles, then x4 per level
                    if tris > DISP_TRI_CAP or abs(math.log(tris / (side * side / 2))) > abs(
                            math.log(max(6 * fb * 4 ** (lev - 1) if lev else fb, 1) / (side * side / 2))):
                        break
                    lev = L
                c["height"] = {"png": str(cdir / "height.png"), "strength": 2.0 * st["hmax"], "levels": lev}
                c["drop_normal"] = True
                c["scalar_bytes"] = 4  # the height scale ships as one float
            c["mesh_rate"] = mr
            c["maps"] = maps
            add(c)
    # arm f: vertex colour only, from the keep-UV meshes (+ the source)
    if not clay and not MODELS[model].get("vcol"):  # vertex-colour source: arm a already IS the vertex-colour arm
        fgeo = [("f", state["faces_in"], src)] + [("f", int(k.split("_")[1]), Path(v["mesh"]))
                                                  for k, v in sorted(state.items())
                                                  if k.startswith("a_") and isinstance(v, dict) and v.get("ok")]
        for arm, F, mpath in fgeo:
            name = f"f_{F}_0"
            if name in done:
                continue
            cdir = wd / "cand" / name
            cdir.mkdir(parents=True, exist_ok=True)
            mesh = rate.read_mesh(mpath)
            col, factors = sample_basecolor(sjs, sbins, mesh)
            m2 = dict(mesh)
            m2["C"] = col
            m2["UV"] = None
            write_vcol_glb(m2, col, cdir / "cand.glb", factors)
            mr = rate.mesh_rate(m2, uv=False, color=True)
            add({"name": name, "arm": "f", "faces_target": F, "S": 0, "faces": len(mesh["F"]),
                 "path": str(cdir / "cand.glb"), "vcol": True, "factors": factors, "mesh_rate": mr, "maps": [],
                 "scalar_bytes": 8})
    for c in out:
        tot_gpu = c["mesh_rate"]["gpu_bytes"] + sum(m["gpu_bytes"] for m in c["maps"]) + c.get("scalar_bytes", 0)
        disk_mesh = c["mesh_rate"].get("draco_bytes") or c["mesh_rate"]["meshopt_zstd_bytes"]
        ktx = [m.get("ktx2_bytes") for m in c["maps"]]
        c["R_gpu"] = int(tot_gpu)
        ok = all(k is not None for k in ktx)
        c["R_disk"] = int(disk_mesh + sum(k for k in ktx if k) + c.get("scalar_bytes", 0)) if ok else None
        c["R_disk_meshopt"] = int(c["mesh_rate"]["meshopt_zstd_bytes"] + sum(k for k in ktx if k)
                                  + c.get("scalar_bytes", 0)) if ok else None
        c["R_disk_png"] = int(disk_mesh + sum(m["png_bytes"] for m in c["maps"]) + c.get("scalar_bytes", 0))
        c["mesh_bytes_gpu"] = c["mesh_rate"]["gpu_bytes"]
        c["map_bytes_gpu"] = int(sum(m["gpu_bytes"] for m in c["maps"]))
    jdump(wd / "cands.json", out)
    return out


# ------------------------------------------------------------------------------------------------------- render
def render(model: str, wd: Path) -> dict:
    cs = jload(wd / "cands.json", [])
    clay = bool(MODELS[model].get("clay"))
    rdir = wd / "render"
    groups: dict[str, list] = {"ref": [{"name": "ref"}]}
    rb = jload(wd / "refb.json", {}) or {}
    if rb.get("ok"):
        groups["ref"].append({"name": "refB", "path": rb["mesh"]})
    for c in cs:
        if c["S"] and c["S"] not in S_GRID:
            continue
        groups.setdefault(c["arm"], []).append({k: c[k] for k in ("name", "path", "vcol", "factors", "height",
                                                                  "drop_normal") if k in c})
    res = {}
    for g, lst in groups.items():
        todo = [c for c in lst if not (rdir / c["name"] / "info.json").is_file()]
        if not todo:
            continue
        for i in range(0, len(todo), 24):  # <= 24 candidates per Blender process (inside the 900 s cap)
            part = todo[i:i + 24]
            rc, so, se, dt = blender(HERE / "_blender_rd_render.py", {"source": str(wd / "src.glb"),
                                                                       "res": RENDER_RES, "samples": 16,
                                                                       "clay": clay, "out": str(rdir),
                                                                       "cands": part},
                                     wd / f"render_job_{g}_{i}.json")
            res[f"{g}_{i}"] = {"rc": rc, "seconds": round(dt, 1), "n": len(part)}
            log(model, "render", g, i, res[f"{g}_{i}"], (se.strip().splitlines() or [""])[-1][:200] if rc else "")
    return res


# ------------------------------------------------------------------------------------------------------- score
def flip_masked(ref: np.ndarray, cand: np.ndarray, mask: np.ndarray) -> float:
    import flip_evaluator as fe

    import metrics

    # crop to the mask's bounding box + FLIP_PAD px of composited background (the FLIP filters see the same
    # neighbourhood as on the full frame up to the pad; measured max |delta| in the hand-back)
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - FLIP_PAD), min(mask.shape[0], ys.max() + FLIP_PAD + 1)
    x0, x1 = max(0, xs.min() - FLIP_PAD), min(mask.shape[1], xs.max() + FLIP_PAD + 1)
    a = metrics.composite(ref[y0:y1, x0:x1]) / 255.0
    b = metrics.composite(cand[y0:y1, x0:x1]) / 255.0
    err, _, _ = fe.evaluate(a.astype(np.float32), b.astype(np.float32), "LDR", applyMagma=False)
    err = np.asarray(err)
    if err.ndim == 3:
        err = err[:, :, 0]
    return float(err[mask[y0:y1, x0:x1]].mean())


def image_scores(ref_dir: Path, cand_dir: Path) -> dict:
    import metrics

    out: dict[str, Any] = {}
    allp, allf, ious = [], [], []
    for k in range(3):
        ps, fs = [], []
        for i in range(12):
            a = metrics.load_rgba(ref_dir / f"r{k}_v{i}.png")
            b = metrics.load_rgba(cand_dir / f"r{k}_v{i}.png")
            ps.append(metrics.psnr(a, b))
            fs.append(flip_masked(a, b, metrics.union_mask(a, b)))
            if k == 0:
                ious.append(metrics.sil_iou(a, b))
        out[f"psnr_r{k}"] = round(float(np.mean(ps)), 3)
        out[f"flip_r{k}"] = round(float(np.mean(fs)), 5)
        allp += ps
        allf += fs
    out["psnr_mean"] = round(float(np.mean(allp)), 3)
    out["psnr_worst"] = round(float(np.min(allp)), 3)
    out["flip_mean"] = round(float(np.mean(allf)), 5)
    out["flip_worst"] = round(float(np.max(allf)), 5)
    out["sil_iou_mean"] = round(float(np.mean(ious)), 5)
    out["sil_iou_min"] = round(float(np.min(ious)), 5)
    return out


SCORE_WORKERS = int(os.environ.get("RD_SCORE_WORKERS", "4"))


def _score_job(args: tuple[str, str, str]) -> tuple[str, dict]:
    ref_dir, rdir, name = args
    t0 = time.perf_counter()
    s = image_scores(Path(ref_dir), Path(rdir) / name)
    s["score_s"] = round(time.perf_counter() - t0, 2)
    return name, s


def _pool_scores(ref_dir: Path, rdir: Path, names: list[str]):
    """FLIP / PSNR of many candidates against one reference, SCORE_WORKERS processes (each single-threaded)."""
    if not names:
        return
    jobs = [(str(ref_dir), str(rdir), n) for n in names]
    if SCORE_WORKERS <= 1:
        for j in jobs:
            yield _score_job(j)
        return
    import multiprocessing as mp

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    with mp.get_context("spawn").Pool(SCORE_WORKERS) as pool:
        yield from pool.imap_unordered(_score_job, jobs)


def score(model: str, wd: Path, cli: str) -> list[dict]:
    cs = jload(wd / "cands.json", [])
    sc = jload(wd / "scores.json", {}) or {}
    rdir = wd / "render"
    geo_sc = jload(wd / "bench_scores.json", {}) or {}
    cs = [c for c in cs if c["S"] == 0 or c["S"] in S_GRID]  # the RD2 grid (off-grid rows of earlier runs: kept, unused)
    todo = [c["name"] for c in cs if c["name"] not in sc and (rdir / c["name"] / "info.json").is_file()]
    for name, s in _pool_scores(rdir / "ref", rdir, todo):
        s["render"] = jload(rdir / name / "info.json", {})
        sc[name] = s
        jdump(wd / "scores.json", sc)
    # RD2 reference (b): every candidate (and reference (a) itself, the floor of (b)) against the re-baked source
    if (rdir / "refB" / "info.json").is_file():
        sb = jload(wd / "scores_b.json", {}) or {}
        todo = [n for n in [c["name"] for c in cs] + ["ref"] if n not in sb and (rdir / n / "info.json").is_file()]
        for name, s in _pool_scores(rdir / "refB", rdir, todo):
            sb[name] = s
            jdump(wd / "scores_b.json", sb)
    if not (wd / "scores_a_floor.json").is_file() and (rdir / "refB" / "info.json").is_file():
        jdump(wd / "scores_a_floor.json", image_scores(rdir / "ref", rdir / "refB"))  # refB against (a)
    # geometric measures once per mesh (the maps do not change the mesh)
    for c in cs:
        gkey = f"{c['arm']}_{c['faces_target']}"
        if c["arm"] == "e" or gkey in geo_sc:
            continue
        rc, so, se, dt = fym(cli, ["bench-score", wd / "src.glb", c["path"]], 900)
        try:
            j = json.loads(so)
        except ValueError:
            j = {"status": f"exit {rc}"}
        m = j.get("metrics") or {}
        geo_sc[gkey] = {k: m.get(k, j.get(k)) for k in ("status", "mean_vis", "haus_vis", "normal_dev_vis_deg",
                                                        "sil_iou_min", "mean_all", "haus_all")}
        geo_sc[gkey]["d"] = j.get("d")  # the reference's bounding-box diagonal (distances are in model units)
        geo_sc[gkey]["seconds"] = round(dt, 2)
        jdump(wd / "bench_scores.json", geo_sc)
    # tex_err.py (renderer-free colour error) on the keep-UV rows: its own UVs + the input texture
    te = jload(wd / "tex_err.json", {}) or {}
    if not MODELS[model].get("clay"):
        for c in cs:
            if c["arm"] != "a" or c["name"] in te:
                continue
            rc, so, se, dt = run(["timeout", "-s", "KILL", "600", "prlimit", "--as=8000000000", sys.executable,
                                  REPO / "scripts/attrs/tex_err.py", wd / "src.glb", c["path"], "--n", "100000"], 660)
            try:
                te[c["name"]] = json.loads(so.strip().splitlines()[-1])
            except (ValueError, IndexError):
                te[c["name"]] = {"rc": rc, "err": se.strip()[-200:]}
            jdump(wd / "tex_err.json", te)
    return cs


# ------------------------------------------------------------------------------------------------------- view
def view(model: str, wd: Path, out: Path, budget_kib: int) -> dict:
    """A .blend with the source and, per arm, the best (lowest FLIP mean) candidate whose R_gpu <= the budget."""
    cs = {c["name"]: c for c in jload(wd / "cands.json", []) if c["S"] == 0 or c["S"] in S_GRID}
    sc = jload(wd / "scores.json", {}) or {}
    sb = jload(wd / "scores_b.json", {}) or {}
    rows = [dict(cs[n], **s, flip_b=(sb.get(n) or s).get("flip_mean")) for n, s in sc.items() if n in cs]
    picks = []
    for arm in ARMS:  # RD2: picked by FLIP against reference (b) (== (a) where the source has no rendered map)
        p = hull.best_under([r for r in rows if r["arm"] == arm], budget_kib * 1024, lambda r: r["R_gpu"],
                            lambda r: r["flip_b"])
        if p is None:
            continue
        lab = (f"{arm}: {ARMS[arm]}\nF {p['faces']}  S {p['S']}\nmesh {p['mesh_bytes_gpu'] * 8 / 1e6:.2f} Mbit  "
               f"maps {p['map_bytes_gpu'] * 8 / 1e6:.2f} Mbit\nFLIP (a) {p['flip_mean']:.3f}  FLIP (b) {p['flip_b']:.3f}")
        picks.append({k: p[k] for k in ("name", "path", "vcol", "factors", "height", "drop_normal") if k in p} |
                     {"label": lab})
    out.mkdir(parents=True, exist_ok=True)
    blend = out / f"{model}_{budget_kib}KiB.blend"
    rc, so, se, dt = blender(HERE / "_blender_rd_view.py", {"source": str(wd / "src.glb"), "cands": picks,
                                                             "clay": bool(MODELS[model].get("clay")),
                                                             "out_blend": str(blend)}, wd / "view_job.json")
    res = {"rc": rc, "blend": str(blend), "picks": [p["name"] for p in picks], "seconds": round(dt, 1),
           "err": (se.strip().splitlines() or [""])[-1][:200] if rc else ""}
    log(model, "view", res)
    return res


# ------------------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--step", required=True, choices=("geo", "refb", "cands", "render", "score", "geod", "all", "report", "view"))
    ap.add_argument("--budget-kib", type=int, default=1176)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""))
    a = ap.parse_args(argv)
    if a.step == "report":
        import report_v2

        return report_v2.main(a.work, a.out or REPO / "out" / "rd_v02")
    if not a.model:
        ap.error("--model is required")
    wd = a.work / a.model
    wd.mkdir(parents=True, exist_ok=True)
    if a.step == "view":
        return 0 if view(a.model, wd, (a.out or REPO / "out" / "rd_v02") / "view", a.budget_kib)["rc"] == 0 else 1
    t0 = time.perf_counter()
    times = jload(wd / "times.json", {}) or {}
    for step in (("geo", "refb", "cands", "render", "score", "geod") if a.step == "all" else (a.step,)):
        s0 = time.perf_counter()
        if step == "geo":
            geo(a.model, wd, a.fymesher)
        elif step == "refb":
            refb(a.model, wd)
        elif step == "geod":
            import geodist

            geodist.run_model(a.model, wd)
        elif step == "cands":
            cands(a.model, wd)
        elif step == "render":
            render(a.model, wd)
        elif step == "score":
            score(a.model, wd, a.fymesher)
        times[step] = round(times.get(step, 0.0) + time.perf_counter() - s0, 1)
        jdump(wd / "times.json", times)
        log(a.model, step, "done", round(time.perf_counter() - s0, 1), "s")
    log(a.model, "total", round(time.perf_counter() - t0, 1), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
