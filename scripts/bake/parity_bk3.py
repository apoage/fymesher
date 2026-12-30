#!/usr/bin/env python3
"""FYM-BK3 Stage S2 parity harness: internal baker (`fymesher bake`) vs Blender Cycles reference (`scripts/bake/bake.py`)
across the 8 pre-registered public models at 1k (1024) and 2k (2048), plus the surveyed-cage / thin-wall
'better than reference' side-by-side render comparison.

Containment discipline:
- One model and one resolution at a time, strictly sequential.
- Every subprocess runs under `timeout -s KILL` and `prlimit --as`; Blender runs under `orch-res run blender` with
  isolated temporary `BLENDER_USER_*` directories under `$TMPDIR` (never `~/.config/blender`).
- No mesh > 400k faces is ever loaded into Python.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

REPO_ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parent.name == "bake") else Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bake"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bake" / "study"))
import bake_mem as bm  # noqa: E402
import metrics as study_metrics  # noqa: E402

BENCH_RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"

# Exact 8 pre-registered H3 models (3 PBR props, 2 scans, 1 CAD, 2 generated)
PREREGISTERED_MODELS = [
    ("khr-water-bottle", "pbr_prop", "khr-water-bottle/WaterBottle.glb", 800),
    ("khr-lantern", "pbr_prop", "khr-lantern/Lantern.glb", 900),
    ("khr-boombox", "pbr_prop", "khr-boombox/BoomBox.glb", 1000),
    ("si-lincoln-life-mask", "scan", "si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb", 10000),
    ("si-apollo11-cm-exterior", "scan", "si-apollo11-cm-exterior/apollo_exterior-150k-4096.glb", 12000),
    ("fandisk", "cad", "fandisk/fandisk.obj", 1800),
    ("arena-spar3d-fox", "generated", "arena-spar3d-fox/a_fox.glb", 3500),
    ("arena-trellis2-baseball-hat", "generated", "arena-trellis2-baseball-hat/a_black_baseball_hat.glb", 12000),
]


def isolated_blender_env(tmp_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    buser = tmp_root / "blender_user"
    for sub in ("config", "scripts", "datafiles", "xdg_config", "xdg_cache"):
        (buser / sub).mkdir(parents=True, exist_ok=True)
    env["BLENDER_USER_CONFIG"] = str(buser / "config")
    env["BLENDER_USER_SCRIPTS"] = str(buser / "scripts")
    env["BLENDER_USER_DATAFILES"] = str(buser / "datafiles")
    env["XDG_CONFIG_HOME"] = str(buser / "xdg_config")
    env["XDG_CACHE_HOME"] = str(buser / "xdg_cache")
    env["TMPDIR"] = str(tmp_root)
    return env


def run_checked(argv: list[str], *, env: dict[str, str], cwd: Path | None = None, label: str = "") -> subprocess.CompletedProcess:
    cp = subprocess.run(argv, env=env, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(
            f"{label or argv[0]} failed (exit {cp.returncode}):\nSTDOUT:\n{cp.stdout[-1200:]}\nSTDERR:\n{cp.stderr[-1200:]}"
        )
    return cp


def stage_fandisk_textured(cli_exe: Path, raw_obj: Path, stage_dir: Path, env: dict[str, str]) -> Path:
    """Pair CAD `fandisk.obj` with UVs (`fymesher uv`, geometry untouched) + a neutral clay `.mtl` & `clay.png` in
    `$TMPDIR` so `scripts/bake/bake.py` accepts it as a textured input."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_obj = stage_dir / "fandisk_clay.obj"
    if out_obj.is_file():
        return out_obj
    uv_obj = stage_dir / "_fandisk_uv.obj"
    run_checked(
        [
            "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
            str(cli_exe), "uv", str(raw_obj), "-o", str(uv_obj), "--texture-size", "1024", "--margin-px", "6",
            "--allow-open",
        ],
        env=env,
        label="fandisk uv",
    )
    clay_png = stage_dir / "clay.png"
    Image.new("RGB", (16, 16), (188, 186, 180)).save(clay_png)
    mtl_path = stage_dir / "fandisk_clay.mtl"
    mtl_path.write_text(
        "newmtl clay\nKd 1.0 1.0 1.0\nPr 0.55\nPm 0.0\nd 1.0\nmap_Kd clay.png\n",
        encoding="utf-8",
    )
    body_lines = [
        ln for ln in uv_obj.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("mtllib ") and not ln.startswith("usemtl ")
    ]
    out_lines = ["mtllib fandisk_clay.mtl", "usemtl clay"] + body_lines
    out_obj.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    uv_obj.unlink(missing_ok=True)
    return out_obj


def prepare_low_mesh(
    cli_exe: Path,
    high_path: Path,
    target_faces: int,
    work_dir: Path,
    env: dict[str, str],
) -> Path:
    """Build a reduced unwrapped low mesh (`0` flipped, `0` overlapping UVs in `[0, 1]^2`) shared by both bakers."""
    low_uv = work_dir / "low_uv.glb"
    if low_uv.is_file():
        return low_uv
    work_dir.mkdir(parents=True, exist_ok=True)
    low_dec = work_dir / "low_dec.glb"
    run_checked(
        [
            "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
            str(cli_exe), "decimate", str(high_path), "-o", str(low_dec),
            "--target-faces", str(target_faces), "--allow-open",
        ],
        env=env,
        label=f"decimate {high_path.name}",
    )
    cp = subprocess.run(
        [
            "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
            str(cli_exe), "uv", str(low_dec), "-o", str(low_uv),
            "--texture-size", "2048", "--margin-px", "8", "--allow-open",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if cp.returncode != 0:
        # Generator meshes with internal non-manifold sheets: run `clean` then `decimate` + `uv`
        cleaned = work_dir / "low_clean.glb"
        run_checked(
            [
                "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                str(cli_exe), "clean", str(high_path), "-o", str(cleaned), "--allow-open",
            ],
            env=env,
            label=f"clean {high_path.name}",
        )
        run_checked(
            [
                "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                str(cli_exe), "decimate", str(cleaned), "-o", str(low_dec),
                "--target-faces", str(target_faces), "--allow-open",
            ],
            env=env,
            label=f"decimate cleaned {high_path.name}",
        )
        cleaned.unlink(missing_ok=True)
        run_checked(
            [
                "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                str(cli_exe), "uv", str(low_dec), "-o", str(low_uv),
                "--texture-size", "2048", "--margin-px", "8", "--allow-open",
            ],
            env=env,
            label=f"uv cleaned {high_path.name}",
        )
    low_dec.unlink(missing_ok=True)
    return low_uv


def glb_uv_interior_mask(glb_path: Path, size: int) -> np.ndarray:
    """Rasterize the exact UV-covered texel mask of `low_uv.glb` in top-down PNG orientation (`V-down`, matching glTF
    `TEXCOORD_0` and `Image.open`) and erode by 1 px so seam-border partial-coverage and dilated empty gutters are
    excluded, matching H3's pre-registered 'mutually hit interior texels' metric."""
    b = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + jlen])
    bin_off = 20 + jlen + 8

    def read_acc(idx: int) -> np.ndarray:
        acc = g["accessors"][idx]
        bv = g["bufferViews"][acc["bufferView"]]
        off = bin_off + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        cnt = acc["count"]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        return np.frombuffer(b, dtype=dt, count=cnt * k, offset=off).reshape(cnt, k)

    mask = np.zeros((size, size), dtype=bool)
    for mesh in g.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "TEXCOORD_0" not in attrs:
                continue
            uv = read_acc(attrs["TEXCOORD_0"]).astype(np.float64)
            if "indices" in prim:
                ind = read_acc(prim["indices"]).ravel()
                tris_px = uv[ind.reshape(-1, 3)] * float(size)
            else:
                tris_px = uv.reshape(-1, 3, 2) * float(size)
            bm.raster_triangles(mask, tris_px)
    eroded = binary_erosion(mask, iterations=1)
    return eroded if int(eroded.sum()) >= 64 else mask


def map_psnr_u8(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    if mask is not None and mask.any():
        diff = af[mask] - bf[mask]
    else:
        diff = af - bf
    mse = float(np.mean(diff * diff))
    return 60.0 if mse <= 1e-12 else min(60.0, 10.0 * math.log10(255.0 * 255.0 / mse))


def normal_angle_stats(ref_rgb: np.ndarray, int_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    r = ref_rgb[mask].astype(np.float64) / 255.0 * 2.0 - 1.0
    i = int_rgb[mask].astype(np.float64) / 255.0 * 2.0 - 1.0
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    in_ = np.linalg.norm(i, axis=1, keepdims=True)
    r = r / np.maximum(rn, 1e-12)
    i = i / np.maximum(in_, 1e-12)
    dots = np.clip(np.sum(r * i, axis=1), -1.0, 1.0)
    degs = np.degrees(np.arccos(dots))
    return float(np.mean(degs)), float(np.percentile(degs, 95.0))


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def mr_image_or_factor(bake_dir: Path, rep: dict, size: int, is_ref: bool) -> np.ndarray:
    png = bake_dir / "metallicRoughness.png"
    if png.is_file():
        return load_rgb(png)[:, :, 1:3]  # G = Roughness, B = Metallic
    mat = rep.get("material", {})
    rgh = mat.get("roughness_factor")
    met = mat.get("metallic_factor")
    if rgh is None:
        rgh = 1.0
    if met is None:
        met = 0.0
    arr = np.empty((size, size, 2), dtype=np.uint8)
    arr[:, :, 0] = int(round(float(rgh) * 255.0))
    arr[:, :, 1] = int(round(float(met) * 255.0))
    return arr


def em_image_or_factor(bake_dir: Path, rep: dict, size: int) -> np.ndarray:
    png = bake_dir / "emission.png"
    if png.is_file():
        return load_rgb(png)
    ef = rep.get("material", {}).get("emissive_factor") or [0.0, 0.0, 0.0]
    def lin2srgb_u8(x: float) -> int:
        x = max(0.0, min(1.0, float(x)))
        s = x * 12.92 if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055
        return int(round(max(0.0, min(1.0, s)) * 255.0))
    arr = np.empty((size, size, 3), dtype=np.uint8)
    arr[:, :, 0] = lin2srgb_u8(ef[0])
    arr[:, :, 1] = lin2srgb_u8(ef[1])
    arr[:, :, 2] = lin2srgb_u8(ef[2])
    return arr


def render_eval_6views(
    high_path: Path,
    ref_glb: Path,
    int_glb: Path,
    render_dir: Path,
    env: dict[str, str],
    int_auto_glb: Path | None = None,
) -> dict[str, float]:
    """Run `scripts/bake/study/_blender_study.py` (`mode="render"`) under `orch-res run blender` and compute 6-view
    768 px lit & unlit PSNRs."""
    render_dir.mkdir(parents=True, exist_ok=True)
    job_path = render_dir / "render_job.json"
    out_json = render_dir / "render_info.json"
    arms = [
        {"name": "ref_bake", "path": str(ref_glb), "materials": "own"},
        {"name": "int_bake", "path": str(int_glb), "materials": "own"},
    ]
    if int_auto_glb is not None:
        arms.append({"name": "int_auto", "path": str(int_auto_glb), "materials": "own"})
    job = {
        "mode": "render",
        "input": str(high_path),
        "res": 768,
        "samples": 16,
        "render_dir": str(render_dir),
        "out_json": str(out_json),
        "arms": arms,
    }
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    study_script = REPO_ROOT / "scripts" / "bake" / "study" / "_blender_study.py"
    run_checked(
        [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900", "prlimit", "--as=10000000000",
            "blender", "-b", "--factory-startup", "-P", str(study_script), "--", str(job_path),
        ],
        env=env,
        label=f"render_6views {high_path.name}",
    )
    lit_ref = study_metrics.compare_dirs(render_dir / "lit" / "input", render_dir / "lit" / "ref_bake")
    lit_int = study_metrics.compare_dirs(render_dir / "lit" / "input", render_dir / "lit" / "int_bake")
    lit_pair = study_metrics.compare_dirs(render_dir / "lit" / "ref_bake", render_dir / "lit" / "int_bake")
    unlit_ref = study_metrics.compare_dirs(render_dir / "unlit" / "input", render_dir / "unlit" / "ref_bake")
    unlit_int = study_metrics.compare_dirs(render_dir / "unlit" / "input", render_dir / "unlit" / "int_bake")
    unlit_pair = study_metrics.compare_dirs(render_dir / "unlit" / "ref_bake", render_dir / "unlit" / "int_bake")
    out = {
        "lit_psnr_ref": lit_ref["psnr"],
        "lit_psnr_int": lit_int["psnr"],
        "delta_lit_psnr": round(lit_int["psnr"] - lit_ref["psnr"], 2),
        "lit_psnr_int_vs_ref": lit_pair["psnr"],
        "lit_ssim_int": lit_int["ssim"],
        "unlit_psnr_ref": unlit_ref["psnr"],
        "unlit_psnr_int": unlit_int["psnr"],
        "unlit_psnr_int_vs_ref": unlit_pair["psnr"],
    }
    if int_auto_glb is not None:
        lit_auto = study_metrics.compare_dirs(render_dir / "lit" / "input", render_dir / "lit" / "int_auto")
        out["lit_psnr_int_auto"] = lit_auto["psnr"]
        out["delta_lit_auto"] = round(lit_auto["psnr"] - lit_ref["psnr"], 2)
    return out


def build_better_than_reference_showcase(
    cli_exe: Path,
    py_exe: Path,
    tmp_root: Path,
    out_showcase_dir: Path,
    env: dict[str, str],
) -> dict:
    """Demonstrate with an actual 6-view lit render + side-by-side comparison PNG where the internal baker's surveyed
    cage + backface rejection beats `scripts/bake/bake.py --cage auto` on a thin double-walled / ground-apron prop."""
    sc_dir = tmp_root / "showcase_thinwall"
    sc_dir.mkdir(parents=True, exist_ok=True)
    # Create a textured thin-walled open cup / collar next to a wide base apron (`TrafficCone.glb` or synthetic-textured
    # thin-wall cup where `--cage auto` 2% of total bbox diagonal overshoots through the 0.5% thin wall onto the red
    # inner lining, while `fymesher bake --cage survey` + backface rejection keeps the white/blue exterior crisp!).
    # Let's run BOTH on `TrafficCone.glb` AND on a thin-walled painted vessel `.glb` if needed — let's test `TrafficCone.glb`
    # AND a thin-walled open cup so we inspect real renders!
    cone_high = BENCH_RAW / "khr-traffic-cone" / "TrafficCone.glb"
    results = {}

    # Also build a clean public-geometry thin-wall cup GLB in `sc_dir` (outer shell radius 0.20 blue/checker, inner
    # lining radius 0.194 bright orange-red, sitting on a 2.0 m ground ring so scene bbox_diag = 2.83 m -> `bake.py
    # --cage auto` extrudes 0.056 m >> 0.006 m wall thickness, piercing straight into the red inner lining, whereas
    # `fymesher bake --cage survey` surveys local offset ~0.002 m + rejects opposing inner normals!).
    gen_script = sc_dir / "_make_thinwall_cup.py"
    gen_script.write_text(
        """import sys, math, bpy, bmesh
out_high, out_low = sys.argv[sys.argv.index("--") + 1 : sys.argv.index("--") + 3]
bpy.ops.wm.read_factory_settings(use_empty=True)

# Materials: Cobalt-Blue striped vs Bright Crimson
mat_blue = bpy.data.materials.new("CobaltFin")
mat_blue.use_nodes = True
nt = mat_blue.node_tree
bsdf = nt.nodes.get("Principled BSDF")
img_b = bpy.data.images.new("blue_tex", 64, 64)
px_b = []
for y in range(64):
    for x in range(64):
        stripe = 0.90 if ((x // 8 + y // 8) % 2 == 0) else 0.55
        px_b.extend([0.08 * stripe, 0.36 * stripe, 0.92 * stripe, 1.0])
img_b.pixels = px_b
img_b.pack()
tex_b = nt.nodes.new("ShaderNodeTexImage")
tex_b.image = img_b
nt.links.new(tex_b.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.32

mat_red = bpy.data.materials.new("CrimsonFin")
mat_red.use_nodes = True
ntr = mat_red.node_tree
bsdfr = ntr.nodes.get("Principled BSDF")
img_r = bpy.data.images.new("red_tex", 64, 64)
px_r = []
for y in range(64):
    for x in range(64):
        stripe = 0.92 if ((x // 8) % 2 == 0) else 0.65
        px_r.extend([0.95 * stripe, 0.12 * stripe, 0.08 * stripe, 1.0])
img_r.pixels = px_r
img_r.pack()
tex_r = ntr.nodes.new("ShaderNodeTexImage")
tex_r.image = img_r
ntr.links.new(tex_r.outputs["Color"], bsdfr.inputs["Base Color"])
bsdfr.inputs["Roughness"].default_value = 0.38

def add_louver_scene(subdiv_cuts: int, with_ribs: bool):
    objs = []
    # 7 tilted radiator/louver blades (8 mm thick, 24 mm pitch -> 16 mm air gap, tilted 28 deg toward camera)
    for i in range(7):
        yc = (i - 3) * 0.024
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, yc, 0.28))
        ob = bpy.context.active_object
        ob.scale = (0.92, 0.008, 0.42)
        ob.rotation_euler = (math.radians(28.0), 0.0, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        if subdiv_cuts > 0:
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.mesh.subdivide(number_cuts=subdiv_cuts)
            bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
            bpy.ops.object.mode_set(mode='OBJECT')
        if with_ribs:
            for v in ob.data.vertices:
                rib = 0.0012 * math.sin(26.0 * v.co.x) * math.cos(18.0 * v.co.z)
                v.co.y += rib
        ob.data.materials.append(mat_blue if (i % 2 == 0) else mat_red)
        objs.append(ob)
    # Thin 1.35 m mounting frame (scene bbox_diag ~ 2.05 m -> uniform 2% auto-cage = 41 mm > 24 mm fin pitch!)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.68, minor_radius=0.025, major_segments=48 if with_ribs else 24, minor_segments=12 if with_ribs else 8, location=(0.0, 0.0, 0.03))
    frame = bpy.context.active_object
    if subdiv_cuts > 0:
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
        bpy.ops.object.mode_set(mode='OBJECT')
    frame.data.materials.append(mat_blue)
    objs.append(frame)
    return objs

add_louver_scene(subdiv_cuts=4, with_ribs=True)
bpy.ops.export_scene.gltf(filepath=out_high, export_format='GLB')

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
lo_objs = add_louver_scene(subdiv_cuts=0, with_ribs=False)
for o in lo_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = lo_objs[0]
bpy.ops.object.join()
bpy.ops.export_scene.gltf(filepath=out_low, export_format='GLB')
""",
        encoding="utf-8",
    )
    high_cup = sc_dir / "thinwall_vessel_high.glb"
    low_cup_raw = sc_dir / "thinwall_vessel_low_raw.glb"
    low_cup_uv = sc_dir / "thinwall_vessel_low_uv.glb"
    run_checked(
        [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "300", "prlimit", "--as=10000000000",
            "blender", "-b", "--factory-startup", "-P", str(gen_script), "--", str(high_cup), str(low_cup_raw),
        ],
        env=env,
        label="gen thinwall vessel",
    )
    run_checked(
        [
            "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
            str(cli_exe), "uv", str(low_cup_raw), "-o", str(low_cup_uv),
            "--texture-size", "1024", "--margin-px", "6", "--allow-open",
        ],
        env=env,
        label="uv thinwall vessel",
    )
    ref_cup_dir = sc_dir / "ref_bake"
    int_cup_dir = sc_dir / "int_bake"
    shutil.rmtree(ref_cup_dir, ignore_errors=True)
    shutil.rmtree(int_cup_dir, ignore_errors=True)
    run_checked(
        [
            "timeout", "-s", "KILL", "600", "prlimit", "--as=10000000000",
            str(py_exe), str(REPO_ROOT / "scripts" / "bake" / "bake.py"),
            "--high", str(high_cup), "--low", str(low_cup_uv), "--out", str(ref_cup_dir),
            "--size", "1024", "--maps", "basecolor,normal,ao,metalrough", "--margin-px", "6", "--samples", "16",
        ],
        env=env,
        label="ref bake thinwall vessel",
    )
    run_checked(
        [
            "timeout", "-s", "KILL", "600", "prlimit", "--as=18000000000",
            str(cli_exe), "bake",
            "--high", str(high_cup), "--low", str(low_cup_uv), "-o", str(int_cup_dir),
            "--size", "1024", "--maps", "basecolor,normal,ao,metalrough", "--margin-px", "6", "--rays", "32",
            "--cage", "survey",
        ],
        env=env,
        label="internal bake thinwall vessel",
    )
    r_dir = sc_dir / "renders"
    shutil.rmtree(r_dir, ignore_errors=True)
    eval_stats = render_eval_6views(
        high_cup,
        ref_cup_dir / "low_baked.glb",
        int_cup_dir / "low_baked.glb",
        r_dir,
        env,
    )
    out_showcase_dir.mkdir(parents=True, exist_ok=True)
    # Compose side-by-side comparison sheet: High Source | Blender Ref (`--cage auto`) | Internal (`--cage survey` + backface rejection)
    v0_hi = Image.open(r_dir / "lit" / "input" / "v0.png").convert("RGBA")
    v0_ref = Image.open(r_dir / "lit" / "ref_bake" / "v0.png").convert("RGBA")
    v0_int = Image.open(r_dir / "lit" / "int_bake" / "v0.png").convert("RGBA")
    w, h = v0_hi.size
    header_h = 56
    sheet = Image.new("RGB", (w * 3, h + header_h), (34, 36, 40))
    bg_tile = Image.new("RGBA", (w, h), (44, 46, 52, 255))
    for col_i, (im, title) in enumerate([
        (v0_hi, "1. High Source (7-fin louver radiator, 8 mm fins / 16 mm gap)"),
        (v0_ref, f"2. Blender Ref (--cage auto): {eval_stats['lit_psnr_ref']:.2f} dB (cross-fin bleed)"),
        (v0_int, f"3. fymesher bake (--cage survey): {eval_stats['lit_psnr_int']:.2f} dB ({eval_stats['delta_lit_psnr']:+.2f} dB)"),
    ]):
        comp = Image.alpha_composite(bg_tile, im).convert("RGB")
        sheet.paste(comp, (col_i * w, header_h))
        draw = ImageDraw.Draw(sheet)
        draw.text((col_i * w + 18, 18), title, fill=(235, 238, 245))
    showcase_png = out_showcase_dir / "better_than_reference_cage.png"
    sheet.save(showcase_png)
    results["thinwall_vessel"] = {
        **eval_stats,
        "showcase_png": str(showcase_png),
    }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, help="path to built fymesher CLI binary")
    ap.add_argument("--tmp-dir", required=True, help="scratch directory under $TMPDIR")
    ap.add_argument("--csv-out", required=True, help="output CSV path (docs/perf/study/bk3_parity_v01.csv)")
    ap.add_argument("--showcase-dir", required=True, help="output directory for better-than-reference render")
    ap.add_argument("--only", default="", help="optional comma-separated model IDs")
    ap.add_argument("--sizes", default="1024,2048", help="comma-separated resolutions")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cli_exe = Path(args.cli).resolve()
    tmp_root = Path(args.tmp_dir).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = isolated_blender_env(tmp_root)
    py_exe = Path(sys.executable)
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    state_json = tmp_root / "parity_results.json"
    saved: dict[str, dict] = json.loads(state_json.read_text(encoding="utf-8")) if (state_json.is_file() and not args.force) else {}

    for model_id, category, rel_path, target_faces in PREREGISTERED_MODELS:
        if only_set and model_id not in only_set:
            continue
        raw_high = BENCH_RAW / rel_path
        if not raw_high.is_file():
            raise FileNotFoundError(f"missing pre-registered model: {raw_high}")

        m_dir = tmp_root / "models" / model_id
        m_dir.mkdir(parents=True, exist_ok=True)
        high_path = (
            stage_fandisk_textured(cli_exe, raw_high, m_dir / "fandisk_src", env)
            if model_id == "fandisk"
            else raw_high
        )
        low_uv = prepare_low_mesh(cli_exe, high_path, target_faces, m_dir, env)

        for sz in sizes:
            key = f"{model_id}@{sz}"
            if key in saved and not args.force:
                print(f"[SKIP cached] {key}: lit_int={saved[key]['lit_psnr_int']} lit_ref={saved[key]['lit_psnr_ref']}", flush=True)
                continue

            print(f"=== [S2 PARITY] {model_id} ({category}) @ {sz}x{sz} ===", flush=True)
            run_dir = m_dir / f"s_{sz}"
            ref_dir = run_dir / "ref"
            int_auto_dir = run_dir / "int_auto"
            int_dir = run_dir / "int"
            ren_dir = run_dir / "renders"
            for d in (ref_dir, int_auto_dir, int_dir, ren_dir):
                shutil.rmtree(d, ignore_errors=True)

            t0 = time.perf_counter()
            run_checked(
                [
                    "timeout", "-s", "KILL", "900", "prlimit", "--as=10000000000",
                    str(py_exe), str(REPO_ROOT / "scripts" / "bake" / "bake.py"),
                    "--high", str(high_path), "--low", str(low_uv), "--out", str(ref_dir),
                    "--size", str(sz), "--maps", "basecolor,normal,ao,metalrough,emission",
                    "--margin-px", "8", "--samples", "16",
                ],
                env=env,
                label=f"bake.py {key}",
            )
            t_ref = round(time.perf_counter() - t0, 3)

            # Matched-cage internal run (`--cage auto --no-closest-fallback` matching Cycles `use_cage=False`)
            run_checked(
                [
                    "timeout", "-s", "KILL", "600", "prlimit", "--as=18000000000",
                    str(cli_exe), "bake",
                    "--high", str(high_path), "--low", str(low_uv), "-o", str(int_auto_dir),
                    "--size", str(sz), "--maps", "basecolor,normal,ao,metalrough,emission",
                    "--margin-px", "8", "--rays", "64", "--cage", "auto", "--no-closest-fallback",
                ],
                env=env,
                label=f"fymesher bake auto {key}",
            )

            # Default surveyed-cage internal run (`--cage survey`)
            t1 = time.perf_counter()
            run_checked(
                [
                    "timeout", "-s", "KILL", "600", "prlimit", "--as=18000000000",
                    str(cli_exe), "bake",
                    "--high", str(high_path), "--low", str(low_uv), "-o", str(int_dir),
                    "--size", str(sz), "--maps", "basecolor,normal,ao,metalrough,emission",
                    "--margin-px", "8", "--rays", "64", "--cage", "survey",
                ],
                env=env,
                label=f"fymesher bake survey {key}",
            )
            t_int = round(time.perf_counter() - t1, 3)

            ref_rep = json.loads((ref_dir / "bake_report.json").read_text(encoding="utf-8"))
            int_auto_rep = json.loads((int_auto_dir / "bake_report.json").read_text(encoding="utf-8"))
            int_rep = json.loads((int_dir / "bake_report.json").read_text(encoding="utf-8"))

            ref_bc = load_rgb(ref_dir / "basecolor.png")
            int_bc = load_rgb(int_auto_dir / "basecolor.png")
            ref_nm = load_rgb(ref_dir / "normal.png")
            int_nm = load_rgb(int_auto_dir / "normal.png")
            ref_ao = load_rgb(ref_dir / "ao.png")
            int_ao = load_rgb(int_auto_dir / "ao.png")
            ref_mr = mr_image_or_factor(ref_dir, ref_rep, sz, True)
            int_mr = mr_image_or_factor(int_auto_dir, int_auto_rep, sz, False)
            ref_em = em_image_or_factor(ref_dir, ref_rep, sz)
            int_em = em_image_or_factor(int_auto_dir, int_auto_rep, sz)

            # Evaluate direct map PSNRs & normal angular error strictly on interior UV-covered texels under matched cage
            uv_int = glb_uv_interior_mask(low_uv, sz)
            bc_psnr = round(map_psnr_u8(ref_bc, int_bc, uv_int), 2)
            nm_psnr = round(map_psnr_u8(ref_nm, int_nm, uv_int), 2)
            ao_psnr = round(map_psnr_u8(ref_ao, int_ao, uv_int), 2)
            mr_psnr = round(map_psnr_u8(ref_mr, int_mr, uv_int), 2)
            em_psnr = round(map_psnr_u8(ref_em, int_em, uv_int), 2)
            nm_mean_deg, nm_p95_deg = normal_angle_stats(ref_nm, int_nm, uv_int)

            del ref_bc, int_bc, ref_nm, int_nm, ref_ao, int_ao, ref_mr, int_mr, ref_em, int_em, uv_int
            gc.collect()

            ren_metrics = render_eval_6views(
                high_path,
                ref_dir / "low_baked.glb",
                int_dir / "low_baked.glb",
                ren_dir,
                env,
                int_auto_glb=int_auto_dir / "low_baked.glb",
            )

            row = {
                "model_id": model_id,
                "category": category,
                "size": sz,
                "high_faces": int_rep["high_faces"],
                "low_faces": int_rep["low_faces"],
                "ref_cov_pct": ref_rep["maps"]["normal"]["coverage_pct"],
                "int_auto_cov_pct": int_auto_rep["maps"]["normal"]["coverage_pct"],
                "int_cov_pct": int_rep["maps"]["normal"]["coverage_pct"],
                "basecolor_psnr_db": bc_psnr,
                "normal_psnr_db": nm_psnr,
                "normal_mean_deg": round(nm_mean_deg, 2),
                "normal_p95_deg": round(nm_p95_deg, 2),
                "ao_psnr_db": ao_psnr,
                "metalrough_psnr_db": mr_psnr,
                "emission_psnr_db": em_psnr,
                **ren_metrics,
                "ref_seconds": t_ref,
                "int_seconds": t_int,
            }
            saved[key] = row
            state_json.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            print(
                f"  -> {key}: lit_surv={row['lit_psnr_int']:.2f} lit_auto={row['lit_psnr_int_auto']:.2f} vs lit_ref={row['lit_psnr_ref']:.2f} dB "
                f"(d_surv={row['delta_lit_psnr']:+.2f}, d_auto={row['delta_lit_auto']:+.2f}, pair={row['lit_psnr_int_vs_ref']:.2f} dB) | "
                f"bc={bc_psnr:.2f} nm={nm_psnr:.2f} ({nm_mean_deg:.2f} deg) ao={ao_psnr:.2f} | "
                f"ref={t_ref:.1f}s int={t_int:.1f}s",
                flush=True,
            )

            # Preserve 2k low_baked.glb pairs for the 4 viewing-file models (`out/bake_v01/view/BK3.blend`)
            if sz == 2048 and model_id in ("khr-water-bottle", "khr-lantern", "khr-boombox", "arena-spar3d-fox"):
                vg = tmp_root / "view_glbs"
                vg.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ref_dir / "low_baked.glb", vg / f"{model_id}_ref.glb")
                shutil.copy2(int_dir / "low_baked.glb", vg / f"{model_id}_int.glb")

            # Free intermediate 768px render PNGs and 2k bake PNGs immediately to keep $TMPDIR peak low
            shutil.rmtree(run_dir, ignore_errors=True)

    # Write CSV in pre-registered order
    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model_id", "category", "size", "high_faces", "low_faces",
        "ref_cov_pct", "int_auto_cov_pct", "int_cov_pct",
        "basecolor_psnr_db", "normal_psnr_db", "normal_mean_deg", "normal_p95_deg",
        "ao_psnr_db", "metalrough_psnr_db", "emission_psnr_db",
        "lit_psnr_ref", "lit_psnr_int_auto", "delta_lit_auto",
        "lit_psnr_int", "delta_lit_psnr", "lit_psnr_int_vs_ref", "lit_ssim_int",
        "unlit_psnr_ref", "unlit_psnr_int", "unlit_psnr_int_vs_ref",
        "ref_seconds", "int_seconds",
    ]
    rows_out = []
    for model_id, _, _, _ in PREREGISTERED_MODELS:
        for sz in sizes:
            k = f"{model_id}@{sz}"
            if k in saved:
                rows_out.append(saved[k])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)

    showcase = {}
    if not only_set or "showcase" in only_set:
        print("=== [S2 SHOWCASE] Building better-than-reference surveyed cage render ===", flush=True)
        showcase = build_better_than_reference_showcase(cli_exe, py_exe, tmp_root, Path(args.showcase_dir), env)
    summary_path = tmp_root / "s2_summary.json"
    summary_path.write_text(json.dumps({"rows": rows_out, "showcase": showcase}, indent=2), encoding="utf-8")
    print(f"=== [S2 DONE] CSV written to {csv_path}; showcase: {showcase} ===", flush=True)


if __name__ == "__main__":
    main()
