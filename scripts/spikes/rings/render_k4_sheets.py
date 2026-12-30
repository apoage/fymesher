"""Blender headless tile renderer & 2x3 visual comparison sheet composer for FYM-K4.

Per model at 5k budget, renders 3 arms in 2 rows (Full View + Face Close-up) with poles marked:
  Columns: 1. K3 (quantised + mirror)  |  2. K4 (conformal patches + relax + sizing + genus)  |  3. Blender QuadriFlow
  Poles:   cyan spheres = valence-3 (N-poles), magenta spheres = valence-5+ (E-poles).

Blender mode (ALWAYS invoked inside `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 -P ... -- --render-jobs JOBS.json`).
Compose mode (called directly from run_k4.py): writes JPEG sheets strictly < 600 KB under out/rings_v04/.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


MAX_JPEG_BYTES = 580_000

# Tight normalized face-closeup camera targets (same calibrated framing as K2/K3)
FACE_CLOSEUPS: dict[str, dict[str, Any]] = {
    "synth_face":   {"center": [0.00,  0.01,  0.22], "radius": 0.24,  "yaw": 12.0, "pitch": 4.0},
    "lincoln_mask": {"center": [0.00,  0.00,  0.19], "radius": 0.22,  "yaw": 10.0, "pitch": 4.0},
    "helen_bust":   {"center": [-0.05, 0.255, 0.16], "radius": 0.145, "yaw": 10.0, "pitch": 3.0},
    "nerdy_bear":   {"center": [0.015, 0.165, -0.14], "radius": 0.185, "yaw": 12.0, "pitch": 4.0},
    "armadillo":    {"center": [0.00,  0.215, -0.14], "radius": 0.155, "yaw": 14.0, "pitch": 6.0},
    "spar3d_fox":   {"center": [0.095, 0.180, -0.12], "radius": 0.175, "yaw": 14.0, "pitch": 6.0},
    "crane_spot":   {"center": [0.00,  0.175, -0.22], "radius": 0.195, "yaw": 22.0, "pitch": 8.0},
}


# ---------------------------------------------------------------------------
# Blender Headless Worker
# ---------------------------------------------------------------------------

def _blender_run_render_jobs(jobs_path: Path) -> None:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    def _clear_scene() -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def _load_obj_raw(path: str) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
        verts: list[tuple[float, float, float]] = []
        faces: list[list[int]] = []
        with open(path, "r") as fh:
            for line in fh:
                if line.startswith("v "):
                    p = line.split()
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("f "):
                    p = line.split()[1:]
                    idx = [int(tok.split("/")[0]) - 1 for tok in p]
                    if len(idx) >= 3:
                        faces.append(idx)
        return verts, faces

    def _create_mesh(
        name: str,
        verts: list[tuple[float, float, float]],
        faces: list[list[int]],
        smooth: bool = False,
    ) -> bpy.types.Object:
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        for poly in me.polygons:
            poly.use_smooth = smooth
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def _make_emission(name: str, rgba: tuple[float, float, float, float], strength: float = 1.0) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = rgba
        if mat.node_tree is None:
            mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = rgba
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return mat

    def _make_clay(name: str, front_col: tuple[float, float, float, float], roughness: float = 0.48) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        if mat.node_tree is None:
            mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = roughness
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = front_col
        mix.inputs["B"].default_value = (0.76, 0.32, 0.24, 1.0)
        nt.links.new(geom.outputs["Backfacing"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    def _add_wire_overlay(
        scene: bpy.types.Scene,
        src_obj: bpy.types.Object,
        mat_wire: bpy.types.Material,
        radius: float,
    ) -> None:
        wire_me = src_obj.data.copy()
        wire_ob = bpy.data.objects.new("QuadWire", wire_me)
        scene.collection.objects.link(wire_ob)
        ng = bpy.data.node_groups.new("EdgeTubes", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n_in = ng.nodes.new("NodeGroupInput")
        n_out = ng.nodes.new("NodeGroupOutput")
        n_m2c = ng.nodes.new("GeometryNodeMeshToCurve")
        n_circ = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
        n_circ.inputs["Resolution"].default_value = 4
        n_circ.inputs["Radius"].default_value = radius
        n_c2m = ng.nodes.new("GeometryNodeCurveToMesh")
        n_mat = ng.nodes.new("GeometryNodeSetMaterial")
        n_mat.inputs["Material"].default_value = mat_wire
        ng.links.new(n_in.outputs["Geometry"], n_m2c.inputs["Mesh"])
        ng.links.new(n_m2c.outputs["Curve"], n_c2m.inputs["Curve"])
        ng.links.new(n_circ.outputs["Curve"], n_c2m.inputs["Profile Curve"])
        ng.links.new(n_c2m.outputs["Mesh"], n_mat.inputs["Geometry"])
        ng.links.new(n_mat.outputs["Geometry"], n_out.inputs["Geometry"])
        mod = wire_ob.modifiers.new("EdgeTubes", "NODES")
        mod.node_group = ng

    def _add_spheres(
        scene: bpy.types.Scene,
        name: str,
        centers: list[list[float]],
        radius: float,
        mat: bpy.types.Material,
    ) -> None:
        if not centers:
            return
        bm = bmesh.new()
        for c in centers:
            bmesh.ops.create_icosphere(
                bm, subdivisions=2, radius=radius,
                matrix=Matrix.Translation(Vector((float(c[0]), float(c[1]), float(c[2])))),
            )
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)

    def _extract_poles_norm(
        verts_n: list[tuple[float, float, float]],
        faces: list[list[int]],
    ) -> tuple[list[list[float]], list[list[float]]]:
        n_v = len(verts_n)
        edge_cnt: dict[tuple[int, int], int] = {}
        nbrs: list[set[int]] = [set() for _ in range(n_v)]
        for f in faces:
            m = len(f)
            for i in range(m):
                a, b = f[i], f[(i + 1) % m]
                ek = (a, b) if a < b else (b, a)
                edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
                nbrs[a].add(b)
                nbrs[b].add(a)
        bnd = {a for (a, b), c in edge_cnt.items() if c == 1} | {b for (a, b), c in edge_cnt.items() if c == 1}
        p3, p5 = [], []
        for vi in range(n_v):
            if vi in bnd:
                continue
            deg = len(nbrs[vi])
            if deg == 3:
                p3.append(list(verts_n[vi]))
            elif deg >= 5:
                p5.append(list(verts_n[vi]))
        return p3, p5

    def _setup_scene_and_camera(
        scene: bpy.types.Scene,
        res: int,
        view_front: list[float],
        view_up: list[float],
        target_center: Vector,
        target_extents: Vector,
        yaw_deg: float,
        pitch_deg: float,
        is_closeup: bool = False,
    ) -> None:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"
        scene.render.resolution_x = res
        scene.render.resolution_y = res
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 16

        world = bpy.data.worlds.new("StudioWorld")
        scene.world = world
        if world.node_tree is None:
            world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        lp = nt.nodes.new("ShaderNodeLightPath")
        bg_cam = nt.nodes.new("ShaderNodeBackground")
        bg_cam.inputs[0].default_value = (0.94, 0.95, 0.97, 1.0)
        bg_cam.inputs[1].default_value = 1.0
        bg_amb = nt.nodes.new("ShaderNodeBackground")
        bg_amb.inputs[0].default_value = (0.72, 0.76, 0.82, 1.0)
        bg_amb.inputs[1].default_value = 0.40
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
        nt.links.new(bg_amb.outputs["Background"], mix_sh.inputs[1])
        nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

        fwd = Vector(view_front).normalized()
        up_hint = Vector(view_up).normalized()
        right = up_hint.cross(fwd)
        if right.length < 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        up = fwd.cross(right).normalized()

        yr = math.radians(yaw_deg)
        pr = math.radians(pitch_deg)
        cam_dir = (
            math.cos(pr) * (math.cos(yr) * fwd + math.sin(yr) * right)
            + math.sin(pr) * up
        ).normalized()
        cam_right = up.cross(cam_dir).normalized()
        cam_up = cam_dir.cross(cam_right).normalized()

        fov_rad = math.radians(32.0)
        if is_closeup:
            rad = float(target_extents.x)
            dist = (rad * 1.15) / math.tan(0.5 * fov_rad) + rad * 0.9
        else:
            max_proj = max(
                abs(cam_right.x) * target_extents.x + abs(cam_right.y) * target_extents.y + abs(cam_right.z) * target_extents.z,
                abs(cam_up.x) * target_extents.x + abs(cam_up.y) * target_extents.y + abs(cam_up.z) * target_extents.z,
            )
            depth_proj = abs(cam_dir.x) * target_extents.x + abs(cam_dir.y) * target_extents.y + abs(cam_dir.z) * target_extents.z
            dist = (0.58 * max_proj) / math.tan(0.5 * fov_rad) + 0.55 * depth_proj

        cam_pos = target_center + cam_dir * dist
        cam_data = bpy.data.cameras.new("Cam")
        cam_data.lens_unit = "FOV"
        cam_data.angle = fov_rad
        cam_data.clip_start = max(1e-4, dist * 0.02)
        cam_data.clip_end = dist * 20.0
        cam_ob = bpy.data.objects.new("Cam", cam_data)
        scene.collection.objects.link(cam_ob)
        cam_ob.matrix_world = Matrix((
            (cam_right.x, cam_up.x, cam_dir.x, cam_pos.x),
            (cam_right.y, cam_up.y, cam_dir.y, cam_pos.y),
            (cam_right.z, cam_up.z, cam_dir.z, cam_pos.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        scene.camera = cam_ob

        def _add_sun(lname: str, ldir: Vector, energy: float, color: tuple[float, float, float]) -> None:
            ld = bpy.data.lights.new(lname, type="SUN")
            ld.energy = energy
            ld.color = color
            ld.angle = math.radians(15.0)
            lo = bpy.data.objects.new(lname, ld)
            scene.collection.objects.link(lo)
            z = ldir.normalized()
            x = Vector((0, 0, 1)).cross(z)
            if x.length < 1e-4:
                x = Vector((1, 0, 0)).cross(z)
            x.normalize()
            y = z.cross(x).normalized()
            lo.matrix_world = Matrix((
                (x.x, y.x, z.x, 0.0),
                (x.y, y.y, z.y, 0.0),
                (x.z, y.z, z.z, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ))

        _add_sun("KeySun", (0.75 * cam_dir + 0.55 * cam_right + 0.55 * cam_up), 2.8, (1.0, 0.98, 0.95))
        _add_sun("FillSun", (0.55 * cam_dir - 0.75 * cam_right + 0.25 * cam_up), 1.3, (0.85, 0.92, 1.0))
        _add_sun("RimSun", (-0.65 * cam_dir + 0.25 * cam_right + 0.70 * cam_up), 1.5, (1.0, 0.96, 0.90))

    spec = json.loads(jobs_path.read_text())
    res = int(spec.get("resolution", 480))
    done = []
    arm_colors = {
        "k3": (0.48, 0.58, 0.72, 1.0),
        "k4": (0.24, 0.64, 0.74, 1.0),
        "quadriflow": (0.48, 0.60, 0.48, 1.0),
    }

    for job in spec["jobs"]:
        t0 = time.time()
        out_png = job["out_png"]
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        try:
            _clear_scene()
            scene = bpy.context.scene
            verts, faces = _load_obj_raw(job["mesh_obj"])
            center = Vector(job["norm_center"])
            diag = float(job["norm_diag"])
            verts_n = [((v[0] - center.x) / diag, (v[1] - center.y) / diag, (v[2] - center.z) / diag) for v in verts]

            xs = [v[0] for v in verts_n]
            ys = [v[1] for v in verts_n]
            zs = [v[2] for v in verts_n]
            bmin = Vector((min(xs), min(ys), min(zs)))
            bmax = Vector((max(xs), max(ys), max(zs)))
            bcent = 0.5 * (bmin + bmax)
            bext = bmax - bmin

            arm = job["arm"]
            is_cu = bool(job.get("closeup", False))
            ob = _create_mesh("MainMesh", verts_n, faces, smooth=False)
            mat_clay = _make_clay("QuadClay", arm_colors.get(arm, (0.5, 0.5, 0.6, 1.0)), roughness=0.48)
            ob.data.materials.append(mat_clay)
            mat_wire = _make_emission("WireMat", (0.05, 0.07, 0.11, 1.0), 1.0)
            _add_wire_overlay(scene, ob, mat_wire, radius=(0.00105 if is_cu else 0.00145))

            p3, p5 = _extract_poles_norm(verts_n, faces)
            mat_p3 = _make_emission("Pole3Mat", (0.04, 0.78, 0.96, 1.0), 1.45)
            mat_p5 = _make_emission("Pole5Mat", (0.94, 0.10, 0.54, 1.0), 1.55)
            prad = 0.0058 if is_cu else 0.0085
            _add_spheres(scene, "PolesV3", p3, radius=prad, mat=mat_p3)
            _add_spheres(scene, "PolesV5", p5, radius=prad * 1.15, mat=mat_p5)

            if is_cu:
                cu = job["closeup_cfg"]
                t_cent = Vector(cu["center"])
                t_ext = Vector((cu["radius"], cu["radius"], cu["radius"]))
                yaw = float(cu.get("yaw", 12.0))
                pitch = float(cu.get("pitch", 4.0))
            else:
                t_cent = bcent
                t_ext = bext
                yaw = float(job.get("yaw_deg", 16.0))
                pitch = float(job.get("pitch_deg", 6.0))

            _setup_scene_and_camera(
                scene, res=res,
                view_front=job["view_front"],
                view_up=job["view_up"],
                target_center=t_cent,
                target_extents=t_ext,
                yaw_deg=yaw,
                pitch_deg=pitch,
                is_closeup=is_cu,
            )
            scene.render.filepath = out_png
            bpy.ops.render.render(write_still=True)
            done.append({"out_png": out_png, "status": "ok", "wall_s": round(time.time() - t0, 2)})
            print(f"[render_k4] {Path(out_png).name}: ok ({time.time()-t0:.2f}s)", flush=True)
        except Exception as exc:
            traceback.print_exc()
            done.append({"out_png": out_png, "status": f"error:{exc}", "wall_s": round(time.time() - t0, 2)})

    if "report_json" in spec:
        Path(spec["report_json"]).write_text(json.dumps({"rendered": done}, indent=2))


# ---------------------------------------------------------------------------
# PIL 2x3 Sheet Composer (Full + Face Close-up: K3 | K4 | QuadriFlow)
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    paths = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _save_jpeg_under_limit(img, out_path: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jpg.part")
    for q in (88, 84, 80, 76, 72, 66, 60, 52, 44):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    for q in (50, 42, 34):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    os.replace(tmp, out_path)
    return out_path.stat().st_size, 34


def compose_k4_sheet(
    model_name: str,
    role: str,
    arm_rows_5k: dict[str, dict[str, Any]],
    tile_paths: dict[str, str | None],
    out_jpg: Path,
    p5_info: dict[str, Any],
    tile_size: int = 420,
) -> dict[str, Any]:
    """Compose a 2x3 sheet: K3 | K4 | QuadriFlow (row 1 = full view, row 2 = face close-up, poles marked)."""
    from PIL import Image, ImageDraw

    pad = 10
    hdr_h = 64
    col_h = 28
    row_lbl_h = 22
    ftr_h = 112
    W = 3 * tile_size + 4 * pad
    H = hdr_h + col_h + row_lbl_h + tile_size + pad + row_lbl_h + tile_size + ftr_h + 2 * pad

    canvas = Image.new("RGB", (W, H), (240, 243, 248))
    dr = ImageDraw.Draw(canvas)

    dr.rectangle([0, 0, W, hdr_h], fill=(20, 28, 38))
    f_hdr = _font(21, bold=True)
    f_sub = _font(13, bold=False)
    f_col = _font(14, bold=True)
    f_row = _font(12, bold=True)
    f_ftr = _font(11, bold=False)
    f_ftr_b = _font(11, bold=True)

    k4 = arm_rows_5k.get("k4", {})
    ginfo = k4.get("genus_info", {})
    ps = k4.get("patch_stats", {})
    title = f"FYM-K4 Conformal Ring Patches (B=5k): {model_name}  [{role}]"
    dr.text((pad, 9), title, fill=(244, 247, 252), font=f_hdr)
    sub = (
        f"Mode={k4.get('symmetry_mode','-')} | 2D conformal={ps.get('conformal_share',0)*100:.0f}% | "
        f"Genus={ginfo.get('input_genus',0)} ({ginfo.get('mode','-')}) | "
        f"P5={p5_info.get('p5_raw','-')}/{p5_info.get('p5_occiput','-')} | Poles: cyan=v3, magenta=v5+"
    )
    dr.text((pad, 38), sub, fill=(186, 198, 214), font=f_sub)

    cols = [
        ("k3", "1. K3 Quantised + Mirror (isoline)"),
        ("k4", "2. K4 Conformal + Relax + Sizing (ours)"),
        ("quadriflow", "3. Blender QuadriFlow (5k / 2.5k Q)"),
    ]

    def _fmt_footer(arm_key: str) -> list[str]:
        r = arm_rows_5k.get(arm_key, {})
        if r.get("status") != "ok":
            dm = r.get("diag_metrics")
            if dm:
                gi = r.get("genus_info", {})
                pl = dm.get("pure_quad_loops", {})
                ts = dm.get("toposcore", {})
                ts_str = f"FOLLOWS={ts['follows']:.3f} USABLE={ts['usable']:.3f}" if ts.get("follows") is not None else "N/A"
                return [
                    f"DECLINED ({r.get('status')}: g={gi.get('input_genus')}, euler={gi.get('out_euler')} wt={gi.get('out_watertight')})",
                    f"Diag cut: Q={dm.get('quads',0):,} | SJ={dm.get('sj_mean',0):.3f} (neg={dm.get('sj_neg_count',0)}) | CV={dm.get('edge_len_cv',0):.3f}",
                    f"Pure loops={pl.get('r0_hits_025','-')}/{pl.get('r0_count','-')} | Poles={dm.get('irregular_interior',0)} (micro-handle cascade)",
                    f"mvis={dm.get('mean_vis',0):.5f} | haus={dm.get('haus_vis',0):.4f} | IoU={dm.get('sil_iou_min',0):.3f} | {r.get('wall_s',0):.1f}s",
                    f"toposcore v1.0 (diag): {ts_str}",
                ]
            return [f"STATUS: {r.get('status', 'N/A')}", "Arm unavailable / cancelled", "", "", ""]
        pp = r.get("pole_placement", {})
        pl = r.get("pure_quad_loops", {})
        ts = r.get("toposcore", {})
        f_sc = ts.get("follows")
        u_sc = ts.get("usable")
        ts_str = f"FOLLOWS={f_sc:.3f} USABLE={u_sc:.3f}" if (f_sc is not None and u_sc is not None) else "toposcore=N/A"
        l1 = f"Q={r.get('quads',0):,} ({r.get('budget_err_rel',0)*100:+.1f}%) | SJ={r.get('sj_mean',0):.3f} (min={r.get('sj_min',0):.2f}, neg={r.get('sj_neg_count',0)})"
        l2 = f"Poles={r.get('irregular_interior',0)} ({r.get('irregular_share',0)*100:.1f}%) [v3={pp.get('val_3','-')},v5={pp.get('val_5','-')},v6+={pp.get('val_6plus','-')}]"
        l3 = f"Pure loops={pl.get('r0_hits_025','-')}/{pl.get('r0_count','-')} | edge CV={r.get('edge_len_cv',0):.3f} | sym={r.get('sym_med_norm',0):.5f}"
        l4 = f"mvis={r.get('mean_vis',0):.5f} | haus={r.get('haus_vis',0):.4f} | IoU={r.get('sil_iou_min',0):.3f} | {r.get('wall_s',0):.1f}s"
        l5 = f"toposcore v1.0: {ts_str}"
        return [l1, l2, l3, l4, l5]

    def _placeholder(title_txt: str, sub_txt: str) -> Image.Image:
        im = Image.new("RGB", (tile_size, tile_size), (58, 38, 42))
        d2 = ImageDraw.Draw(im)
        ft = _font(24, bold=True)
        fs = _font(13, bold=False)
        tw = d2.textlength(title_txt, font=ft)
        d2.text(((tile_size - tw) / 2, tile_size * 0.40), title_txt, fill=(255, 220, 220), font=ft)
        sw = d2.textlength(sub_txt, font=fs)
        d2.text(((tile_size - sw) / 2, tile_size * 0.52), sub_txt, fill=(230, 232, 238), font=fs)
        return im

    y_col = hdr_h + pad // 2
    y_r1_lbl = y_col + col_h
    y_r1_img = y_r1_lbl + row_lbl_h
    y_r2_lbl = y_r1_img + tile_size + pad
    y_r2_img = y_r2_lbl + row_lbl_h
    y_ftr = y_r2_img + tile_size + 4

    for ci, (akey, col_title) in enumerate(cols):
        x0 = pad + ci * (tile_size + pad)
        bg_col = (22, 82, 98) if akey == "k4" else (42, 48, 60)
        dr.rectangle([x0, y_col, x0 + tile_size, y_col + col_h], fill=bg_col)
        dr.text((x0 + 8, y_col + 6), col_title, fill=(242, 246, 252), font=f_col)

        for row_tag, y_lbl, y_im, lbl_txt in (
            ("full", y_r1_lbl, y_r1_img, "Full View (poles marked)"),
            ("closeup", y_r2_lbl, y_r2_img, "Face / Feature Close-Up"),
        ):
            dr.rectangle([x0, y_lbl, x0 + tile_size, y_im], fill=(224, 229, 236))
            dr.text((x0 + 8, y_lbl + 4), lbl_txt, fill=(44, 52, 64), font=f_row)
            tp = tile_paths.get(f"{akey}_{row_tag}")
            if tp and Path(tp).exists():
                im = Image.open(tp).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            else:
                st = str(arm_rows_5k.get(akey, {}).get("status", "unavailable"))[:38]
                im = _placeholder("FAILED / N/A", st)
            canvas.paste(im, (x0, y_im))
            dr.rectangle([x0, y_im, x0 + tile_size - 1, y_im + tile_size - 1], outline=(175, 182, 195))

        dr.rectangle([x0, y_ftr, x0 + tile_size, y_ftr + ftr_h], fill=(252, 253, 255), outline=(194, 200, 212))
        for li, ln in enumerate(_fmt_footer(akey)):
            dr.text((x0 + 7, y_ftr + 6 + li * 20), ln, fill=(24, 28, 36), font=(f_ftr_b if li == 0 else f_ftr))

    sz, qual = _save_jpeg_under_limit(canvas, out_jpg)
    return {"sheet": str(out_jpg), "bytes": sz, "quality": qual, "size": [W, H]}


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    if "--render-jobs" in argv:
        idx = argv.index("--render-jobs")
        _blender_run_render_jobs(Path(argv[idx + 1]))
    else:
        raise SystemExit("Usage: blender -b ... -P render_k4_sheets.py -- --render-jobs JOBS.json")


if __name__ == "__main__":
    main()
