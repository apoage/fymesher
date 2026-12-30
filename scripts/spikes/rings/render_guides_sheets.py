"""Blender 3D tile renderer & 2x5 (full + face close-up) comparison sheet composer for FYM-K2.

Renders 5 arms at the 5k budget per model (full view + tight face close-up):
  1. Landmarks + Guide Rings
  2. Route A (No Guides)
  3. Route A (With Guides)
  4. K1 Mesher (rings_quad)
  5. Blender QuadriFlow

Blender mode (run inside `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 -P ... -- --render-jobs JOBS.json`):
  Reuses K1's studio lighting/EEVEE setup with an added face close-up camera framing & guide-ring overlay.
Compose mode (run in normal Python venv):
  Assembles 2x5 JPEG sheets strictly < 600 KB under out/rings_v02/.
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


# Tight normalized face-closeup camera targets (center_norm, half_extent_norm, yaw_deg, pitch_deg)
FACE_CLOSEUPS: dict[str, dict[str, Any]] = {
    "synth_face":   {"center": [0.00,  0.01,  0.22], "radius": 0.24, "yaw": 12.0, "pitch":  4.0},
    "lincoln_mask": {"center": [0.00,  0.00,  0.19], "radius": 0.21, "yaw": 10.0, "pitch":  4.0},
    "helen_bust":   {"center": [-0.05, 0.255, 0.16], "radius": 0.135, "yaw": 10.0, "pitch":  3.0},
    "nerdy_bear":   {"center": [0.015, 0.165, -0.14], "radius": 0.175, "yaw": 12.0, "pitch":  4.0},
    "armadillo":    {"center": [0.00,  0.215, -0.14], "radius": 0.135, "yaw": 14.0, "pitch":  6.0},
    "spar3d_fox":   {"center": [0.095, 0.180, -0.12], "radius": 0.165, "yaw": 14.0, "pitch":  6.0},
    "crane_spot":   {"center": [0.00,  0.175, -0.22], "radius": 0.185, "yaw": 22.0, "pitch":  8.0},
}


# ---------------------------------------------------------------------------
# Blender headless worker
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

    def _create_mesh(name: str, verts: list[tuple[float, float, float]], faces: list[list[int]], smooth: bool = False) -> bpy.types.Object:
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

    def _add_wire_overlay(scene: bpy.types.Scene, src_obj: bpy.types.Object, mat_wire: bpy.types.Material, radius: float) -> None:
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

    def _add_polylines(scene: bpy.types.Scene, name: str, polylines: list[list[list[float]]], closed: bool, bevel: float, mat: bpy.types.Material) -> None:
        if not polylines:
            return
        cu = bpy.data.curves.new(name, type="CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = bevel
        cu.bevel_resolution = 2
        cu.materials.append(mat)
        for pts in polylines:
            if len(pts) < 2:
                continue
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            for i, p in enumerate(pts):
                sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
            sp.use_cyclic_u = closed
        ob = bpy.data.objects.new(name, cu)
        scene.collection.objects.link(ob)

    def _add_spheres(scene: bpy.types.Scene, name: str, centers: list[list[float]], radius: float, mat: bpy.types.Material) -> None:
        if not centers:
            return
        bm = bmesh.new()
        for c in centers:
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius, matrix=Matrix.Translation(Vector((float(c[0]), float(c[1]), float(c[2])))))
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)

    def _setup_scene_and_camera(
        scene: bpy.types.Scene,
        res: int,
        view_front: list[float],
        view_up: list[float],
        target_center: Vector,
        target_extents: Vector,
        yaw_deg: float,
        pitch_deg: float,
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
        bg_amb.inputs[0].default_value = (0.74, 0.78, 0.84, 1.0)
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
        cam_dir = (math.cos(pr) * (math.cos(yr) * fwd + math.sin(yr) * right) + math.sin(pr) * up).normalized()
        cam_right = up.cross(cam_dir).normalized()
        cam_up = cam_dir.cross(cam_right).normalized()

        max_proj = max(
            abs(cam_right.x) * target_extents.x + abs(cam_right.y) * target_extents.y + abs(cam_right.z) * target_extents.z,
            abs(cam_up.x) * target_extents.x + abs(cam_up.y) * target_extents.y + abs(cam_up.z) * target_extents.z,
        )
        depth_proj = abs(cam_dir.x) * target_extents.x + abs(cam_dir.y) * target_extents.y + abs(cam_dir.z) * target_extents.z
        fov_rad = math.radians(32.0)
        dist = (0.58 * max_proj) / math.tan(0.5 * fov_rad) + 0.65 * depth_proj

        cam_pos = target_center + cam_dir * dist
        cam_data = bpy.data.cameras.new("Cam")
        cam_data.lens_unit = "FOV"
        cam_data.angle = fov_rad
        cam_data.clip_start = max(1e-4, dist * 0.01)
        cam_data.clip_end = dist * 25.0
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

        _add_sun("KeySun", (0.75 * cam_dir + 0.55 * cam_right + 0.55 * cam_up), 2.7, (1.0, 0.98, 0.95))
        _add_sun("FillSun", (0.55 * cam_dir - 0.75 * cam_right + 0.25 * cam_up), 1.3, (0.86, 0.93, 1.0))
        _add_sun("RimSun", (-0.65 * cam_dir + 0.25 * cam_right + 0.70 * cam_up), 1.4, (1.0, 0.96, 0.90))

    spec = json.loads(jobs_path.read_text())
    res = int(spec.get("resolution", 380))
    done = []
    # Color palette per panel mode
    CLAY_COLS = {
        "route_a_unguided": (0.64, 0.58, 0.52, 1.0),  # warm stone
        "route_a_guided":   (0.38, 0.58, 0.78, 1.0),  # steel blue
        "rings_quad":       (0.42, 0.64, 0.58, 1.0),  # sage teal
        "quadriflow":       (0.56, 0.62, 0.48, 1.0),  # olive
    }

    for job in spec["jobs"]:
        t0 = time.time()
        out_png = job["out_png"]
        mode = job["mode"]
        is_closeup = bool(job.get("closeup", False))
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

            use_smooth = (mode == "guides")
            ob = _create_mesh("MainMesh", verts_n, faces, smooth=use_smooth)

            if mode == "guides":
                mat = _make_clay("GuideClay", (0.74, 0.76, 0.80, 1.0), roughness=0.58)
                ob.data.materials.append(mat)
                scale_f = 0.65 if is_closeup else 1.0
                _add_spheres(scene, "Sockets", job.get("socket_pts", []), radius=0.013 * scale_f, mat=_make_emission("SockM", (0.02, 0.78, 0.98, 1.0), 1.4))
                _add_spheres(scene, "Protrusions", job.get("protrusion_pts", []), radius=0.013 * scale_f, mat=_make_emission("ProtM", (0.98, 0.38, 0.06, 1.0), 1.4))
                _add_polylines(scene, "ExactR0", job.get("r0_loops", []), closed=True, bevel=0.0036 * scale_f, mat=_make_emission("R0M", (0.04, 0.28, 0.94, 1.0), 1.3))
                _add_polylines(scene, "ExactR1", job.get("r1_loops", []), closed=True, bevel=0.0024 * scale_f, mat=_make_emission("R1M", (0.14, 0.68, 0.72, 1.0), 1.1))
                _add_polylines(scene, "Spokes", job.get("spokes", []), closed=False, bevel=0.0016 * scale_f, mat=_make_emission("SpkM", (0.96, 0.66, 0.06, 1.0), 1.0))
                _add_polylines(scene, "SymLine", job.get("sym_polylines", []), closed=False, bevel=0.0026 * scale_f, mat=_make_emission("SymM", (0.92, 0.84, 0.08, 1.0), 1.1))
            else:
                col = CLAY_COLS.get(mode, (0.55, 0.58, 0.62, 1.0))
                ob.data.materials.append(_make_clay("QuadClay", col, roughness=0.46))
                wire_r = 0.00085 if is_closeup else 0.00135
                _add_wire_overlay(scene, ob, _make_emission("WireM", (0.04, 0.06, 0.10, 1.0), 1.0), radius=wire_r)
                # Subtle guide r0 rings on guided closeup so edge alignment is unmistakably visible!
                if job.get("overlay_r0_loops"):
                    _add_polylines(
                        scene, "OverlayR0", job["overlay_r0_loops"], closed=True,
                        bevel=0.0018 if is_closeup else 0.0024,
                        mat=_make_emission("OverR0", (0.98, 0.14, 0.42, 1.0), 1.4),
                    )

            if is_closeup:
                fc = job["closeup_frame"]
                t_cent = Vector(fc["center"])
                r = float(fc["radius"])
                t_ext = Vector((2.0 * r, 2.0 * r, 2.0 * r))
                yaw = float(fc.get("yaw", 12.0))
                pitch = float(fc.get("pitch", 4.0))
            else:
                t_cent = bcent
                t_ext = bext
                yaw = float(job.get("yaw_deg", 16.0))
                pitch = float(job.get("pitch_deg", 6.0))

            _setup_scene_and_camera(scene, res, job["view_front"], job["view_up"], t_cent, t_ext, yaw, pitch)
            scene.render.filepath = out_png
            bpy.ops.render.render(write_still=True)
            done.append({"out_png": out_png, "status": "ok", "wall_s": round(time.time() - t0, 2)})
        except Exception as exc:
            traceback.print_exc()
            done.append({"out_png": out_png, "status": f"error:{exc}", "wall_s": round(time.time() - t0, 2)})

    if "report_json" in spec:
        Path(spec["report_json"]).write_text(json.dumps({"rendered": done}, indent=2))


# ---------------------------------------------------------------------------
# Pillow 2x5 Sheet Composer (< 600 KB JPEG)
# ---------------------------------------------------------------------------
MAX_JPEG_BYTES = 575_000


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
    for q in (48, 40, 32):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    os.replace(tmp, out_path)
    return out_path.stat().st_size, 32


def compose_k2_sheet(
    model_name: str,
    header_sub: str,
    panel_specs: list[dict[str, Any]],
    out_jpg: Path,
    tile_size: int = 336,
) -> dict[str, Any]:
    """Compose a 2x5 sheet (Row 1 = Full 3/4 view, Row 2 = Face Close-up) under 600 KB JPEG.

    `panel_specs`: list of 5 dicts with keys:
      'title', 'full_png', 'close_png', 'footer_lines' (3 short lines), 'fail_msg' (optional).
    """
    from PIL import Image, ImageDraw

    pad = 8
    row_lbl_w = 24
    hdr_h = 56
    col_h = 26
    ftr_h = 66
    W = row_lbl_w + 5 * tile_size + 6 * pad
    H = hdr_h + col_h + 2 * tile_size + 3 * pad + ftr_h

    canvas = Image.new("RGB", (W, H), (240, 243, 248))
    dr = ImageDraw.Draw(canvas)

    f_hdr = _font(20, bold=True)
    f_sub = _font(12, bold=False)
    f_col = _font(12, bold=True)
    f_ftr_b = _font(11, bold=True)
    f_ftr = _font(11, bold=False)

    # Top banner
    dr.rectangle([0, 0, W, hdr_h], fill=(24, 29, 38))
    dr.text((pad, 8), f"FYM-K2 Ring Landmarks as Guides: {model_name} (Budget ~ 5k tri-equiv)", fill=(244, 247, 252), font=f_hdr)
    dr.text((pad, 34), header_sub, fill=(186, 198, 214), font=f_sub)

    y_col = hdr_h + pad // 2
    y_r1 = y_col + col_h
    y_r2 = y_r1 + tile_size + pad
    y_ftr = y_r2 + tile_size + pad // 2

    # Side row labels (rotated)
    for row_txt, y_top in (("FULL VIEW", y_r1), ("FACE CLOSE-UP", y_r2)):
        strip = Image.new("RGB", (tile_size, row_lbl_w), (42, 48, 60))
        sd = ImageDraw.Draw(strip)
        tw = sd.textlength(row_txt, font=f_col)
        sd.text(((tile_size - tw) / 2, 5), row_txt, fill=(232, 238, 248), font=f_col)
        canvas.paste(strip.rotate(90, expand=True), (2, y_top))

    def _load_or_placeholder(path: str | None, fail_msg: str | None) -> Image.Image:
        if path and Path(path).exists():
            return Image.open(path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        im = Image.new("RGB", (tile_size, tile_size), (58, 38, 42))
        d2 = ImageDraw.Draw(im)
        t1 = "CANCELLED / N/A"
        w1 = d2.textlength(t1, font=_font(20, bold=True))
        d2.text(((tile_size - w1) / 2, tile_size * 0.42), t1, fill=(255, 218, 218), font=_font(20, bold=True))
        if fail_msg:
            w2 = d2.textlength(fail_msg[:38], font=f_sub)
            d2.text(((tile_size - w2) / 2, tile_size * 0.54), fail_msg[:38], fill=(230, 225, 228), font=f_sub)
        return im

    for i, ps in enumerate(panel_specs):
        x0 = row_lbl_w + pad + i * (tile_size + pad)
        dr.rectangle([x0, y_col, x0 + tile_size, y_r1], fill=(42, 48, 60))
        dr.text((x0 + 6, y_col + 6), ps["title"], fill=(238, 242, 248), font=f_col)

        t1 = _load_or_placeholder(ps.get("full_png"), ps.get("fail_msg"))
        t2 = _load_or_placeholder(ps.get("close_png"), ps.get("fail_msg"))
        canvas.paste(t1, (x0, y_r1))
        dr.rectangle([x0, y_r1, x0 + tile_size - 1, y_r1 + tile_size - 1], outline=(182, 190, 202))
        canvas.paste(t2, (x0, y_r2))
        dr.rectangle([x0, y_r2, x0 + tile_size - 1, y_r2 + tile_size - 1], outline=(182, 190, 202))

        dr.rectangle([x0, y_ftr, x0 + tile_size, y_ftr + ftr_h], fill=(252, 253, 255), outline=(196, 202, 212))
        for li, ln in enumerate(ps.get("footer_lines", [])[:3]):
            dr.text((x0 + 6, y_ftr + 5 + li * 20), ln, fill=(26, 30, 38), font=f_ftr_b if li == 0 else f_ftr)

    sz, qual = _save_jpeg_under_limit(canvas, out_jpg)
    return {"sheet": str(out_jpg), "bytes": sz, "quality": qual, "size": [W, H]}


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    if "--render-jobs" in argv:
        idx = argv.index("--render-jobs")
        _blender_run_render_jobs(Path(argv[idx + 1]))
    else:
        raise SystemExit("Usage: blender -b ... -P render_guides_sheets.py -- --render-jobs JOBS.json")
