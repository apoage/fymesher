#!/usr/bin/env python3
"""Blender headless Workbench renderer + PIL contact sheet composer for FYM-Q1.

Two modes:
  1) Inside Blender (headless, under `orch-res run blender --`):
       blender -b --factory-startup --python-exit-code 1 \
         --python scripts/gallery/quad_render_sheets.py -- --render-frames JOBS.json
     Renders each job to a PNG using BLENDER_WORKBENCH (Studio + Cavity + Material
     shading: cool clay for quads, warm orange for triangles) overlaid with an exact
     polygon-edge WIREFRAME modifier in dark ink (no viewport-overlay hack).

  2) With repo Python (PIL):
       python3 scripts/gallery/quad_render_sheets.py --compose-sheets SHEETS.json
     Composes 1600 px wide comparison sheets and close-up sheets with crisp cell
     headers (face count, quad share, SJ, fidelity) saved as JPEG < 600 KB each.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


def _parse_cli(argv: list[str]) -> tuple[str, str]:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    if len(argv) >= 2 and argv[0] in ("--render-frames", "--compose-sheets"):
        return argv[0], argv[1]
    raise SystemExit("Usage: quad_render_sheets.py [--render-frames JOBS.json | --compose-sheets SHEETS.json]")


# ---------------------------------------------------------------------------- Blender Workbench frame renderer

def _load_obj_pydata(path: str) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                if len(p) >= 4:
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                n = len(verts)
                idx = []
                for t in toks:
                    raw = int(t.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else n + raw)
                if len(idx) >= 3:
                    faces.append(idx)
    return verts, faces


def _clear_scene(bpy) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_mesh_raw_frame(bpy, mathutils, path: str, swap_yz: bool = False):
    """Import OBJ directly via from_pydata or glTF/GLB via import_scene.gltf, returning joined mesh object."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".obj":
        verts, faces = _load_obj_pydata(str(p))
        if swap_yz:
            verts = [(x, -z, y) for (x, y, z) in verts]
        mesh = bpy.data.meshes.new("Mesh")
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new("MeshObj", mesh)
        bpy.context.collection.objects.link(obj)
        return obj
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(p))
        mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        if not mesh_objs:
            raise RuntimeError(f"No mesh objects imported from {p}")
        bpy.ops.object.select_all(action="DESELECT")
        for o in mesh_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        if len(mesh_objs) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        # Note: Blender glTF importer automatically converts glTF Y-up to Blender Z-up: (x, y, z) -> (x, -z, y).
        # If swap_yz is False (meaning raw coords are Z-up, like synthetic GLBs or CAD), undo glTF's +90 X rotation
        # so the mesh matches fymesher's raw (x, y, z) OBJ output!
        if not swap_yz:
            # Undo glTF's (x, y, z)_raw -> (x, -z, y)_bl by mapping (X, Y, Z)_bl -> (X, Z, -Y)
            for v in obj.data.vertices:
                X, Y, Z = v.co.x, v.co.y, v.co.z
                v.co = (X, Z, -Y)
            obj.data.update()
        return obj
    else:
        raise RuntimeError(f"Unsupported extension: {ext}")


def _setup_workbench(bpy, width: int, height: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    # Clean light studio background
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = (0.95, 0.96, 0.98)

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 0.85
    sh.cavity_valley_factor = 0.85
    sh.show_specular_highlight = True
    sh.show_object_outline = False
    scene.display.render_aa = "FXAA"
    # Use 8-sample MSAA if available
    for aa in ("8", "5", "FXAA"):
        try:
            scene.display.render_aa = aa
            break
        except TypeError:
            continue
    scene.view_settings.view_transform = "Standard"


def _make_mat(bpy, name: str, rgba: tuple[float, float, float, float], rough: float = 0.55, metal: float = 0.05):
    m = bpy.data.materials.new(name)
    m.diffuse_color = rgba
    m.roughness = rough
    m.metallic = metal
    return m


def _bbox_stats(obj, mathutils):
    pts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    lo = mathutils.Vector((min(xs), min(ys), min(zs)))
    hi = mathutils.Vector((max(xs), max(ys), max(zs)))
    center = 0.5 * (lo + hi)
    size = hi - lo
    diag = size.length
    return lo, hi, center, size, max(diag, 1e-9)


def _render_frames_blender(jobs_path: str) -> None:
    import bpy
    import mathutils

    jobs = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    print(f"[quad_render_sheets] Rendering {len(jobs)} frames in Blender {bpy.app.version_string}", flush=True)

    for idx, job in enumerate(jobs):
        out_png = Path(job["out_png"])
        if out_png.exists() and not job.get("force", False):
            continue
        out_png.parent.mkdir(parents=True, exist_ok=True)
        mesh_path = job["mesh"]
        width = int(job.get("width", 520))
        height = int(job.get("height", 440))
        swap_yz = bool(job.get("swap_yz", False))
        show_wire = bool(job.get("wireframe", True))
        tint_tris = bool(job.get("tint_tris", True))
        azim_deg = float(job.get("azim_deg", 35.0))
        elev_deg = float(job.get("elev_deg", 24.0))
        zoom = float(job.get("zoom", 1.0))
        focus_rel = job.get("focus_rel", [0.0, 0.0, 0.0])  # offset in bbox-size fractions [-0.5..0.5]
        wire_scale = float(job.get("wire_scale", 1.0))

        _clear_scene(bpy)
        _setup_workbench(bpy, width, height)

        obj = _import_mesh_raw_frame(bpy, mathutils, mesh_path, swap_yz=swap_yz)
        lo, hi, center, size, diag = _bbox_stats(obj, mathutils)

        # Normalize to unit diagonal centred at origin (use reference bbox if supplied so all arms align!)
        if "ref_bbox" in job and job["ref_bbox"] is not None:
            rlo = mathutils.Vector(job["ref_bbox"][0])
            rhi = mathutils.Vector(job["ref_bbox"][1])
            rc = 0.5 * (rlo + rhi)
            rsize = rhi - rlo
            rdiag = max(rsize.length, 1e-9)
        else:
            rc, rsize, rdiag = center, size, diag

        # Transform vertices into normalized frame (centred at rc, scaled by 1/rdiag)
        inv_d = 1.0 / rdiag
        for v in obj.data.vertices:
            v.co = (v.co - rc) * inv_d
        obj.data.update()

        # Materials: slot 0 = quad clay, slot 1 = triangle coral-orange
        mat_quad = _make_mat(bpy, "QuadClay", (0.76, 0.80, 0.86, 1.0), rough=0.52, metal=0.05)
        mat_tri = _make_mat(bpy, "TriTint", (0.94, 0.56, 0.28, 1.0), rough=0.55, metal=0.02)
        mat_in = _make_mat(bpy, "InputClay", (0.78, 0.80, 0.83, 1.0), rough=0.50, metal=0.05)
        obj.data.materials.clear()
        if tint_tris:
            obj.data.materials.append(mat_quad)
            obj.data.materials.append(mat_tri)
            for poly in obj.data.polygons:
                poly.material_index = 0 if len(poly.vertices) == 4 else 1
                poly.use_smooth = False
        else:
            obj.data.materials.append(mat_in)
            for poly in obj.data.polygons:
                poly.material_index = 0
                poly.use_smooth = True

        # Exact polygon-edge wireframe copy (for quads & triangles, skipped on dense raw inputs if show_wire=False)
        if show_wire and len(obj.data.polygons) > 0:
            wf_mesh = obj.data.copy()
            wf_obj = bpy.data.objects.new("WireframeObj", wf_mesh)
            bpy.context.collection.objects.link(wf_obj)
            mat_wire = _make_mat(bpy, "WireInk", (0.08, 0.10, 0.14, 1.0), rough=1.0, metal=0.0)
            wf_mesh.materials.clear()
            wf_mesh.materials.append(mat_wire)
            for poly in wf_mesh.polygons:
                poly.material_index = 0
            # Scale wireframe thickness inversely with sqrt(faces) and zoom so 20k and 1.5k both read cleanly
            n_poly = max(len(wf_mesh.polygons), 1)
            base_t = 0.0022 * (2500.0 / n_poly) ** 0.28 / max(zoom, 1.0) ** 0.65
            thickness = max(0.00055, min(0.0042, base_t)) * wire_scale
            mod = wf_obj.modifiers.new("Wire", "WIREFRAME")
            mod.thickness = thickness
            mod.offset = 0.25
            mod.use_replace = True
            mod.use_even_offset = False
            mod.use_relative_offset = False
            mod.use_boundary = True

        # Camera framing
        cam_data = bpy.data.cameras.new("Cam")
        cam_data.type = "ORTHO" if job.get("ortho", False) else "PERSP"
        cam_data.lens = 55.0
        cam_data.clip_start = 0.005
        cam_data.clip_end = 100.0
        cam_obj = bpy.data.objects.new("Cam", cam_data)
        bpy.context.collection.objects.link(cam_obj)
        bpy.context.scene.camera = cam_obj

        norm_size = rsize * inv_d
        target = mathutils.Vector((
            focus_rel[0] * norm_size.x,
            focus_rel[1] * norm_size.y,
            focus_rel[2] * norm_size.z,
        ))
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        direction = mathutils.Vector((
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ))
        dist = 1.85 / max(zoom, 0.1)
        cam_obj.location = target + direction * dist
        rot_quat = (target - cam_obj.location).to_track_quat("-Z", "Y")
        cam_obj.rotation_euler = rot_quat.to_euler()
        if cam_data.type == "ORTHO":
            cam_data.ortho_scale = 1.15 / max(zoom, 0.1)

        bpy.context.scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        if (idx + 1) % 10 == 0 or idx + 1 == len(jobs):
            print(f"[quad_render_sheets] Rendered {idx + 1}/{len(jobs)}: {out_png.name}", flush=True)


# ---------------------------------------------------------------------------- PIL Contact Sheet Composer

def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _compose_sheets_pil(sheets_path: str) -> None:
    from PIL import Image, ImageDraw

    specs = json.loads(Path(sheets_path).read_text(encoding="utf-8"))
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(14, bold=False)
    f_cell = _load_font(14, bold=True)
    f_meta = _load_font(12, bold=False)
    f_fail = _load_font(22, bold=True)

    for sp in specs:
        out_jpg = Path(sp["out_jpg"])
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        title = sp["title"]
        subtitle = sp.get("subtitle", "")
        rows = sp["rows"]  # list of list of cells: {"png": str|None, "label": str, "sub": str, "fail": str|None}
        n_rows = len(rows)
        n_cols = max(len(r) for r in rows)
        target_w = int(sp.get("width", 1600))
        pad = 10
        header_h = 62 if subtitle else 40
        cell_hdr_h = 38
        cell_w = (target_w - pad * (n_cols + 1)) // n_cols
        # Infer cell image height from first existing png
        cell_img_h = int(sp.get("cell_height", round(cell_w * 0.84)))
        for r in rows:
            for c in r:
                if c.get("png") and os.path.exists(c["png"]):
                    with Image.open(c["png"]) as im:
                        cell_img_h = round(cell_w * im.height / im.width)
                    break
            else:
                continue
            break

        row_h = cell_hdr_h + cell_img_h
        total_h = header_h + pad + n_rows * (row_h + pad)
        canvas = Image.new("RGB", (target_w, total_h), (245, 247, 250))
        dr = ImageDraw.Draw(canvas)

        # Header banner
        dr.rectangle([0, 0, target_w, header_h], fill=(24, 29, 38))
        dr.text((14, 10), title, fill=(245, 248, 252), font=f_title)
        if subtitle:
            dr.text((14, 36), subtitle, fill=(182, 194, 210), font=f_sub)

        for ri, row in enumerate(rows):
            y0 = header_h + pad + ri * (row_h + pad)
            for ci, cell in enumerate(row):
                x0 = pad + ci * (cell_w + pad)
                # Cell card border
                dr.rectangle([x0, y0, x0 + cell_w - 1, y0 + row_h - 1], fill=(255, 255, 255), outline=(205, 212, 222))
                # Cell header bar
                bar_col = (232, 237, 245) if not cell.get("highlight") else (220, 242, 228)
                if cell.get("fail"):
                    bar_col = (250, 224, 224)
                dr.rectangle([x0 + 1, y0 + 1, x0 + cell_w - 2, y0 + cell_hdr_h], fill=bar_col)
                dr.text((x0 + 8, y0 + 4), cell.get("label", ""), fill=(22, 26, 34), font=f_cell)
                if cell.get("sub"):
                    dr.text((x0 + 8, y0 + 21), cell["sub"], fill=(60, 68, 82), font=f_meta)

                img_y = y0 + cell_hdr_h + 1
                if cell.get("png") and os.path.exists(cell["png"]):
                    with Image.open(cell["png"]) as im:
                        im_rgb = im.convert("RGB")
                        if im_rgb.size != (cell_w - 2, cell_img_h - 2):
                            im_rgb = im_rgb.resize((cell_w - 2, cell_img_h - 2), Image.Resampling.LANCZOS)
                        canvas.paste(im_rgb, (x0 + 1, img_y))
                else:
                    dr.rectangle([x0 + 1, img_y, x0 + cell_w - 2, y0 + row_h - 2], fill=(248, 236, 236))
                    msg = cell.get("fail") or "NO OUTPUT"
                    dr.text((x0 + 24, img_y + cell_img_h // 2 - 14), msg, fill=(175, 32, 32), font=f_fail)

        max_bytes = int(sp.get("max_bytes", 580_000))
        used_q = 86
        for q in (88, 84, 80, 75, 70, 64, 58, 52, 45):
            canvas.save(out_jpg, "JPEG", quality=q, optimize=True, progressive=True)
            used_q = q
            if out_jpg.stat().st_size <= max_bytes:
                break
        sz = out_jpg.stat().st_size
        print(f"[compose] {out_jpg} ({canvas.size[0]}x{canvas.size[1]}, q={used_q}, {sz/1024:.1f} KB)", flush=True)


def main() -> int:
    mode, arg = _parse_cli(sys.argv)
    if mode == "--render-frames":
        _render_frames_blender(arg)
    else:
        _compose_sheets_pil(arg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
