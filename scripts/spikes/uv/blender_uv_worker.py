"""Headless Blender 5.3 worker for FYM-U1:
  - smart_uv_batch: runs Blender Smart UV Project (66 deg, margin 0.005) on a batch of meshes
  - render_seams_batch: renders shaded 3D meshes with crisp colour-coded 3D seam tubes + colour landmarks
  - render_rebake_batch: renders 8 fixed turntable views (unlit Emission shader) of original textured
    meshes and re-baked UV meshes for exact foreground-masked PSNR evaluation + hero renders.

Invoke via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/spikes/uv/blender_uv_worker.py -- <mode> <manifest.json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Euler
import numpy as np


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_from_vf(name: str, V: np.ndarray, F: np.ndarray, uv_corners: np.ndarray | None = None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    if uv_corners is not None:
        uv_layer = me.uv_layers.new(name="UVMap")
        # Each polygon has 3 loops in order 0,1,2 matching F
        uv_flat = np.asarray(uv_corners, dtype=np.float32).reshape(-1, 2)
        uv_layer.data.foreach_set("uv", uv_flat.ravel())
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _setup_eevee(res: int, samples: int = 16, transparent_bg: bool = False) -> None:
    scene = bpy.context.scene
    # Blender 5.x EEVEE engine name check
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            continue
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent_bg else "RGB"
    scene.render.film_transparent = transparent_bg
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    # Standard sRGB colour management so unlit Emission PSNR is exact (no AgX tone-curve shift!)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def _ensure_world(color=(0.14, 0.15, 0.17, 1.0)) -> None:
    scene = bpy.context.scene
    w = bpy.data.worlds.new("World")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = color
        bg.inputs[1].default_value = 1.0


def _make_camera_at(target: Vector, direction: Vector, dist: float, lens: float = 50.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens
    cam_data.clip_start = max(dist * 0.002, 1e-4)
    cam_data.clip_end = dist * 40.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    d = direction.normalized()
    cam_obj.location = target + d * dist
    look = (target - cam_obj.location).to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = look.to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def _add_studio_lights(center: Vector, radius: float) -> None:
    specs = [
        ("Key", (1.6, -1.8, 1.5), 3.0),
        ("Fill", (-1.8, -1.0, 0.8), 1.4),
        ("Rim", (0.2, 2.0, 1.4), 1.6),
    ]
    for name, d, energy in specs:
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + Vector(d) * radius * 2.5
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()


def _make_principled_mat(name: str, color=(0.74, 0.76, 0.79, 1.0), rough=0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = rough
    return mat


def _make_emission_mat(name: str, color=(1.0, 0.15, 0.15, 1.0), strength=1.2):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_texture_emission_mat(name: str, image_path: str):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(image_path, check_existing=True)
    tex.image = img
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_seam_curve_obj(name: str, V: np.ndarray, edges: np.ndarray, bevel_radius: float, mat):
    """Create a fast Poly Curve object with bevel tubes for a list of 3D seam edges (K, 2)."""
    if len(edges) == 0:
        return None
    cdata = bpy.data.curves.new(name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = bevel_radius
    cdata.bevel_resolution = 1

    # Chain adjacent edges into polylines so curve creation is fast & clean!
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        ia, ib = int(a), int(b)
        adj.setdefault(ia, []).append(ib)
        adj.setdefault(ib, []).append(ia)
    visited: set[tuple[int, int]] = set()
    polylines: list[list[int]] = []

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    for s in [v for v, nb in adj.items() if len(nb) != 2] + list(adj.keys()):
        for nxt in adj[s]:
            k = ekey(s, nxt)
            if k in visited:
                continue
            path = [s, nxt]
            visited.add(k)
            cur = nxt
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                cand = n0 if n1 == path[-2] else n1
                ek = ekey(cur, cand)
                if ek in visited:
                    break
                visited.add(ek)
                path.append(cand)
                cur = cand
            polylines.append(path)

    for path in polylines:
        sp = cdata.splines.new("POLY")
        sp.points.add(len(path) - 1)
        pts = V[path]
        coords = np.ones((len(path), 4), dtype=np.float32)
        coords[:, :3] = pts
        sp.points.foreach_set("co", coords.ravel())

    obj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------- MODE 1: Smart UV Project batch

def run_smart_uv_batch(manifest: dict) -> None:
    for item in manifest["items"]:
        _clear_scene()
        npz = np.load(item["mesh_npz"])
        V = npz["V"]
        F = npz["F"]
        obj = _mesh_from_vf("mesh", V, F)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        # Ensure active UV layer exists
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(float(item.get("angle_limit_deg", 66.0))),
            island_margin=float(item.get("island_margin", 0.005)),
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=False,
        )
        bpy.ops.object.mode_set(mode="OBJECT")

        me = obj.data
        uv_layer = me.uv_layers.active
        n_loops = len(me.loops)
        uv_flat = np.zeros(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_flat)
        uv_corners = uv_flat.reshape(len(F), 3, 2).astype(np.float64)

        out_path = Path(item["out_uv_npy"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, uv_corners)
        print(f"[smart_uv] {item['name']} -> {out_path} shape={uv_corners.shape}")


# ---------------------------------------------------------------- MODE 2: 3D Seam & Landmark Renders

def run_render_seams_batch(manifest: dict) -> None:
    res = int(manifest.get("res", 480))
    for item in manifest["items"]:
        _clear_scene()
        _setup_eevee(res=res, samples=16, transparent_bg=False)
        _ensure_world((0.13, 0.14, 0.16, 1.0))

        npz = np.load(item["mesh_npz"])
        V = npz["V"]
        F = npz["F"]
        # Optional upright rotation (e.g. Z-up vs Y-up glTF models -> display upright!)
        R_up = np.asarray(item.get("rot_mat", np.eye(3).tolist()), dtype=np.float64)
        Vr = V @ R_up.T
        center = 0.5 * (Vr.min(0) + Vr.max(0))
        ext = Vr.max(0) - Vr.min(0)
        radius = max(float(np.linalg.norm(ext)) * 0.5, 1e-6)

        obj = _mesh_from_vf("mesh", Vr, F)
        # Smooth shading only on organic meshes; flat/auto on hard-surface
        for poly in obj.data.polygons:
            poly.use_smooth = bool(item.get("smooth_shading", False))

        # Apply either subtle grey base material or vertex-color/baseColor texture if requested
        if item.get("texture_png") and item.get("uv_npy"):
            uv_c = np.load(item["uv_npy"])
            uv_layer = obj.data.uv_layers.new(name="UVMap")
            uv_layer.data.foreach_set("uv", uv_c.astype(np.float32).reshape(-1, 2).ravel())
            mat = bpy.data.materials.new("TexBase")
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(item["texture_png"], check_existing=True)
            # Blend 65% texture + 35% light grey so seams remain super legible!
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs["Factor"].default_value = 0.30
            mix.inputs["B"].default_value = (0.78, 0.78, 0.80, 1.0)
            nt.links.new(tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.55
            obj.data.materials.append(mat)
        else:
            obj.data.materials.append(_make_principled_mat("Clay", (0.72, 0.75, 0.79, 1.0), rough=0.48))

        # Draw colour-coded seam groups as 3D curves (slight outward offset so never z-fights)
        bevel = radius * float(item.get("bevel_rel", 0.0055))
        for sg in item.get("seam_groups", []):
            edges_arr = np.load(sg["edges_npy"])
            if len(edges_arr) == 0:
                continue
            col = tuple(sg["color"])
            mat_s = _make_emission_mat(sg["name"], col, strength=1.4)
            _make_seam_curve_obj(sg["name"], Vr, edges_arr, bevel * float(sg.get("width", 1.0)), mat_s)

        # Draw optional landmark spheres (for colour-landmark visualization!)
        for lm in item.get("landmarks", []):
            pos = (np.asarray(lm["pos_world"], dtype=np.float64) @ R_up.T)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=radius * 0.028, location=pos.tolist())
            sph = bpy.context.active_object
            sph.data.materials.append(_make_emission_mat("LM", tuple(lm.get("color", [1.0, 0.85, 0.05, 1.0])), strength=1.8))

        _add_studio_lights(Vector(center.tolist()), radius)
        cam_dir = Vector(item.get("cam_dir", [0.55, -1.0, 0.42]))
        _make_camera_at(Vector(center.tolist()), cam_dir, dist=radius * 3.15, lens=50.0)

        out_png = Path(item["out_png"])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        print(f"[seam_render] {out_png.name}")


# ---------------------------------------------------------------- MODE 3: 8-View Unlit Re-Bake PSNR Renders

def run_render_rebake_batch(manifest: dict) -> None:
    """Render 8 fixed views (unlit Emission) for each textured model (original + rebaked arms) and save PNGs."""
    res = int(manifest.get("res", 384))
    # 8 well-distributed views around the object: 6 turntable azimuths at +18 deg elev + top-front + bottom-front
    cam_dirs = [
        [math.cos(math.radians(a)) * math.cos(math.radians(18)),
         -math.sin(math.radians(a)) * math.cos(math.radians(18)),
         math.sin(math.radians(18))]
        for a in (30, 90, 150, 210, 270, 330)
    ] + [
        [0.45, -0.75, 0.85],
        [-0.45, -0.75, -0.65],
    ]

    for item in manifest["items"]:
        _clear_scene()
        _setup_eevee(res=res, samples=8, transparent_bg=True)
        _ensure_world((0.0, 0.0, 0.0, 0.0))

        npz = np.load(item["mesh_npz"])
        V = npz["V"]
        F = npz["F"]
        R_up = np.asarray(item.get("rot_mat", np.eye(3).tolist()), dtype=np.float64)
        Vr = V @ R_up.T
        center = 0.5 * (Vr.min(0) + Vr.max(0))
        radius = max(float(np.linalg.norm(Vr.max(0) - Vr.min(0))) * 0.5, 1e-6)

        uv_c = np.load(item["uv_npy"])
        obj = _mesh_from_vf("mesh", Vr, F, uv_corners=uv_c)

        # Multi-material support for original mesh (or single re-baked PNG for candidate arms!)
        if "materials" in item:
            fmat = np.load(item["face_mat_npy"])
            for mspec in item["materials"]:
                if mspec.get("image_png"):
                    mat = _make_texture_emission_mat(mspec["name"], mspec["image_png"])
                else:
                    c = mspec.get("factor", [0.75, 0.75, 0.75])
                    mat = _make_emission_mat(mspec["name"], (c[0], c[1], c[2], 1.0), strength=1.0)
                obj.data.materials.append(mat)
            obj.data.polygons.foreach_set("material_index", fmat.astype(np.int32))
        else:
            mat = _make_texture_emission_mat("RebakeMat", item["texture_png"])
            obj.data.materials.append(mat)

        out_dir = Path(item["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cam = _make_camera_at(Vector(center.tolist()), Vector(cam_dirs[0]), dist=radius * 3.15, lens=50.0)
        for vi, dvec in enumerate(cam_dirs):
            d = Vector(dvec).normalized()
            cam.location = Vector(center.tolist()) + d * (radius * 3.15)
            cam.rotation_euler = (Vector(center.tolist()) - cam.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.scene.render.filepath = str(out_dir / f"v{vi}.png")
            bpy.ops.render.render(write_still=True)
        print(f"[rebake_views] {item['tag']} -> {out_dir}")


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender -b --factory-startup -P blender_uv_worker.py -- <mode> <manifest.json>")
    args = argv[argv.index("--") + 1 :]
    mode, manifest_path = args[0], args[1]
    manifest = json.loads(Path(manifest_path).read_text())
    if mode == "smart_uv_batch":
        run_smart_uv_batch(manifest)
    elif mode == "render_seams_batch":
        run_render_seams_batch(manifest)
    elif mode == "render_rebake_batch":
        run_render_rebake_batch(manifest)
    else:
        raise SystemExit(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
