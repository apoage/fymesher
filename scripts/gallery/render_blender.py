"""Headless Blender 5.3 renderer for FYM-G1 mesh gallery.

Invoked via:
  orch-res run blender -- timeout -s KILL 1200 blender -b --factory-startup -P scripts/gallery/render_blender.py -- JOBS.json [REPORT.json]

Wireframe rendering:
  - Triangle meshes (`.glb`, `.gltf`, input `.obj`): EEVEE `ShaderNodeWireframe` in pixel space
    (zero extra geometry, zero miter spikes on 0.001-deg slivers, adaptive opacity for dense inputs).
  - Quad meshes (`is_quad=True`, `lod*_quads_v01.obj`): Geometry Nodes edge-tube overlay
    (`Mesh to Curve -> Curve to Mesh`) so true quad edges render without diagonal triangulation lines
    and with zero miter spikes even on degenerate/sliver corners.
  - Backfaces tinted terracotta (subtle in standard mode to expose flipped normals; vivid in cutaway
    mode to separate exposed interior walls from exterior surfaces).
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Sequence

import bmesh
import bpy
from mathutils import Euler, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_mesh_objects(filepath: str, rot_xyz_deg: tuple[float, float, float]) -> list[bpy.types.Object]:
    p = Path(filepath)
    ext = p.suffix.lower()
    before = set(bpy.data.objects)
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(p), forward_axis="NEGATIVE_Z", up_axis="Y")
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(p))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(p))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(p))
    else:
        raise RuntimeError(f"unsupported mesh extension: {ext}")

    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        return []

    bpy.context.view_layer.update()
    rot_m = Euler([math.radians(a) for a in rot_xyz_deg], "XYZ").to_matrix().to_4x4()
    bm_all = bmesh.new()
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(rot_m @ obj.matrix_world)
        me_tmp = bpy.data.meshes.new("_tmp_copy")
        bm.to_mesh(me_tmp)
        bm.free()
        bm_all.from_mesh(me_tmp)
        bpy.data.meshes.remove(me_tmp)

    for obj in added:
        bpy.data.objects.remove(obj, do_unlink=True)

    me = bpy.data.meshes.new("GalleryMesh")
    bm_all.to_mesh(me)
    bm_all.free()
    # Flat shading makes triangulation facets, creases, slivers, and flipped normals unmistakable
    for poly in me.polygons:
        poly.use_smooth = False
    me.update()

    ob = bpy.data.objects.new("GalleryMesh", me)
    bpy.context.scene.collection.objects.link(ob)
    return [ob]


def _world_bbox(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    lo = Vector((float("inf"), float("inf"), float("inf")))
    hi = Vector((float("-inf"), float("-inf"), float("-inf")))
    for ob in objs:
        for v in ob.data.vertices:
            co = ob.matrix_world @ v.co
            lo.x = min(lo.x, co.x)
            lo.y = min(lo.y, co.y)
            lo.z = min(lo.z, co.z)
            hi.x = max(hi.x, co.x)
            hi.y = max(hi.y, co.y)
            hi.z = max(hi.z, co.z)
    if not math.isfinite(lo.x):
        return Vector((-0.5, -0.5, -0.5)), Vector((0.5, 0.5, 0.5))
    return lo, hi


def _configure_render(scene: bpy.types.Scene, engine: str, res_x: int, res_y: int) -> None:
    try:
        scene.render.engine = engine
        chosen = engine
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
        chosen = "BLENDER_EEVEE"

    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Light-Path world: bright neutral backdrop for camera rays, soft low ambient for surface contrast
    world = bpy.data.worlds.new("GalleryWorld")
    scene.world = world
    nt = world.node_tree
    if nt is None:
        world.use_nodes = True
        nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.89, 0.91, 0.93, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs[0].default_value = (0.85, 0.89, 0.96, 1.0)
    bg_env.inputs[1].default_value = 0.28
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    if chosen == "BLENDER_EEVEE" and hasattr(scene, "eevee"):
        ee = scene.eevee
        if hasattr(ee, "taa_render_samples"):
            ee.taa_render_samples = 16
        if hasattr(ee, "use_shadows"):
            ee.use_shadows = False
        if hasattr(ee, "use_raytracing"):
            ee.use_raytracing = False
    elif chosen == "BLENDER_WORKBENCH":
        sh = scene.display.shading
        sh.light = "STUDIO"
        sh.color_type = "MATERIAL"
        sh.show_cavity = True
        sh.cavity_type = "BOTH"
        sh.cavity_ridge_factor = 0.9
        sh.cavity_valley_factor = 0.9
        sh.show_shadows = False


def _setup_lights(scene: bpy.types.Scene, center: Vector, diag: float) -> None:
    specs = (
        ("KeyLight", 2.2, (46.0, 14.0, 36.0), (1.0, 0.98, 0.95)),
        ("FillLight", 0.55, (68.0, -12.0, -128.0), (0.82, 0.90, 1.0)),
        ("RimLight", 0.95, (118.0, 0.0, 158.0), (0.94, 0.97, 1.0)),
    )
    for name, energy, rot_deg, col in specs:
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        ldata.color = col
        if hasattr(ldata, "use_shadow"):
            ldata.use_shadow = False
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = center + Vector((0, 0, diag))
        lobj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        scene.collection.objects.link(lobj)


def _make_materials(
    *,
    use_shader_wire: bool,
    wire_size_px: float = 1.15,
    wire_alpha: float = 0.72,
    cutaway: bool = False,
    is_quad: bool = False,
) -> tuple[bpy.types.Material, bpy.types.Material]:
    mat_clay = bpy.data.materials.new("ClayMat")
    mat_clay.diffuse_color = (0.36, 0.44, 0.54, 1.0) if is_quad else (0.42, 0.46, 0.52, 1.0)
    nt = mat_clay.node_tree
    if nt is None:
        mat_clay.use_nodes = True
        nt = mat_clay.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    front_col = (0.36, 0.48, 0.62, 1.0) if is_quad else (0.44, 0.48, 0.54, 1.0)
    back_col = (0.86, 0.28, 0.12, 1.0) if cutaway else (0.76, 0.30, 0.22, 1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mix_side = nt.nodes.new("ShaderNodeMix")
    mix_side.data_type = "RGBA"
    mix_side.inputs["A"].default_value = front_col
    mix_side.inputs["B"].default_value = back_col
    nt.links.new(geom.outputs["Backfacing"], mix_side.inputs["Factor"])

    if use_shader_wire:
        wf = nt.nodes.new("ShaderNodeWireframe")
        wf.use_pixel_size = True
        wf.inputs["Size"].default_value = wire_size_px
        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.inputs["B"].default_value = (0.04, 0.06, 0.09, 1.0)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = wire_alpha
        nt.links.new(wf.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], mix_w.inputs["Factor"])
        nt.links.new(mix_side.outputs["Result"], mix_w.inputs["A"])
        nt.links.new(mix_w.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(mix_side.outputs["Result"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_wire = bpy.data.materials.new("WireMat")
    mat_wire.diffuse_color = (0.05, 0.07, 0.11, 1.0)
    nt2 = mat_wire.node_tree
    if nt2 is None:
        mat_wire.use_nodes = True
        nt2 = mat_wire.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    emit2 = nt2.nodes.new("ShaderNodeEmission")
    emit2.inputs["Color"].default_value = (0.05, 0.07, 0.11, 1.0)
    emit2.inputs["Strength"].default_value = 1.0
    nt2.links.new(emit2.outputs["Emission"], out2.inputs["Surface"])

    return mat_clay, mat_wire


def _add_quad_edge_overlay(
    scene: bpy.types.Scene,
    src_obj: bpy.types.Object,
    mat_wire: bpy.types.Material,
    radius: float,
) -> bpy.types.Object | None:
    """Create a constant-radius tube overlay on true polygon edges via Geometry Nodes (zero miter spikes)."""
    wire_me = src_obj.data.copy()
    wire_ob = bpy.data.objects.new("QuadWireOverlay", wire_me)
    scene.collection.objects.link(wire_ob)

    ng = bpy.data.node_groups.new("QuadEdgeTubes", "GeometryNodeTree")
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
    return wire_ob


def _apply_cutaway(
    ob: bpy.types.Object,
    center: Vector,
    extents: Vector,
    normal_xyz: Sequence[float],
    offset_rel: float,
) -> None:
    n = Vector(normal_xyz)
    if n.length < 1e-8:
        n = Vector((0.0, -1.0, 0.0))
    n.normalize()
    half_proj = 0.5 * (abs(n.x) * extents.x + abs(n.y) * extents.y + abs(n.z) * extents.z)
    plane_co = center + n * (offset_rel * half_proj)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        dist=1e-6 * max(extents.length, 1e-4),
        plane_co=plane_co,
        plane_no=n,
        use_snap_center=False,
        clear_outer=True,
        clear_inner=False,
    )
    bm.to_mesh(ob.data)
    bm.free()
    for poly in ob.data.polygons:
        poly.use_smooth = False
    ob.data.update()


def _setup_camera(
    scene: bpy.types.Scene,
    lo: Vector,
    hi: Vector,
    az_deg: float,
    el_deg: float,
    *,
    focus_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    zoom: float = 1.0,
) -> float:
    center = 0.5 * (lo + hi)
    ext = hi - lo
    half = 0.5 * ext
    target = center + Vector((focus_offset[0] * half.x, focus_offset[1] * half.y, focus_offset[2] * half.z))

    az = math.radians(az_deg)
    el = math.radians(el_deg)
    cam_dir = Vector((
        math.cos(el) * math.sin(az),
        -math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()

    up_world = Vector((0.0, 0.0, 1.0))
    right = (-cam_dir).cross(up_world)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    up = right.cross(-cam_dir).normalized()

    corners = [
        Vector((x, y, z)) - center
        for x in (lo.x, hi.x)
        for y in (lo.y, hi.y)
        for z in (lo.z, hi.z)
    ]
    max_rx = max(abs(c.dot(right)) for c in corners)
    max_ry = max(abs(c.dot(up)) for c in corners)
    max_rz = max(abs(c.dot(cam_dir)) for c in corners)

    aspect = scene.render.resolution_x / max(scene.render.resolution_y, 1)
    lens = 50.0
    sensor_w = 36.0
    fov_h = 2.0 * math.atan(sensor_w / (2.0 * lens))
    fov_v = 2.0 * math.atan((sensor_w / aspect) / (2.0 * lens))
    margin = 1.12
    dist_h = (max_rx * margin) / max(math.tan(fov_h / 2.0), 1e-4)
    dist_v = (max_ry * margin) / max(math.tan(fov_v / 2.0), 1e-4)
    dist = (max(dist_h, dist_v) + max_rz) / max(zoom, 0.1)
    dist = max(dist, ext.length * 0.15, 1e-3)

    cam_data = bpy.data.cameras.new("GalleryCam")
    cam_data.lens = lens
    cam_data.sensor_width = sensor_w
    cam_data.clip_start = max(dist * 0.01, 1e-5)
    cam_data.clip_end = max(dist * 20.0, ext.length * 50.0, 100.0)
    cam_obj = bpy.data.objects.new("GalleryCam", cam_data)
    cam_obj.location = target + cam_dir * dist
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return dist


def _render_one(
    job: dict,
    lo: Vector,
    hi: Vector,
    rot_xyz_deg: tuple[float, float, float],
    default_az: float,
    default_el: float,
    engine: str,
) -> dict:
    t0 = time.time()
    out_png = Path(job["out_png"])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    kind = job.get("kind", "standard")
    res_x = int(job.get("res_x", 400))
    res_y = int(job.get("res_y", 300))
    is_quad = bool(job.get("is_quad", False))

    _clear_scene()
    scene = bpy.context.scene
    _configure_render(scene, engine, res_x, res_y)
    center = 0.5 * (lo + hi)
    ext = hi - lo
    diag = max(ext.length, 1e-4)
    _setup_lights(scene, center, diag)

    objs = _import_mesh_objects(job["mesh"], rot_xyz_deg)
    if not objs:
        return {"out_png": str(out_png), "ok": False, "error": "imported mesh has 0 polygons"}
    ob = objs[0]

    if kind == "cutaway":
        _apply_cutaway(
            ob,
            center,
            ext,
            job.get("cutaway_normal", (0.0, -1.0, 0.0)),
            float(job.get("cutaway_offset", 0.0)),
        )

    n_faces = len(ob.data.polygons)

    if kind == "closeup":
        cam_dist = _setup_camera(
            scene,
            lo,
            hi,
            float(job.get("az_deg", default_az)),
            float(job.get("el_deg", default_el)),
            focus_offset=tuple(job.get("closeup_offset", (0.0, 0.0, 0.0))),
            zoom=float(job.get("closeup_zoom", 2.6)),
        )
    elif kind == "cutaway":
        cam_dist = _setup_camera(
            scene,
            lo,
            hi,
            float(job.get("cutaway_az_deg", default_az)),
            float(job.get("cutaway_el_deg", default_el)),
            zoom=float(job.get("cutaway_zoom", 1.25)),
        )
    else:
        cam_dist = _setup_camera(
            scene,
            lo,
            hi,
            float(job.get("az_deg", default_az)),
            float(job.get("el_deg", default_el)),
        )

    # Adaptive pixel-space wireframe for triangle meshes; Geometry Nodes edge tubes for true quad meshes
    if is_quad and n_faces <= 60_000:
        use_shader_wire = False
        wire_mode = "quad_tubes"
    else:
        use_shader_wire = True
        wire_mode = "shader"

    if n_faces > 250_000:
        wire_size_px, wire_alpha = 0.70, 0.24
    elif n_faces > 60_000:
        wire_size_px, wire_alpha = 0.85, 0.42
    elif n_faces > 15_000:
        wire_size_px, wire_alpha = 1.00, 0.62
    else:
        wire_size_px, wire_alpha = 1.25, 0.80

    mat_clay, mat_wire = _make_materials(
        use_shader_wire=use_shader_wire,
        wire_size_px=wire_size_px,
        wire_alpha=wire_alpha,
        cutaway=(kind == "cutaway"),
        is_quad=is_quad,
    )
    ob.data.materials.clear()
    ob.data.materials.append(mat_clay)

    if wire_mode == "quad_tubes" and n_faces > 0:
        # ~0.65 px radius at camera target plane
        world_per_px = (cam_dist * (36.0 / 50.0)) / max(res_x, 1)
        tube_r = max(world_per_px * 0.55, diag * 0.0004)
        _add_quad_edge_overlay(scene, ob, mat_wire, tube_r)

    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return {
        "out_png": str(out_png),
        "ok": out_png.is_file(),
        "faces": n_faces,
        "wire_mode": wire_mode,
        "seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 1:
        print("usage: blender -b --factory-startup -P render_blender.py -- JOBS.json [REPORT.json]", file=sys.stderr)
        return 2
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    report_path = Path(argv[1]) if len(argv) >= 2 else None
    engine = spec.get("engine", "BLENDER_EEVEE")
    results: list[dict] = []

    for mspec in spec.get("models", []):
        rot = tuple(float(x) for x in mspec.get("rot_xyz_deg", (0.0, 0.0, 0.0)))
        az = float(mspec.get("az_deg", 35.0))
        el = float(mspec.get("el_deg", 25.0))
        _clear_scene()
        ref_objs = _import_mesh_objects(mspec["input_mesh"], rot)
        if not ref_objs:
            print(f"render_blender: FAILED ref import for {mspec['id']}", file=sys.stderr)
            continue
        lo, hi = _world_bbox(ref_objs)
        print(
            f"render_blender: {mspec['id']} ref bbox lo=({lo.x:.3g},{lo.y:.3g},{lo.z:.3g}) hi=({hi.x:.3g},{hi.y:.3g},{hi.z:.3g})",
            file=sys.stderr,
            flush=True,
        )
        for job in mspec.get("jobs", []):
            try:
                res = _render_one(job, lo, hi, rot, az, el, engine)
                results.append(res)
                print(
                    f"render_blender: {mspec['id']} {job.get('kind')} {Path(job['out_png']).name} ok={res['ok']} {res.get('seconds')}s ({res.get('wire_mode')})",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                results.append({"out_png": job.get("out_png"), "ok": False, "error": err, "trace": traceback.format_exc(limit=3)})
                print(f"render_blender: ERROR {job.get('out_png')}: {err}", file=sys.stderr, flush=True)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
