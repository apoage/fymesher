"""Headless Blender 5.3 worker for FYM-K1: (1) QuadriFlow baseline remeshing and (2) 3D visual tile rendering.

Invoked under the machine-wide blender lease:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 \
      -P scripts/spikes/rings/blender_baselines.py -- --quadriflow-jobs JOBS.json
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 \
      -P scripts/spikes/rings/blender_baselines.py -- --render-jobs JOBS.json
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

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


def _save_obj_raw(path: str, ob: bpy.types.Object) -> tuple[int, int]:
    me = ob.data
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for v in me.vertices:
            co = ob.matrix_world @ v.co
            fh.write(f"v {co.x:.8f} {co.y:.8f} {co.z:.8f}\n")
        for poly in me.polygons:
            fh.write("f " + " ".join(str(vi + 1) for vi in poly.vertices) + "\n")
    return len(me.vertices), len(me.polygons)


def _create_mesh_object(name: str, verts: list[tuple[float, float, float]], faces: list[list[int]], smooth: bool = False) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for poly in me.polygons:
        poly.use_smooth = smooth
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def run_quadriflow_jobs(jobs_path: Path) -> None:
    spec = json.loads(jobs_path.read_text())
    results = []
    for job in spec["jobs"]:
        name = job["model"]
        in_obj = job["input_obj"]
        out_obj = job["out_obj"]
        target_quads = int(job["target_quads"])
        t0 = time.time()
        entry: dict[str, Any] = {
            "model": name,
            "target_quads": target_quads,
            "out_obj": out_obj,
            "status": "error",
        }
        try:
            _clear_scene()
            verts, faces = _load_obj_raw(in_obj)
            ob = _create_mesh_object("InputMesh", verts, faces, smooth=False)
            bpy.context.view_layer.objects.active = ob
            ob.select_set(True)
            bpy.ops.object.mode_set(mode="OBJECT")
            ret = bpy.ops.object.quadriflow_remesh(
                use_mesh_symmetry=False,
                use_preserve_sharp=False,
                use_preserve_boundary=True,
                preserve_attributes=False,
                smooth_normals=False,
                mode="FACES",
                target_faces=target_quads,
                seed=0,
            )
            if "FINISHED" in ret and len(ob.data.polygons) > 0:
                nv, nf = _save_obj_raw(out_obj, ob)
                entry["status"] = "ok"
                entry["vertices"] = nv
                entry["faces"] = nf
            else:
                entry["status"] = f"cancelled:{ret}"
        except Exception as exc:
            entry["status"] = f"error:{type(exc).__name__}:{str(exc)[:180]}"
        entry["wall_s"] = round(time.time() - t0, 3)
        results.append(entry)
        print(f"[quadriflow] {name:14s}: {entry['status']} faces={entry.get('faces',0)} ({entry['wall_s']}s)", flush=True)

    Path(spec["report_json"]).write_text(json.dumps({"results": results}, indent=2))


def _make_emission_mat(name: str, rgba: tuple[float, float, float, float], strength: float = 1.0) -> bpy.types.Material:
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


def _make_clay_mat(name: str, front_col: tuple[float, float, float, float], roughness: float = 0.50) -> bpy.types.Material:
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
    mix.inputs["B"].default_value = (0.76, 0.32, 0.24, 1.0)  # subtle terracotta backfacing
    nt.links.new(geom.outputs["Backfacing"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_quad_wire_overlay(
    scene: bpy.types.Scene,
    src_obj: bpy.types.Object,
    mat_wire: bpy.types.Material,
    radius: float,
) -> bpy.types.Object:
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


def _add_polylines_object(
    scene: bpy.types.Scene,
    name: str,
    polylines: list[list[list[float]]],
    closed: bool,
    bevel_depth: float,
    mat: bpy.types.Material,
) -> bpy.types.Object | None:
    if not polylines:
        return None
    cu = bpy.data.curves.new(name, type="CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel_depth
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
    return ob


def _add_spheres_object(
    scene: bpy.types.Scene,
    name: str,
    centers: list[list[float]],
    radius: float,
    mat: bpy.types.Material,
) -> bpy.types.Object | None:
    if not centers:
        return None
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
    return ob


def _setup_scene_and_camera(
    scene: bpy.types.Scene,
    res: int,
    view_front: list[float],
    view_up: list[float],
    bbox_center: Vector,
    bbox_extents: Vector,
    yaw_deg: float = 18.0,
    pitch_deg: float = 8.0,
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

    # Light-Path clean neutral studio background
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.93, 0.94, 0.96, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_amb = nt.nodes.new("ShaderNodeBackground")
    bg_amb.inputs[0].default_value = (0.72, 0.76, 0.82, 1.0)
    bg_amb.inputs[1].default_value = 0.38
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_amb.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    # Compute orthonormal camera basis from view_front & view_up with subtle 3/4 yaw+pitch
    fwd = Vector(view_front).normalized()
    up_hint = Vector(view_up).normalized()
    right = up_hint.cross(fwd)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    up = fwd.cross(right).normalized()

    # Rotate camera direction around `up` by yaw_deg and tilt by pitch_deg
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    cam_dir = (
        math.cos(pr) * (math.cos(yr) * fwd + math.sin(yr) * right)
        + math.sin(pr) * up
    ).normalized()
    cam_right = up.cross(cam_dir).normalized()
    cam_up = cam_dir.cross(cam_right).normalized()

    # Compute orthographic/perspective framing distance from projected bbox extents
    max_proj = max(
        abs(cam_right.x) * bbox_extents.x + abs(cam_right.y) * bbox_extents.y + abs(cam_right.z) * bbox_extents.z,
        abs(cam_up.x) * bbox_extents.x + abs(cam_up.y) * bbox_extents.y + abs(cam_up.z) * bbox_extents.z,
    )
    depth_proj = abs(cam_dir.x) * bbox_extents.x + abs(cam_dir.y) * bbox_extents.y + abs(cam_dir.z) * bbox_extents.z
    fov_rad = math.radians(34.0)
    dist = (0.58 * max_proj) / math.tan(0.5 * fov_rad) + 0.55 * depth_proj

    cam_pos = bbox_center + cam_dir * dist
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = fov_rad
    cam_data.clip_start = max(1e-4, dist * 0.02)
    cam_data.clip_end = dist * 20.0
    cam_ob = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_ob)
    # Build camera rotation matrix (local +X = cam_right, +Y = cam_up, +Z = cam_dir)
    rot_mat = Matrix((
        (cam_right.x, cam_up.x, cam_dir.x, cam_pos.x),
        (cam_right.y, cam_up.y, cam_dir.y, cam_pos.y),
        (cam_right.z, cam_up.z, cam_dir.z, cam_pos.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_ob.matrix_world = rot_mat
    scene.camera = cam_ob

    # 3-point studio sun/area lighting in camera frame
    def _add_sun(lname: str, ldir: Vector, energy: float, color: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(lname, type="SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = math.radians(15.0)
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        # Sun shines along local -Z, so local +Z points toward light source `ldir`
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


def run_render_jobs(jobs_path: Path) -> None:
    spec = json.loads(jobs_path.read_text())
    res = int(spec.get("resolution", 512))
    done = []
    for job in spec["jobs"]:
        t0 = time.time()
        out_png = job["out_png"]
        mode = job["mode"]
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        try:
            _clear_scene()
            scene = bpy.context.scene
            verts, faces = _load_obj_raw(job["mesh_obj"])
            # Normalize mesh into bbox-centered, unit-diagonal frame matching our overlay coordinates!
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

            use_smooth = mode in ("landmarks", "rings")
            ob = _create_mesh_object("MainMesh", verts_n, faces, smooth=use_smooth)

            if mode == "landmarks":
                mat = _make_clay_mat("InputClay", (0.66, 0.68, 0.72, 1.0), roughness=0.55)
                ob.data.materials.append(mat)
                mat_sock = _make_emission_mat("SockMat", (0.02, 0.78, 0.98, 1.0), 1.4)
                mat_prot = _make_emission_mat("ProtMat", (0.98, 0.36, 0.06, 1.0), 1.4)
                mat_sym = _make_emission_mat("SymMat", (0.95, 0.85, 0.10, 1.0), 1.1)
                _add_spheres_object(scene, "Sockets", job.get("socket_pts", []), radius=0.017, mat=mat_sock)
                _add_spheres_object(scene, "Protrusions", job.get("protrusion_pts", []), radius=0.017, mat=mat_prot)
                _add_polylines_object(scene, "SymLine", job.get("sym_polylines", []), closed=False, bevel_depth=0.0032, mat=mat_sym)

            elif mode == "rings":
                mat = _make_clay_mat("SoftClay", (0.76, 0.78, 0.82, 1.0), roughness=0.62)
                ob.data.materials.append(mat)
                mat_ring = _make_emission_mat("RingMat", (0.04, 0.42, 0.86, 1.0), 1.2)
                mat_glob = _make_emission_mat("GlobMat", (0.14, 0.68, 0.68, 1.0), 1.0)
                mat_spoke = _make_emission_mat("SpokeMat", (0.95, 0.64, 0.05, 1.0), 1.2)
                mat_pole = _make_emission_mat("PoleMat", (0.92, 0.08, 0.56, 1.0), 1.6)
                _add_polylines_object(scene, "GlobalIso", job.get("global_isolines", []), closed=True, bevel_depth=0.0022, mat=mat_glob)
                _add_polylines_object(scene, "LocalRings", job.get("local_rings", []), closed=True, bevel_depth=0.0034, mat=mat_ring)
                _add_polylines_object(scene, "Spokes", job.get("spokes", []), closed=False, bevel_depth=0.0024, mat=mat_spoke)
                _add_spheres_object(scene, "Saddles", job.get("saddle_pts", []), radius=0.016, mat=mat_pole)

            elif mode in ("rings_mesh", "quadriflow_mesh"):
                col = (0.34, 0.54, 0.72, 1.0) if mode == "rings_mesh" else (0.50, 0.58, 0.48, 1.0)
                mat = _make_clay_mat("QuadClay", col, roughness=0.48)
                ob.data.materials.append(mat)
                mat_wire = _make_emission_mat("WireMat", (0.05, 0.07, 0.11, 1.0), 1.0)
                _add_quad_wire_overlay(scene, ob, mat_wire, radius=0.0014)
                if mode == "rings_mesh" and job.get("pole_pts"):
                    mat_pole = _make_emission_mat("MeshPoleMat", (0.94, 0.10, 0.54, 1.0), 1.5)
                    _add_spheres_object(scene, "MeshPoles", job["pole_pts"], radius=0.0095, mat=mat_pole)

            _setup_scene_and_camera(
                scene, res=res,
                view_front=job["view_front"],
                view_up=job["view_up"],
                bbox_center=bcent,
                bbox_extents=bext,
                yaw_deg=float(job.get("yaw_deg", 16.0)),
                pitch_deg=float(job.get("pitch_deg", 6.0)),
            )
            scene.render.filepath = out_png
            bpy.ops.render.render(write_still=True)
            done.append({"out_png": out_png, "status": "ok", "wall_s": round(time.time() - t0, 2)})
            print(f"[render] {Path(out_png).name}: ok ({time.time()-t0:.2f}s)", flush=True)
        except Exception as exc:
            traceback.print_exc()
            done.append({"out_png": out_png, "status": f"error:{exc}", "wall_s": round(time.time() - t0, 2)})

    if "report_json" in spec:
        Path(spec["report_json"]).write_text(json.dumps({"rendered": done}, indent=2))


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    if "--quadriflow-jobs" in argv:
        idx = argv.index("--quadriflow-jobs")
        run_quadriflow_jobs(Path(argv[idx + 1]))
    elif "--render-jobs" in argv:
        idx = argv.index("--render-jobs")
        run_render_jobs(Path(argv[idx + 1]))
    else:
        raise SystemExit("Usage: ... -- (--quadriflow-jobs JOBS.json | --render-jobs JOBS.json)")


if __name__ == "__main__":
    main()
