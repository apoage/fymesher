"""Headless Blender 5.3.0 worker for FYM-G2 bridge solver baselines and sheet tile rendering.

Invoked ONLY under `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup --python-exit-code 1 -P ... -- ...`:
  Mode 1 (`--mode fill`):
    Runs Blender `mesh.fill_grid` (disc holes) and `mesh.bridge_edge_loops` (annulus / circle-in-grid gaps)
    on the exact same open-boundary meshes as our bridge solver; records success/cancel, face counts, wall time.
  Mode 2 (`--mode render`):
    Renders clean wireframe-over-shaded PNG tiles with color-coded gap/bridge regions, open-boundary rim highlight,
    and explicit pole markers (blue = val-3 N-pole, red-orange = val-5+ E-pole, gold = parity triangle).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
import bmesh
from mathutils import Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _load_obj_manual(path: Path) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    vs: list[tuple[float, float, float]] = []
    fs: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = []
                for t in toks:
                    raw = int(t.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else len(vs) + raw)
                if len(idx) >= 3:
                    fs.append(idx)
    return vs, fs


def _save_bmesh_obj(bm: bmesh.types.BMesh, path: Path) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    n_q = n_t = n_ng = 0
    with open(path, "w", encoding="utf-8") as fh:
        for v in bm.verts:
            fh.write(f"v {v.co.x:.7f} {v.co.y:.7f} {v.co.z:.7f}\n")
        for f in bm.faces:
            m = len(f.verts)
            if m == 4:
                n_q += 1
            elif m == 3:
                n_t += 1
            else:
                n_ng += 1
            fh.write("f " + " ".join(str(v.index + 1) for v in f.verts) + "\n")
    return {"verts": len(bm.verts), "faces": len(bm.faces), "quads": n_q, "tris": n_t, "ngons": n_ng}


def _create_mesh_obj(name: str, vs: list[tuple[float, float, float]], fs: list[list[int]]) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vs, [], fs)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _run_fill_job(job: dict[str, Any]) -> dict[str, Any]:
    _clear_scene()
    t0 = time.time()
    in_obj = Path(job["in_obj"])
    out_obj = Path(job["out_obj"])
    fill_op = job["fill_op"]  # "grid_fill" | "bridge_loops"
    target_cuts = int(job.get("cuts", 1))
    loop_edge_indices = job.get("boundary_only", True)
    gap_v_indices = job.get("gap_boundary_verts", None)  # optional explicit vertex indices for open gap

    vs, fs = _load_obj_manual(in_obj)
    obj = _create_mesh_obj("GapHost", vs, fs)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    n_faces_before = len(fs)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = False

    gap_v_set = set(int(i) for i in gap_v_indices) if gap_v_indices is not None else None
    sel_edges = 0
    for e in bm.edges:
        if e.is_boundary:
            if gap_v_set is None or (e.verts[0].index in gap_v_set and e.verts[1].index in gap_v_set):
                e.select = True
                e.verts[0].select = True
                e.verts[1].select = True
                sel_edges += 1
    bmesh.update_edit_mesh(obj.data)

    status = "ok"
    err_msg = ""
    try:
        if sel_edges < 3:
            status = "no_boundary"
            err_msg = f"selected only {sel_edges} boundary edges"
        elif fill_op == "grid_fill":
            res = bpy.ops.mesh.fill_grid(use_interp_simple=False)
            if "FINISHED" not in res:
                status = "cancelled"
                err_msg = f"fill_grid returned {res}"
        elif fill_op == "bridge_loops":
            res = bpy.ops.mesh.bridge_edge_loops(
                type="CLOSED",
                number_cuts=max(0, target_cuts),
                interpolation="SURFACE",
                smoothness=0.5,
            )
            if "FINISHED" not in res:
                status = "cancelled"
                err_msg = f"bridge_edge_loops returned {res}"
        else:
            status = "error"
            err_msg = f"unknown fill_op {fill_op}"
    except Exception as exc:
        status = "error"
        err_msg = str(exc)[:240]

    # Count newly added faces and verify whether open boundary closed
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    n_faces_after = len(bm.faces)
    added_faces = n_faces_after - n_faces_before

    # If the operator ran without throwing but added 0 faces, mark as failed/noop
    if status == "ok" and added_faces <= 0:
        status = "noop"
        err_msg = "operator added 0 faces"

    # Extract ONLY the newly added faces if requested, and also save full welded mesh
    stats_full = _save_bmesh_obj(bm, out_obj)
    added_q = added_t = added_ng = 0
    if added_faces > 0 and job.get("out_patch_obj"):
        p_out = Path(job["out_patch_obj"])
        p_out.parent.mkdir(parents=True, exist_ok=True)
        # Newly created faces are the last `added_faces` faces in BMesh
        new_fs = list(bm.faces)[n_faces_before:]
        used_v = {}
        v_list = []
        f_list = []
        for f in new_fs:
            m = len(f.verts)
            if m == 4:
                added_q += 1
            elif m == 3:
                added_t += 1
            else:
                added_ng += 1
            poly = []
            for v in f.verts:
                if v.index not in used_v:
                    used_v[v.index] = len(v_list)
                    v_list.append((v.co.x, v.co.y, v.co.z))
                poly.append(used_v[v.index])
            f_list.append(poly)
        with open(p_out, "w", encoding="utf-8") as fh:
            for x, y, z in v_list:
                fh.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
            for poly in f_list:
                fh.write("f " + " ".join(str(i + 1) for i in poly) + "\n")

    rem_bnd = sum(1 for e in bm.edges if e.is_boundary)
    bpy.ops.object.mode_set(mode="OBJECT")

    return {
        "id": job["id"],
        "fill_op": fill_op,
        "status": status,
        "error": err_msg,
        "sel_edges": sel_edges,
        "added_faces": added_faces,
        "added_quads": added_q,
        "added_tris": added_t,
        "added_ngons": added_ng,
        "remaining_bnd_edges": rem_bnd,
        "full_stats": stats_full,
        "out_obj": str(out_obj),
        "out_patch_obj": job.get("out_patch_obj"),
        "wall_s": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Wireframe-over-shaded + pole-marker tile renderer
# ---------------------------------------------------------------------------

def _make_mat(name: str, rgba: tuple[float, float, float, float], rough: float = 0.48, emission: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = rough
        if emission > 0.0:
            bsdf.inputs["Emission Color"].default_value = rgba
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def _add_wire_overlay(obj: bpy.types.Object, thickness: float, mat: bpy.types.Material) -> None:
    w_obj = obj.copy()
    w_obj.data = obj.data.copy()
    bpy.context.collection.objects.link(w_obj)
    w_obj.data.materials.clear()
    w_obj.data.materials.append(mat)
    mod = w_obj.modifiers.new("Wire", "WIREFRAME")
    mod.thickness = thickness
    mod.offset = 0.25
    mod.use_replace = True
    mod.use_even_offset = False
    mod.use_boundary = True


def _add_polyline_tubes(name: str, edges_pts: list[tuple[list[float], list[float]]], radius: float, mat: bpy.types.Material) -> None:
    if not edges_pts:
        return
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    for p0, p1 in edges_pts:
        sp = curve.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co = (p0[0], p0[1], p0[2], 1.0)
        sp.points[1].co = (p1[0], p1[1], p1[2], 1.0)
    c_obj = bpy.data.objects.new(name, curve)
    c_obj.data.materials.append(mat)
    bpy.context.collection.objects.link(c_obj)


def _add_spheres(name: str, points: list[list[float]], radius: float, mat: bpy.types.Material) -> None:
    if not points:
        return
    bm = bmesh.new()
    for p in points:
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
        for v in ret["verts"]:
            v.co += Vector((p[0], p[1], p[2]))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)


def _setup_lighting_and_cam(
    bbox_min: Vector,
    bbox_max: Vector,
    view_dir: list[float],
    view_up: list[float],
    res: int,
    dist_scale: float = 1.85,
) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("BridgeWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.94, 0.95, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 0.65
    scene.world = world

    center = 0.5 * (bbox_min + bbox_max)
    diag = max((bbox_max - bbox_min).length, 1e-4)
    vdir = Vector(view_dir).normalized()
    vup = Vector(view_up).normalized()
    if abs(vdir.dot(vup)) > 0.98:
        vup = Vector((0.0, 1.0, 0.0)) if abs(vdir.y) < 0.9 else Vector((1.0, 0.0, 0.0))

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50.0
    cam_data.clip_start = 0.001 * diag
    cam_data.clip_end = 50.0 * diag
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_pos = center + vdir * (dist_scale * diag)
    cam_obj.location = cam_pos
    look = (center - cam_pos).normalized()
    right = look.cross(vup).normalized()
    true_up = right.cross(look).normalized()
    from mathutils import Matrix
    rot_m = Matrix((
        (right.x, true_up.x, -look.x),
        (right.y, true_up.y, -look.y),
        (right.z, true_up.z, -look.z),
    ))
    cam_obj.rotation_euler = rot_m.to_euler()
    scene.camera = cam_obj

    # 3-point soft studio lighting
    for lname, offset, energy in (
        ("Key", right * 1.4 + true_up * 1.6 + vdir * 1.6, 2.4),
        ("Fill", -right * 1.8 + true_up * 0.5 + vdir * 1.2, 1.1),
        ("Rim", -vdir * 1.6 + true_up * 1.2, 1.2),
    ):
        ld = bpy.data.lights.new(lname, "SUN")
        ld.energy = energy
        ld.angle = math.radians(25.0)
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = center + offset * diag
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()


def _render_tile(job: dict[str, Any]) -> dict[str, Any]:
    _clear_scene()
    res = int(job.get("res", 400))
    out_png = Path(job["out_png"])
    out_png.parent.mkdir(parents=True, exist_ok=True)

    mat_host = _make_mat("HostMat", (0.76, 0.79, 0.83, 1.0), rough=0.52)
    mat_fill = _make_mat("FillMat", (0.36, 0.75, 0.68, 1.0), rough=0.42)
    mat_blender_fill = _make_mat("BlenderFillMat", (0.85, 0.67, 0.42, 1.0), rough=0.45)
    mat_tri = _make_mat("TriMat", (0.98, 0.82, 0.15, 1.0), rough=0.35, emission=0.25)
    mat_wire = _make_mat("WireMat", (0.09, 0.11, 0.14, 1.0), rough=0.8)
    mat_rim = _make_mat("RimMat", (0.92, 0.16, 0.16, 1.0), rough=0.3, emission=0.35)
    mat_pole3 = _make_mat("Pole3Mat", (0.10, 0.45, 0.98, 1.0), rough=0.25, emission=0.45)
    mat_pole5 = _make_mat("Pole5Mat", (0.96, 0.22, 0.12, 1.0), rough=0.25, emission=0.45)

    all_pts: list[tuple[float, float, float]] = []
    objs_for_wire: list[bpy.types.Object] = []

    # Optional underlying reference surface (translucent/light grey) for gap-before panels
    if job.get("ref_bg_obj") and Path(job["ref_bg_obj"]).exists():
        vr, fr = _load_obj_manual(Path(job["ref_bg_obj"]))
        all_pts.extend(vr)
        o_ref = _create_mesh_obj("RefBG", vr, fr)
        o_ref.data.materials.append(_make_mat("RefBGMat", (0.90, 0.87, 0.84, 1.0), rough=0.72))

    # Host / solved surrounding mesh
    if job.get("host_obj") and Path(job["host_obj"]).exists():
        vh, fh = _load_obj_manual(Path(job["host_obj"]))
        all_pts.extend(vh)
        o_host = _create_mesh_obj("Host", vh, fh)
        o_host.data.materials.append(mat_host)
        objs_for_wire.append(o_host)

    # Bridge fill mesh (color-code quads vs parity triangles!)
    if job.get("fill_obj") and Path(job["fill_obj"]).exists():
        vf, ff = _load_obj_manual(Path(job["fill_obj"]))
        all_pts.extend(vf)
        use_fill_mat = mat_blender_fill if job.get("is_blender_fill") else mat_fill
        o_fill = _create_mesh_obj("Fill", vf, ff)
        o_fill.data.materials.append(use_fill_mat)
        o_fill.data.materials.append(mat_tri)
        for poly in o_fill.data.polygons:
            if len(poly.vertices) == 3:
                poly.material_index = 1
        objs_for_wire.append(o_fill)

    if not all_pts:
        return {"id": job["id"], "status": "empty"}

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    zs = [p[2] for p in all_pts]
    bmin = Vector(job["bbox_min"]) if "bbox_min" in job else Vector((min(xs), min(ys), min(zs)))
    bmax = Vector(job["bbox_max"]) if "bbox_max" in job else Vector((max(xs), max(ys), max(zs)))
    diag = max((bmax - bmin).length, 1e-4)

    wire_t = float(job.get("wire_scale", 0.0022)) * diag
    for o in objs_for_wire:
        _add_wire_overlay(o, wire_t, mat_wire)

    # Open gap rim edges highlighted in red
    if job.get("rim_edges"):
        _add_polyline_tubes("GapRim", job["rim_edges"], radius=0.0055 * diag, mat=mat_rim)

    # Pole markers
    pole_r = float(job.get("pole_radius_scale", 0.015)) * diag
    if job.get("poles_val3"):
        _add_spheres("PolesVal3", job["poles_val3"], radius=pole_r, mat=mat_pole3)
    if job.get("poles_val5"):
        _add_spheres("PolesVal5", job["poles_val5"], radius=pole_r, mat=mat_pole5)

    _setup_lighting_and_cam(
        bmin, bmax,
        view_dir=job.get("view_dir", [0.45, -0.75, 0.55]),
        view_up=job.get("view_up", [0.0, 0.0, 1.0]),
        res=res,
        dist_scale=float(job.get("dist_scale", 1.65)),
    )
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return {"id": job["id"], "status": "ok", "out_png": str(out_png)}


def main() -> int:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fill", "render"), required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    jobs = json.loads(args.manifest.read_text(encoding="utf-8"))
    results = []
    for job in jobs:
        if args.mode == "fill":
            results.append(_run_fill_job(job))
        else:
            results.append(_render_tile(job))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
