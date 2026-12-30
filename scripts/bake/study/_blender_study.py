"""Blender side of the FYM-B3 bake study. Run only by run_study.py, one Blender at a time:

    orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P _blender_study.py -- <job.json>

job["mode"] == "prep":   Blender-only route B3 geometry: import the source, join + apply transforms, DROP the UV
                         layers and custom normals, merge by distance (so UV / normal seams no longer split the
                         surface), triangulate, Decimate COLLAPSE to each target; export one GLB per target (positions
                         only: no UVs, no normals, no materials) for scripts/bake/bake.py --unwrap smart.
job["mode"] == "render": the FYM-A3 evaluation renders, unchanged (scene, EEVEE 16 samples, 768 px, 4 sun lights,
                         grey world, 6 fixed views, camera fit to the SOURCE bounding box: copied from the A3v
                         `blender_attrs_eval.py`), of the source and of every arm, twice: "lit" (the materials as they
                         are) and "unlit" (every Principled BSDF replaced by an Emission of its base colour, so only
                         the colour transfer is compared). Arms: {"name", "path", "materials": "rebind" | "own"} or
                         {"name", "bl_decimate": target_faces} (route A2: Blender Decimate COLLAPSE of the joined
                         source with its UVs, exactly the A3 comparator).
"""
import json
import math
import os
import re
import sys
import time

import bpy
from mathutils import Vector

VIEWS = [(35.0, 20.0), (125.0, 20.0), (215.0, 20.0), (305.0, 20.0), (35.0, 55.0), (215.0, -20.0)]


def strip_blender_suffix(name):
    return re.sub(r"\.\d{3}$", "", name)


def setup_scene(res=768, samples=16):
    scene = bpy.context.scene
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
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    w = bpy.data.worlds.new("StudioWorld")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.55, 0.57, 0.60, 1.0)
        bg.inputs[1].default_value = 0.85


def add_studio_lights(center, radius):
    for name, d, energy in [("Key", (1.6, -1.8, 1.5), 2.8), ("Fill", (-1.8, -1.0, 0.9), 1.5),
                            ("Rim", (0.2, 2.0, 1.4), 1.6), ("Under", (0.0, -0.4, -2.0), 0.7)]:
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + Vector(d) * radius * 3.0
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()


def world_bbox(objs):
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = 0.5 * (lo + hi)
    diag = (hi - lo).length
    return lo, hi, center, max(0.5 * diag, 1e-4), max(diag, 1e-4)


def make_camera(radius):
    cam_data = bpy.data.cameras.new("EvalCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    dist = radius / math.sin(math.atan(18.0 / 50.0)) * 1.12
    cam_data.clip_start = max(dist * 0.002, 1e-4)
    cam_data.clip_end = dist * 40.0
    cam_obj = bpy.data.objects.new("EvalCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj, dist


def render_6_views(cam_obj, center, dist, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i, (az_deg, el_deg) in enumerate(VIEWS):
        az, el = math.radians(az_deg), math.radians(el_deg)
        d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        cam_obj.location = center + d * dist
        cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.render.filepath = os.path.join(out_dir, f"v{i}.png")
        bpy.ops.render.render(write_still=True)


def set_vis(objs, visible):
    for o in objs:
        o.hide_render = not visible
        o.hide_viewport = not visible


def import_any(path):
    before = set(bpy.data.objects)
    if path.lower().endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def joined_copy(orig_objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    dups = []
    for o in orig_objs:
        cp = o.copy()
        cp.data = o.data.copy()
        bpy.context.collection.objects.link(cp)
        cp.hide_viewport = False
        cp.hide_render = False
        cp.parent = None
        cp.matrix_world = o.matrix_world.copy()
        dups.append(cp)
    for cp in dups:
        cp.select_set(True)
    bpy.context.view_layer.objects.active = dups[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(dups) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    return obj


def triangulate(obj):
    if any(len(p.vertices) != 3 for p in obj.data.polygons):
        bpy.context.view_layer.objects.active = obj
        tm = obj.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=tm.name)


def decimate_collapse(obj, target):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    triangulate(obj)
    n_in = len(obj.data.polygons)
    t0 = time.perf_counter()
    dm = obj.modifiers.new("Dec", "DECIMATE")
    dm.decimate_type = "COLLAPSE"
    dm.ratio = min(1.0, max(1e-4, float(target) / max(n_in, 1)))
    dm.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=dm.name)
    return n_in, len(obj.data.polygons), round(time.perf_counter() - t0, 3)


def remove_objects(objs):
    for o in objs:
        if o.name in bpy.data.objects:
            data = o.data if o.type == "MESH" else None
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)


def to_emission(mat):
    if mat is None or not mat.use_nodes:
        return
    nt = mat.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output), None) or \
        next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if out is None or bsdf is None:
        return
    inp = bsdf.inputs["Base Color"]
    em = nt.nodes.new("ShaderNodeEmission")
    if inp.links:
        nt.links.new(inp.links[0].from_socket, em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = tuple(inp.default_value)
    # keep the cut-out of alpha-masked materials (leaves, decals) as in the lit render
    a_in = bsdf.inputs.get("Alpha")
    if a_in is not None and (a_in.links or a_in.default_value < 1.0):
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        if a_in.links:
            nt.links.new(a_in.links[0].from_socket, mix.inputs["Fac"])
        else:
            mix.inputs["Fac"].default_value = a_in.default_value
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


def rebind(meshes, orig_by_name, orig_list):
    ok = tot = 0
    for fo in meshes:
        for si, smat in enumerate(fo.data.materials):
            tot += 1
            if smat is None:
                if orig_list:
                    fo.data.materials[si] = orig_list[min(si, len(orig_list) - 1)]
                    ok += 1
                continue
            base = strip_blender_suffix(smat.name)
            if smat.name in orig_by_name:
                fo.data.materials[si] = orig_by_name[smat.name]
            elif base in orig_by_name:
                fo.data.materials[si] = orig_by_name[base]
            elif len(orig_list) == 1:
                fo.data.materials[si] = orig_list[0]
            elif si < len(orig_list):
                fo.data.materials[si] = orig_list[si]
            else:
                continue
            ok += 1
        if len(fo.data.materials) == 0 and orig_list:
            fo.data.materials.append(orig_list[0])
            tot += 1
            ok += 1
    return f"{ok}/{tot}"


def mode_prep(job):
    orig = [o for o in import_any(job["input"]) if o.type == "MESH"]
    out = {}
    for pct, target in job["targets"].items():
        obj = joined_copy(orig, f"B3_{pct}")
        me = obj.data
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        try:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        except Exception:
            pass
        lo, hi, _, _, diag = world_bbox([obj])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=1e-6 * diag)
        bpy.ops.object.mode_set(mode="OBJECT")
        n_in, n_out, sec = decimate_collapse(obj, int(target))
        me.materials.clear()
        for o in bpy.data.objects:
            o.select_set(o == obj)
        dst = os.path.join(job["out_dir"], f"b3_{pct}.glb")
        bpy.ops.export_scene.gltf(filepath=dst, use_selection=True, export_format="GLB", export_texcoords=False,
                                  export_normals=False, export_materials="NONE", export_yup=True)
        out[pct] = {"path": dst, "faces_in": n_in, "faces": n_out, "seconds": sec}
        remove_objects([obj])
    with open(job["out_json"], "w") as f:
        json.dump(out, f, indent=1)


def mode_render(job):
    setup_scene(job.get("res", 768), job.get("samples", 16))
    orig = [o for o in import_any(job["input"]) if o.type == "MESH"]
    by_name, olist = {}, []
    for o in orig:
        for m in o.data.materials:
            if m is not None and m.name not in by_name:
                by_name[m.name] = m
                olist.append(m)
    lo, hi, center, radius, diag = world_bbox(orig)
    add_studio_lights(center, radius)
    cam, dist = make_camera(radius)
    root = job["render_dir"]
    info = {}
    arms = []  # (name, objs)
    set_vis(orig, True)
    render_6_views(cam, center, dist, os.path.join(root, "lit", "input"))
    set_vis(orig, False)
    for arm in job["arms"]:
        name = arm["name"]
        if "bl_decimate" in arm:
            obj = joined_copy(orig, name)
            n_in, n_out, sec = decimate_collapse(obj, int(arm["bl_decimate"]))
            objs = [obj]
            info[name] = {"faces": n_out, "faces_in": n_in, "seconds": sec}
        else:
            new = import_any(arm["path"])
            objs = [o for o in new if o.type == "MESH"]
            for o in new:
                if o.type != "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
            d = {"faces": sum(len(o.data.polygons) for o in objs)}
            if arm.get("materials") == "rebind":
                d["rebound_mats"] = rebind(objs, by_name, olist)
            flo, fhi, fc, _, _ = world_bbox(objs)
            d["bbox_align_err"] = round(max((fc - center).length, ((fhi - flo) - (hi - lo)).length) / diag, 5)
            info[name] = d
        set_vis(objs, True)
        render_6_views(cam, center, dist, os.path.join(root, "lit", name))
        set_vis(objs, False)
        arms.append((name, objs))
    seen = set()
    for m in list(bpy.data.materials):
        if m.as_pointer() not in seen:
            seen.add(m.as_pointer())
            to_emission(m)
    set_vis(orig, True)
    render_6_views(cam, center, dist, os.path.join(root, "unlit", "input"))
    set_vis(orig, False)
    for name, objs in arms:
        set_vis(objs, True)
        render_6_views(cam, center, dist, os.path.join(root, "unlit", name))
        set_vis(objs, False)
    with open(job["out_json"], "w") as f:
        json.dump(info, f, indent=1)


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1:][0]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    {"prep": mode_prep, "render": mode_render}[job["mode"]](job)


if __name__ == "__main__":
    main()
