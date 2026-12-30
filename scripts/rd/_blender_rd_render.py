"""Blender side of the FYM-RD1 distortion measurement. Run only by scripts/rd/run_rd.py, one Blender at a time:

    orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup \
        -P _blender_rd_render.py -- <job.json>

Reuses the FYM-A3 / B3 evaluation scene of scripts/bake/study/_blender_study.py (EEVEE, Standard view transform,
transparent film, grey studio world, 50 mm camera fitted to the SOURCE bounding box, the 4-sun studio rig) and adds:
- 12 views: a Fibonacci sphere of directions (both hemispheres), the camera at the study's fit distance
  (job key `dist_mult`, default 1, pushes it back: fewer pixels per object, so the sampler reads coarser mips; FYM-BK5bv);
- 3 light rigs, rendered one after the other: 0 = the study's 4-sun studio rig, 1 = one grazing sun (elevation 12 deg)
  + a dim world (exposes normal-map / displacement relief), 2 = a top-back key + front fill (specular, rim);
- candidates of four kinds: a GLB as is; "vcol" (vertex colour feeds the base colour); "height" (merge by distance,
  smooth, Simple subdivision to the stated level, Displace along the normal with the decoded height map);
  "clay" models (no source material): every material becomes a grey dielectric, normal-map links kept.
Writes <out>/<name>/r<rig>_v<view>.png and <out>/<name>/info.json (rendered triangles, seconds).
"""
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bake", "study"))
import _blender_study as st  # noqa: E402  (the FYM-A3 / B3 scene: setup_scene, lights, camera, import)

N_VIEWS = 12
CLAY = (0.6, 0.6, 0.6, 1.0)


def fib_dirs(n=N_VIEWS):
    out = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out.append(Vector((math.cos(ga * i) * r, math.sin(ga * i) * r, z)))
    return out


def add_rigs(center, radius):
    """Lights per rig, hidden by toggling hide_render. Rig 0 = the study's add_studio_lights."""
    before = set(bpy.data.objects)
    st.add_studio_lights(center, radius)
    rigs = {0: [o for o in bpy.data.objects if o not in before]}
    specs = {1: [("Graze", (2.0, -0.6, 0.43), 4.0)], 2: [("TopBack", (-0.5, 1.6, 2.2), 3.2), ("Front", (0.3, -2.0, 0.5), 0.8)]}
    for rig, lights in specs.items():
        rigs[rig] = []
        for name, d, energy in lights:
            ld = bpy.data.lights.new(f"{name}{rig}", type="SUN")
            ld.energy = energy
            lo = bpy.data.objects.new(f"{name}{rig}", ld)
            bpy.context.collection.objects.link(lo)
            lo.location = center + Vector(d) * radius * 3.0
            lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
            rigs[rig].append(lo)
    return rigs


def use_rig(rigs, k):
    for r, objs in rigs.items():
        for o in objs:
            o.hide_render = r != k
    w = bpy.context.scene.world
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[1].default_value = {0: 0.85, 1: 0.15, 2: 0.35}[k]


def render_all(cam, center, dist, rigs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for k in sorted(rigs):
        use_rig(rigs, k)
        for i, d in enumerate(fib_dirs()):
            cam.location = center + d * dist
            up = "Y" if abs(d.z) < 0.99 else "X"
            cam.rotation_euler = (center - cam.location).to_track_quat("-Z", up).to_euler()
            bpy.context.scene.render.filepath = os.path.join(out_dir, f"r{k}_v{i}.png")
            bpy.ops.render.render(write_still=True)


def clay_material(mat):
    """Grey dielectric; keeps the Normal input link (a baked normal map) of a Principled material."""
    if mat is None or not mat.use_nodes:
        return
    nt = mat.node_tree
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            for key, val in (("Base Color", CLAY), ("Roughness", 0.45), ("Metallic", 0.0)):
                inp = n.inputs[key]
                for l in list(inp.links):
                    nt.links.remove(l)
                inp.default_value = val


def new_clay():
    m = bpy.data.materials.new("RDClay")
    m.use_nodes = True
    clay_material(m)
    return m


def vcol_material(objs, factors):
    m = bpy.data.materials.new("RDVcol")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    names = [a.name for a in objs[0].data.color_attributes] if objs[0].data.color_attributes else []
    if names:
        attr.layer_name = names[0]
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = factors.get("metallic", 0.0)
    bsdf.inputs["Roughness"].default_value = factors.get("roughness", 0.5)
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(m)


def apply_height(objs, h):
    """Merge by distance + smooth, Simple subdivision (levels h['levels']), Displace along the normal by the decoded
    height map: displacement = (value - 0.5) * strength. Returns the rendered (evaluated) triangle count."""
    img = bpy.data.images.load(h["png"])
    img.colorspace_settings.name = "Non-Color"
    tex = bpy.data.textures.new("RDHeight", type="IMAGE")
    tex.image = img
    tex.extension = "EXTEND"
    tris = 0
    for o in objs:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(o.data)
        diag = max((max(v.co[k] for v in bm.verts) - min(v.co[k] for v in bm.verts)) for k in range(3)) or 1.0
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * diag)
        bm.to_mesh(o.data)
        bm.free()
        for p in o.data.polygons:
            p.use_smooth = True
        sub = o.modifiers.new("RDSub", "SUBSURF")
        sub.subdivision_type = "SIMPLE"
        sub.levels = sub.render_levels = int(h["levels"])
        dm = o.modifiers.new("RDDisp", "DISPLACE")
        dm.texture = tex
        dm.texture_coords = "UV"
        if o.data.uv_layers:
            dm.uv_layer = o.data.uv_layers[0].name
        dm.direction = "NORMAL"
        dm.mid_level = 0.5
        dm.strength = float(h["strength"])
        dg = bpy.context.evaluated_depsgraph_get()
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        tris += len(me.loop_triangles)
        ev.to_mesh_clear()
    return tris


def drop_normal_maps(objs):
    for o in objs:
        for m in o.data.materials:
            if m is None or not m.use_nodes:
                continue
            for n in m.node_tree.nodes:
                if n.bl_idname == "ShaderNodeBsdfPrincipled":
                    for l in list(n.inputs["Normal"].links):
                        m.node_tree.links.remove(l)


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    st.setup_scene(job.get("res", 512), job.get("samples", 16))
    src = [o for o in st.import_any(job["source"]) if o.type == "MESH"]
    lo, hi, center, radius, diag = st.world_bbox(src)
    rigs = add_rigs(center, radius)
    cam, dist = st.make_camera(radius)
    # FYM-BK5bv: `dist_mult` pushes the camera back (the object covers fewer pixels, so the sampler reads coarser mips)
    dist *= float(job.get("dist_mult", 1.0))
    cam.data.clip_end = max(cam.data.clip_end, dist * 40.0)
    clay = job.get("clay", False)
    cm = new_clay() if clay else None
    if clay:
        for o in src:
            if not o.data.materials:
                o.data.materials.append(cm)
            for i, m in enumerate(o.data.materials):
                if m is None:
                    o.data.materials[i] = cm
                else:
                    clay_material(m)
    st.set_vis(src, False)
    for c in job["cands"]:
        out_dir = os.path.join(job["out"], c["name"])
        if os.path.isfile(os.path.join(out_dir, "info.json")):
            continue
        t0 = time.perf_counter()
        if c["name"] == "ref":
            objs = src
        else:
            new = st.import_any(c["path"])
            objs = [o for o in new if o.type == "MESH"]
            for o in objs:  # keep the world transform before the parent empties are removed
                mw = o.matrix_world.copy()
                o.parent = None
                o.matrix_world = mw
            for o in new:
                if o.type != "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
        info = {"faces": sum(len(o.data.polygons) for o in objs)}
        if c.get("vcol"):
            vcol_material(objs, c.get("factors", {}))
        if c.get("drop_normal"):
            drop_normal_maps(objs)
        if clay and objs is not src:
            for o in objs:
                if not o.data.materials:
                    o.data.materials.append(cm)
                for m in o.data.materials:
                    clay_material(m)
        if c.get("height"):
            info["rendered_tris"] = apply_height(objs, c["height"])
        st.set_vis(objs, True)
        render_all(cam, center, dist, rigs, out_dir)
        st.set_vis(objs, False)
        if objs is not src:
            st.remove_objects(objs)
        info["seconds"] = round(time.perf_counter() - t0, 2)
        with open(os.path.join(out_dir, "info.json"), "w") as f:
            json.dump(info, f)


if __name__ == "__main__":
    main()
