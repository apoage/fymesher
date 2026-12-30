"""FYM-Q7 contact sheet (Blender, headless Workbench): rows of meshes x 5 panels with one shared camera set.

Panels: four orbit views (wireframe over shaded; quads clay, triangles orange, BACK faces red: a flipped patch or a
layer seen from inside shows red), then a clipped cross-section: the half of the mesh behind a plane through the
first row's bbox centre (normal = the longer horizontal bbox axis), seen orthographically along the plane normal, with the
plane's cut curve in green (nested layers = several green curves). A label panel opens each row.

  orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup \
      -P scripts/quads_q7/sheet_blender.py -- JOB.json

JOB.json: {"out": "sheet.png", "rows": [{"label": "text", "mesh": "path.obj|.glb"}], "panel": 420}
Rows above 60k faces are drawn without wireframe. Composition uses Blender's bundled numpy (no PIL).
"""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

GREY = (0.72, 0.74, 0.78, 1.0)
ORANGE = (0.95, 0.55, 0.2, 1.0)
RED = (0.85, 0.1, 0.1, 1.0)
INK = (0.05, 0.05, 0.08, 1.0)
GREEN = (0.1, 0.85, 0.2, 1.0)


def mat(name, rgba):
    m = bpy.data.materials.new(name)
    m.diffuse_color = rgba
    return m


def read_obj(path):
    vs, fs = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("v "):
            p = line.split()
            # OBJ is Y-up (as Blender's OBJ importer and the glTF importer assume): to Blender's Z-up
            vs.append((float(p[1]), -float(p[3]), float(p[2])))
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            fs.append([i - 1 if i > 0 else len(vs) + i for i in idx])
    return vs, fs


def load(path, name):
    if path.lower().endswith(".obj"):
        vs, fs = read_obj(path)
        me = bpy.data.meshes.new(name)
        me.from_pydata(vs, [], fs)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in bpy.data.objects:
        if o not in before and o.type != "MESH":
            bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in new:
        o.select_set(True)
    bpy.context.view_layer.objects.active = new[0]
    if len(new) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.parent = None
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.name = name
    return ob


def style(ob, mats, wire, edge_len):
    """Clay quads / orange triangles, red back faces (a flipped copy with culling), optional ink wireframe."""
    me = ob.data
    me.materials.clear()
    me.materials.append(mats["grey"])
    me.materials.append(mats["orange"])
    poly = any(len(p.vertices) == 4 for p in me.polygons)
    for p in me.polygons:
        p.material_index = 1 if poly and len(p.vertices) == 3 else 0
    back = ob.copy()
    back.data = me.copy()
    bpy.context.scene.collection.objects.link(back)
    bm = bmesh.new()
    bm.from_mesh(back.data)
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(back.data)
    bm.free()
    back.data.materials.clear()
    back.data.materials.append(mats["red"])
    for p in back.data.polygons:
        p.material_index = 0
    extra = [back]
    if wire:
        w = ob.copy()
        w.data = me.copy()
        bpy.context.scene.collection.objects.link(w)
        md = w.modifiers.new("wire", "WIREFRAME")
        md.thickness = 0.06 * edge_len
        md.use_replace = True
        md.use_even_offset = False
        w.data.materials.clear()
        w.data.materials.append(mats["ink"])
        extra.append(w)
    return extra


def mean_edge(ob):
    me = ob.data
    if not me.edges:
        return 1.0
    v = me.vertices
    n = min(len(me.edges), 20000)
    step = max(1, len(me.edges) // n)
    s = [(v[me.edges[i].vertices[0]].co - v[me.edges[i].vertices[1]].co).length for i in range(0, len(me.edges), step)]
    return sum(s) / len(s)


def half_and_cut(ob, c, nrm, mats, thick):
    """A copy clipped to the half behind the plane (c, nrm) and the cut curve on it."""
    h = ob.copy()
    h.data = ob.data.copy()
    bpy.context.scene.collection.objects.link(h)
    bm = bmesh.new()
    bm.from_mesh(h.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=c, plane_no=nrm, clear_outer=True)
    bm.to_mesh(h.data)
    bm.free()
    cut = ob.copy()
    cut.data = ob.data.copy()
    bpy.context.scene.collection.objects.link(cut)
    bm = bmesh.new()
    bm.from_mesh(cut.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=c, plane_no=nrm, clear_outer=True, clear_inner=True)
    bm.to_mesh(cut.data)
    bm.free()
    for o in bpy.context.scene.objects:
        o.select_set(False)
    cut.select_set(True)
    bpy.context.view_layer.objects.active = cut
    ok = len(cut.data.edges) > 0
    if ok:
        bpy.ops.object.convert(target="CURVE")
        cut.data.bevel_depth = thick
        cut.data.materials.clear()
        cut.data.materials.append(mats["green"])
    return h, (cut if ok else None)


def setup(panel):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x = panel
    sc.render.resolution_y = panel
    sc.render.film_transparent = False
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.show_backface_culling = True
    sh.show_cavity = False
    sc.display.render_aa = "8"
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.color = (1.0, 1.0, 1.0)


def camera(ortho_scale):
    cd = bpy.data.cameras.new("cam")
    cd.type = "ORTHO"
    cd.ortho_scale = ortho_scale
    cd.clip_start = 1e-4 * ortho_scale
    cd.clip_end = 100 * ortho_scale
    cam = bpy.data.objects.new("cam", cd)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def aim(cam, eye, target, up):
    d = (target - eye).normalized()
    cam.location = eye
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def render_to(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def show_only(objs):
    keep = set(o.name for o in objs if o is not None)
    for o in bpy.context.scene.objects:
        if o.type == "CAMERA":
            continue
        o.hide_render = o.name not in keep


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    panel = int(job.get("panel", 420))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup(panel)
    mats = {k: mat(k, c) for k, c in (("grey", GREY), ("orange", ORANGE), ("red", RED), ("ink", INK), ("green", GREEN))}
    rows = []
    for i, r in enumerate(job["rows"]):
        ob = load(r["mesh"], "m%d" % i)
        rows.append((r, ob))
    # shared frame: the first row's bbox
    ob0 = rows[0][1]
    pts = [ob0.matrix_world @ Vector(c) for c in ob0.bound_box]
    lo = Vector([min(p[k] for p in pts) for k in range(3)])
    hi = Vector([max(p[k] for p in pts) for k in range(3)])
    c = (lo + hi) / 2
    ext = hi - lo
    diag = ext.length
    up_axis = 2
    up = Vector((0, 0, 1)) if up_axis == 2 else Vector((0, 1, 0))
    cut_axis = max((0, 1), key=lambda k: ext[k])
    nrm = Vector([1.0 if k == cut_axis else 0.0 for k in range(3)])
    cam = camera(diag * 0.85)
    tmp = job["tmp"]
    panels = []
    for i, (r, ob) in enumerate(rows):
        el = mean_edge(ob)
        wire = len(ob.data.polygons) <= 60000
        extra = style(ob, mats, wire, el)
        half, cut = half_and_cut(ob, c, nrm, mats, 0.004 * diag)
        hextra = style(half, mats, False, el)
        row = []
        for k, az in enumerate((30, 120, 210, 300)):
            a = math.radians(az)
            e = math.radians(20)
            if up_axis == 2:
                dvec = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
            else:
                dvec = Vector((math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)))
            aim(cam, c + dvec * diag * 2, c, None)
            show_only([ob] + extra)
            p = "%s/r%d_v%d.png" % (tmp, i, k)
            render_to(p)
            row.append(p)
        aim(cam, c + nrm * diag * 2, c, None)
        show_only([half] + hextra + [cut])
        p = "%s/r%d_cut.png" % (tmp, i)
        render_to(p)
        row.append(p)
        show_only([])
        panels.append(row)
    # compose: label strip on top of each row is not rendered (labels go to the sheet's .txt and the hand-back)
    imgs = []
    for row in panels:
        arrs = []
        for p in row:
            im = bpy.data.images.load(p)
            a = np.array(im.pixels[:], dtype=np.float32).reshape(panel, panel, 4)
            arrs.append(a)
            bpy.data.images.remove(im)
        sep = np.ones((panel, 4, 4), dtype=np.float32)
        sep[..., :3] = 0.3
        line = []
        for a in arrs:
            line += [a, sep]
        imgs.append(np.concatenate(line[:-1], axis=1))
    hsep = np.ones((6, imgs[0].shape[1], 4), dtype=np.float32)
    hsep[..., :3] = 0.3
    full = []
    for a in reversed(imgs):  # Blender pixel rows run bottom-up: the first row goes on top
        full += [a, hsep]
    big = np.concatenate(full[:-1], axis=0)
    H, W = big.shape[:2]
    out = bpy.data.images.new("sheet", W, H, alpha=True)
    out.pixels[:] = big.ravel()
    out.filepath_raw = job["out"]
    out.file_format = "PNG"
    out.save()
    with open(job["out"][:-4] + ".txt", "w") as f:
        f.write("rows top to bottom:\n" + "\n".join("%d: %s" % (i, r["label"]) for i, (r, _) in enumerate(rows)) + "\n")
        f.write("panels: 4 orbit views (az 30/120/210/300, el 20), then the half behind the plane x%d = %.4g seen along +axis with the cut curve (green)\n" % (cut_axis, c[cut_axis]))
    print("SHEET", job["out"], W, H)


if __name__ == "__main__":
    main()
