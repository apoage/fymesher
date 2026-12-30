"""FYM-FS9 view file for the owner (Blender, background):

    blender -b --factory-startup -P fs9_blend.py -- --spec spec.json --out FS9.blend

spec.json: {"rows": [{"label": str, "items": [{"label": str, "obj": path}]}],
            "cages": [{"label": str, "obj": path, "roles": {role: [[vertex ids], ...]}}]}
Each row is laid out left to right (spacing from the largest bounding box); the cage row comes last, each cage with
its role edges as a separate wire object coloured by role (eye, mouth, nose, jaw, brow, nasolabial) above the
surface. Text labels above every object. Only the OBJ importer of Blender is used."""
import json
import sys

import bpy
import bmesh

ROLE_RGB = {"eye": (0.1, 0.5, 1.0), "mouth": (1.0, 0.15, 0.15), "nose": (1.0, 0.8, 0.0), "jaw": (0.1, 0.8, 0.2),
            "brow": (0.8, 0.2, 1.0), "nasolabial": (1.0, 0.5, 0.0)}


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    return a[a.index("--spec") + 1], a[a.index("--out") + 1]


def import_obj(path, name):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    ob = new[0]
    ob.name = name
    ob.rotation_euler = (0, 0, 0)
    return ob


def label(text, loc, size):
    cu = bpy.data.curves.new(type="FONT", name="lbl_" + text)
    cu.body = text
    cu.size = size
    ob = bpy.data.objects.new("lbl_" + text, cu)
    ob.location = loc
    ob.rotation_euler = (1.5708, 0, 0)
    bpy.context.collection.objects.link(ob)


def mat(name, rgb):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    return m


def role_wire(cage_ob, roles, name):
    me = cage_ob.data
    for role, loops in roles.items():
        if not loops:
            continue
        bm = bmesh.new()
        vs = {}
        for lp in loops:
            closed = role in ("eye", "mouth")
            pairs = list(zip(lp, lp[1:] + (lp[:1] if closed else [])))
            for a, b in pairs:
                for x in (a, b):
                    if x not in vs:
                        co = me.vertices[x].co.copy() + me.vertices[x].normal * 0.002
                        vs[x] = bm.verts.new(co)
                try:
                    bm.edges.new((vs[a], vs[b]))
                except ValueError:
                    pass
        m2 = bpy.data.meshes.new(f"{name}_{role}")
        bm.to_mesh(m2)
        bm.free()
        ob = bpy.data.objects.new(f"{name}_{role}", m2)
        ob.parent = cage_ob
        bpy.context.collection.objects.link(ob)
        mod = ob.modifiers.new("skin", "SKIN")
        for v in m2.skin_vertices[0].data:
            v.radius = (0.004, 0.004)
        ob.data.materials.append(mat("role_" + role, ROLE_RGB.get(role, (1, 1, 1))))


def main():
    spec_p, out = args()
    spec = json.load(open(spec_p))
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    y = 0.0
    step = 0.0
    rows = []
    for r in spec["rows"]:
        obs = [(it["label"], import_obj(it["obj"], f"{r['label']}_{it['label']}")) for it in r["items"]]
        rows.append((r["label"], obs))
        for _, o in obs:
            step = max(step, max(o.dimensions) * 1.25)
    cages = [(c, import_obj(c["obj"], c["label"])) for c in spec.get("cages", [])]
    for r_label, obs in rows:
        for i, (lab, o) in enumerate(obs):
            o.location = (i * step, 0, y)
            label(f"{r_label} {lab}", (i * step - 0.4 * step, 0, y + 0.6 * step), 0.06 * step)
        y -= step
    cs = max([max(o.dimensions) for _, o in cages] + [1e-9]) * 1.4
    for i, (c, o) in enumerate(cages):
        o.location = (i * cs, 0, y)
        label(c["label"], (i * cs - 0.4 * cs, 0, y + 0.6 * cs), 0.06 * cs)
        role_wire(o, c.get("roles", {}), c["label"])
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("saved", out)


main()
