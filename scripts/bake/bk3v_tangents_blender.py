"""FYM-BK3v: Blender side of the tangent-basis check. Imports a glTF low mesh, runs Blender's MikkTSpace
(`mesh.calc_tangents`) on its UV map and writes one row per loop, converted back to the glTF frame:
[px,py,pz, u,v(V-up), nx,ny,nz, tx,ty,tz, sign].

    orch-res run blender -- blender -b --factory-startup -P bk3v_tangents_blender.py -- <low.glb> <out.json>
"""
import json
import sys

import bpy

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src, merge_vertices=False)
rows = []


def to_gltf(v):  # Blender Z-up -> glTF Y-up (the importer applies (x, y, z) -> (x, -z, y))
    return [v[0], v[2], -v[1]]


for ob in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    me = ob.data
    mw = ob.matrix_world
    m3 = mw.to_3x3()
    uvl = me.uv_layers.active
    me.calc_tangents(uvmap=uvl.name)
    for poly in me.polygons:
        if poly.loop_total != 3:
            raise SystemExit(f"non-triangle polygon in {ob.name}")
        for li in poly.loop_indices:
            lp = me.loops[li]
            co = mw @ me.vertices[lp.vertex_index].co
            n = (m3 @ lp.normal).normalized()
            t = (m3 @ lp.tangent).normalized()
            uv = uvl.data[li].uv
            rows.append(to_gltf(co) + [uv[0], uv[1]] + to_gltf(n) + to_gltf(t) + [lp.bitangent_sign])
with open(dst, "w") as f:
    json.dump({"corners": rows, "det_negative": any(o.matrix_world.determinant() < 0 for o in bpy.context.scene.objects)}, f)
print(f"wrote {len(rows)} loops")
