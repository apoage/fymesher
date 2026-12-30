"""FYM-FS5 steps 2 and 3 of the owner scene (Blender; ONE step per Blender process).

    blender -b --factory-startup -P build_blender.py -- --step hi    --dir <out>/<variant>
    blender -b --factory-startup -P build_blender.py -- --step input --dir <out>/<variant>

--step hi:    pre_remesh.obj -> subdivision (gt.json settings.subsurf) -> 'little sculpt' (smooth noise along the vertex
              normal, amplitude gt.json sculpt.amplitude, seeded) -> voxel remesh (voxel size from the surface area so
              the result lands near settings.remesh_target_tris) -> hi.obj (the high-poly)
--step input: hi.obj -> Decimate 'Un-Subdivide' (settings.unsubdiv_iterations); when that leaves more than
              settings.input_max_tris triangles, Decimate 'Collapse' to settings.input_target_tris -> input.obj (THE INPUT)
Each step appends its facts to <dir>/blender_<step>.json. Coordinates are kept (OBJ axes forward Y, up Z both ways).
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
step = argv[argv.index("--step") + 1]
d = Path(argv[argv.index("--dir") + 1])
gt = json.loads((d / "gt.json").read_text())
st = gt["settings"]

bpy.ops.wm.read_factory_settings(use_empty=True)


def load(p):
    bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = ob
    return ob


def save(ob, p):
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.ops.wm.obj_export(filepath=str(p), export_selected_objects=True, export_materials=False, export_uv=False,
                          export_normals=False, apply_modifiers=True, forward_axis="Y", up_axis="Z")


def apply_mod(ob, m):
    bpy.ops.object.modifier_apply(modifier=m.name)


def area(ob):
    me = ob.data
    return float(sum(p.area for p in me.polygons))


facts = {"blender": bpy.app.version_string, "step": step}
if step == "hi":
    ob = load(d / "pre_remesh.obj")
    facts["pre_faces"] = len(ob.data.polygons)
    m = ob.modifiers.new("subsurf", "SUBSURF")
    m.levels = st["subsurf"]["levels"]
    m.render_levels = st["subsurf"]["levels"]
    m.subdivision_type = "SIMPLE" if st["subsurf"]["type"] == "SIMPLE" else "CATMULL_CLARK"
    apply_mod(ob, m)
    facts["subsurf_faces"] = len(ob.data.polygons)
    amp = float(gt["sculpt"]["amplitude"])
    if amp > 0:
        me = ob.data
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        nr = np.empty(n * 3)
        me.vertex_normals.foreach_get("vector", nr)
        nr = nr.reshape(-1, 3)
        rng = np.random.default_rng(int(gt["sculpt"]["seed"]))
        diag = float(gt["scene_diag"])
        disp = np.zeros(n)
        k = 8
        for _ in range(k):
            w = rng.normal(0.0, 1.0, 3)
            w = w / np.linalg.norm(w) * (2 * math.pi / (diag * rng.uniform(0.08, 0.25)))  # wavelengths 8-25 % of diag
            disp += np.sin(co @ w + rng.uniform(0, 2 * math.pi))
        disp *= amp / np.sqrt(k / 2.0)  # unit RMS per mode sum -> RMS displacement = amp
        co = co + disp[:, None] * nr
        me.vertices.foreach_set("co", co.reshape(-1))
        me.update()
        facts["sculpt_rms"] = float(np.sqrt(np.mean(disp ** 2)))
        facts["sculpt_max"] = float(np.abs(disp).max())
    A = area(ob)
    vs = math.sqrt(2.0 * A / float(st["remesh_target_tris"]))
    ob.data.remesh_voxel_size = vs
    ob.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    facts["voxel_size"] = vs
    facts["area_before_remesh"] = A
    facts["hi_faces"] = len(ob.data.polygons)
    facts["hi_tris"] = int(sum(len(p.vertices) - 2 for p in ob.data.polygons))
    save(ob, d / "hi.obj")
elif step == "input":
    ob = load(d / "hi.obj")
    m = ob.modifiers.new("unsub", "DECIMATE")
    m.decimate_type = "UNSUBDIV"
    m.iterations = int(st["unsubdiv_iterations"])
    apply_mod(ob, m)
    facts["unsubdiv_faces"] = len(ob.data.polygons)
    facts["unsubdiv_tris"] = int(sum(len(p.vertices) - 2 for p in ob.data.polygons))
    tgt = int(st.get("input_target_tris", 150000))
    if facts["unsubdiv_tris"] > int(st.get("input_max_tris", 200000)):
        # Un-Subdivide stalls on the irregular parts of a voxel grid: finish with Blender's collapse decimate
        m2 = ob.modifiers.new("collapse", "DECIMATE")
        m2.decimate_type = "COLLAPSE"
        m2.ratio = tgt / facts["unsubdiv_tris"]
        apply_mod(ob, m2)
        facts["collapse_ratio"] = m2.ratio
    facts["input_faces"] = len(ob.data.polygons)
    facts["input_tris"] = int(sum(len(p.vertices) - 2 for p in ob.data.polygons))
    save(ob, d / "input.obj")
else:
    raise SystemExit(f"unknown --step {step}")
(d / f"blender_{step}.json").write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
print("FS5_BLENDER", json.dumps(facts))
