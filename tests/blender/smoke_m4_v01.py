"""M4 gate: the fymesher add-on's operators run headless in Blender 5.3 on a test scene.
Run (from the repo root, through the project's job runner):
  FYMESHER_BIN=target/release/fymesher FYM_SMOKE_OUT=<new dir> \
    <blender> -b --factory-startup --python-exit-code 1 --python tests/blender/smoke_m4_v01.py
Writes <FYM_SMOKE_OUT>/smoke_report_v01.json; any failed check raises (exit code 1)."""
import json
import math
import os
import subprocess
import sys

import bmesh
import bpy

# Blender's embedded Python ignores PYTHONUNBUFFERED: line-buffer explicitly so a hard crash keeps the SMOKE lines
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "blender_addon"))
import fymesher_blender  # noqa: E402
from fymesher_blender import guides_io, operators  # noqa: E402

OUT = os.environ.get("FYM_SMOKE_OUT") or os.path.join(ROOT, "out", "blender_smoke")
os.makedirs(OUT, exist_ok=True)
rep = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "checks": {}}


def check(name, ok, info=None):
    rep["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"SMOKE {name}: {'ok' if ok else 'FAIL'} {info if info is not None else ''}")


fymesher_blender.register()
check("register", hasattr(bpy.types.Object, "fymesher") and hasattr(bpy.ops.fymesher, "preview"))

# test scene: a capped cylinder of quads (48 around, 16 rings, r 0.3, height 1), z up
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=48, radius1=0.3, radius2=0.3, depth=1.0)
side = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 0.5]
bmesh.ops.subdivide_edges(bm, edges=side, cuts=15, use_grid_fill=False)
bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
me = bpy.data.meshes.new("cyl")
bm.to_mesh(me)
bm.free()
obj = bpy.data.objects.new("cyl", me)
bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
nq = sum(1 for p in me.polygons if len(p.vertices) == 4)
check("scene", len(me.vertices) > 700 and nq > 700, {"verts": len(me.vertices), "quads": nq})

# 1 surface stroke with snapping: a vertical flow stroke drawn 5 cm off the surface lands on it
pts = [[0.35 * math.cos(0.3), 0.35 * math.sin(0.3), -0.4 + 0.8 * k / 9] for k in range(10)]
r = bpy.ops.fymesher.add_stroke(points_json=json.dumps(pts), kind="flow", snap="SURFACE")
g = operators.get_guides(obj)
rad = [math.hypot(p[0], p[1]) for p in g["strokes"][-1]["points"]]
check("stroke_surface_snap", r == {"FINISHED"} and all(abs(x - 0.3) < 0.01 for x in rad), {"radii": [round(x, 4) for x in rad[:3]]})
# vertex snapping: points near vertices land exactly on vertex positions
vco = [tuple(v.co) for v in me.vertices]
near = [[c[0] * 1.02, c[1] * 1.02, c[2] + 0.003] for c in vco[100:104]]
r = bpy.ops.fymesher.add_stroke(points_json=json.dumps(near), kind="feature", snap="VERTEX", snap_radius=0.05)
sp = operators.get_guides(obj)["strokes"][-1]["points"]
check("stroke_vertex_snap", r == {"FINISHED"} and all(min(math.dist(p, c) for c in vco) < 1e-6 for p in sp))
# a seam on an edge
r = bpy.ops.fymesher.add_stroke(points_json=json.dumps([[-0.31, 0.0, -0.45], [-0.31, 0.0, 0.45]]), kind="seam", snap="EDGE", snap_radius=0.05)
check("stroke_seam", r == {"FINISHED"})

# 2 loop picker: the ring at z ~ 0.0625 (a horizontal side edge) -> an exact loop with 48 points
bm = bmesh.new()
bm.from_mesh(me)
bm.edges.ensure_lookup_table()
target = min((e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6 and abs(math.hypot(*e.verts[0].co.xy) - 0.3) < 1e-4),
             key=lambda e: abs(e.verts[0].co.z - 0.06))
ei, zring = target.index, target.verts[0].co.z
bm.free()
r = bpy.ops.fymesher.loop_pick(edge_index=ei, keep="exact")
lp = operators.get_guides(obj)["loops"]
check("loop_pick", r == {"FINISHED"} and len(lp) == 1 and len(lp[0]["points"]) == 48 and all(abs(p[2] - zring) < 1e-6 for p in lp[0]["points"]),
      {"points": len(lp[0]["points"]) if lp else 0, "z": zring})
# a second loop with 1 extra loop, from the selection path (one selected edge in edit mode)
bpy.ops.object.mode_set(mode="EDIT")
bme = bmesh.from_edit_mesh(me)
bme.edges.ensure_lookup_table()
for e in bme.edges:
    e.select = False
t2 = min((e for e in bme.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6 and abs(math.hypot(*e.verts[0].co.xy) - 0.3) < 1e-4),
         key=lambda e: abs(e.verts[0].co.z + 0.3))
t2.select = True
bmesh.update_edit_mesh(me)
r = bpy.ops.fymesher.loop_pick(keep="soft", extra_loops=1)
bpy.ops.object.mode_set(mode="OBJECT")
lp = operators.get_guides(obj)["loops"]
check("loop_pick_selection", r == {"FINISHED"} and len(lp) == 2 and lp[1]["keep"] == "soft" and lp[1]["extra_loops"] == 1)

# 3 pole empty at the top cap centre
bpy.context.scene.cursor.location = (0.0, 0.0, 0.5)
r = bpy.ops.fymesher.add_pole(valence=5)
poles = operators.collect_poles(obj)
check("pole_empty", r == {"FINISHED"} and len(poles) == 1 and poles[0][1] == 5 and math.dist(poles[0][0], (0, 0, 0.5)) < 1e-6, poles)

# 4 density paint: the group, weights painted on the upper third -> density regions
r = bpy.ops.fymesher.density_group()
vg = obj.vertex_groups.get(operators.DENSITY_GROUP)
vg.add([v.index for v in me.vertices if v.co.z > 0.3], 1.0, "REPLACE")
obj.fymesher.density_scale = 0.7
obj.fymesher.density_radius = 0.5
dens = operators.collect_density(obj, obj.fymesher.density_scale)
check("density_paint", r == {"FINISHED"} and len(dens) >= 1 and all(abs(d["scale"] - 0.7) < 1e-6 for d in dens),  # weights are float32
      {"r": list(r), "regions": len(dens), "scales": [d["scale"] for d in dens]})

# 5 annotations -> guides (Blender 5.x scene.annotation)
ann = bpy.data.annotations.new("fym_ann")
layer = ann.layers.new("flow")
frame = layer.frames.new(1)
st = frame.strokes.new()
st.points.add(5)
for k, p in enumerate(st.points):
    a = 1.2 + 0.1 * k
    p.co = (0.32 * math.cos(a), 0.32 * math.sin(a), 0.2)
bpy.context.scene.annotation = ann
n0 = len(operators.get_guides(obj)["strokes"])
r = bpy.ops.fymesher.strokes_to_guides()
check("annotations_to_guides", r == {"FINISHED"} and len(operators.get_guides(obj)["strokes"]) == n0 + 1,
      {"r": list(r), "strokes": len(operators.get_guides(obj)["strokes"]), "n0": n0, "layer_info": layer.info,
       "active_frame": layer.active_frame is not None, "points": len(st.points)})

# 6 export (symmetry x) + validation by the CLI
obj.fymesher.symmetry = "X"
gpath = os.path.join(OUT, "guides_v01.json")
r = bpy.ops.fymesher.export_guides(filepath=gpath)
exe = os.environ.get("FYMESHER_BIN")
val = subprocess.run([exe, "validate-guides", gpath], capture_output=True, text=True) if exe else None
check("export_guides", r == {"FINISHED"} and os.path.exists(gpath) and (val is None or val.returncode == 0),
      json.loads(val.stdout) if val is not None and val.returncode == 0 else (val.stderr if val else "no FYMESHER_BIN"))

# 7 low-budget preview (CLI, route A, guides incl. symmetry)
r = bpy.ops.fymesher.preview(budget=600)
prev = bpy.data.objects.get("cyl_fym_preview")
summ = json.loads(prev["fymesher_check"]) if prev is not None else {}
check("preview", r == {"FINISHED"} and prev is not None and summ.get("quads", 0) > 50, summ)
check("preview_exact_loop_exists", bool(summ.get("exact_loops_all_exist")), summ.get("exact_loops_all_exist"))
check("preview_mirror_identical", bool(summ.get("mirror_identical")), summ.get("mirror_identical"))
# live preview: the timer function re-runs when the guides change
obj.fymesher.live = True
obj.fymesher.preview_budget = 400
operators._live_tick()
k1 = obj.get("fymesher_preview_key")
operators._live_tick()
check("live_preview_tick", k1 is not None and obj.get("fymesher_preview_key") == k1 and "fymesher_preview_error" not in obj,
      obj.get("fymesher_preview_error"))
obj.fymesher.live = False

# 8 remesh (isotropic, module or CLI fallback)
r = bpy.ops.fymesher.remesh(target_faces=800)
check("remesh", r == {"FINISHED"} and bpy.data.objects.get("cyl_fym") is not None)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "smoke_scene_v01.blend"))
fymesher_blender.unregister()
check("unregister", not hasattr(bpy.types.Object, "fymesher"))
with open(os.path.join(OUT, "smoke_report_v01.json"), "w") as fh:
    json.dump(rep, fh, indent=1)
bad = [k for k, v in rep["checks"].items() if not v["ok"]]
print("SMOKE RESULT", "PASS" if not bad else f"FAIL {bad}")
if bad:
    raise SystemExit(1)
