"""Headless Blender suite for FYM-B3 (UV unwrap, consolidate, clean fill / keep_closed, function search, the watertight
record, exit 3 / Allow open, attributes round trip on a rigged fixture).

Run via pytest (`-m blender`, test_blender_v03.py) or directly inside the Blender lease:
  FYMESHER_BIN=<cli> FYM_V03_TEST_OUT=<dir> orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 \\
    blender -b --factory-startup --python-exit-code 1 -P blender_addon/tests/blender_v03_suite.py

Fixtures: examples/quickstart/icosphere.obj (in the repo; 642 vertices, 1280 triangles) and a synthetic rigged
cylinder built here (2-bone armature + vertex groups, a UV map, a material, a corner colour attribute). The exit-3
checks run the operator against a shim CLI (a script that answers like the CLI does on exit 3, and on --allow-open
writes the input through), because none of the add-on's recipes opens a closed mesh on demand; the real CLI's exit 3
is tested without Blender (test_commands_v03.py::test_real_cli_exit_3_then_allow_open).
"""

from __future__ import annotations

import json
import math
import os
import stat
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import commands, guides_io, mesh_bridge  # noqa: E402

OUT = Path(os.environ.get("FYM_V03_TEST_OUT") or tempfile.mkdtemp(prefix="fym_v03_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT: dict = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "checks": {}}
REAL_CLI = mesh_bridge.find_cli()


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"V03_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str) if info is not None else ''}")


def clear_scene() -> None:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


def activate(ob) -> None:
    for o in bpy.context.scene.objects:
        if o is not None:
            o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def load_icosphere():
    v, f = guides_io.read_poly_obj(ROOT / "examples" / "quickstart" / "icosphere.obj")
    me = bpy.data.meshes.new("ico")
    me.from_pydata(v, [], f)
    me.update()
    ob = bpy.data.objects.new("ico", me)
    bpy.context.collection.objects.link(ob)
    activate(ob)
    return ob


def make_rigged_cylinder():
    """Cylinder (16 sides, 4 rings, closed caps) along +Z with UVs, one material, a corner colour attribute, and a
    2-bone armature (vertex groups 'lower' / 'upper', linear blend over the height)."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=16, radius1=0.5, radius2=0.5, depth=2.0,
                          calc_uvs=True)
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1.5],
                              cuts=3, use_grid_fill=False)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, 1.0))
    bmesh.ops.triangulate(bm, faces=bm.faces)
    me = bpy.data.meshes.new("rigged")
    bm.to_mesh(me)
    bm.free()
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    me.uv_layers[0].name = "src_uv"
    mat = bpy.data.materials.new("fixture_mat")
    me.materials.append(mat)
    col = me.color_attributes.new("fixture_col", "BYTE_COLOR", "CORNER")
    for i, lp in enumerate(me.loops):
        z = me.vertices[lp.vertex_index].co.z / 2.0
        col.data[i].color = (z, 0.2, 1.0 - z, 1.0)
    ob = bpy.data.objects.new("rigged", me)
    bpy.context.collection.objects.link(ob)
    arm = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", arm)
    bpy.context.collection.objects.link(rig)
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    b1 = arm.edit_bones.new("lower")
    b1.head, b1.tail = (0, 0, 0), (0, 0, 1)
    b2 = arm.edit_bones.new("upper")
    b2.head, b2.tail = (0, 0, 1), (0, 0, 2)
    b2.parent = b1
    bpy.ops.object.mode_set(mode="OBJECT")
    lo, up = ob.vertex_groups.new(name="lower"), ob.vertex_groups.new(name="upper")
    for v in me.vertices:
        t = max(0.0, min(1.0, v.co.z / 2.0))
        lo.add([v.index], 1.0 - t, "REPLACE")
        up.add([v.index], max(t, 1e-3), "REPLACE")
    ob.parent = rig
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    activate(ob)
    return ob, rig


def loop_uv_set(ob, layer_index: int, nd: int = 4):
    """{(position, uv)} over every loop, rounded: compares UV maps across a vertex split / reorder."""
    me = ob.data
    uv = me.uv_layers[layer_index].data
    mw = ob.matrix_world
    return {(tuple(round(c, nd) for c in (mw @ me.vertices[lp.vertex_index].co)), tuple(round(c, nd) for c in uv[i].uv))
            for i, lp in enumerate(me.loops)}


def skin_weight_error(ob) -> float:
    """Largest |weight - expected| over the vertices of a result of the rigged fixture: 'upper' = z / 2 and 'lower' =
    1 - z / 2 (world z; the fixture's raw weights normalised to sum 1, as glTF stores them)."""
    gi = {g.index: g.name for g in ob.vertex_groups}
    err = 0.0
    for v in ob.data.vertices:
        t = max(0.0, min(1.0, (ob.matrix_world @ v.co).z / 2.0))
        lo, up = 1.0 - t, max(t, 1e-3)
        exp = {"lower": lo / (lo + up), "upper": up / (lo + up)}
        got = {gi[g.group]: g.weight for g in v.groups}
        err = max(err, *(abs(got.get(k, 0.0) - exp[k]) for k in exp))
    return round(err, 6)


def tri_count(ob) -> int:
    ob.data.calc_loop_triangles()
    return len(ob.data.loop_triangles)


def is_closed(ob) -> bool:
    """Edge-manifold and no boundary after a position weld (the CLI's rule, without the volume part)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    ok = all(len(e.link_faces) == 2 for e in bm.edges)
    bm.free()
    return ok


def call(opname: str, **kw):
    """bpy.ops.fymesher.<opname>(**kw) -> (result set, error text or '')."""
    try:
        return getattr(bpy.ops.fymesher, opname)(**kw), ""
    except RuntimeError as e:  # an operator ERROR report raises in background mode
        return {"CANCELLED"}, str(e)


def write_exit3_shim(path: Path) -> str:
    """A CLI stand-in: `run <recipe> <src> -o <dir> ...` / `uv <src> -o <dst> ...`. Without --allow-open: exit 3 with
    an opened watertight_check (nothing written: the add-on must not import). With it: the input copied to the save
    path, exit 0, allow_open true."""
    code = f'''#!{sys.executable}
import json, os, shutil, sys
a = sys.argv[1:]
wt = {{"watertight": False, "boundary_edges": 6, "nonmanifold_edges": 0, "inconsistent_edges": 0,
      "nonpositive_volume_components": 0, "volume": 1.0, "input_watertight": True, "opened": True,
      "open_by_design": False, "meshes_checked": 1, "allow_open": "--allow-open" in a}}
if "--allow-open" not in a:
    print(json.dumps({{"faces": 1, "watertight_check": wt}}))
    sys.stderr.write("fymesher: watertight rule broken: the input is closed, the output is not (6 boundary edges)\\n")
    sys.exit(3)
if a[0] == "run":
    os.makedirs(a[4], exist_ok=True)
    shutil.copyfile(a[2], os.path.join(a[4], "out.glb"))
else:
    shutil.copyfile(a[1], a[3])
print(json.dumps({{"faces": 1, "watertight_check": wt}}))
sys.stderr.write("warning: watertight rule broken, accepted (--allow-open)\\n")
'''
    path.write_text(code)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


# ---------------------------------------------------------------------------------------------------------------------


def suite_uv():
    clear_scene()
    src = load_icosphere()
    r, err = call("uv_unwrap", uv_set="0", texture_size=512, margin_px=4)
    out = bpy.data.objects.get("ico_fym_uv")
    ok = r == {"FINISHED"} and out is not None
    rep = json.loads(out["fymesher_uv_report"]) if ok else {}
    check("uv_set0_icosphere", ok and tri_count(out) == 1280 and [u.name for u in out.data.uv_layers] == ["fym_uv0"]
          and rep.get("flipped") == 0 and rep.get("overlapping") == 0
          and out["fymesher_watertight_summary"] == "closed in -> closed out" and is_closed(out),
          {"result": sorted(r), "err": err, "tris": tri_count(out) if out else None,
           "uv_layers": [u.name for u in out.data.uv_layers] if out else None, "charts": rep.get("charts"),
           "watertight": out.get("fymesher_watertight_summary") if out else None,
           "src_tris": tri_count(src)})
    # set 1 on the unwrapped result: set 0 stays untouched
    activate(out)
    before = loop_uv_set(out, 0)
    r1, err1 = call("uv_unwrap", uv_set="1", texture_size=512)
    out1 = bpy.data.objects.get("ico_fym_uv_fym_uv")
    ok1 = r1 == {"FINISHED"} and out1 is not None
    names = [u.name for u in out1.data.uv_layers] if ok1 else None
    same0 = ok1 and loop_uv_set(out1, 0) == before
    check("uv_set1_leaves_set0", ok1 and names == ["fym_uv0", "fym_uv1"] and same0 and tri_count(out1) == 1280,
          {"result": sorted(r1), "err": err1, "uv_layers": names, "set0_identical": same0})
    # set 1 without a set 0: the CLI's exit 2 message reaches the user, nothing imported
    activate(src)
    n_before = len(bpy.data.objects)
    r2, err2 = call("uv_unwrap", uv_set="1")
    check("uv_set1_without_set0_errors", r2 == {"CANCELLED"} and "set 0" in err2 and len(bpy.data.objects) == n_before,
          {"err": err2[-300:]})


def suite_clean_consolidate():
    clear_scene()
    load_icosphere()
    for fill in ("minimal", "refine", "fair"):
        r, err = call("clean", fill=fill, keep_closed=True)
        out = bpy.data.objects.get("ico_fym_clean" if fill == "minimal" else
                                   ("ico_fym_clean.001" if fill == "refine" else "ico_fym_clean.002"))
        ok = r == {"FINISHED"} and out is not None
        check(f"clean_{fill}_keep_closed", ok and tri_count(out) == 1280 and is_closed(out)
              and out["fymesher_watertight_summary"] == "closed in -> closed out",
              {"result": sorted(r), "err": err, "tris": tri_count(out) if out else None,
               "watertight": out.get("fymesher_watertight_summary") if out else None})
        activate(bpy.data.objects["ico"])
    r, err = call("consolidate", variant="SURFACE")
    out = bpy.data.objects.get("ico_fym_consolidated")
    check("consolidate_surface_icosphere", r == {"FINISHED"} and out is not None and tri_count(out) == 1280
          and is_closed(out) and out["fymesher_watertight_summary"] == "closed in -> closed out",
          {"result": sorted(r), "err": err, "tris": tri_count(out) if out else None})
    quad, why = commands.consolidate_recipe("QUAD")
    activate(bpy.data.objects["ico"])
    r, err = call("consolidate", variant="QUAD", budget=400)
    if quad is None:
        check("consolidate_quad_absent_is_a_clear_error", r == {"CANCELLED"} and "not in this checkout" in err,
              {"err": err, "why": why})
    else:
        out = bpy.data.objects.get("ico_fym_consolidated.001")
        quads = sum(1 for p in out.data.polygons if len(p.vertices) == 4) if out else 0
        check("consolidate_quad", r == {"FINISHED"} and out is not None and quads > 0
              and out["fymesher_watertight_summary"] == "closed in -> closed out",
              {"err": err, "faces": len(out.data.polygons) if out else None, "quads": quads})


def suite_exit3():
    clear_scene()
    load_icosphere()
    real = os.environ.get("FYMESHER_BIN", "")
    os.environ["FYMESHER_BIN"] = write_exit3_shim(OUT / "exit3_shim.py")
    try:
        n0 = len(bpy.data.objects)
        r, err = call("clean", fill="minimal")
        check("exit3_clean_error_nothing_imported", r == {"CANCELLED"} and "watertight rule broken" in err
              and "closed in -> OPEN out (6 boundary edges)" in err and "Allow open" in err
              and len(bpy.data.objects) == n0, {"err": err[-300:]})
        r, err = call("clean", fill="minimal", allow_open=True)
        out = bpy.data.objects.get("ico_fym_clean")
        check("exit3_clean_allow_open_imports", r == {"FINISHED"} and out is not None
              and out["fymesher_watertight_summary"].endswith("allowed (--allow-open)"),
              {"err": err, "summary": out.get("fymesher_watertight_summary") if out else None})
        activate(bpy.data.objects["ico"])
        r, err = call("uv_unwrap")
        check("exit3_uv_error", r == {"CANCELLED"} and "Allow open" in err, {"err": err[-200:]})
        r, err = call("uv_unwrap", allow_open=True)
        check("exit3_uv_allow_open", r == {"FINISHED"} and bpy.data.objects.get("ico_fym_uv") is not None, {"err": err})
        activate(bpy.data.objects["ico"])
        r, err = call("remesh", target_faces=400)
        check("exit3_remesh_error", r == {"CANCELLED"} and "Allow open" in err, {"err": err[-200:]})
    finally:
        os.environ["FYMESHER_BIN"] = real


def suite_attributes_round_trip():
    """The rigged fixture through clean (fair, keep_closed), consolidate and uv set 1: what survives."""
    out_info = {}
    for opname, kw, name in (("clean", {"fill": "fair", "keep_closed": True}, "rigged_fym_clean"),
                             ("consolidate", {"variant": "SURFACE"}, "rigged_fym_consolidated"),
                             ("uv_unwrap", {"uv_set": "1"}, "rigged_fym_uv")):
        clear_scene()
        src, rig = make_rigged_cylinder()
        src_uv = loop_uv_set(src, 0)
        r, err = call(opname, **kw)
        out = bpy.data.objects.get(name)
        if r != {"FINISHED"} or out is None:
            check(f"attrs_{opname}", False, {"err": err})
            continue
        me = out.data
        arm_mods = [m for m in out.modifiers if m.type == "ARMATURE" and m.object is not None]
        vg = sorted(g.name for g in out.vertex_groups)
        uv_names = [u.name for u in me.uv_layers]
        info = {
            "tris_in": tri_count(src), "tris_out": tri_count(out), "closed": is_closed(out),
            "uv_layers": uv_names, "uv0_identical": bool(me.uv_layers) and loop_uv_set(out, 0) == src_uv,
            "materials": [m.name for m in me.materials if m], "color_attributes": [c.name for c in me.color_attributes],
            "armature_modifier": bool(arm_mods), "vertex_groups": vg,
            "armature_bones": sorted(b.name for b in arm_mods[0].object.data.bones) if arm_mods else [],
            "watertight": out.get("fymesher_watertight_summary"),
        }
        out_info[opname] = info
        info["source_materials"] = [m.name for m in src.data.materials]
        info["max_weight_err"] = skin_weight_error(out)
        ok = (info["closed"] and bool(info["uv_layers"]) and info["materials"] == info["source_materials"]
              and info["color_attributes"] == ["fixture_col"] and info["armature_modifier"] and vg == ["lower", "upper"]
              and info["watertight"] == "closed in -> closed out" and info["max_weight_err"] < 0.01)
        if opname == "uv_unwrap":
            ok = ok and uv_names == ["src_uv", "fym_uv1"] and info["uv0_identical"]
        else:
            ok = ok and uv_names[:1] == ["src_uv"]
        check(f"attrs_{opname}", ok, info)
    (OUT / "attributes_round_trip.json").write_text(json.dumps(out_info, indent=1), encoding="utf-8")


def suite_function_search():
    clear_scene()
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=24, radius1=1.0, radius2=1.0, depth=2.0)
    me = bpy.data.meshes.new("cyl")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("cyl", me)
    bpy.context.collection.objects.link(ob)
    activate(ob)
    commands.clear_function_search_cache()
    ok, why = commands.function_search_status()
    check("function_search_available", ok, {"why": why, "python": mesh_bridge.find_spike_python()})
    if ok:
        r, err = call("function_search", levels="min,200", split_parts=False, timeout_s=300)
        made = sorted(o.name for o in bpy.data.objects if o.name.startswith("cyl_fym_fs_"))
        lv = {n: (tri_count(bpy.data.objects[n]), bpy.data.objects[n]["fymesher_watertight_summary"]) for n in made}
        check("function_search_levels", r == {"FINISHED"} and made == ["cyl_fym_fs_200", "cyl_fym_fs_min"]
              and all(s == "closed in -> closed out" for _t, s in lv.values())
              and all(t <= 200 for t, _s in lv.values()), {"err": err, "levels": lv})
    # greyed out: a Python without numpy / scipy
    bad = OUT / "nodeps_python.sh"
    bad.write_text("#!/bin/sh\necho \"ModuleNotFoundError: No module named 'scipy'\" >&2\nexit 1\n")
    bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
    old = os.environ.get("FYMESHER_PYTHON")
    os.environ["FYMESHER_PYTHON"] = str(bad)
    commands.clear_function_search_cache()
    try:
        polled = bpy.ops.fymesher.function_search.poll()
        _ok, why2 = commands.function_search_status()
        check("function_search_greyed_out_without_deps", polled is False and "numpy / scipy" in why2, {"why": why2})
    finally:
        if old is None:
            os.environ.pop("FYMESHER_PYTHON", None)
        else:
            os.environ["FYMESHER_PYTHON"] = old
        commands.clear_function_search_cache()


def main() -> int:
    if not REAL_CLI:
        print("V03_SUITE RESULT FAIL ['fymesher CLI not found (set FYMESHER_BIN)']")
        return 1
    fymesher_blender.register()
    check("registered", all(hasattr(bpy.ops.fymesher, n) for n in ("uv_unwrap", "consolidate", "clean",
                                                                   "function_search"))
          and hasattr(bpy.types, "FYM_PT_tools"))
    for fn in (suite_uv, suite_clean_consolidate, suite_exit3, suite_attributes_round_trip, suite_function_search):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one failing block must not hide the others
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__}_raised", False, repr(e))
    fymesher_blender.unregister()
    check("unregistered", not hasattr(bpy.types, "FYM_PT_tools"))
    (OUT / "v03_suite_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
    bad = [k for k, v in REPORT["checks"].items() if not v["ok"]]
    print("V03_SUITE RESULT", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
