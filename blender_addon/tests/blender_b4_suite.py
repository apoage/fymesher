"""Headless Blender suite for FYM-B4 (the Mesh panel): each box once, Live debounce + replace, Cancel, the face-count
guard, exit 3, the compare helpers, the Check. Run via pytest (`-m blender`, test_blender_b4.py) or directly:
  FYMESHER_BIN=<cli> FYM_B4_TEST_OUT=<dir> orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 \\
    blender -b --factory-startup --python-exit-code 1 -P blender_addon/tests/blender_b4_suite.py

Fixtures: Blender's own monkey (primitive_monkey_add: 500 faces, open, with UVs) and examples/quickstart/icosphere.obj
(closed, 1,280 triangles). Jobs are driven by `mesh_panel.pump()` (no event loop in background mode; in the GUI the
`bpy.app.timers` timer calls the same `SCHED.tick()`). Optional: FYM_B4_QUADRIFLOW_CLI (a CLI built --features
quadriflow) + FYMESHER_QUADRIFLOW (the upstream executable) add the QuadriFlow solver check; FYMESHER_PYTHON (numpy +
scipy) is needed by the LOD chain, the router and the function search.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

import bpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import guides_io, mesh_bridge, mesh_panel, meshing  # noqa: E402
from scripts._test_process import alive  # noqa: E402

OUT = Path(os.environ.get("FYM_B4_TEST_OUT") or tempfile.mkdtemp(prefix="fym_b4_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT: dict = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "checks": {}}
ONLY = set(filter(None, os.environ.get("FYM_B4_ONLY", "").split(",")))


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"B4_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str) if info is not None else ''}")


def activate(ob) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def load_icosphere(name="ico"):
    v, f = guides_io.read_poly_obj(ROOT / "examples" / "quickstart" / "icosphere.obj")
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    activate(ob)
    return ob


def load_monkey():
    bpy.ops.mesh.primitive_monkey_add(location=(0.0, 0.0, 0.0))
    ob = bpy.context.active_object
    ob.name = "Suzanne"
    return ob


def results(src, box):
    return [o for o in bpy.data.objects if o.get("fymesher_source") == src.name and o.get("fymesher_box") == box]


def run_box(ob, box, **props):
    activate(ob)
    for k, v in props.items():
        setattr(ob.fymesher_mesh, k, v)
    t0 = time.monotonic()
    before = set(bpy.data.objects)
    try:
        r = bpy.ops.fymesher.mesh_run(box=box, wait=True)
    except RuntimeError:  # an ERROR report raises in background mode; the message is in the scheduler slot
        r = {"CANCELLED"}
    state, msg, _ = mesh_panel.SCHED.status(mesh_panel.key_of(ob, box))
    new = [o for o in bpy.data.objects if o not in before]
    return r, state, msg, new, round(time.monotonic() - t0, 2)


def info_of(o):
    me = o.data
    return {"name": o.name, "faces": len(me.polygons), "quads": sum(1 for p in me.polygons if p.loop_total == 4),
            "uv": [u.name for u in me.uv_layers], "line": o.get("fymesher_result_line"),
            "cmd": str(o.get("fymesher_cmd", ""))[:200]}


def want(box):
    return not ONLY or box in ONLY


def write_exit3_shim(path: Path) -> str:
    code = f'''#!{sys.executable}
import json, sys
wt = {{"watertight": False, "boundary_edges": 6, "nonmanifold_edges": 0, "inconsistent_edges": 0,
      "nonpositive_volume_components": 0, "volume": 1.0, "input_watertight": True, "opened": True,
      "open_by_design": False, "meshes_checked": 1, "allow_open": False}}
print(json.dumps({{"faces": 1, "watertight_check": wt}}))
sys.stderr.write("fymesher: watertight rule broken: the input is closed, the output is not (6 boundary edges)\\n")
sys.exit(3)
'''
    path.write_text(code)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def write_router_standin(path: Path) -> str:
    """A stand-in for `<python> scripts/router/route.py ...`: decimates the input with the real CLI to --budget and
    writes routed.glb + route.json (schema fymesher.route/1 fields the add-on reads)."""
    code = f'''#!{sys.executable}
import json, os, subprocess, sys
a = sys.argv[2:]
inp, budget, out, cli = a[a.index("--in") + 1], a[a.index("--budget") + 1], a[a.index("--out") + 1], a[a.index("--fymesher") + 1]
os.makedirs(out, exist_ok=True)
mesh = os.path.join(out, "routed.glb")
r = subprocess.run([cli, "decimate", inp, "-o", mesh, "--target-faces", budget], capture_output=True, text=True)
json.dump({{"status": "ok" if r.returncode == 0 else "failed", "winner": {{"arm": "standin_decimate", "mesh": mesh}}}},
          open(os.path.join(out, "route.json"), "w"))
sys.exit(r.returncode)
'''
    path.write_text(code)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def main() -> None:
    fymesher_blender.register()
    real_cli = mesh_bridge.find_cli()
    lines = mesh_panel.check_lines()
    check("check_setup", any(ln.startswith("version: fymesher") for ln in lines), lines)
    check("panel_order", bpy.types.FYM_PT_mesh.bl_order == 0 and
          "DEFAULT_CLOSED" in bpy.types.FYM_PT_main.bl_options and "DEFAULT_CLOSED" in bpy.types.FYM_PT_tools.bl_options,
          None)

    ico = load_icosphere()
    monkey = load_monkey()
    monkey.location = (3.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # ---- each box once ------------------------------------------------------------------------------------------
    if want("voxel"):
        r, st, msg, new, sec = run_box(ico, "voxel", voxel_faces=600)
        o = new[0] if new else None
        check("box_voxel", r == {"FINISHED"} and len(new) == 1 and o.name == f"ico_voxel_{len(o.data.polygons)}f"
              and "WATERTIGHT" in o["fymesher_result_line"] and "closed in -> closed out" in
              o.get("fymesher_watertight_summary", ""), {"msg": msg, "s": sec, **(info_of(o) if o else {})})

    if want("decimate"):
        r, st, msg, new, sec = run_box(monkey, "decimate", dec_use_ratio=True, dec_ratio=0.5, dec_keep_uvs=True)
        o = new[0] if new else None
        tris = sum(len(p.vertices) - 2 for p in monkey.data.polygons)  # 968: ratio 0.5 -> 484 triangles
        # the monkey's default UVs have 856 seam edges: keep-UV decimation stops early (CLI: 'budget 484 not
        # reached (stopped at 890 faces ...)'); the panel must say so, not pretend
        reached = o is not None and len(o.data.polygons) <= 1.02 * tris / 2
        check("box_decimate_keep_uvs", r == {"FINISHED"} and o is not None and len(o.data.polygons) < tris
              and (reached or f"budget {tris // 2} not reached" in o["fymesher_result_line"])
              and len(o.data.uv_layers) >= 1 and o.name == f"Suzanne_dec_{len(o.data.polygons)}f",
              {"msg": msg, "s": sec, **(info_of(o) if o else {})})
        if o is not None:  # the GLB round trip is world space: same place as the source (bbox centre ~ x = 3)
            xs = [(o.matrix_world @ __import__("mathutils").Vector(c)).x for c in o.bound_box]
            check("decimate_world_place", abs(0.5 * (min(xs) + max(xs)) - 3.0) < 0.1, xs[:2])
        r, st, msg, new, sec = run_box(ico, "decimate", dec_use_ratio=False, dec_target=320, dec_keep_uvs=False)
        o = new[0] if new else None
        check("box_decimate_geometry", r == {"FINISHED"} and o is not None and len(o.data.polygons) == 320
              and o["fymesher_result_line"].startswith("320 faces, WATERTIGHT"), {"msg": msg, **(info_of(o) if o else {})})

    if want("quad"):
        for solver in ("greedy", "flow"):
            r, st, msg, new, sec = run_box(ico, "quad", quad_faces=200, quad_solver=solver)
            o = new[0] if new else None
            ok = o is not None and o.name == f"ico_quad_{len(o.data.polygons)}f" and "% quads" in o["fymesher_result_line"]
            info = {"msg": msg, "s": sec, **(info_of(o) if o else {})}
            if solver == "flow" and o is not None:
                ok = ok and '"integer_solver":"flow"' in o["fymesher_cmd"]
            check(f"box_quad_{solver}", r == {"FINISHED"} and ok, info)
        qf_cli = os.environ.get("FYM_B4_QUADRIFLOW_CLI")
        if qf_cli and os.environ.get("FYMESHER_QUADRIFLOW"):
            os.environ["FYMESHER_BIN"] = qf_cli
            meshing.clear_caches()
            mesh_panel.check_lines()
            try:
                r, st, msg, new, sec = run_box(ico, "quad", quad_faces=200, quad_solver="quadriflow")
                o = new[0] if new else None
                check("box_quad_quadriflow", r == {"FINISHED"} and o is not None and
                      o.data.polygons and sum(p.loop_total == 4 for p in o.data.polygons) == len(o.data.polygons),
                      {"msg": msg, "s": sec, **(info_of(o) if o else {})})
            finally:
                os.environ["FYMESHER_BIN"] = real_cli
                meshing.clear_caches()
                mesh_panel.check_lines()
        else:
            REPORT["skipped_quadriflow"] = "FYM_B4_QUADRIFLOW_CLI / FYMESHER_QUADRIFLOW not set"
            ico.fymesher_mesh.quad_solver = "quadriflow"
            r, st, msg, new, sec = run_box(ico, "quad")
            check("box_quad_quadriflow_unavailable_is_an_error", r == {"CANCELLED"} and not new and "QuadriFlow" in msg,
                  msg)
        ico.fymesher_mesh.quad_solver = "greedy"

    if want("clean"):
        r, st, msg, new, sec = run_box(monkey, "clean", clean_fill="fair", clean_keep_closed=True)
        o = new[0] if new else None
        check("box_clean", r == {"FINISHED"} and o is not None and len(o.data.uv_layers) >= 1
              and o.name.startswith("Suzanne_clean_"), {"msg": msg, "s": sec, **(info_of(o) if o else {})})

    if want("uv"):
        r, st, msg, new, sec = run_box(monkey, "uv", uv_set="0")
        o = new[0] if new else None
        check("box_uv", r == {"FINISHED"} and o is not None and "fym_uv0" in [u.name for u in o.data.uv_layers],
              {"msg": msg, "s": sec, **(info_of(o) if o else {})})

    if want("consolidate"):
        r, st, msg, new, sec = run_box(ico, "consolidate", cons_variant="SURFACE")
        o = new[0] if new else None
        check("box_consolidate", r == {"FINISHED"} and o is not None and o.name.startswith("ico_consolidated_")
              and "WATERTIGHT" in o["fymesher_result_line"], {"msg": msg, "s": sec, **(info_of(o) if o else {})})

    if want("lod"):
        r, st, msg, new, sec = run_box(monkey, "lod", lod_levels="50,25", lod_route="keep-uv")
        names = sorted(o.name for o in new)
        coll = bpy.data.collections.get("Suzanne_LODs")
        lod1 = bpy.data.objects.get("Suzanne_LOD1")
        lods_json = [json.loads(o["fymesher_lod"]) for o in new if "fymesher_lod" in o]
        check("box_lod", r == {"FINISHED"} and names == ["Suzanne_LOD0", "Suzanne_LOD1", "Suzanne_LOD2"]
              and coll is not None and len(coll.objects) == 3 and lod1 is not None and len(lod1.data.uv_layers) >= 1
              and all(len(bpy.data.objects[f"Suzanne_LOD{j['n']}"].data.polygons) == j["faces"] for j in lods_json)
              and ("target missed" in monkey["fymesher_result_lod"]) == any(j["reached"] is False for j in lods_json),
              {"msg": msg, "s": sec, "names": names, "line": monkey.get("fymesher_result_lod"), "lods": lods_json})

        r, st, msg, new, sec = run_box(ico, "lod", lod_levels="50,25", lod_route="auto")
        lods_json = [json.loads(o["fymesher_lod"]) for o in new if "fymesher_lod" in o]
        check("box_lod_auto_reaches_on_icosphere", r == {"FINISHED"} and sorted(o.name for o in new) == [
            "ico_LOD0", "ico_LOD1", "ico_LOD2"] and [j["faces"] for j in lods_json if j["n"] > 0]
              and all(j["reached"] for j in lods_json if j["n"] > 0) and "WATERTIGHT" in ico["fymesher_result_lod"],
              {"msg": msg, "s": sec, "lods": lods_json})

    if want("router"):
        why = meshing.router_limit_problem()
        if why:  # the mandated `prlimit --as=10 GB` on this Blender: the router (12 GB prlimit) cannot run here
            r, st, msg, new, sec = run_box(ico, "router", router_budget=400, router_purpose="static_prop")
            check("box_router_lower_limit_is_a_clear_error", r == {"CANCELLED"} and not new and msg == why, msg)
            # the import path with a stand-in for route.py's python: writes route.json + routed.glb as route.py does
            # (the real router's command line is run on the real CLI in test_meshing_b4.py)
            os.environ["FYMESHER_PYTHON"], real_py = write_router_standin(OUT / "route_standin.py"), \
                os.environ.get("FYMESHER_PYTHON", "")
            orig = meshing.router_limit_problem
            meshing.router_limit_problem = lambda hard_as=None: ""
            try:
                r, st, msg, new, sec = run_box(ico, "router", router_budget=400, router_purpose="static_prop")
            finally:
                meshing.router_limit_problem = orig
                os.environ["FYMESHER_PYTHON"] = real_py
            label = "box_router_import_standin"
        else:
            r, st, msg, new, sec = run_box(ico, "router", router_budget=400, router_purpose="static_prop")
            label = "box_router"
        o = new[0] if new else None
        check(label, r == {"FINISHED"} and o is not None and o.name.startswith("ico_auto_")
              and o.get("fymesher_router_winner") and o["fymesher_result_line"].startswith(o["fymesher_router_winner"])
              and "WATERTIGHT" in o["fymesher_result_line"], {"msg": msg, "s": sec, **(info_of(o) if o else {})})

    if want("fsearch"):
        r, st, msg, new, sec = run_box(ico, "fsearch", fs_levels="min,300")
        check("box_fsearch", r == {"FINISHED"} and len(new) >= 1 and all(o.name.startswith("ico_fs_") for o in new),
              {"msg": msg, "s": sec, "names": [o.name for o in new], "line": ico.get("fymesher_result_fsearch")})

    # ---- Live: two quick changes -> one result; the running first process killed; replace keeps the transform ---
    if want("live"):
        s = ico.fymesher_mesh
        key = mesh_panel.key_of(ico, "voxel")
        slot = mesh_panel.SCHED.slot(key)
        s.voxel_faces = 2000
        s.live_voxel = True  # schedules a run (debounced)
        deadline = time.monotonic() + 30
        while (slot.job is None) and time.monotonic() < deadline:
            mesh_panel.SCHED.tick()
            time.sleep(0.02)
        first = slot.job
        first_pid, first_dir = (first.pid, first.workdir) if first else (None, None)
        s.voxel_faces = 800  # while the first run is going: it is killed now
        s.voxel_faces = 900  # a second quick change: still one pending run
        killed = first_pid is not None and not alive(first_pid) and not os.path.exists(first_dir)
        mesh_panel.pump(600)
        live_objs = mesh_panel.previous_live_results("ico", "voxel")
        check("live_two_changes_one_result_first_killed",
              killed and len(live_objs) == 1 and abs(len(live_objs[0].data.polygons) - 900) <= 9
              and len(slot.cancelled_jobs) == 1,
              {"first_pid": first_pid, "killed": killed, "live": [info_of(o) for o in live_objs],
               "runs": slot.runs, "cancelled": len(slot.cancelled_jobs)})
        if live_objs:
            live_objs[0].location.x += 5.0
            loc = tuple(live_objs[0].matrix_world.translation)
            s.voxel_faces = 500
            time.sleep(0.7)
            mesh_panel.pump(600)
            live2 = mesh_panel.previous_live_results("ico", "voxel")
            check("live_replace_same_transform", len(live2) == 1 and abs(len(live2[0].data.polygons) - 500) <= 5
                  and all(abs(a - b) < 1e-6 for a, b in zip(loc, live2[0].matrix_world.translation)),
                  {"live": [info_of(o) for o in live2], "loc": loc})
        s.live_voxel = False

        # cancel: no orphan process, no temp dir, no object
        n0 = len(bpy.data.objects)
        activate(ico)
        bpy.ops.fymesher.mesh_run(box="voxel")
        slot = mesh_panel.SCHED.slot(key)
        job = slot.job
        pid, wd = job.pid, job.workdir
        pgid = os.getpgid(pid)
        bpy.ops.fymesher.mesh_cancel(key=key)
        # FYM-B5: Cancel no longer blocks the UI (SIGTERM, then the timer waits for the exit): the group must be
        # gone once the scheduler has driven the cancel to its end, not at the moment the button returns
        mesh_panel.pump(30)
        try:
            os.killpg(pgid, 0)
            group_alive = True
        except ProcessLookupError:
            group_alive = False
        check("cancel_kills_group_removes_dir", not alive(pid) and not group_alive and not os.path.exists(wd)
              and len(bpy.data.objects) == n0 and mesh_panel.SCHED.status(key)[0] == "cancelled",
              {"pid": pid, "group_alive": group_alive, "dir_exists": os.path.exists(wd)})

        # face-count guard
        orig = mesh_panel._pref
        mesh_panel._pref = lambda n, d: 1000 if n == "live_max_faces" else orig(n, d)
        try:
            s.live_voxel = True  # 1,280 faces > 1,000
            st, msg, _ = mesh_panel.SCHED.status(key)
            check("live_face_guard", s.live_voxel is False and st == "error" and "Live off" in msg
                  and not mesh_panel.SCHED.active(), msg)
        finally:
            mesh_panel._pref = orig

    # ---- exit 3: error naming what broke, nothing imported ------------------------------------------------------
    if want("exit3"):
        os.environ["FYMESHER_BIN"] = write_exit3_shim(OUT / "exit3_shim.py")
        try:
            n0 = len(bpy.data.objects)
            r, st, msg, new, sec = run_box(ico, "voxel", voxel_faces=600)
            check("exit3_error_nothing_imported", r == {"CANCELLED"} and not new and len(bpy.data.objects) == n0
                  and "watertight rule broken" in msg and "closed in -> OPEN out (6 boundary edges)" in msg, msg)
        finally:
            os.environ["FYMESHER_BIN"] = real_cli

    # ---- compare helpers ----------------------------------------------------------------------------------------
    activate(ico)
    res = mesh_panel.results_of(ico)
    bpy.ops.fymesher.side_by_side()
    bpy.context.view_layer.update()
    xs = sorted(o.matrix_world.translation.x + 0.0 for o in res)
    check("side_by_side", len(res) >= 2 and all(o.matrix_world.translation.x > 0.5 for o in res)
          and len(set(round(x, 3) for x in xs)) == len(xs), {"n": len(res)})
    bpy.context.scene.fymesher_wire = True
    check("wire_on_results", res and all(o.show_wire for o in res) and not ico.show_wire, None)
    if res:
        activate(res[0])
        bpy.ops.fymesher.select_source()
        check("select_source", bpy.context.view_layer.objects.active == ico, None)

    leftovers = [p.name for p in Path(bpy.app.tempdir or tempfile.gettempdir()).glob("fym_*")]
    check("no_temp_dirs_left", not leftovers, leftovers)
    fymesher_blender.unregister()


try:
    main()
except Exception as exc:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    check("suite_exception", False, repr(exc))
(OUT / "b4_suite_report.json").write_text(json.dumps(REPORT, indent=2, default=str))
failed = [k for k, v in REPORT["checks"].items() if not v["ok"]]
print(f"B4_SUITE RESULT {'PASS' if not failed else 'FAIL'} {len(REPORT['checks'])} checks, failed={failed}")
sys.exit(1 if failed else 0)
