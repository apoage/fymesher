"""Headless Blender suite for FYM-B5 (the Mesh panel on big meshes): progress stream through each operator, Cancel
mid-run (exit 130, scene unchanged, no temp left, no orphan pid), a stalled reader, the per-tick UI cost, Diagnose with
its defect overlay, End closed, the pre-pass switch and its refusals, Generated mesh, Mesh from FILE + Import result
reduced, and the export time of an object at 0.1 / 0.4 M faces. Run via pytest (`-m blender`, test_blender_b5.py) or:
  FYMESHER_BIN=<cli with diagnose> FYM_B5_TEST_OUT=<dir> orch-res run blender -- timeout -s KILL 900 \\
    prlimit --as=10000000000 blender -b --factory-startup --python-exit-code 1 -P blender_addon/tests/blender_b5_suite.py

Models: Blender primitives (synthetic) and, when present, the public Stanford bunny (69,451 faces) and armadillo
(345,944 faces) from $FYM_BENCH (default ~/.cache/fymesher-bench/raw), read only. Background Blender has no event
loop: jobs are driven by `mesh_panel.pump()` / `SCHED.tick()`, the same calls the GUI timer makes every 0.1 s.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import live, mesh_bridge, mesh_panel, meshing  # noqa: E402

OUT = Path(os.environ.get("FYM_B5_TEST_OUT") or tempfile.mkdtemp(prefix="fym_b5_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
BENCH = Path(os.environ.get("FYM_BENCH") or Path.home() / ".cache" / "fymesher-bench" / "raw")
BUNNY = BENCH / "stanford-bunny" / "bun_zipper.ply"
ARMADILLO = BENCH / "stanford-armadillo" / "Armadillo.ply"
REPORT: dict = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "checks": {}, "export": []}
ONLY = set(filter(None, os.environ.get("FYM_B5_ONLY", "").split(",")))
SCHED = mesh_panel.SCHED


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"B5_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:1500] if info is not None else ''}")


def want(name):
    return not ONLY or name in ONLY


def activate(ob) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(") ", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def import_ply(path, name):
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=str(path))
    ob = [o for o in bpy.data.objects if o not in before][0]
    ob.name = name
    activate(ob)
    return ob


def ico(name, subdiv, loc=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob


def scene_state():
    return sorted((o.name, len(o.data.polygons) if o.type == "MESH" else -1) for o in bpy.data.objects)


def temp_dirs():
    root = bpy.app.tempdir or tempfile.gettempdir()
    return sorted(p.name for p in Path(root).glob("fym_*"))


def start(ob, box, **props):
    """Start a box without waiting (the button), return its key and job."""
    activate(ob)
    for k, v in props.items():
        setattr(ob.fymesher_mesh, k, v)
    key = mesh_panel.key_of(ob, box)
    SCHED.run_now(key)
    return key, SCHED.slot(key).job


def drive(key, timeout=600.0, sleep=0.05, on_tick=None):
    """Tick until the key's slot is idle; returns (state, message, views seen)."""
    t_end = time.monotonic() + timeout
    views = []
    while SCHED.slot(key).job is not None or SCHED.slot(key).pending_since is not None:
        SCHED.tick()
        v = SCHED.view(key)
        if v is not None:
            views.append(v)
        if on_tick is not None:
            on_tick(v)
        if time.monotonic() > t_end:
            break
        time.sleep(sleep)
    s = SCHED.slot(key)
    return s.state, s.message, views


def run(ob, box, **props):
    before = set(bpy.data.objects)
    key, job = start(ob, box, **props)
    t0 = time.monotonic()
    st, msg, views = drive(key)
    new = [o for o in bpy.data.objects if o not in before]
    return {"state": st, "msg": msg, "views": views, "new": new, "s": round(time.monotonic() - t0, 2), "job": job}


def summary(r):
    v = r["views"]
    return {"state": r["state"], "msg": r["msg"][:300], "s": r["s"], "views": len(v),
            "texts": [x["text"] for x in v[:: max(1, len(v) // 6)]][:8], "new": [o.name for o in r["new"]]}


def export_times():
    """Export an object to the CLI's input (OBJ: geometry boxes; GLB: attribute boxes) at ~0.1 and ~0.4 M faces."""
    rows = []
    for subdiv, label in ((7, "0.08M"), (8, "0.33M")):  # Blender icosphere: 20 * 4^(n-1) faces: 81,920 / 327,680
        ob = ico(f"exp_{label}", subdiv, loc=(20.0, 0.0, 0.0))
        d = tempfile.mkdtemp(prefix="fym_exp_", dir=str(OUT))
        for kind in ("obj", "glb"):
            t0 = time.perf_counter()
            if kind == "obj":
                mesh_panel._write_obj(ob, os.path.join(d, "in.obj"))
            else:
                mesh_panel._export_glb(ob, os.path.join(d, "in.glb"))
            rows.append({"kind": kind, "faces": len(ob.data.polygons), "seconds": round(time.perf_counter() - t0, 3),
                         "bytes": os.path.getsize(os.path.join(d, f"in.{kind}"))})
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(me)
    if ARMADILLO.is_file():  # a real scan at 0.35 M faces
        ob = import_ply(ARMADILLO, "exp_armadillo")
        d = tempfile.mkdtemp(prefix="fym_exp_", dir=str(OUT))
        for kind in ("obj", "glb"):
            t0 = time.perf_counter()
            if kind == "obj":
                mesh_panel._write_obj(ob, os.path.join(d, "in.obj"))
            else:
                mesh_panel._export_glb(ob, os.path.join(d, "in.glb"))
            rows.append({"kind": kind, "faces": len(ob.data.polygons), "seconds": round(time.perf_counter() - t0, 3),
                         "bytes": os.path.getsize(os.path.join(d, f"in.{kind}")), "model": "armadillo"})
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(me)
    fits = {}
    for kind in ("obj", "glb"):
        pts = [(r["faces"], r["seconds"]) for r in rows if r["kind"] == kind and "model" not in r]
        a, b = meshing.export_fit(pts)
        fits[kind] = {"a_s": round(a, 4), "s_per_Mface": round(b * 1e6, 3),
                      "at_17M_s_extrapolated": round(a + b * 17e6, 1), "at_50M_s_extrapolated": round(a + b * 50e6, 1)}
    return rows, fits


def main() -> None:
    fymesher_blender.register()
    cli = mesh_bridge.find_cli()
    caps = meshing.cli_capabilities(cli, refresh=True)
    has_diag = meshing.cli_has_flag(cli, "diagnose", "--mark")
    check("cli", bool(caps.get("ok")) and has_diag, {"cli": cli, "version": caps.get("version"), "diagnose": has_diag})

    small = ico("ball", 4)  # 5,120 faces, closed
    bunny = import_ply(BUNNY, "bunny") if BUNNY.is_file() else None
    if bunny is not None:
        bunny.location = (3.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # ---- progress through each operator (small public / synthetic models) -----------------------------------------
    if want("progress"):
        for box, ob, props in (("decimate", small, {"dec_use_ratio": False, "dec_target": 1000, "dec_keep_uvs": False}),
                               ("decimate", small, {"dec_use_ratio": True, "dec_ratio": 0.5, "dec_keep_uvs": True}),
                               ("voxel", small, {"voxel_faces": 2000}),
                               ("quad", small, {"quad_faces": 500, "quad_solver": "greedy"}),
                               ("uv", small, {}),
                               ("clean", bunny or small, {"clean_fill": "fair", "clean_close": True})):
            r = run(ob, box, **props)
            seen = r["job"].fold.events if r["job"] is not None else 0
            argv = r["job"].argv_run[0] if r["job"] is not None else []
            ok = (r["state"] == "done" and len(r["new"]) == 1 and seen >= 2 and "--progress" in argv
                  and r["job"].fold.finished and r["job"].fold.exit_code in (0, 3))
            extra = {}
            if box == "clean":
                o = r["new"][0] if r["new"] else None
                extra = {"line": o.get("fymesher_result_line") if o else None, "cmd": o.get("fymesher_cmd", "")[:300]
                         if o else None}
                ok = ok and o is not None and "WATERTIGHT" in o["fymesher_result_line"]
            name = f"progress_{box}" + ("_keepuv" if props.get("dec_keep_uvs") else "")
            check(name, ok, {**summary(r), "events": seen, **extra})
        # LOD chain + router (wrapper scripts with their own --progress), when the checkout's python works
        py = mesh_bridge.find_spike_python()
        if py and meshing.script_status(meshing.MAKE_LODS)[0]:
            r = run(small, "lod", lod_levels="50,10", lod_route="auto")
            check("progress_lod_wrapper", r["state"] == "done" and r["job"].fold.events >= 2 and r["job"].fold.finished,
                  {**summary(r), "events": r["job"].fold.events, "cmd0": r["job"].argv_run[0][:3]})

    # ---- pre-pass switch, refusals, generated ---------------------------------------------------------------------
    if want("prepass"):
        r = run(small, "decimate", dec_use_ratio=False, dec_target=1000, dec_keep_uvs=True, decimate_prepass="on")
        check("prepass_keep_uv_refused", r["state"] == "error" and "positions only" in r["msg"] and not r["new"],
              summary(r))
        r = run(small, "decimate", dec_use_ratio=False, dec_target=1000, dec_keep_uvs=False, decimate_prepass="on")
        argv = r["job"].argv_run[0] if r["job"] else []
        check("prepass_decimate_on_runs", r["state"] == "done" and "--prepass" in argv and len(r["new"]) == 1,
              {**summary(r), "argv_tail": argv[-6:]})
        small.fymesher_mesh.decimate_prepass = "off"
        quad_has = meshing.cli_has_flag(cli, "quad", "--prepass")
        r = run(small, "quad", quad_faces=300, quad_prepass="auto")
        check("prepass_quad_follows_the_cli", (r["state"] == "done") if quad_has else
              (r["state"] == "error" and "no --prepass" in r["msg"]), {**summary(r), "cli_has": quad_has})
        small.fymesher_mesh.quad_prepass = "off"
        root = mesh_panel.commands.repo_root()
        sup = meshing.route_supports_consolidate(root)
        r = run(small, "router", router_budget=500, router_generated="AUTO")
        limit = meshing.router_limit_problem()  # Blender under prlimit: the router refuses before the checkbox
        try:
            meshing.router_cmd("py", root, cli, "in.obj", "out", budget=500, generated=True)
            direct = "accepted"
        except ValueError as exc:
            direct = str(exc)
        check("generated_needs_route_consolidate",
              (sup and direct == "accepted") or (not sup and "--consolidate" in direct and r["state"] == "error"
                                                 and ("--consolidate" in r["msg"] or (limit and limit in r["msg"]))),
              {**summary(r), "route_has_consolidate": sup, "direct": direct, "limit": limit})
        small.fymesher_mesh.router_generated = "OFF"

    # ---- diagnose + overlay ----------------------------------------------------------------------------------------
    if want("diagnose") and bunny is not None:
        r = run(bunny, "diagnose")
        summ = json.loads(bunny.get("fymesher_diagnose", "{}") or "{}")
        objs = mesh_panel.defect_objects("bunny")
        cls = sorted(o["fymesher_defect_class"] for o in objs if o.get("fymesher_defect_class"))
        want_cls = sorted(summ.get("mark", {}).get("faces_per_class", {}))
        faces_ok = all(o["fymesher_defect_faces"] == summ["mark"]["faces_per_class"][o["fymesher_defect_class"]]
                       for o in objs if o.get("fymesher_defect_class") not in (None, "ring"))
        parent = bpy.data.objects.get("bunny_defects")
        check("diagnose_overlay", r["state"] == "done" and summ.get("watertight") is False
              and cls == sorted(want_cls + ["ring"]) and len(objs) == len(cls) + 1 and parent is not None
              and all(o.parent is parent for o in objs if o is not parent) and faces_ok,
              {**summary(r), "classes": cls, "objects": len(objs), "lines": summ.get("lines", [])[:5]})
        # toggles per class
        o = [x for x in objs if x.get("fymesher_defect_class") == "boundary"]
        if o:
            o[0].hide_viewport = True
        check("diagnose_toggle", bool(o) and o[0].hide_viewport, None)
        r2 = run(bunny, "diagnose")  # a second run replaces the overlay, never stacks it
        check("diagnose_rerun_replaces", len(mesh_panel.defect_objects("bunny")) == len(objs), summary(r2))
        r3 = run(small, "diagnose")
        s3 = json.loads(small.get("fymesher_diagnose", "{}"))
        check("diagnose_closed_mesh", r3["state"] == "done" and s3.get("watertight") is True
              and not [x for x in mesh_panel.defect_objects("ball") if x.get("fymesher_defect_class")],
              {**summary(r3), "lines": s3.get("lines")})

    # ---- cancel mid-run ----------------------------------------------------------------------------------------------
    if want("cancel") and ARMADILLO.is_file():
        arm = import_ply(ARMADILLO, "arm")
        arm.location = (-3.0, 0.0, 0.0)
        before_scene, before_tmp = scene_state(), temp_dirs()
        key, job = start(arm, "clean", clean_fill="fair", clean_close=True)
        pid, wd = job.pid, job.workdir
        t_end = time.monotonic() + 120
        while job.fold.events < 2 and job.poll() is None and time.monotonic() < t_end:  # until the CLI is working
            time.sleep(0.05)
            SCHED.tick()
        stage_at_cancel = job.fold.stage
        t0 = time.perf_counter()
        bpy.ops.fymesher.mesh_cancel(key=key)
        t_button = time.perf_counter() - t0
        st, msg, _ = drive(key, timeout=60)
        t_gone = time.perf_counter() - t0
        check("cancel_mid_run", st == "cancelled" and SCHED.slot(key).last_exit == 130 and "exit 130" in msg
              and scene_state() == before_scene + [] and not os.path.isdir(wd) and temp_dirs() == before_tmp
              and not alive(pid) and t_button < 0.1,
              {"msg": msg, "stage": stage_at_cancel, "button_s": round(t_button, 4), "gone_s": round(t_gone, 3),
               "pid_alive": alive(pid), "dir_left": os.path.isdir(wd), "tmp": temp_dirs()[:5]})
        # the stalled reader: nobody ticks while the CLI runs; it finishes on its own, the next ticks catch up
        key, job = start(arm, "decimate", dec_use_ratio=False, dec_target=20000, dec_keep_uvs=False,
                         decimate_prepass="off")
        rc = job.proc.wait(timeout=600)
        n_before = job.fold.events
        st, msg, views = drive(key)
        check("stalled_reader_catches_up", rc == 0 and n_before == 0 and job.fold.events >= 3 and job.fold.finished
              and st == "done", {"rc": rc, "events": job.fold.events, "msg": msg})
        # the per-tick cost while a job runs (no import in the tick) on a 0.35 M-face job
        SCHED.tick_ms.clear()
        SCHED.finish_ms.clear()
        key, job = start(arm, "decimate", dec_use_ratio=False, dec_target=20000, dec_keep_uvs=False)
        st, msg, views = drive(key, sleep=live.TICK_S)
        tm = sorted(SCHED.tick_ms)
        check("tick_under_100ms", st == "done" and tm and tm[-1] < 100.0,
              {"ticks": len(tm), "max_ms": round(tm[-1], 3) if tm else None,
               "p50_ms": round(tm[len(tm) // 2], 3) if tm else None,
               "finish_ms": [round(x, 1) for x in SCHED.finish_ms], "views": len(views),
               "eta_shown": any(v["eta_s"] is not None for v in views),
               "texts": [v["text"] for v in views[:: max(1, len(views) // 5)]]})
        me = arm.data
        for o in [x for x in bpy.data.objects if x.get("fymesher_source") == "arm"]:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.objects.remove(arm, do_unlink=True)
        bpy.data.meshes.remove(me)

    # ---- Mesh from FILE + Import result reduced ---------------------------------------------------------------------
    if want("file") and ARMADILLO.is_file():
        n_mesh_before = len(bpy.data.meshes)
        r = bpy.ops.fymesher.use_file(filepath=str(ARMADILLO))
        anchor = bpy.context.active_object
        check("use_file_anchor", r == {"FINISHED"} and anchor.type == "EMPTY" and anchor["fymesher_file_faces"] == 345944
              and len(bpy.data.meshes) == n_mesh_before, {"faces": anchor.get("fymesher_file_faces"),
                                                          "how": anchor.get("fymesher_file_faces_how")})
        outdir = OUT / "full_results"
        rr = run(anchor, "decimate", dec_use_ratio=True, dec_ratio=0.5, dec_keep_uvs=False, import_reduced=True,
                 preview_faces=5000, out_dir=str(outdir))
        o = rr["new"][0] if rr["new"] else None
        full = o.get("fymesher_full_result") if o else None
        nfull = meshing.mesh_file_faces(full)[0] if full else None
        check("file_decimate_reduced_import", rr["state"] == "done" and o is not None and len(o.data.polygons) <= 5000
              and full and os.path.isfile(full) and nfull and nfull > 100000 and len(rr["job"].argv_run) == 2
              and rr["job"].argv_run[0][2] == str(ARMADILLO),
              {**summary(rr), "full": full, "full_faces": nfull, "preview_faces": len(o.data.polygons) if o else None,
               "line": o.get("fymesher_result_line") if o else None})
        if o is not None:  # the PLY is imported as is: the preview's bbox sits where Blender's PLY import puts it
            xs = [c[2] for c in o.bound_box]
            check("file_preview_axes", max(xs) - min(xs) > 1.0, {"z_extent": max(xs) - min(xs)})
        rd = run(anchor, "diagnose")
        check("file_diagnose", rd["state"] == "done" and anchor.get("fymesher_diagnose") is not None, summary(rd))

    # ---- export time ---------------------------------------------------------------------------------------------
    if want("export"):
        rows, fits = export_times()
        REPORT["export"] = rows
        REPORT["export_fit"] = fits
        check("export_measured", len(rows) >= 4, {"rows": rows, "fits": fits})

    # ---- teardown: nothing left running ---------------------------------------------------------------------------
    left = [k for k, s in SCHED.slots.items() if s.job is not None]
    check("no_job_left", not left, left)
    fymesher_blender.unregister()
    ok = all(v["ok"] for v in REPORT["checks"].values())
    (OUT / "b5_suite_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
    print("B5_SUITE RESULT", "PASS" if ok else "FAIL", f"{sum(v['ok'] for v in REPORT['checks'].values())}/"
          f"{len(REPORT['checks'])}")
    if not ok:
        sys.exit(1)


try:
    main()
except SystemExit:
    raise
except BaseException:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    (OUT / "b5_suite_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
    print("B5_SUITE RESULT FAIL (exception)")
    sys.exit(1)
