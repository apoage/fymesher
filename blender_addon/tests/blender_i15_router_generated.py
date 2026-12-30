"""Headless Blender check for FYM-I15: the Mesh panel's router box with 'Generated mesh' on (FYM-B5 checkbox) drives
`scripts/router/route.py --consolidate auto` (FYM-R5): on a public generated model whose consolidation signal fires
(arena-triposr-baby-penguin), the route streams progress events, the winner is the consolidation arm and the result
imports. FYM-R6: the box is now a choice Off / Auto / On; 'On' passes `--consolidate on` (the arm always runs: the
'fires' and 'cancel' parts), 'Auto' passes `--consolidate auto` and route.json records the layers rule's verdict
(the 'auto' part; the penguin is one of the rule's misses: 1 cavity, so the arm is NOT added); Cancel from the panel while the consolidation candidate runs leaves the scene untouched, removes the temp dir
and leaves no process behind; with the box off the panel's route.py call has no --consolidate, and the routed mesh +
the exported input are saved so the caller can compare them with main's route.py byte for byte.

Run (the router puts `prlimit --as=12 GB` on its CLI calls, so Blender's HARD address-space limit must be >= 12 GB;
a soft limit of 10 GB still caps Blender itself):
  FYMESHER_BIN=<cli> FYM_I15_OUT=<dir> orch-res run blender -- timeout -s KILL 900 \\
    prlimit --as=10000000000:13000000000 blender -b --factory-startup --python-exit-code 1 \\
    -P blender_addon/tests/blender_i15_router_generated.py
Models (public, read only): $FYM_BENCH (default ~/.cache/fymesher-bench/raw)/arena-triposr-baby-penguin and
kenney-firetruck. FYM_I15_ONLY=fires,auto,cancel,off selects parts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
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
from fymesher_blender import mesh_bridge, mesh_panel, meshing  # noqa: E402

OUT = Path(os.environ.get("FYM_I15_OUT") or tempfile.mkdtemp(prefix="fym_i15_"))
OUT.mkdir(parents=True, exist_ok=True)
BENCH = Path(os.environ.get("FYM_BENCH") or Path.home() / ".cache" / "fymesher-bench" / "raw")
PENGUIN = BENCH / "arena-triposr-baby-penguin" / "a_baby_penguin.glb"
FIRETRUCK = BENCH / "kenney-firetruck" / "firetruck.obj"
CONS_ARM = "generated_consolidate_decimate"
ONLY = set(filter(None, os.environ.get("FYM_I15_ONLY", "").split(",")))
SCHED = mesh_panel.SCHED
REPORT: dict = {"blender": bpy.app.version_string, "checks": {}, "off_runs": []}
ROUTES: list = []  # every router_result() call: out dir, route.json winner, routed mesh sha256 (before the dir goes)

_orig_router_result = meshing.router_result


def _recording_router_result(out_dir):
    r = _orig_router_result(out_dir)
    rec = {"out": str(out_dir), "status": r["status"], "arm": r["arm"], "mesh": r["mesh"]}
    p = Path(out_dir) / "route.json"
    if p.is_file():
        doc = json.loads(p.read_text(encoding="utf-8"))
        rec["consolidate"] = doc.get("consolidate", {}) and {k: doc["consolidate"].get(k)
                                                             for k in ("mode", "fired", "arm", "rule", "verdict")}
        keep = OUT / f"route_{len(ROUTES)}"
        keep.mkdir(exist_ok=True)
        shutil.copy2(p, keep / "route.json")
        if r["mesh"] and os.path.isfile(r["mesh"]):
            rec["routed_sha256"] = hashlib.sha256(Path(r["mesh"]).read_bytes()).hexdigest()
            shutil.copy2(r["mesh"], keep / Path(r["mesh"]).name)
        src = Path(out_dir).parent / "in.obj"
        if src.is_file():
            shutil.copy2(src, keep / "in.obj")
            rec["in_obj"] = str(keep / "in.obj")
        rec["kept"] = str(keep)
    ROUTES.append(rec)
    return r


meshing.router_result = _recording_router_result


def check(name, ok, info=None):
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"I15_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:2000] if info is not None else ''}")


def want(name):
    return not ONLY or name in ONLY


def activate(ob):
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def import_model(path, name):
    before = set(bpy.data.objects)
    if path.suffix == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        bpy.ops.wm.obj_import(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if len(new) > 1:  # several parts: one mesh object, as a user would join them
        activate(new[0])
        for o in new:
            o.select_set(True)
        bpy.ops.object.join()
    ob = new[0]
    ob.name = name
    activate(ob)
    return ob


def scene_state():
    return sorted((o.name, len(o.data.polygons) if o.type == "MESH" else -1) for o in bpy.data.objects)


def procs_with(text):
    """pids whose command line contains `text` (the job's work dir: every route.py / CLI call names a path in it)."""
    hits = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            state = (d / "stat").read_text().rsplit(") ", 1)[1].split()[0]
        except OSError:
            continue
        if text in cmd and state != "Z":
            hits.append((int(d.name), cmd[:200]))
    return hits


def start(ob, **props):
    activate(ob)
    for k, v in props.items():
        setattr(ob.fymesher_mesh, k, v)
    key = mesh_panel.key_of(ob, "router")
    SCHED.run_now(key)
    return key, SCHED.slot(key).job


def drive(key, timeout=800.0, on_tick=None):
    t_end = time.monotonic() + timeout
    views = []
    while SCHED.slot(key).job is not None or SCHED.slot(key).pending_since is not None:
        SCHED.tick()
        v = SCHED.view(key)
        if v is not None:
            views.append(v)
        if on_tick is not None and on_tick(v):
            break
        if time.monotonic() > t_end:
            break
        time.sleep(0.05)
    s = SCHED.slot(key)
    return s.state, s.message, views


def run(ob, **props):
    before = set(bpy.data.objects)
    key, job = start(ob, **props)
    t0 = time.monotonic()
    st, msg, views = drive(key)
    new = [o for o in bpy.data.objects if o not in before]
    return {"state": st, "msg": msg, "views": views, "new": new, "s": round(time.monotonic() - t0, 1), "job": job}


def stages(views):
    out = []
    for v in views:
        t = (v or {}).get("stage")
        if t and (not out or out[-1] != t):
            out.append(t)
    return out


def main():
    fymesher_blender.register()
    cli = mesh_bridge.find_cli()
    root = mesh_panel.commands.repo_root()
    check("setup", bool(cli) and meshing.route_supports_consolidate(root) and not meshing.router_limit_problem()
          and PENGUIN.is_file(), {"cli": cli, "root": str(root), "limit": meshing.router_limit_problem()})
    peng = import_model(PENGUIN, "penguin")
    base = {"router_budget": 5000, "router_purpose": "static_prop", "router_quads": False}

    if want("fires"):
        r = run(peng, router_generated="ON", **base)
        job = r["job"]
        argv = job.argv_run[0] if job is not None else []
        rec = ROUTES[-1] if ROUTES else {}
        o = r["new"][0] if r["new"] else None
        check("generated_on_fires_consolidation_arm",
              r["state"] == "done" and "--consolidate" in argv and argv[argv.index("--consolidate") + 1] == "on"
              and "--progress" in argv and job.fold.events >= 2 and job.fold.finished
              and CONS_ARM in (rec.get("arm") or "") and (rec.get("consolidate") or {}).get("fired") is True
              and o is not None and CONS_ARM in (o.get("fymesher_router_winner") or "") and len(o.data.polygons) > 0,
              {"state": r["state"], "msg": r["msg"][:300], "s": r["s"], "events": job.fold.events if job else 0,
               "stages": stages(r["views"]), "route": rec, "argv_tail": argv[-8:],
               "imported": o.name if o else None, "faces": len(o.data.polygons) if o else None,
               "line": peng.get("fymesher_result_router")})

    if want("auto"):
        n0 = len(ROUTES)
        r = run(peng, router_generated="AUTO", **base)
        argv = r["job"].argv_run[0] if r["job"] is not None else []
        rec = ROUTES[-1] if len(ROUTES) > n0 else {}
        cons = rec.get("consolidate") or {}
        check("generated_auto_passes_consolidate_auto_layers_rule",
              r["state"] == "done" and "--consolidate" in argv and argv[argv.index("--consolidate") + 1] == "auto"
              and cons.get("mode") == "auto" and cons.get("rule") == "layers"
              and cons.get("verdict") in ("fired", "not fired") and len(r["new"]) == 1,
              {"state": r["state"], "msg": r["msg"][:300], "s": r["s"], "route": rec, "argv_tail": argv[-8:]})

    if want("cancel"):
        before_scene = scene_state()
        key, job = start(peng, router_generated="ON", **base)
        wd = str(job.workdir)
        seen = {}

        def at_candidate(v):  # the consolidation recipe run is alive: press Cancel (the button's operator)
            hits = [h for h in procs_with(wd) if CONS_ARM in h[1]]
            if hits:
                seen["hits"] = hits
                seen["stage"] = (v or {}).get("stage")
                return True
            return False

        st0, _, _ = drive(key, timeout=600, on_tick=at_candidate)
        t0 = time.perf_counter()
        if seen:
            bpy.ops.fymesher.mesh_cancel(key=key)
        st, msg, _ = drive(key, timeout=60)
        t_gone = time.perf_counter() - t0
        time.sleep(0.5)
        left = procs_with(wd)
        check("cancel_during_consolidation_candidate",
              bool(seen) and st == "cancelled" and SCHED.slot(key).last_exit == 130 and scene_state() == before_scene
              and not os.path.exists(wd) and not left,
              {"seen": seen, "state": st, "msg": msg[:200], "exit": SCHED.slot(key).last_exit,
               "s_to_gone": round(t_gone, 2), "left": left, "workdir_exists": os.path.exists(wd)})

    if want("off"):
        models = [peng]
        if FIRETRUCK.is_file():
            ft = import_model(FIRETRUCK, "firetruck")
            ft.location = (5.0, 0.0, 0.0)
            models.append(ft)
        for ob in models:
            n0 = len(ROUTES)
            r = run(ob, router_generated="OFF", **base)
            argv = r["job"].argv_run[0] if r["job"] is not None else []
            rec = ROUTES[-1] if len(ROUTES) > n0 else {}
            REPORT["off_runs"].append({"model": ob.name, "argv": argv, "route": rec})
            check(f"generated_off_{ob.name}",
                  r["state"] == "done" and "--consolidate" not in argv and bool(rec.get("routed_sha256"))
                  and (rec.get("consolidate") or {}).get("fired") is False and len(r["new"]) == 1,
                  {"state": r["state"], "msg": r["msg"][:300], "s": r["s"], "route": rec})

    left = [k for k, s in SCHED.slots.items() if s.job is not None]
    check("no_job_left", not left, left)
    fymesher_blender.unregister()
    ok = all(v["ok"] for v in REPORT["checks"].values())
    REPORT["routes"] = ROUTES
    (OUT / "i15_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
    print("I15_SUITE RESULT", "PASS" if ok else "FAIL",
          f"{sum(v['ok'] for v in REPORT['checks'].values())}/{len(REPORT['checks'])}")
    if not ok:
        sys.exit(1)


try:
    main()
except SystemExit:
    raise
except BaseException:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    REPORT["routes"] = ROUTES
    (OUT / "i15_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
    print("I15_SUITE RESULT FAIL (exception)")
    sys.exit(1)
