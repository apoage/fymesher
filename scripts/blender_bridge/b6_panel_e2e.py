"""FYM-B6: end-to-end Mesh-panel run (button -> export -> CLI -> import -> result object) on a synthetic mesh,
with the new bridge or the old one (FYMESHER_LEGACY_BRIDGE=1), one size + one bridge per Blender process:

  orch-res run blender -- env FYMESHER_BIN=<cli> [FYMESHER_LEGACY_BRIDGE=1] BLENDER_USER_RESOURCES=$TMPDIR/bu \
      timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup -P scripts/blender_bridge/b6_panel_e2e.py \
      -- --faces 1000000 --box decimate --keep-uvs 0 --target 100000 --out DIR

Writes DIR/e2e_<bridge>_<box>_<uv>_<faces>.json: total seconds, export / CLI / import seconds (the panel's own
EXPORT_TIMES / IMPORT_TIMES and the job's elapsed time), result faces.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))
sys.path.insert(0, str(ROOT / "scripts" / "blender_bridge"))

import fymesher_blender  # noqa: E402
from fymesher_blender import mesh_panel  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, required=True)
    ap.add_argument("--box", default="decimate")
    ap.add_argument("--keep-uvs", type=int, default=0)
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    fymesher_blender.register()
    import b6_bench  # noqa: F401  (module import runs nothing: main() is guarded below)
    ob = b6_bench.build(a.faces)
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob
    s = ob.fymesher_mesh
    s.dec_use_ratio, s.dec_target, s.dec_keep_uvs = False, a.target, bool(a.keep_uvs)
    before = set(bpy.data.objects)
    key = mesh_panel.key_of(ob, a.box)
    sched = mesh_panel.SCHED
    t0 = time.perf_counter()
    sched.run_now(key)
    t_started = time.perf_counter() - t0
    job = sched.slot(key).job
    t_end = time.monotonic() + 850
    while (sched.slot(key).job is not None or sched.slot(key).pending_since is not None) and time.monotonic() < t_end:
        sched.tick()
        time.sleep(0.01)
    total = time.perf_counter() - t0
    slot = sched.slot(key)
    new = [o for o in bpy.data.objects if o not in before]
    bridge = "old" if mesh_panel.legacy_bridge() else "new"
    res = {"bridge": bridge, "box": a.box, "keep_uvs": bool(a.keep_uvs), "faces_in": len(ob.data.polygons),
           "target": a.target, "state": slot.state, "msg": slot.message[:300], "total_s": round(total, 3),
           "button_s": round(t_started, 3), "job_elapsed_s": round(job.elapsed(), 3) if job else None,
           "export": mesh_panel.EXPORT_TIMES[-1:], "import": mesh_panel.IMPORT_TIMES[-1:],
           "faces_out": len(new[0].data.polygons) if new else None, "blender": bpy.app.version_string}
    p = a.out / f"e2e_{bridge}_{a.box}_uv{int(a.keep_uvs)}_{a.faces}.json"
    p.write_text(json.dumps(res, indent=1, default=str))
    print("B6E2E", json.dumps(res, default=str))


main()
