"""Headless Blender check for FYM-K1v (Item 4): every item of the Mesh panel's 'Inner parts' control
(TARGET = 'By target', KEEP = 'Keep', DROP = 'Remove (aggressive)') reaches the CLI / router with the right argument
and produces the expected inner-part result in both the Clean and Auto (router) boxes.

Run under the Blender lease (hard address-space limit >= 12 GB because route.py sets 12 GB on its CLI children):
  orch-res run blender -- env FYMESHER_BIN=<cli> FYMESHER_PYTHON=<python> BLENDER_USER_RESOURCES=$TMPDIR/blender_user \
    timeout -s KILL 900 python -m pytest -m blender -rs blender_addon/tests/test_inner_parts_k1.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import mesh_bridge, mesh_panel, meshing  # noqa: E402

OUT = Path(os.environ.get("FYM_K1V_BLENDER_OUT") or tempfile.mkdtemp(prefix="fym_k1v_bl_"))
OUT.mkdir(parents=True, exist_ok=True)
SCHED = mesh_panel.SCHED
REPORT: dict = {"blender": bpy.app.version_string, "checks": {}}


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"K1V_BL_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:1200] if info is not None else ''}")


def activate(ob) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def make_lamp_bulb() -> tuple[bpy.types.Object, int, int]:
    """Closed UV-sphere shade (r=1.0) enclosing a closed UV-sphere bulb (r=0.3), triangulated into one mesh object."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=(0.0, 0.0, 0.0))
    shade = bpy.context.active_object
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")
    shade_tris = len(shade.data.polygons)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.3, location=(0.0, 0.0, -0.25))
    bulb = bpy.context.active_object
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")
    bulb_tris = len(bulb.data.polygons)

    activate(shade)
    shade.select_set(True)
    bulb.select_set(True)
    bpy.ops.object.join()
    shade.name = "LampWithBulb"
    activate(shade)
    return shade, shade_tris, bulb_tris


def run_box(ob, box: str, **props) -> dict:
    activate(ob)
    for k, v in props.items():
        setattr(ob.fymesher_mesh, k, v)
    before = set(bpy.data.objects)
    key = mesh_panel.key_of(ob, box)
    SCHED.run_now(key)
    job = SCHED.slot(key).job
    t_end = time.monotonic() + 600.0
    while SCHED.slot(key).job is not None or SCHED.slot(key).pending_since is not None:
        SCHED.tick()
        if time.monotonic() > t_end:
            break
        time.sleep(0.05)
    s = SCHED.slot(key)
    new = [o for o in bpy.data.objects if o not in before]
    return {"state": s.state, "msg": s.message, "new": new, "job": job}


def main() -> None:
    fymesher_blender.register()
    cli = mesh_bridge.find_cli()
    root = mesh_panel.commands.repo_root()
    check("setup", bool(cli) and meshing.route_supports_inner_parts(root) and not meshing.router_limit_problem(),
          {"cli": cli, "root": str(root), "limit": meshing.router_limit_problem()})
    lamp, shade_tris, bulb_tris = make_lamp_bulb()

    # 1. Inspect exact prepared CLI command lines and clean recipe JSON for all 3 items across both boxes
    prep_router = {}
    prep_clean = {}
    for item in ("TARGET", "KEEP", "DROP"):
        lamp.fymesher_mesh.inner_parts = item
        lamp.fymesher_mesh.router_purpose = "static_prop"
        lamp.fymesher_mesh.router_budget = 400
        d_r = OUT / f"prep_router_{item}"
        d_r.mkdir(exist_ok=True)
        sr = mesh_panel.prepare(lamp, "router", str(d_r))
        prep_router[item] = sr["cmd"]

        d_c = OUT / f"prep_clean_{item}"
        d_c.mkdir(exist_ok=True)
        sc = mesh_panel.prepare(lamp, "clean", str(d_c))
        rec_doc = json.loads((d_c / "clean.json").read_text(encoding="utf-8"))
        prep_clean[item] = {"cmd": sc["cmd"], "params": rec_doc["steps"][0]["params"]}

    check("prepare_router_all_3_items",
          "--inner-parts" not in prep_router["TARGET"]
          and prep_router["KEEP"][prep_router["KEEP"].index("--inner-parts") + 1] == "keep"
          and prep_router["DROP"][prep_router["DROP"].index("--inner-parts") + 1] == "drop",
          {k: v[-6:] for k, v in prep_router.items()})

    check("prepare_clean_all_3_items",
          "inner_parts" not in prep_clean["TARGET"]["params"]
          and "inner_parts" not in prep_clean["KEEP"]["params"]
          and prep_clean["DROP"]["params"].get("inner_parts") == "drop",
          {k: v["params"] for k, v in prep_clean.items()})

    # 2. Live Clean runs inside Blender: TARGET keeps bulb (shade + bulb tris), DROP removes bulb (shade tris)
    rc_keep = run_box(lamp, "clean", inner_parts="TARGET", clean_fill="minimal", clean_keep_closed=False, clean_close=False)
    ob_ck = rc_keep["new"][0] if rc_keep["new"] else None
    rc_drop = run_box(lamp, "clean", inner_parts="DROP", clean_fill="minimal", clean_keep_closed=False, clean_close=False)
    ob_cd = rc_drop["new"][0] if rc_drop["new"] else None
    check("live_clean_target_keeps_and_drop_removes",
          rc_keep["state"] == "done" and rc_drop["state"] == "done"
          and ob_ck is not None and len(ob_ck.data.polygons) == shade_tris + bulb_tris
          and ob_cd is not None and len(ob_cd.data.polygons) == shade_tris,
          {"shade_tris": shade_tris, "bulb_tris": bulb_tris,
           "target_faces": len(ob_ck.data.polygons) if ob_ck else None,
           "drop_faces": len(ob_cd.data.polygons) if ob_cd else None})

    # 3. Live Router runs inside Blender showing visible difference between TARGET (low_poly drops vs static_prop keeps), KEEP, and DROP
    saved_routes: dict[str, dict] = {}
    orig_rr = meshing.router_result

    def capture_rr(out_dir):
        r = orig_rr(out_dir)
        rp = Path(out_dir) / "route.json"
        if rp.is_file():
            doc = json.loads(rp.read_text(encoding="utf-8"))
            saved_routes["last"] = doc.get("inner_parts") or {}
        return r

    meshing.router_result = capture_rr
    try:
        rr_t_sp = run_box(lamp, "router", inner_parts="TARGET", router_purpose="static_prop", router_budget=350, router_generated="OFF")
        ip_t_sp = dict(saved_routes.get("last") or {})
        rr_t_lp = run_box(lamp, "router", inner_parts="TARGET", router_purpose="low_poly", router_budget=350, router_generated="OFF")
        ip_t_lp = dict(saved_routes.get("last") or {})
        rr_k_lp = run_box(lamp, "router", inner_parts="KEEP", router_purpose="low_poly", router_budget=350, router_generated="OFF")
        ip_k_lp = dict(saved_routes.get("last") or {})
        rr_d_sp = run_box(lamp, "router", inner_parts="DROP", router_purpose="static_prop", router_budget=350, router_generated="OFF")
        ip_d_sp = dict(saved_routes.get("last") or {})
    finally:
        meshing.router_result = orig_rr

    check("live_router_all_3_items_reach_cli_and_act",
          rr_t_sp["state"] == "done" and ip_t_sp.get("policy") == "keep" and ip_t_sp.get("source") == "purpose" and ip_t_sp.get("outcome") == "kept"
          and rr_t_lp["state"] == "done" and ip_t_lp.get("policy") == "drop" and ip_t_lp.get("source") == "purpose"
          and rr_k_lp["state"] == "done" and ip_k_lp.get("policy") == "keep" and ip_k_lp.get("source") == "switch" and ip_k_lp.get("outcome") == "kept"
          and rr_d_sp["state"] == "done" and ip_d_sp.get("policy") == "drop" and ip_d_sp.get("source") == "switch" and ip_d_sp.get("outcome") == "not_checked",
          {"target_static_prop": {k: ip_t_sp.get(k) for k in ("policy", "source", "outcome")},
           "target_low_poly": {k: ip_t_lp.get(k) for k in ("policy", "source", "outcome")},
           "keep_low_poly": {k: ip_k_lp.get(k) for k in ("policy", "source", "outcome")},
           "drop_static_prop": {k: ip_d_sp.get(k) for k in ("policy", "source", "outcome")}})

    fymesher_blender.unregister()
    (OUT / "k1v_blender_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
    ok = all(v["ok"] for v in REPORT["checks"].values())
    print("K1V_BLENDER RESULT", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
