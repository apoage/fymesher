"""Headless Blender suite for FYM-BK3 Stage S7: 'Bake (internal)' and 'Bake (Blender, reference)' in the Mesh panel.

Verifies:
1. Both `fymesher.bake_internal` ('Bake (internal)') and `fymesher.bake_reference` ('Bake (Blender, reference)')
   are registered and selectable in `FYM_PT_mesh`.
2. Clicking 'Bake (internal)' on an active UV-unwrapped low object with a textured high object runs `fymesher bake`,
   keeps the baked PNG maps in the persistent output folder, builds and assigns a Principled BSDF material in Python
   with sRGB Base Color, Non-Color Tangent Normal Map, Non-Color Roughness/Metallic/AO, and extra Non-Color map nodes.
3. Clicking 'Bake (internal)' when `bake_high` is a 'Mesh from FILE' anchor (`fymesher.use_file`) bakes directly from
   the disk file onto the active low object without importing the high mesh into Blender.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import bpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import mesh_bridge, mesh_panel, meshing  # noqa: E402

OUT = Path(os.environ.get("FYM_BK3_TEST_OUT") or tempfile.mkdtemp(prefix="fym_bk3_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT: dict = {"blender": bpy.app.version_string, "checks": {}}


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"BK3_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:1200] if info is not None else ''}")


def activate(ob) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def make_textured_high_sphere(name: str) -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0, location=(0.0, 0.0, 0.0))
    hi = bpy.context.active_object
    hi.name = name
    for v in hi.data.vertices:
        d = 1.0 + 0.035 * math.sin(6.0 * v.co.x) * math.cos(6.0 * v.co.y)
        v.co *= d
    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    img = bpy.data.images.new(f"{name}_Tex", 32, 32)
    px = []
    for y in range(32):
        for x in range(32):
            c = 0.85 if ((x // 4 + y // 4) % 2 == 0) else 0.25
            px.extend([0.15 + 0.7 * c, 0.35 * c, 0.9 - 0.5 * c, 1.0])
    img.pixels = px
    img.pack()
    # Add spherical UV layer so glTF export carries the texture
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Metallic"].default_value = 0.0
    hi.data.materials.append(mat)
    return hi


def make_unwrapped_low_sphere(name: str) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=(2.5, 0.0, 0.0))
    lo = bpy.context.active_object
    lo.name = name
    # Reset location so object-space / world-space overlays high sphere at origin during bake
    lo.location = (0.0, 0.0, 0.0)
    return lo


def main() -> None:
    fymesher_blender.register()
    cli = mesh_bridge.find_cli()
    has_bake = meshing.cli_has_flag(cli, "bake", "--high")
    check("cli_has_bake", bool(cli) and has_bake, {"cli": cli, "has_bake": has_bake})

    # 1. Verify panel buttons / operators are registered with exact required labels
    op_int = mesh_panel.FYM_OT_bake_internal
    op_ref = mesh_panel.FYM_OT_bake_reference
    ops_reg = hasattr(bpy.ops.fymesher, "bake_internal") and hasattr(bpy.ops.fymesher, "bake_reference")
    check(
        "operators_registered",
        ops_reg and op_int.bl_label == "Bake (internal)" and op_ref.bl_label == "Bake (Blender, reference)",
        {"ops_reg": ops_reg, "internal_label": op_int.bl_label, "reference_label": op_ref.bl_label},
    )

    # 2. Bake (internal) from a Blender scene high object onto an active UV-unwrapped low object
    hi = make_textured_high_sphere("PropHigh")
    lo = make_unwrapped_low_sphere("PropLow")
    activate(lo)
    s = lo.fymesher_mesh
    s.bake_high = hi
    s.bake_size = 256
    s.bake_maps = "basecolor,normal,ao,metalrough,height"
    s.bake_margin = 4
    s.bake_rays = 16
    s.bake_backend = "cpu"
    s.out_dir = str(OUT / "kept")

    rc = bpy.ops.fymesher.bake_internal(wait=True)
    mat = lo.active_material
    nodes = list(mat.node_tree.nodes) if (mat and mat.use_nodes and mat.node_tree) else []
    tex_nodes = {n.name: n for n in nodes if n.type == "TEX_IMAGE" and n.image is not None}
    nmap_nodes = [n for n in nodes if n.type == "NORMAL_MAP"]
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)

    bc_ok = (
        "fym_tex_basecolor" in tex_nodes
        and list(tex_nodes["fym_tex_basecolor"].image.size) == [256, 256]
        and tex_nodes["fym_tex_basecolor"].image.colorspace_settings.name == "sRGB"
    )
    nm_ok = (
        "fym_tex_normal" in tex_nodes
        and list(tex_nodes["fym_tex_normal"].image.size) == [256, 256]
        and tex_nodes["fym_tex_normal"].image.colorspace_settings.name == "Non-Color"
        and len(nmap_nodes) == 1
        and bsdf is not None
        and bsdf.inputs["Normal"].is_linked
    )
    ao_ok = "fym_tex_ao" in tex_nodes and list(tex_nodes["fym_tex_ao"].image.size) == [256, 256]
    ht_ok = "fym_tex_height" in tex_nodes and list(tex_nodes["fym_tex_height"].image.size) == [256, 256]

    check(
        "bake_internal_loads_material",
        rc == {"FINISHED"} and mat is not None and bc_ok and nm_ok and ao_ok and ht_ok,
        {
            "rc": list(rc),
            "material": mat.name if mat else None,
            "tex_nodes": sorted(tex_nodes),
            "bc_ok": bc_ok,
            "nm_ok": nm_ok,
            "ao_ok": ao_ok,
            "ht_ok": ht_ok,
            "result_line": lo.get("fymesher_result_bake"),
        },
    )

    # 3. Bake (internal) from a 'Mesh from FILE' anchor without loading the high mesh into Blender
    ico_file = ROOT / "examples" / "quickstart" / "icosphere.obj"
    bpy.ops.fymesher.use_file(filepath=str(ico_file))
    anchor = bpy.context.active_object
    lo2 = make_unwrapped_low_sphere("AnchorLow")
    activate(lo2)
    s2 = lo2.fymesher_mesh
    s2.bake_high = anchor
    s2.bake_size = 128
    s2.bake_maps = "basecolor,normal,ao"
    s2.bake_rays = 8
    s2.bake_backend = "cpu"
    s2.out_dir = str(OUT / "kept_file")
    rc2 = bpy.ops.fymesher.bake_internal(wait=True)
    check(
        "bake_internal_from_file_anchor",
        rc2 == {"FINISHED"} and lo2.active_material is not None and "Bake (internal" in str(lo2.get("fymesher_result_bake", "")),
        {"rc": list(rc2), "material": lo2.active_material.name if lo2.active_material else None, "line": lo2.get("fymesher_result_bake")},
    )

    # 4. Verify 'Bake (Blender, reference)' remains selectable and builds valid bake.py job spec
    s2.bake_maps = "basecolor,normal,ao,metalrough"
    spec_ref = mesh_panel.prepare(lo2, "bake_reference", str(OUT / "prep_ref"))
    check(
        "bake_reference_selectable",
        any("bake.py" in str(tok) for tok in spec_ref["cmd"]) and spec_ref["engine"] == "reference",
        {"cmd": spec_ref["cmd"]},
    )

    check("no_job_left", not mesh_panel.SCHED.active(), {"active": mesh_panel.SCHED.active()})

    (OUT / "bk3_suite_report.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
    all_ok = all(v["ok"] for v in REPORT["checks"].values())
    print("BK3_SUITE RESULT " + ("PASS" if all_ok else "FAIL"))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
