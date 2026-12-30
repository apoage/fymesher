"""Headless Blender extractor for CC0 .blend base-mesh assets -> clean pure-quad OBJs + rig JSON.

Invoked via:
  orch-res run blender -- timeout -s KILL 300 blender -b --factory-startup \
      -P scripts/spikes/template/blender_extract_templates.py -- RAW_DIR OUT_DIR

Extracts:
  - hand_raw.obj: Blender Studio Human Base Meshes v1.4.1 'Hand  - Realistic' (Multires lv1 -> 3,298 pure quads)
  - foot_raw.obj: Blender Studio Human Base Meshes v1.4.1 'Foot - Realistic' (Multires lv1 -> 5,952 pure quads)
  - stylized_head_raw.obj: Blender Studio Human Base Meshes v1.4.1 'GEO-head_stylized' (bottom neck cap opened -> pure quads)
  - quadruped_horse_raw.obj + quadruped_horse_rig.json: OGA riggedHorse.blend 'Plane' (1-level Catmull-Clark -> 14,782 pure quads)
  - animal_head_raw.obj: OGA riggedHorse.blend head+muzzle+ears submesh (1-level Catmull-Clark -> pure quads, open neck)
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import bmesh
import bpy


def _write_bmesh_obj(bm: bmesh.types.BMesh, dst: Path) -> dict[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    nq = sum(1 for f in bm.faces if len(f.verts) == 4)
    nt = sum(1 for f in bm.faces if len(f.verts) == 3)
    no = sum(1 for f in bm.faces if len(f.verts) > 4)
    bnd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    with open(dst, "w", encoding="utf-8") as f:
        for v in bm.verts:
            f.write(f"v {v.co.x:.7f} {v.co.y:.7f} {v.co.z:.7f}\n")
        for fc in bm.faces:
            f.write("f " + " ".join(str(v.index + 1) for v in fc.verts) + "\n")
    return {"verts": len(bm.verts), "quads": nq, "tris": nt, "ngons": no, "bnd": bnd, "nm": nm}


def _keep_largest_component(bm: bmesh.types.BMesh) -> None:
    bm.faces.ensure_lookup_table()
    seen: set[int] = set()
    comps: list[list[bmesh.types.BMFace]] = []
    for f in bm.faces:
        if f.index in seen:
            continue
        comp = []
        dq = deque([f])
        seen.add(f.index)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nb in e.link_faces:
                    if nb.index not in seen:
                        seen.add(nb.index)
                        dq.append(nb)
        comps.append(comp)
    if len(comps) <= 1:
        return
    comps.sort(key=len, reverse=True)
    keep = set(f.index for f in comps[0])
    del_f = [f for f in bm.faces if f.index not in keep]
    bmesh.ops.delete(bm, geom=del_f, context="FACES")
    loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")


def _extract_hbm(hbm_blend: Path, out_dir: Path) -> dict[str, dict[str, int]]:
    bpy.ops.wm.open_mainfile(filepath=str(hbm_blend))
    deps = bpy.context.evaluated_depsgraph_get()
    stats: dict[str, dict[str, int]] = {}

    for obj_name, out_name, use_eval in (
        ("Hand  - Realistic", "hand_raw.obj", True),
        ("Foot - Realistic", "foot_raw.obj", True),
    ):
        ob = bpy.data.objects[obj_name]
        eo = ob.evaluated_get(deps) if use_eval else ob
        me = eo.to_mesh() if use_eval else ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.transform(ob.matrix_world)
        if use_eval:
            eo.to_mesh_clear()
        stats[out_name] = _write_bmesh_obj(bm, out_dir / out_name)
        bm.free()

    # GEO-head_stylized: remove ONLY the flat neck bottom cap containing the 36 tris
    # so the entire head+face+ears+neck is 100% pure manifold quads with a clean open neck loop!
    ob_sh = bpy.data.objects["GEO-head_stylized"]
    bm = bmesh.new()
    bm.from_mesh(ob_sh.data)
    bm.transform(ob_sh.matrix_world)
    zs = [v.co.z for v in bm.verts]
    z_min = min(zs)
    # Delete triangles + any bottom cap faces connected inside the flat neck bottom disk (z < z_min + 0.04)
    # Specifically: seed from all triangle faces (which lie exclusively on the flat bottom cap z in [0.52, 0.547])
    # and expand only to faces whose normal points predominantly downward (nz < -0.55) and z < z_min + 0.045.
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    cap_faces = {f for f in bm.faces if len(f.verts) != 4}
    dq = deque(cap_faces)
    while dq:
        f = dq.popleft()
        for e in f.edges:
            for nb in e.link_faces:
                if nb in cap_faces:
                    continue
                cz = nb.calc_center_median().z
                if cz < z_min + 0.045 and nb.normal.z < -0.55:
                    cap_faces.add(nb)
                    dq.append(nb)
    if cap_faces:
        bmesh.ops.delete(bm, geom=list(cap_faces), context="FACES")
    loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    _keep_largest_component(bm)
    stats["stylized_head_raw.obj"] = _write_bmesh_obj(bm, out_dir / "stylized_head_raw.obj")
    bm.free()
    return stats


def _extract_horse(horse_blend: Path, out_dir: Path) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    bpy.ops.wm.open_mainfile(filepath=str(horse_blend))
    ob = bpy.data.objects["Plane"]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")

    # Save raw armature bone coordinates in world space BEFORE modifying scene
    bones = []
    for b in arm.data.bones:
        bones.append({
            "name": b.name,
            "parent": b.parent.name if b.parent else None,
            "head": [float(c) for c in (arm.matrix_world @ b.head_local)],
            "tail": [float(c) for c in (arm.matrix_world @ b.tail_local)],
        })
    (out_dir / "quadruped_horse_rig.json").write_text(json.dumps({"bones": bones}, indent=2), encoding="utf-8")

    # 1. Full quadruped body: remove ARMATURE modifier (keep rest pose), add 1-level Catmull-Clark SUBSURF
    #    (smooth organic surface + eliminates the 2 tiny ear-tip tris -> 100% pure watertight manifold quads!)
    ob_full = ob.copy()
    ob_full.data = ob.data.copy()
    bpy.context.scene.collection.objects.link(ob_full)
    ob_full.modifiers.clear()
    sub = ob_full.modifiers.new("CC1", type="SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = 1
    sub.render_levels = 1
    deps = bpy.context.evaluated_depsgraph_get()
    eo = ob_full.evaluated_get(deps)
    me = eo.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ob_full.matrix_world)
    eo.to_mesh_clear()
    stats["quadruped_horse_raw.obj"] = _write_bmesh_obj(bm, out_dir / "quadruped_horse_raw.obj")
    bm.free()

    # 2. Animal head (muzzle + eyes + ears + upper neck): extract head faces from base mesh using
    #    vertex groups (Bone.002 + Bone.001_L + Bone.001_R) + clean spatial cut along the upper neck,
    #    then 1-level Catmull-Clark SUBSURF -> 100% pure manifold quads with 1 clean open neck loop!
    vg_names = [vg.name for vg in ob.vertex_groups]
    v_is_head = [False] * len(ob.data.vertices)
    for v in ob.data.vertices:
        w_co = ob.matrix_world @ v.co
        top_g = ""
        if v.groups:
            top_g = vg_names[max(v.groups, key=lambda g: g.weight).group]
        if top_g in ("Bone.002", "Bone.001_L", "Bone.001_R"):
            v_is_head[v.index] = True
        elif w_co.y < -4.7 and w_co.z > 1.35:
            v_is_head[v.index] = True

    bm_h = bmesh.new()
    bm_h.from_mesh(ob.data)
    bm_h.verts.ensure_lookup_table()
    # Keep faces where >= 3 vertices are in head mask (clean edge-loop cut across upper neck)
    del_f = [f for f in bm_h.faces if sum(1 for v in f.verts if v_is_head[v.index]) < 3]
    bmesh.ops.delete(bm_h, geom=del_f, context="FACES")
    loose_v = [v for v in bm_h.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(bm_h, geom=loose_v, context="VERTS")
    _keep_largest_component(bm_h)
    # Remove any isolated 1-face tabs sticking out from the cut boundary (valence-1 boundary faces)
    for _ in range(3):
        tab_f = [f for f in bm_h.faces if sum(1 for e in f.edges if len(e.link_faces) == 1) >= 3]
        if not tab_f:
            break
        bmesh.ops.delete(bm_h, geom=tab_f, context="FACES")
        loose_v = [v for v in bm_h.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm_h, geom=loose_v, context="VERTS")

    me_h = bpy.data.meshes.new("HorseHeadCage")
    bm_h.to_mesh(me_h)
    bm_h.free()
    ob_h = bpy.data.objects.new("HorseHeadCage", me_h)
    ob_h.matrix_world = ob.matrix_world.copy()
    bpy.context.scene.collection.objects.link(ob_h)
    sub_h = ob_h.modifiers.new("CC1", type="SUBSURF")
    sub_h.subdivision_type = "CATMULL_CLARK"
    sub_h.levels = 1
    sub_h.render_levels = 1
    deps = bpy.context.evaluated_depsgraph_get()
    eo_h = ob_h.evaluated_get(deps)
    me_hs = eo_h.to_mesh()
    bm_hs = bmesh.new()
    bm_hs.from_mesh(me_hs)
    bm_hs.transform(ob_h.matrix_world)
    eo_h.to_mesh_clear()
    stats["animal_head_raw.obj"] = _write_bmesh_obj(bm_hs, out_dir / "animal_head_raw.obj")
    bm_hs.free()
    return stats


def main() -> int:
    argv = sys.argv
    if "--" not in argv:
        return 2
    idx = argv.index("--") + 1
    raw_dir = Path(argv[idx])
    out_dir = Path(argv[idx + 1])
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    summary.update(_extract_hbm(raw_dir / "human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend", out_dir))
    summary.update(_extract_horse(raw_dir / "oga/riggedHorse.blend", out_dir))
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
