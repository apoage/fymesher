"""Blender headless FBX -> per-LOD GLB (the fallback of export_lods.py when the engine's glTF export is unavailable).

Run (one Blender at a time):
  orch-res run blender -- blender -b --factory-startup --python scripts/bench/ue/fbx_to_glb.py -- JOBS.json REPORT.json
JOBS.json: [{"id": ..., "src": "/abs/x.fbx", "out_dir": "/abs/<pack>/<slug>"}, ...]
Per job (fresh empty scene): import the FBX, group mesh objects by LOD (object name suffix _LOD<n>, or the child order
of an FBX LodGroup empty; no LOD marker = lod0), skip Unreal collision hulls (UCX_/UBX_/USP_/UCP_), and write
<out_dir>/lod<n>.glb: all objects of that LOD joined in world space, normals + every UV layer (TEXCOORD_0 = UV0,
TEXCOORD_1 = lightmap UV when present), no materials, no images, no animation.
The glTF exporter triangulates: quads / n-gons are split by Blender, NOT by the asset author, so the report records the
polygon counts BEFORE triangulation (quads, ngons) and the triangle count after (tris).
Units: Blender's FBX importer converts to metres; glTF is Y-up (the exporter's default conversion).
Paths are taken as given; nothing is written next to the source.
"""

import json
import re
import sys
import traceback
from pathlib import Path

import bpy

COLLISION_PREFIXES = ("UCX_", "UBX_", "USP_", "UCP_")
LOD_RE = re.compile(r"_LOD(\d+)$", re.IGNORECASE)


def lod_of(obj) -> int:
    m = LOD_RE.search(obj.name.split(".")[0])
    if m:
        return int(m.group(1))
    p = obj.parent
    if p is not None and p.type == "EMPTY" and "lodgroup" in (p.get("fbx_type", "") + p.name).lower():
        kids = sorted(p.children, key=lambda o: o.name)
        return kids.index(obj)
    return 0


def poly_stats(objs) -> dict:
    v = f = tris = quads = ngons = 0
    uv_layers = set()
    for o in objs:
        me = o.data
        v += len(me.vertices)
        f += len(me.polygons)
        for p in me.polygons:
            n = p.loop_total
            tris += n - 2
            quads += n == 4
            ngons += n > 4
        uv_layers.add(len(me.uv_layers))
    return {"objects": len(objs), "verts": v, "polys": f, "tris": tris, "quads": quads, "ngons": ngons,
            "uv_layers": sorted(uv_layers)}


def one(job: dict) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = Path(job["src"])
    out_dir = Path(job["out_dir"])
    rec = {"id": job["id"], "src": str(src), "blender": bpy.app.version_string, "lods": {}, "collision_skipped": []}
    bpy.ops.import_scene.fbx(filepath=str(src))
    meshes = []
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        if o.name.upper().startswith(COLLISION_PREFIXES):
            rec["collision_skipped"].append(o.name)
            continue
        meshes.append(o)
    by_lod: dict[int, list] = {}
    for o in meshes:
        by_lod.setdefault(lod_of(o), []).append(o)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lod, objs in sorted(by_lod.items()):
        st = poly_stats(objs)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        path = out_dir / f"lod{lod}.glb"
        bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                                  export_apply=True, export_normals=True, export_texcoords=True,
                                  export_materials="NONE", export_image_format="NONE", export_animations=False,
                                  export_skins=False, export_morph=False, export_cameras=False,
                                  export_lights=False, export_extras=False)
        st["path"] = str(path)
        st["names"] = [o.name for o in objs]
        rec["lods"][str(lod)] = st
    return rec


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    jobs = json.loads(Path(argv[0]).read_text())
    report = []
    for job in jobs:
        try:
            report.append(one(job))
        except Exception as e:  # noqa: BLE001 - every failure is reported per job
            report.append({"id": job["id"], "src": job["src"], "error": f"{type(e).__name__}: {e}",
                           "trace": traceback.format_exc()[-2000:]})
    Path(argv[1]).write_text(json.dumps(report, indent=1))


main()
