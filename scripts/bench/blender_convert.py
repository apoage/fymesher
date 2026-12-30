"""Blender headless converter for benchmark models fymesher cannot read (USD, FBX, DAE, ...): COPIES only.

Run:
  orch-res run blender -- blender -b --factory-startup --python scripts/bench/blender_convert.py -- JOBS.json REPORT.json
JOBS.json: [{"id": ..., "src": "/path/model.usdc", "out_dir": "/dest/converted"}, ...]
Per job (fresh empty scene each time) it imports the file, records what is in it BEFORE any triangulation, and writes
  <out_dir>/<id>.obj       polygons kept as they are (quads / n-gons not triangulated; glTF cannot hold quads, so the
                           untriangulated copy is an OBJ), modifiers applied, UVs kept, no materials
  <out_dir>/<id>_tri.glb   triangulated GLB (the glTF exporter triangulates), no materials / images
REPORT.json: one entry per job: importer, Blender version, objects (name, type, verts, faces, tris, quads, ngons,
UV layers, UV islands), totals, quad share, feature edges (dihedral angle >= 30 deg: count, share of edges, share of
edge length), edges marked sharp, LOD-like object names, Unreal collision hulls (UCX_ etc.: reported, NOT exported), export
paths, or the error text.
Outputs are validated by fetch_models.blender_job_outputs (FYM-B0r): the job id must be a plain name, out_dir may not
lie in a git work tree, on a mounted drive (/run/media, /media, /mnt; except FYMESHER_ALLOWED_DRIVES) or under the source's directory, and the output
paths must resolve (symlinks included) inside out_dir. A job that fails the check is reported as an error and nothing
is written for it. REPORT.json gets the same directory checks (against every job's source directory). Nothing is
written next to the source.
"""

import json
import math
import sys
import time
import traceback
from pathlib import Path

import bmesh
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_models as fm  # noqa: E402 - stdlib only: the path-safety helpers

UV_ISLAND_FACE_LIMIT = 2_000_000
SHARP_DEG = 30.0
COLLISION_PREFIXES = ("UCX_", "UBX_", "USP_", "UCP_")


def importer(src: Path):
    ext = src.suffix.lower()
    if ext in (".usd", ".usdc", ".usda", ".usdz"):
        return "wm.usd_import", lambda: bpy.ops.wm.usd_import(filepath=str(src))
    if ext == ".fbx":
        return "import_scene.fbx", lambda: bpy.ops.import_scene.fbx(filepath=str(src))
    if ext == ".dae":
        if not hasattr(bpy.ops.wm, "collada_import") or not bpy.ops.wm.collada_import.poll():
            raise RuntimeError(f"no COLLADA importer in Blender {bpy.app.version_string} (removed in 5.0)")
        return "wm.collada_import", lambda: bpy.ops.wm.collada_import(filepath=str(src))
    if ext == ".obj":
        return "wm.obj_import", lambda: bpy.ops.wm.obj_import(filepath=str(src))
    if ext in (".glb", ".gltf"):
        return "import_scene.gltf", lambda: bpy.ops.import_scene.gltf(filepath=str(src))
    if ext == ".ply":
        return "wm.ply_import", lambda: bpy.ops.wm.ply_import(filepath=str(src))
    if ext == ".stl":
        return "wm.stl_import", lambda: bpy.ops.wm.stl_import(filepath=str(src))
    raise RuntimeError(f"no importer for {ext}")


def uv_islands(bm) -> int | None:
    uv = bm.loops.layers.uv.active
    if uv is None:
        return None
    if len(bm.faces) > UV_ISLAND_FACE_LIMIT:
        return None
    parent = list(range(len(bm.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bm.faces.index_update()
    for e in bm.edges:
        lf = e.link_loops
        if len(lf) != 2:
            continue
        a, b = lf
        # loops of the two faces at the edge's two vertices must carry the same UVs
        a0, a1 = a, a.link_loop_next
        b0, b1 = b.link_loop_next, b  # opposite winding
        if a0.vert != b0.vert:
            b0, b1 = b, b.link_loop_next
        same = ((a0[uv].uv - b0[uv].uv).length < 1e-6 and (a1[uv].uv - b1[uv].uv).length < 1e-6)
        if same:
            ra, rb = find(a.face.index), find(b.face.index)
            if ra != rb:
                parent[ra] = rb
    return len({find(i) for i in range(len(bm.faces))})


def mesh_stats(obj) -> dict:
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(obj.matrix_world)
    n = [len(f.verts) for f in bm.faces]
    tris = sum(1 for k in n if k == 3)
    quads = sum(1 for k in n if k == 4)
    ngons = len(n) - tris - quads
    sharp = 0
    sharp_len = total_len = 0.0
    for e in bm.edges:
        ln = e.calc_length()
        total_len += ln
        if len(e.link_faces) == 2:
            ang = e.calc_face_angle(0.0)
            if math.degrees(ang) >= SHARP_DEG:
                sharp += 1
                sharp_len += ln
    marked = sum(1 for e in me.edges if getattr(e, "use_edge_sharp", False))
    out = {"name": obj.name, "verts": len(bm.verts), "faces": len(bm.faces), "tris": tris, "quads": quads,
           "ngons": ngons, "tris_after_triangulation": sum(k - 2 for k in n), "edges": len(bm.edges),
           "uv_layers": len(me.uv_layers), "uv_islands": uv_islands(bm), "feature_edges_30deg": sharp,
           "feature_edge_length_share": (sharp_len / total_len) if total_len else 0.0,
           "marked_sharp_edges": marked, "area": sum(f.calc_area() for f in bm.faces)}
    bm.free()
    return out


def run_job(job: dict) -> dict:
    t0 = time.time()
    src = Path(job["src"])
    obj_path, glb_path = fm.blender_job_outputs(job)  # raises fm.FetchError ("unsafe ...") before any import
    rep = {"id": job["id"], "src": str(src), "blender": bpy.app.version_string}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    name, fn = importer(src)
    rep["importer"] = name
    fn()
    objs = [o for o in bpy.context.scene.objects]
    rep["object_types"] = sorted({o.type for o in objs})
    meshes = [o for o in objs if o.type == "MESH"]
    # Unreal collision hulls (UCX_/UBX_/USP_/UCP_ prefixes) are not render geometry: reported, then removed from
    # the scene before export so the copies hold only the visual mesh
    coll = [o for o in meshes if o.name.upper().startswith(COLLISION_PREFIXES)]
    rep["collision_objects"] = [mesh_stats(o) for o in coll]
    for o in coll:
        bpy.data.objects.remove(o, do_unlink=True)
    meshes = [o for o in meshes if o not in coll]
    rep["objects"] = [mesh_stats(o) for o in meshes]
    if not meshes:
        raise RuntimeError(f"no mesh in the file (objects: {[o.name + ':' + o.type for o in objs][:20]})")
    tot = {k: sum(o[k] for o in rep["objects"]) for k in ("verts", "faces", "tris", "quads", "ngons", "edges",
                                                         "tris_after_triangulation", "feature_edges_30deg",
                                                         "marked_sharp_edges")}
    tot["quad_share"] = tot["quads"] / tot["faces"] if tot["faces"] else 0.0
    tot["feature_edge_share"] = tot["feature_edges_30deg"] / tot["edges"] if tot["edges"] else 0.0
    isl = [o["uv_islands"] for o in rep["objects"]]
    tot["uv_islands"] = sum(isl) if all(i is not None for i in isl) else None
    rep["totals"] = tot
    rep["mesh_objects"] = len(meshes)
    rep["lod_like_names"] = [o.name for o in meshes if "lod" in o.name.lower()]
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.wm.obj_export(filepath=str(obj_path), export_selected_objects=False, apply_modifiers=True,
                          export_triangulated_mesh=False, export_materials=False, export_uv=True,
                          export_normals=False)
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", export_apply=True,
                              export_materials="NONE", export_texcoords=True, export_normals=False)
    rep["exports"] = {"obj_polygons": str(obj_path), "glb_triangulated": str(glb_path)}
    rep["seconds"] = round(time.time() - t0, 2)
    return rep


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        print("usage: blender -b --factory-startup --python blender_convert.py -- JOBS.json REPORT.json",
              file=sys.stderr)
        sys.exit(2)
    jobs = json.loads(Path(argv[0]).read_text())
    report = Path(argv[1])
    try:
        rdir = fm.check_dest(report.parent, [Path(j["src"]).expanduser().resolve().parent for j in jobs],
                             "REPORT.json directory")
        report = fm.safe_target(rdir, report.name)
    except fm.FetchError as e:
        print(f"blender_convert: {e}", file=sys.stderr)
        sys.exit(2)
    reports = []
    for job in jobs:
        try:
            reports.append(run_job(job))
            print(f"blender_convert: ok {job['id']}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
            reports.append({"id": job["id"], "src": job["src"], "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc(limit=3)})
            print(f"blender_convert: FAILED {job['id']}: {e}", file=sys.stderr)
    report.write_text(json.dumps(reports, indent=1))
    sys.exit(0)


main()
