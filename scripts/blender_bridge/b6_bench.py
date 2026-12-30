"""FYM-B6: per-stage timing + peak RSS of the Blender add-on's mesh bridge, BEFORE (the add-on's paths until B6) or
AFTER (fast_mesh / fast_io), on one synthetic mesh size per Blender process.

  orch-res run blender -- env BLENDER_USER_RESOURCES=$TMPDIR/bu timeout -s KILL 900 prlimit --as=10000000000 \
      blender -b --factory-startup -P scripts/blender_bridge/b6_bench.py -- --faces 1000000 --mode after --out DIR

Mesh: a k x k grid split into 2 k^2 triangles (k = round(sqrt(faces / 2))), with 2 UV maps, a BYTE_COLOR corner colour
(one colour per vertex; --worst-colour: a random colour per corner),
2 materials, sharp + seam edges on one column, custom normals. Writes DIR/b6_<mode>_<faces>.json with, per stage,
seconds and the stage's peak RSS above the RSS before it (VmHWM reset through /proc/self/clear_refs), plus the files
for the CLI-read timing (in.obj / in.ply / in.glb / out.glb) that the caller times with `fymesher info`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

from fymesher_blender import cli_ops, fast_io, fast_mesh, mesh_bridge, operators  # noqa: E402


def _status(key):
    for ln in Path("/proc/self/status").read_text().splitlines():
        if ln.startswith(key + ":"):
            return int(ln.split()[1]) * 1024
    return 0


class Stage:
    def __init__(self, rows, name):
        self.rows, self.name = rows, name

    def __enter__(self):
        try:
            Path("/proc/self/clear_refs").write_text("5")
        except OSError:
            pass
        self.rss0 = _status("VmRSS")
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        dt = time.perf_counter() - self.t0
        self.rows[self.name] = {"s": round(dt, 4), "peak_mb": round((_status("VmHWM") - self.rss0) / 1e6, 1)}
        print(f"B6BENCH {self.name}: {dt:.3f} s")
        return False


def grid(faces):
    k = max(2, int(round((faces / 2) ** 0.5)))
    xs = np.linspace(0, 1, k + 1, dtype=np.float64)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = 0.05 * np.sin(6 * X) * np.cos(5 * Y)
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    a = (i * (k + 1) + j).ravel()
    b, c, d = a + (k + 1), a + (k + 1) + 1, a + 1
    tris = np.stack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 1).reshape(-1, 3).astype(np.int32)
    return pos, tris, k


def build(faces, worst=False):
    pos, tris, k = grid(faces)
    md = fast_io.tri_mesh_data(pos, tris)
    nl = len(md.corner_verts)
    uv = pos[md.corner_verts][:, :2].copy()
    md.attrs.append(fast_io.Attr("UVMap", "CORNER", "FLOAT2", uv))
    md.attrs.append(fast_io.Attr("UV2", "CORNER", "FLOAT2", uv[:, ::-1].copy()))
    rng = np.random.default_rng(1)
    if worst:  # every corner its own random colour: no two corners of a vertex agree (the GLB split's worst case)
        col = np.round(rng.random((nl, 4), dtype=np.float32) * 255) / 255
    else:  # a colour per vertex (painted / baked vertex colour): corners of a vertex agree
        col = np.round(rng.random((len(pos), 4), dtype=np.float32) * 255)[md.corner_verts] / 255
    md.attrs.append(fast_io.Attr("Col", "CORNER", "BYTE_COLOR", col.astype(np.float32)))
    md.attrs.append(fast_io.Attr("material_index", "FACE", "INT", (np.arange(len(tris)) * 2 >= len(tris)).astype(np.int32)))
    me = fast_mesh.new_mesh("bench", md)
    for nm in ("bench_A", "bench_B"):
        me.materials.append(bpy.data.materials.get(nm) or bpy.data.materials.new(nm))
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.attributes[".edge_verts"].data.foreach_get("value", ev)
    ev = ev.reshape(-1, 2)
    col_j = k // 2
    on = ((ev % (k + 1)) == col_j).all(axis=1)
    for nm in ("sharp_edge", "uv_seam"):
        at = me.attributes.new(nm, "BOOLEAN", "EDGE")
        at.data.foreach_set("value", on)
    n = np.zeros((nl, 3), np.float32)
    n[:, 2] = 1
    n[:, 0] = 0.1 * np.sin(md.corner_verts * 0.01)  # smooth (per vertex) custom normals
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    fast_mesh.set_corner_normals(me, n)
    ob = bpy.data.objects.new("bench", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def before(ob, out, rows):
    me = ob.data
    with Stage(rows, "export_obj.mesh_access"):
        me = ob.data
    with Stage(rows, "export_obj.triangulate"):
        me.calc_loop_triangles()
    with Stage(rows, "export_obj.attr_read"):
        v = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", v)
        f = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", f)
    with Stage(rows, "export_obj.file_write"):
        mesh_bridge.write_obj(out / "in.obj", v.reshape(-1, 3).tolist(), f.reshape(-1, 3).tolist())
    with Stage(rows, "export_glb.exporter_total"):
        cli_ops.export_glb(bpy.context, ob, str(out / "in_exporter.glb"))
    with Stage(rows, "import_obj.file_read"):
        vs, fs = mesh_bridge.read_poly_obj(out / "in.obj")
    with Stage(rows, "import_obj.mesh_build"):
        me2 = bpy.data.meshes.new("imp")
        me2.from_pydata([tuple(x) for x in vs], [], [list(x) for x in fs])
        me2.update()
    del vs, fs
    bpy.data.meshes.remove(me2)
    with Stage(rows, "import_glb.importer_total"):
        obs = cli_ops.import_glb(bpy.context, str(out / "in_exporter.glb"), "imp_glb")
    rows["_import_glb_faces"] = len(obs[0].data.polygons)


def after(ob, out, rows):
    with Stage(rows, "export_ply.mesh_access"):
        cm = fast_mesh.source_mesh(ob)
        me = cm.__enter__()
    with Stage(rows, "export_ply.attr_read+triangulate"):
        pos, tris = fast_mesh.tri_arrays(me)
    with Stage(rows, "export_ply.file_write"):
        fast_io.write_ply(out / "in.ply", fast_io.tri_mesh_data(pos, tris), container=False)
    with Stage(rows, "export_objfast.file_write"):
        fast_io.write_obj_fast(out / "in_fast.obj", pos, tris.reshape(-1), np.full(len(tris), 3))
    with Stage(rows, "export_glb.attr_read"):
        g = fast_mesh.glb_mesh(ob, me)
    with Stage(rows, "export_glb.file_write"):
        fast_io.write_glb(out / "in.glb", g)
    del g
    with Stage(rows, "export_container.attr_read"):
        md = fast_mesh.mesh_data(me)
    with Stage(rows, "export_container.file_write"):
        fast_io.write_ply(out / "container.ply", md)
    del md
    cm.__exit__(None, None, None)
    mesh_bridge.write_obj(out / "in.obj", pos.astype(np.float64).tolist(), tris.tolist()) if not (out / "in.obj").exists() else None
    with Stage(rows, "import_obj.file_read"):
        md = fast_io.read_obj_fast(out / "in.obj")
    with Stage(rows, "import_obj.mesh_build"):
        me2 = fast_mesh.new_mesh("imp", md)
    rows["_import_obj_pos_bit_equal"] = bool(np.array_equal(md.positions, pos))
    bpy.data.meshes.remove(me2)
    del md
    fast_io.write_glb(out / "tri_result.glb", fast_io.GlbMesh(pos, tris, np.zeros(len(tris), np.int32)))
    with Stage(rows, "import_triglb.file_read"):  # a triangle result as the CLI's GLB (positions + indices)
        g = fast_io.read_glb_full(out / "tri_result.glb", weld=False, zup=False)
    with Stage(rows, "import_triglb.mesh_build"):
        me4 = fast_mesh.new_mesh("imp_tg", fast_io.tri_mesh_data(g.positions, g.tris))
    bpy.data.meshes.remove(me4)
    del g
    src = out / "in_exporter.glb"
    if not src.exists():
        src = out / "in.glb"
    rows["_import_glb_file"] = src.name
    with Stage(rows, "import_glb.file_read"):
        g = fast_io.read_glb_full(src)
    with Stage(rows, "import_glb.mesh_build+attrs"):
        me3 = fast_mesh.mesh_from_glb("imp_glb", g)
    rows["_import_glb_faces"] = len(me3.polygons)
    with Stage(rows, "import_container.file_read"):
        md = fast_io.read_ply(out / "container.ply")
    with Stage(rows, "import_container.mesh_build+attrs"):
        fast_mesh.new_mesh("imp_c", md)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, required=True)
    ap.add_argument("--mode", choices=("before", "after"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worst-colour", action="store_true", help="a random colour per corner (GLB split worst case)")
    a = ap.parse_args(argv)
    out = a.out / (str(a.faces) + ("_worst" if a.worst_colour else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows: dict = {}
    res = {"faces_asked": a.faces, "mode": a.mode, "worst_colour": a.worst_colour, "blender": bpy.app.version_string, "rows": rows}
    try:
        with Stage(rows, "build_synthetic"):
            ob = build(a.faces, a.worst_colour)
        res["faces"] = len(ob.data.polygons)
        res["vertices"] = len(ob.data.vertices)
        (before if a.mode == "before" else after)(ob, out, rows)
        res["ok"] = True
    except MemoryError as exc:
        res["ok"] = False
        res["error"] = f"MemoryError: {exc}"
    res["process_peak_mb"] = round(_status("VmHWM") / 1e6, 1)
    res["sizes_mb"] = {p.name: round(p.stat().st_size / 1e6, 1) for p in out.iterdir() if p.is_file()}
    (a.out / f"b6_{a.mode}_{a.faces}{'_worst' if a.worst_colour else ''}.json").write_text(json.dumps(res, indent=1))
    print("B6BENCH DONE", json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main()
