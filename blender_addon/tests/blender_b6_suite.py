"""Headless Blender suite for FYM-B6 (the fast mesh bridge): lossless round trip Blender -> file -> Blender with no CLI
step on 8 public models + a 2 M synthetic, the attribute-box GLB round trip, modifiers (evaluated vs base mesh),
transforms (local vs world), quads arriving as quads, a per-element-loop detector (line-event counts that must not grow
with the mesh) + a time bound relative to memcpy, the panel using the bridge everywhere (geometry box, attribute box,
Mesh from FILE reduced preview, Diagnose overlay) and the old bridge behind the preference. Run via pytest
(`-m blender`, test_blender_b6.py) or:
  FYMESHER_BIN=<cli> FYM_B6_TEST_OUT=<dir> orch-res run blender -- env BLENDER_USER_RESOURCES=<tmp> \\
    timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup --python-exit-code 1 \\
    -P blender_addon/tests/blender_b6_suite.py
FYM_B6_ONLY=<check-prefix,...> runs a subset. Models are PUBLIC (Khronos glTF samples, Stanford scans) read only from
$FYM_BENCH (default ~/.cache/fymesher-bench/raw); missing ones are reported, not skipped silently.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import fast_io, fast_mesh, mesh_bridge, mesh_panel  # noqa: E402

OUT = Path(os.environ.get("FYM_B6_TEST_OUT") or tempfile.mkdtemp(prefix="fym_b6_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
BENCH = Path(os.environ.get("FYM_BENCH") or Path.home() / ".cache" / "fymesher-bench" / "raw")
MODELS = [
    ("chair_damask_multiUV", "khr-chair-damask/ChairDamaskPurplegold.glb"),
    ("flight_helmet", "khr-flight-helmet/FlightHelmet.gltf"),
    ("toy_car", "khr-toy-car/ToyCar.glb"),
    ("milk_truck", "khr-cesium-milk-truck/CesiumMilkTruck.glb"),
    ("sunglasses", "khr-sunglasses/SunglassesKhronos.glb"),
    ("beautiful_game", "khr-a-beautiful-game/ABeautifulGame.glb"),
    ("bunny", "stanford-bunny/bun_zipper.ply"),
    ("armadillo", "stanford-armadillo/Armadillo.ply"),
]
REPORT: dict = {"blender": bpy.app.version_string, "checks": {}, "exact": [], "timing": {}}
ONLY = [x for x in os.environ.get("FYM_B6_ONLY", "").split(",") if x]
SCHED = mesh_panel.SCHED


def check(name, ok, info=None):
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"B6_TEST {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:1500] if info is not None else ''}")


def want(name):
    return not ONLY or any(name.startswith(p) for p in ONLY)


def activate(ob):
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def remove(ob):
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and getattr(me, "users", 1) == 0:
        bpy.data.meshes.remove(me)


def import_model(rel, name):
    p = BENCH / rel
    before = set(bpy.data.objects)
    if p.suffix == ".ply":
        bpy.ops.wm.ply_import(filepath=str(p))
    else:
        bpy.ops.import_scene.gltf(filepath=str(p))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    others = [o.name for o in new if o.type != "MESH"]
    for o in bpy.context.scene.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    mw = ob.matrix_world.copy()
    ob.parent = None
    ob.matrix_world = mw
    for nm in others:
        o = bpy.data.objects.get(nm)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
    ob.name = name
    return ob


def decorate(ob, seed=1):
    """Add what the bridge must carry if the model lacks it: a BYTE_COLOR corner colour, a FLOAT_COLOR point colour,
    a second UV map, sharp edges + seams on random edges, custom normals (from the importer, else set), a FLOAT
    point attribute."""
    me = ob.data
    rng = np.random.default_rng(seed)
    nl, nv, ne = len(me.loops), len(me.vertices), len(me.edges)
    if "b6_col" not in me.color_attributes:
        c = me.color_attributes.new("b6_col", "BYTE_COLOR", "CORNER")
        c.data.foreach_set("color_srgb", (np.round(rng.random(nl * 4) * 255) / 255).astype(np.float32))
    if "b6_pcol" not in me.color_attributes:
        c = me.color_attributes.new("b6_pcol", "FLOAT_COLOR", "POINT")
        c.data.foreach_set("color", rng.random(nv * 4, dtype=np.float32))
    if len(me.uv_layers) < 2:
        me.uv_layers.new(name="b6_uv2")
        a = me.attributes["b6_uv2"]
        a.data.foreach_set("vector", rng.random(nl * 2, dtype=np.float32))
    for nm in ("sharp_edge", "uv_seam"):
        a = me.attributes.get(nm) or me.attributes.new(nm, "BOOLEAN", "EDGE")
        a.data.foreach_set("value", rng.random(ne) < 0.05)
    if not me.has_custom_normals:
        n = rng.random((nl, 3), dtype=np.float32) - 0.5
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        fast_mesh.set_corner_normals(me, n)
    if "b6_w" not in me.attributes:
        me.attributes.new("b6_w", "FLOAT", "POINT").data.foreach_set("value", rng.random(nv, dtype=np.float32))


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint8)


def compare(md0, md1):
    """Field-by-field bit comparison of two lossless MeshData."""
    bad = []
    for f in ("positions", "corner_verts", "poly_sizes", "edges", "corner_edges"):
        if not np.array_equal(bits(getattr(md0, f)), bits(getattr(md1, f))):
            bad.append(f)
    names0 = [(a.name, a.domain, a.data_type) for a in md0.attrs]
    names1 = [(a.name, a.domain, a.data_type) for a in md1.attrs]
    if sorted(names0) != sorted(names1):
        bad.append(f"attr set {sorted(set(names0) ^ set(names1))}")
    for a in md0.attrs:
        b = md1.attr(a.name)
        if b is not None and not np.array_equal(bits(a.values), bits(b.values)):
            bad.append(a.name)
    if md0.materials != md1.materials:
        bad.append("materials")
    if md0.meta != md1.meta:
        bad.append(f"meta {md0.meta} != {md1.meta}")
    return bad


def corner_normals(me):
    n = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", n)
    return n.reshape(-1, 3)


def roundtrip_container(ob, label):
    me = ob.data
    t0 = time.perf_counter()
    md0 = fast_mesh.mesh_data(me)
    p = OUT / f"rt_{label}.ply"
    fast_io.write_ply(p, md0)
    t_out = time.perf_counter() - t0
    t0 = time.perf_counter()
    md_file = fast_io.read_ply(p)
    me1 = fast_mesh.new_mesh(f"{label}_rt", md_file)
    t_in = time.perf_counter() - t0
    md1 = fast_mesh.mesh_data(me1)
    bad = compare(md0, md1)
    if not np.array_equal(bits(corner_normals(me)), bits(corner_normals(me1))):
        bad.append("corner_normals")
    row = {"model": label, "faces": len(me.polygons), "verts": len(me.vertices), "corners": len(me.loops),
           "quads_ngons": int((md0.poly_sizes > 3).sum()), "materials": len(md0.materials),
           "uv_maps": len(me.uv_layers), "attrs": [a.name for a in md0.attrs], "export_s": round(t_out, 3),
           "import_s": round(t_in, 3), "bad": bad}
    bpy.data.meshes.remove(me1)
    return row


def roundtrip_glb(ob, label):
    """The attribute boxes' file: positions bit-equal (Y-up swap is exact), triangles equal, UVs within 1 - (1 - v)
    (<= 1 ulp at 1.0 = 6e-8), colours / normals bit-equal (float32), materials by name."""
    with fast_mesh.source_mesh(ob, False) as me:
        g0 = fast_mesh.glb_mesh(ob, me, matrix=False)
    p = OUT / f"rt_{label}.glb"
    fast_io.write_glb(p, g0)
    g1 = fast_io.read_glb_full(p, weld=False)
    order = np.argsort(g0.tri_material, kind="stable")  # the writer groups triangles by material
    c0 = (order[:, None] * 3 + np.arange(3)).reshape(-1)
    out = {"pos": bool(np.array_equal(bits(g0.positions[g0.tris][order]), bits(g1.positions[g1.tris]))),
           "mat": bool(np.array_equal(g0.tri_material[order], g1.tri_material)),
           "uv_max_err": max([float(np.abs(a[c0] - b).max()) if len(a) else 0.0 for a, b in zip(g0.uvs, g1.uvs)] or [0.0]),
           "uv_sets": [len(g0.uvs), len(g1.uvs)],
           "col": g0.color is None or bool(np.array_equal(bits(g0.color[c0]), bits(g1.color))),
           "nrm": g0.normals is None or bool(np.array_equal(bits(g0.normals[c0]), bits(g1.normals))),
           "names": [m["name"] for m in g1.materials] == [m["name"] for m in g0.materials]}
    out["ok"] = all(out[k] for k in ("pos", "mat", "col", "nrm", "names")) and out["uv_max_err"] <= 6e-8 \
        and out["uv_sets"][0] == out["uv_sets"][1]
    return out


def synthetic(faces, name):
    sys.path.insert(0, str(ROOT / "scripts" / "blender_bridge"))
    k = max(2, int(round((faces / 2) ** 0.5)))
    xs = np.linspace(0, 1, k + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), 0.05 * np.sin(6 * X.ravel())], 1).astype(np.float32)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    a = (i * (k + 1) + j).ravel()
    quads = np.stack([a, a + k + 1, a + k + 2, a + 1], 1)
    tris = np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], 1).reshape(-1, 3)
    md = fast_io.tri_mesh_data(pos, tris)
    md.attrs.append(fast_io.Attr("UVMap", "CORNER", "FLOAT2", pos[md.corner_verts][:, :2].copy()))
    md.attrs.append(fast_io.Attr("material_index", "FACE", "INT", (np.arange(len(tris)) % 2).astype(np.int32)))
    me = fast_mesh.new_mesh(name, md)
    for m in ("b6_A", "b6_B"):
        me.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------------------------------------------------------------


def exactness():
    for label, rel in MODELS:
        if not (BENCH / rel).is_file():
            check(f"exact_{label}", False, {"missing": rel})
            continue
        ob = import_model(rel, f"b6_{label}")
        decorate(ob)
        row = roundtrip_container(ob, label)
        row["glb"] = roundtrip_glb(ob, label)
        REPORT["exact"].append(row)
        check(f"exact_{label}", not row["bad"] and row["glb"]["ok"], row)
        remove(ob)
    bpy.ops.mesh.primitive_monkey_add(location=(0, 0, 3))  # quads + triangles
    mk = bpy.context.active_object
    bpy.ops.mesh.primitive_circle_add(vertices=12, fill_type="NGON", location=(3, 0, 3))  # a 12-gon
    for o in bpy.context.scene.objects:
        o.select_set(o in (mk, bpy.context.active_object))
    bpy.context.view_layer.objects.active = mk
    bpy.ops.object.join()
    mk.name = "b6_quads_ngon"
    mk.data.materials.append(bpy.data.materials.get("b6_A") or bpy.data.materials.new("b6_A"))
    decorate(mk)
    row = roundtrip_container(mk, "monkey_quads_ngon")
    row["glb"] = roundtrip_glb(mk, "monkey_quads_ngon")
    REPORT["exact"].append(row)
    sizes = fast_mesh.poly_sizes(mk.data)
    check("exact_quads_ngon", not row["bad"] and row["glb"]["ok"] and int((sizes == 4).sum()) > 0
          and int(sizes.max()) == 12, dict(row, poly_size_counts={int(k): int(v) for k, v in
                                                                  zip(*np.unique(sizes, return_counts=True))}))
    remove(mk)
    ob = synthetic(2_000_000, "b6_synth2M")
    decorate(ob)
    row = roundtrip_container(ob, "synthetic_2M")
    row["glb"] = roundtrip_glb(ob, "synthetic_2M")
    REPORT["exact"].append(row)
    check("exact_synthetic_2M", not row["bad"] and row["glb"]["ok"] and row["faces"] >= 2_000_000, row)
    remove(ob)
    multi_mat = [r for r in REPORT["exact"] if r["materials"] >= 3]
    multi_uv = [r for r in REPORT["exact"] if r["uv_maps"] >= 2 and r["model"].startswith("chair")]
    check("exact_coverage_multi_material_multi_uv", len(multi_mat) >= 3 and len(multi_uv) == 1,
          {"multi_material": [r["model"] for r in multi_mat], "multi_uv_native": [r["model"] for r in multi_uv]})


def modifiers_and_transforms():
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(3.0, -1.0, 0.5), rotation=(0.3, 0.2, 0.1))
    ob = bpy.context.active_object
    ob.name = "b6_mod"
    ob.scale = (1.5, 1.0, 0.5)
    bpy.context.view_layer.update()
    ob.modifiers.new("sub", "SUBSURF").levels = 2
    with fast_mesh.source_mesh(ob, True) as me:
        n_eval = len(me.polygons)
        pos_eval, tris_eval = fast_mesh.tri_arrays(me)
    with fast_mesh.source_mesh(ob, False) as me:
        n_base = len(me.polygons)
    check("modifiers_evaluated_vs_base", n_eval == 6 * 16 and n_base == 6 and len(tris_eval) == 2 * 96,
          {"evaluated": n_eval, "base": n_base, "today_before_B6": "base mesh (obj.data, glTF export_apply=False)"})
    d = Path(tempfile.mkdtemp(prefix="fym_b6_", dir=str(OUT)))
    mesh_panel._write_ply(ob, str(d / "in.ply"))
    md = fast_io.read_ply(d / "in.ply")
    local_ok = np.array_equal(md.positions, pos_eval)
    mesh_panel._export_glb(ob, str(d / "in.glb"))
    g = fast_io.read_glb_full(d / "in.glb", weld=False)
    m = np.array(ob.matrix_world, dtype=np.float64)
    world = pos_eval.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    err = float(np.abs(g.positions[g.tris].astype(np.float64) - world[tris_eval]).max())
    cli = mesh_bridge.find_cli()
    cli_bbox = None
    if cli:
        import subprocess

        r = subprocess.run([cli, "info", str(d / "in.glb")], capture_output=True, text=True, timeout=120)
        j = json.loads(r.stdout) if r.returncode == 0 else {}
        cli_bbox = j.get("bbox_diag")
    wd = float(np.linalg.norm(fast_io.to_yup(world).max(0) - fast_io.to_yup(world).min(0)))
    check("transform_local_ply_world_glb", local_ok and err < 1e-5 and (cli_bbox is None or abs(cli_bbox - wd) < 1e-4),
          {"ply_local_bit_equal": bool(local_ok), "glb_world_max_err": err, "cli_bbox_diag": cli_bbox,
           "world_bbox_diag": wd})
    remove(ob)


def quads_arrive_as_quads():
    d = Path(tempfile.mkdtemp(prefix="fym_b6_", dir=str(OUT)))
    p = d / "q.obj"
    pos = np.array([[x, y, 0] for y in range(4) for x in range(4)], np.float32)
    q = []
    for y in range(3):
        for x in range(3):
            a = y * 4 + x
            q.append([a, a + 1, a + 5, a + 4])
    sizes = [4] * 8 + [5]
    cv = np.array(sum(q[:8], []) + [8, 9, 10, 14, 13], np.int32)
    fast_io.write_obj_fast(p, pos, cv, np.array(sizes))
    coll = bpy.context.scene.collection
    ob = mesh_panel._result_object(str(p), "object", "b6_quads", coll)
    tot = np.empty(len(ob.data.polygons), np.int32)
    ob.data.polygons.foreach_get("loop_total", tot)
    vs, fs = mesh_bridge.read_poly_obj(p)
    same = [list(map(int, f)) for f in np.split(np.asarray(cv), np.cumsum(sizes)[:-1])] == fs
    check("quads_arrive_as_quads", tot.tolist() == sizes and same and mesh_panel.IMPORT_TIMES[-1]["via"] == "foreach_set",
          {"loop_totals": tot.tolist(), "via": mesh_panel.IMPORT_TIMES[-1]["via"]})
    remove(ob)


def _line_events(fn, files=None):
    """Python line events inside `files` (default: fast_io / fast_mesh) while fn runs (a per-element loop makes this
    grow with the mesh)."""
    files = {fast_io.__file__, fast_mesh.__file__} if files is None else set(files)
    n = [0]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename in files:
            if event == "line":
                n[0] += 1
            return tracer
        return None

    sys.settrace(tracer)
    try:
        fn()
    finally:
        sys.settrace(None)
    return n[0]


def no_per_element_loops():
    small = synthetic(10_000, "b6_small")
    big = synthetic(400_000, "b6_big")
    decorate(small)
    decorate(big)
    d = Path(tempfile.mkdtemp(prefix="fym_b6_", dir=str(OUT)))
    counts = {}
    for label, ob in (("10k", small), ("400k", big)):
        def path(ob=ob, label=label):
            with fast_mesh.source_mesh(ob) as me:
                pos, tris = fast_mesh.tri_arrays(me)
                md = fast_mesh.mesh_data(me)
                g = fast_mesh.glb_mesh(ob, me)
            fast_io.write_ply(d / f"t_{label}.ply", fast_io.tri_mesh_data(pos, tris), container=False)
            fast_io.write_ply(d / f"c_{label}.ply", md)
            fast_io.write_glb(d / f"g_{label}.glb", g)
            fast_io.write_obj_fast(d / f"o_{label}.obj", pos, tris.reshape(-1), np.full(len(tris), 3))
            bpy.data.meshes.remove(fast_mesh.new_mesh("x", fast_io.read_ply(d / f"c_{label}.ply")))
            bpy.data.meshes.remove(fast_mesh.new_mesh("x", fast_io.read_obj_fast(d / f"o_{label}.obj")))
            bpy.data.meshes.remove(fast_mesh.mesh_from_glb("x", fast_io.read_glb_full(d / f"g_{label}.glb")))
        counts[label] = _line_events(path)
    check("no_per_element_loops_line_events", 0 < counts["10k"] and counts["400k"] <= counts["10k"] + 50,
          {"line_events": counts, "faces": [len(small.data.polygons), len(big.data.polygons)]})
    # time bound: the whole PLY-container trip at 400 k faces vs a memcpy of the same bytes
    me = big.data
    t0 = time.perf_counter()
    md = fast_mesh.mesh_data(me)
    fast_io.write_ply(d / "c.ply", md)
    me2 = fast_mesh.new_mesh("x", fast_io.read_ply(d / "c.ply"))
    t_trip = time.perf_counter() - t0
    bpy.data.meshes.remove(me2)
    nbytes = (d / "c.ply").stat().st_size
    buf = np.frombuffer((d / "c.ply").read_bytes(), np.uint8)
    t0 = time.perf_counter()
    for _ in range(4):
        buf.copy()
    t_copy = (time.perf_counter() - t0) / 4
    bound = max(80 * t_copy, 0.25)
    REPORT["timing"]["trip_400k"] = {"s": t_trip, "memcpy_s": t_copy, "bytes": nbytes, "bound_s": bound}
    check("no_per_element_loops_time_bound", t_trip <= bound,
          {"trip_s": round(t_trip, 4), "memcpy_s": round(t_copy, 5), "ratio": round(t_trip / max(t_copy, 1e-9), 1),
           "bound_s": round(bound, 3), "rule": "trip <= max(80 x memcpy, 0.25 s)"})
    # Negative control for the line-event detector (mechanism, not wall time): the old path runs per-element Python
    # loops in mesh_bridge and never enters fast_io / fast_mesh, so it must fail the same `400k <= 10k + 50` rule
    # (and scale linearly with face count). Timing is recorded as advisory only (memcpy jitter broke the old bound).
    old_files = {mesh_panel.operators.__file__, mesh_bridge.__file__}
    fast_files = {fast_io.__file__, fast_mesh.__file__}
    old_counts = {}
    old_fast_events = {}
    old_s = {}
    for label, ob in (("10k", small), ("400k", big)):
        def old_path(ob=ob, label=label):
            v, f = mesh_panel.operators._mesh_arrays(ob)
            mesh_bridge.write_obj(d / f"old_{label}.obj", v.tolist(), f.tolist())
            vs, fs = mesh_bridge.read_poly_obj(d / f"old_{label}.obj")
            me3 = bpy.data.meshes.new("old")
            me3.from_pydata([tuple(x) for x in vs], [], [list(x) for x in fs])
            bpy.data.meshes.remove(me3)
        hits = {"old": 0, "fast": 0}

        def tracer(frame, event, arg, hits=hits):
            if event == "line":
                fn = frame.f_code.co_filename
                if fn in old_files:
                    hits["old"] += 1
                elif fn in fast_files:
                    hits["fast"] += 1
            return tracer if frame.f_code.co_filename in (old_files | fast_files) else None

        t0 = time.perf_counter()
        sys.settrace(tracer)
        try:
            old_path()
        finally:
            sys.settrace(None)
        old_s[label] = round(time.perf_counter() - t0, 3)
        old_counts[label] = hits["old"]
        old_fast_events[label] = hits["fast"]
    scale = old_counts["400k"] / max(old_counts["10k"], 1)
    check("old_path_breaks_the_bound",
          old_counts["10k"] > 0 and old_counts["400k"] > old_counts["10k"] + 50 and scale > 10.0
          and old_fast_events["10k"] == 0 and old_fast_events["400k"] == 0,
          {"rule": "old path violates 400k <= 10k + 50, scales >10x for 40x faces, and touches no fast_io/fast_mesh",
           "old_line_events": old_counts, "scale": round(scale, 2), "old_fast_events": old_fast_events,
           "advisory_old_traced_s": old_s, "advisory_bound_s": round(bound, 3)})
    remove(small)
    remove(big)


def run_box(ob, box, **props):
    activate(ob)
    for k, v in props.items():
        setattr(ob.fymesher_mesh, k, v)
    before = set(bpy.data.objects)
    key = mesh_panel.key_of(ob, box)
    t0 = time.monotonic()
    SCHED.run_now(key)
    t_end = t0 + 600
    while (SCHED.slot(key).job is not None or SCHED.slot(key).pending_since is not None) and time.monotonic() < t_end:
        SCHED.tick()
        time.sleep(0.02)
    s = SCHED.slot(key)
    return {"state": s.state, "msg": s.message[:300], "s": round(time.monotonic() - t0, 2),
            "new": [o for o in bpy.data.objects if o not in before]}


def panel():
    cli = mesh_bridge.find_cli()
    if not cli:
        check("panel_cli", False, "no CLI (set FYMESHER_BIN)")
        return
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0, location=(0, 4, 0))
    ob = bpy.context.active_object
    ob.name = "b6_ico"
    uv = ob.data.uv_layers.new(name="UVMap")
    del uv
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project()
    bpy.ops.object.mode_set(mode="OBJECT")
    for nm in ("b6_red", "b6_blue"):
        ob.data.materials.append(bpy.data.materials.get(nm) or bpy.data.materials.new(nm))
    mi = ob.data.attributes.new("material_index", "INT", "FACE")
    mi.data.foreach_set("value", (np.arange(len(ob.data.polygons)) % 2).astype(np.int32))
    n_exp, n_imp = len(mesh_panel.EXPORT_TIMES), len(mesh_panel.IMPORT_TIMES)
    r = run_box(ob, "decimate", dec_use_ratio=False, dec_target=2000, dec_keep_uvs=False)
    ex, im = mesh_panel.EXPORT_TIMES[n_exp:], mesh_panel.IMPORT_TIMES[n_imp:]
    check("panel_geometry_box_ply_foreach", r["state"] == "done" and [e["kind"] for e in ex] == ["ply"]
          and [i["via"] for i in im] == ["foreach_set"] and len(r["new"]) == 1,
          {"run": {k: r[k] for k in ("state", "msg", "s")}, "export": ex, "import": im})
    for o in r["new"]:
        remove(o)
    n_exp, n_imp = len(mesh_panel.EXPORT_TIMES), len(mesh_panel.IMPORT_TIMES)
    r = run_box(ob, "decimate", dec_use_ratio=False, dec_target=2000, dec_keep_uvs=True)
    ex, im = mesh_panel.EXPORT_TIMES[n_exp:], mesh_panel.IMPORT_TIMES[n_imp:]
    res = r["new"][0] if r["new"] else None
    mats = [m.name for m in res.data.materials] if res else []
    check("panel_attribute_box_native_glb", r["state"] == "done" and [e.get("via") for e in ex] == ["native"]
          and [i["via"] for i in im] == ["native"] and mats == ["b6_red", "b6_blue"]
          and res is not None and len(res.data.uv_layers) >= 1 and res.data.uv_layers[0].name == "UVMap",
          {"run": {k: r[k] for k in ("state", "msg", "s")}, "export": ex, "import": im, "materials": mats,
           "uv": [u.name for u in res.data.uv_layers] if res else None})
    for o in r["new"]:
        remove(o)
    # the old bridge behind the preference / env
    os.environ["FYMESHER_LEGACY_BRIDGE"] = "1"
    try:
        n_exp, n_imp = len(mesh_panel.EXPORT_TIMES), len(mesh_panel.IMPORT_TIMES)
        r1 = run_box(ob, "decimate", dec_use_ratio=False, dec_target=2000, dec_keep_uvs=False)
        r2 = run_box(ob, "decimate", dec_use_ratio=False, dec_target=2000, dec_keep_uvs=True)
        ex, im = mesh_panel.EXPORT_TIMES[n_exp:], mesh_panel.IMPORT_TIMES[n_imp:]
        check("legacy_bridge_preference", r1["state"] == r2["state"] == "done"
              and [e["kind"] for e in ex] == ["obj", "glb"] and ex[1].get("via") == "exporter"
              and [i["via"] for i in im] == ["from_pydata", "importer"],
              {"export": ex, "import": im})
        for o in r1["new"] + r2["new"]:
            remove(o)
    finally:
        os.environ.pop("FYMESHER_LEGACY_BRIDGE", None)
    # Diagnose overlay on an open mesh: native GLB import of the mark file
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2, location=(0, -4, 0))
    grid = bpy.context.active_object
    grid.name = "b6_open"
    n_imp = len(mesh_panel.IMPORT_TIMES)
    r = run_box(grid, "diagnose")
    im = mesh_panel.IMPORT_TIMES[n_imp:]
    shown = mesh_panel.defect_objects(grid.name)
    check("panel_diagnose_overlay_native", r["state"] == "done" and [i["via"] for i in im] == ["native"]
          and len(shown) >= 2, {"run": {k: r[k] for k in ("state", "msg", "s")}, "import": im,
                                "shown": [o.name for o in shown]})
    mesh_panel.remove_defects(grid.name)
    remove(grid)
    # Mesh from FILE + Import result reduced: the preview import is the fast path
    d = Path(tempfile.mkdtemp(prefix="fym_b6_", dir=str(OUT)))
    big = synthetic(60_000, "b6_file_src")
    with fast_mesh.source_mesh(big, False) as me:
        pos, tris = fast_mesh.tri_arrays(me)
    remove(big)
    fp = d / "big.ply"
    fast_io.write_ply(fp, fast_io.tri_mesh_data(pos, tris), container=False)
    before = set(bpy.data.objects)
    bpy.ops.fymesher.use_file(filepath=str(fp))
    anchor = [o for o in bpy.data.objects if o not in before][0]
    n_imp = len(mesh_panel.IMPORT_TIMES)
    r = run_box(anchor, "decimate", dec_use_ratio=False, dec_target=20000, dec_keep_uvs=False, import_reduced=True,
                preview_faces=3000, out_dir=str(d / "keep"))
    im = mesh_panel.IMPORT_TIMES[n_imp:]
    check("panel_file_reduced_preview_fast", r["state"] == "done" and [i["via"] for i in im] == ["foreach_set"]
          and any(o.name.endswith("_preview") for o in r["new"]),
          {"run": {k: r[k] for k in ("state", "msg", "s")}, "import": im, "new": [o.name for o in r["new"]]})
    for o in r["new"]:
        remove(o)
    remove(ob)


def main():
    fymesher_blender.register()
    steps = [("exact", exactness), ("modifiers", modifiers_and_transforms), ("quads", quads_arrive_as_quads),
             ("no_per_element", no_per_element_loops), ("panel", panel)]
    for name, fn in steps:
        if want(name) or any(p.startswith(name) for p in ONLY):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                check(f"{name}_crashed", False, repr(exc))
    (OUT / "b6_suite_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
    failed = [k for k, v in REPORT["checks"].items() if not v["ok"]]
    print(f"B6_SUITE RESULT {'PASS' if not failed else 'FAIL'} {len(REPORT['checks'])} checks; failed={failed}")
    if failed:
        sys.exit(1)


main()
