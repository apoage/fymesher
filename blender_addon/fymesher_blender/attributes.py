"""Named mesh attribute round-trip operators and helpers for fymesher_blender.

Only imported inside Blender (`bpy`).

Index-mapping guarantee:
  Blender meshes can contain quads and arbitrary n-gons. Before calling the CLI (which operates on
  triangles), `extract_triangulated_with_map` triangulates via `mesh.calc_loop_triangles()` WITHOUT
  reordering or adding vertices, and records the exact `tri_to_poly[t] = polygon_index` map.
  - Per-triangle outputs (`fym_visibility`, `fym_component`, `fym_term_id`, `fym_term_kind`) are
    aggregated back onto the ORIGINAL polygons (area-weighted mean for floats, area-weighted
    majority vote for integer labels).
  - Edge outputs (`fym_feature`, computed with `--weld -1`) map directly onto original `me.edges`
    vertex pairs; internal triangulation diagonals are cleanly ignored.
  - Per-polygon weights (`fym_protect`, read from the evaluated mesh so Geometry Nodes modifiers
    like `FYM_Build_Protect` take effect) expand back onto exact-welded triangles for
    `fymesher decimate --weights`.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Sequence

import bmesh
import bpy
import numpy as np

from . import commands, geo_groups, guides_io, mesh_bridge, operators

ATTR_VISIBILITY = "fym_visibility"
ATTR_FEATURE = "fym_feature"
ATTR_COMPONENT = "fym_component"
ATTR_TERM_ID = "fym_term_id"
ATTR_TERM_KIND = "fym_term_kind"
ATTR_LANDMARK = "fym_landmark"
ATTR_LANDMARK_KIND = "fym_landmark_kind"
ATTR_PROTECT = "fym_protect"


# ---------------------------------------------------------------------------------------------------------------------
# Exact mesh extraction & named attribute helpers


def _temp_root() -> str | None:
    d = getattr(bpy.app, "tempdir", "")
    return d if d and os.path.isdir(d) else None


def extract_mesh_triangulation(
    me: bpy.types.Mesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]], int]:
    """Return `(verts (Nv,3), tris (Nt,3), tri_to_poly (Nt,), edge_keys, n_polys)` for `me`
    without modifying `me`'s topology or vertex order."""
    me.calc_loop_triangles()
    nv = len(me.vertices)
    nt = len(me.loop_triangles)
    n_polys = len(me.polygons)

    v = np.empty(nv * 3, dtype=np.float64)
    if nv:
        me.vertices.foreach_get("co", v)
    verts = v.reshape(nv, 3)

    f = np.empty(nt * 3, dtype=np.int64)
    t2p = np.empty(nt, dtype=np.int64)
    if nt:
        me.loop_triangles.foreach_get("vertices", f)
        me.loop_triangles.foreach_get("polygon_index", t2p)
    tris = f.reshape(nt, 3)

    ne = len(me.edges)
    ek_flat = np.empty(ne * 2, dtype=np.int64)
    if ne:
        me.edges.foreach_get("vertices", ek_flat)
    ek_arr = ek_flat.reshape(ne, 2)
    edge_keys = [(int(min(a, b)), int(max(a, b))) for a, b in ek_arr.tolist()]
    return verts, tris, t2p, edge_keys, n_polys


def extract_triangulated_with_map(
    obj: bpy.types.Object,
    *,
    evaluated: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]], int]:
    """Extract triangulation + `tri_to_poly` map from `obj` (optionally with modifiers evaluated)."""
    if not evaluated:
        return extract_mesh_triangulation(obj.data)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        return extract_mesh_triangulation(me)
    finally:
        ev.to_mesh_clear()


def _attr_field_name(data_type: str) -> str:
    if data_type in ("FLOAT", "INT", "BOOLEAN", "INT8"):
        return "value"
    if data_type in ("FLOAT_VECTOR", "FLOAT2"):
        return "vector"
    if data_type in ("FLOAT_COLOR", "BYTE_COLOR"):
        return "color"
    return "value"


def write_mesh_attribute(
    me: bpy.types.Mesh,
    name: str,
    domain: str,
    data_type: str,
    values: Sequence[Any],
) -> bpy.types.Attribute:
    """Create or overwrite named attribute `name` on `me` with exact `domain` and `data_type`.

    All validation happens before any mutation (ValueError on a bad shape/length/value). The original
    attribute survives any failure: same-type overwrites restore the old values, type/domain changes
    are written to a temporary attribute and swapped in only after the write succeeded.
    """
    arr = _validated_attribute_array(me, domain, data_type, values)
    field = _attr_field_name(data_type)
    existing = me.attributes.get(name)
    if existing is not None and existing.domain == domain and existing.data_type == data_type:
        backup = np.empty(arr.shape, dtype=arr.dtype)
        existing.data.foreach_get(field, backup)
        try:
            existing.data.foreach_set(field, arr)
            me.update()
        except Exception:
            existing.data.foreach_set(field, backup)
            raise
        return existing
    if existing is None:
        attr = me.attributes.new(name=name, type=data_type, domain=domain)
        try:
            attr.data.foreach_set(field, arr)
        except Exception:
            me.attributes.remove(attr)
            raise
        me.update()
        return attr
    tmp_name, i = name + ".fym_tmp", 0
    while me.attributes.get(tmp_name) is not None:  # a name nobody uses: never remove somebody else's attribute
        i += 1
        tmp_name = f"{name}.fym_tmp{i}"
    tmp = me.attributes.new(name=tmp_name, type=data_type, domain=domain)
    tmp_name = tmp.name  # Blender may shorten a long name
    try:
        tmp.data.foreach_set(field, arr)
    except Exception:
        me.attributes.remove(tmp)
        raise
    # Blender does not promise that attribute references survive new() / remove(): look both up again
    me.attributes.remove(me.attributes.get(name))
    tmp = me.attributes.get(tmp_name)
    tmp.name = name
    me.update()
    return me.attributes.get(name) or tmp


_ATTR_WIDTH = {"FLOAT_VECTOR": 3, "FLOAT_COLOR": 4, "BYTE_COLOR": 4, "FLOAT2": 2}
_ATTR_DTYPE = {
    "FLOAT": np.float32, "INT": np.int32, "INT8": np.int32, "BOOLEAN": bool,
    "FLOAT_VECTOR": np.float32, "FLOAT_COLOR": np.float32, "BYTE_COLOR": np.float32, "FLOAT2": np.float32,
}


def _domain_count(me: bpy.types.Mesh, domain: str) -> int:
    if domain == "POINT":
        return len(me.vertices)
    if domain == "EDGE":
        return len(me.edges)
    if domain == "FACE":
        return len(me.polygons)
    if domain == "CORNER":
        return len(me.loops)
    raise ValueError(f"unsupported attribute domain {domain!r}")


def _validated_attribute_array(me, domain: str, data_type: str, values) -> np.ndarray:
    """Convert `values` to the flat array foreach_set needs, or raise ValueError (no mesh mutation)."""
    n = _domain_count(me, domain)
    width = _ATTR_WIDTH.get(data_type, 1)
    try:
        a = np.asarray(values, dtype=_ATTR_DTYPE.get(data_type, np.float32))
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(f"cannot convert values to {data_type}: {e}") from e
    if width == 1:
        ok = a.ndim == 1 and a.shape[0] == n
    else:
        ok = (a.ndim == 2 and a.shape == (n, width)) or (a.ndim == 1 and a.shape[0] == n * width)
    if not ok:
        raise ValueError(
            f"{domain} {data_type} needs {n} element(s) x {width} component(s); got shape {tuple(a.shape)}"
        )
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise ValueError(f"{domain} {data_type} values must be finite")
    return np.ascontiguousarray(a.ravel())


def read_mesh_attribute(me: bpy.types.Mesh, name: str) -> tuple[str, str, np.ndarray] | None:
    """Read a named attribute from `me` -> `(domain, data_type, ndarray)`, or None if absent."""
    attr = me.attributes.get(name)
    if attr is None:
        return None
    n = len(attr.data)
    dt = attr.data_type
    field = _attr_field_name(dt)
    if dt == "FLOAT":
        arr = np.empty(n, dtype=np.float32)
        attr.data.foreach_get(field, arr)
        return attr.domain, dt, arr
    if dt in ("INT", "INT8"):
        arr = np.empty(n, dtype=np.int32)
        attr.data.foreach_get(field, arr)
        return attr.domain, dt, arr
    if dt == "BOOLEAN":
        arr = np.empty(n, dtype=bool)
        attr.data.foreach_get(field, arr)
        return attr.domain, dt, arr
    if dt in ("FLOAT_COLOR", "BYTE_COLOR"):
        arr = np.empty(n * 4, dtype=np.float32)
        attr.data.foreach_get(field, arr)
        return attr.domain, dt, arr.reshape(n, 4)
    if dt == "FLOAT_VECTOR":
        arr = np.empty(n * 3, dtype=np.float32)
        attr.data.foreach_get(field, arr)
        return attr.domain, dt, arr.reshape(n, 3)
    return None


def read_polygon_protect_weights(me: bpy.types.Mesh, attr_name: str = ATTR_PROTECT, default: float = 1.0) -> list[float]:
    """Read per-polygon protection weights from `me` (FACE float/int/bool directly; POINT float averaged per poly)."""
    n_polys = len(me.polygons)
    info = read_mesh_attribute(me, attr_name)
    if info is None:
        attr = me.attributes.get(attr_name)
        if attr is not None:  # present but of a type we cannot read (FLOAT2, ...): never treat it as absent
            raise ValueError(f"{attr_name}: unsupported protect attribute {attr.domain} {attr.data_type}")
        return [float(default)] * n_polys
    domain, _dt, arr = info
    if arr.ndim != 1:
        raise ValueError(f"{attr_name}: protect weights must be a scalar attribute, got shape {tuple(arr.shape)}")
    if domain == "FACE" and len(arr) == n_polys:
        return [max(0.0, float(x)) for x in arr.tolist()]
    if domain == "POINT" and len(arr) == len(me.vertices):
        out = []
        for p in me.polygons:
            vs = list(p.vertices)
            out.append(max(0.0, float(np.mean([arr[i] for i in vs]))) if vs else float(default))
        return out
    raise ValueError(f"{attr_name}: unsupported protect domain {domain} with {len(arr)} value(s)")


def _new_mesh_object(name: str, verts, faces, matrix_world=None) -> bpy.types.Object:
    """Create a brand-new Blender mesh object without touching or overwriting the source object."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, x)) for x in verts], [], [list(map(int, f)) for f in faces])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    if matrix_world is not None:
        ob.matrix_world = matrix_world.copy()
    return ob


def _unique_object_name(base: str) -> str:
    if base not in bpy.data.objects:
        return base
    i = 1
    while f"{base}.{i:03d}" in bpy.data.objects:
        i += 1
    return f"{base}.{i:03d}"


# ---------------------------------------------------------------------------------------------------------------------
# Core attribute computation functions (reusable by operators and the node executor)


def compute_visibility_attributes(
    obj: bpy.types.Object,
    *,
    dirs: int = 64,
    seed: int = 20261201,
    write_components: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run `fymesher visibility --scores` on a triangulated copy and write `fym_visibility` (FACE FLOAT)
    and optionally `fym_component` (FACE INT) back onto `obj.data`'s ORIGINAL polygons."""
    verts, tris, t2p, _ek, n_polys = extract_triangulated_with_map(obj, evaluated=False)
    if len(tris) == 0:
        raise RuntimeError("mesh has no faces")
    areas = mesh_bridge.tri_areas(verts, tris)

    with tempfile.TemporaryDirectory(prefix="fym_vis_", dir=_temp_root()) as td:
        src = os.path.join(td, "in.obj")
        scores_p = os.path.join(td, "scores.json")
        mesh_bridge.write_obj(src, verts.tolist(), tris.tolist())
        res = mesh_bridge.run_cli(
            ["visibility", src, "--dirs", str(int(dirs)), "--seed", str(int(seed)), "--scores", scores_p],
            timeout_s=timeout_s,
        )
        report = json.loads(res.stdout)
        scores_data = json.loads(open(scores_p, encoding="utf-8").read())

    tri_scores = scores_data["score"]
    if len(tri_scores) != len(tris):
        raise RuntimeError(f"visibility score length {len(tri_scores)} != triangulated faces {len(tris)}")

    poly_vis = mesh_bridge.aggregate_tri_to_poly_float(tri_scores, t2p, n_polys, tri_weights=areas)
    write_mesh_attribute(obj.data, ATTR_VISIBILITY, "FACE", "FLOAT", poly_vis)

    n_comps = None
    if write_components:
        tri_comps = mesh_bridge.compute_face_components(verts.tolist(), tris.tolist(), exact_weld=True)
        poly_comps = mesh_bridge.aggregate_tri_to_poly_int(tri_comps, t2p, n_polys, tri_weights=areas, default=0)
        write_mesh_attribute(obj.data, ATTR_COMPONENT, "FACE", "INT", poly_comps)
        n_comps = len(set(poly_comps))

    summary = {
        "polygons": n_polys,
        "triangles": len(tris),
        "mean_score": report.get("hidden_share", {}).get("mean_score"),
        "components": n_comps,
    }
    obj["fym_visibility_report"] = json.dumps(summary)
    return summary


def compute_feature_attributes(
    obj: bpy.types.Object,
    *,
    mode: str = "dihedral",
    angle_deg: float = 35.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run `fymesher features --weld -1 --dump` on a triangulated copy and write `fym_feature` (EDGE BOOLEAN)
    onto `obj.data`'s ORIGINAL edges."""
    verts, tris, _t2p, edge_keys, _n_polys = extract_triangulated_with_map(obj, evaluated=False)
    if len(tris) == 0:
        raise RuntimeError("mesh has no faces")

    ord_v, ord_t, new_to_orig, _ = mesh_bridge.tobj_first_appearance_remap(verts.tolist(), tris.tolist())
    with tempfile.TemporaryDirectory(prefix="fym_feat_", dir=_temp_root()) as td:
        src = os.path.join(td, "in.obj")
        dump_p = os.path.join(td, "features.json")
        mesh_bridge.write_obj(src, ord_v, ord_t)
        mesh_bridge.run_cli(
            ["features", src, "--weld", "-1", "--mode", mode, "--angle", str(float(angle_deg)), "--dump", dump_p],
            timeout_s=timeout_s,
        )
        feat_data = json.loads(open(dump_p, encoding="utf-8").read())

    orig_feat_edges = [
        (new_to_orig[int(u)], new_to_orig[int(v)])
        for u, v in feat_data.get("edges", [])
        if int(u) < len(new_to_orig) and int(v) < len(new_to_orig)
    ]
    flags = mesh_bridge.map_feature_edges_to_mesh_edges(orig_feat_edges, edge_keys)
    write_mesh_attribute(obj.data, ATTR_FEATURE, "EDGE", "BOOLEAN", flags)
    return {
        "mode": mode,
        "angle_deg": float(angle_deg),
        "mesh_edges": len(edge_keys),
        "feature_edges": sum(1 for x in flags if x),
        "raw_tri_feature_edges": len(feat_data.get("edges", [])),
    }


def compute_component_attributes(obj: bpy.types.Object) -> dict[str, Any]:
    """Write `fym_component` (FACE INT) onto `obj.data`'s original polygons."""
    verts, tris, t2p, _ek, n_polys = extract_triangulated_with_map(obj, evaluated=False)
    if len(tris) == 0:
        raise RuntimeError("mesh has no faces")
    areas = mesh_bridge.tri_areas(verts, tris)
    tri_comps = mesh_bridge.compute_face_components(verts.tolist(), tris.tolist(), exact_weld=True)
    poly_comps = mesh_bridge.aggregate_tri_to_poly_int(tri_comps, t2p, n_polys, tri_weights=areas, default=0)
    write_mesh_attribute(obj.data, ATTR_COMPONENT, "FACE", "INT", poly_comps)
    return {"polygons": n_polys, "components": len(set(poly_comps))}


def compute_structure_attributes(
    obj: bpy.types.Object,
    *,
    angle_deg: float = 35.0,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run structure term detection (spike subprocess with pure-numpy fallback) and write `fym_term_id` (FACE INT)
    and `fym_term_kind` (FACE INT) onto `obj.data`'s original polygons."""
    verts, tris, t2p, _ek, n_polys = extract_triangulated_with_map(obj, evaluated=False)
    if len(tris) == 0:
        raise RuntimeError("mesh has no faces")
    areas = mesh_bridge.tri_areas(verts, tris)

    ord_v, ord_t, _n2o, _o2n = mesh_bridge.tobj_first_appearance_remap(verts.tolist(), tris.tolist())
    with tempfile.TemporaryDirectory(prefix="fym_struct_op_", dir=_temp_root()) as td:
        src = os.path.join(td, "in.obj")
        mesh_bridge.write_obj(src, ord_v, ord_t)
        res = mesh_bridge.run_structure_labels(src, angle_deg=angle_deg, timeout_s=timeout_s, temp_dir=td)

    poly_tid = mesh_bridge.aggregate_tri_to_poly_int(res["term_id"], t2p, n_polys, tri_weights=areas, default=0)
    poly_kind = mesh_bridge.aggregate_tri_to_poly_int(res["term_kind"], t2p, n_polys, tri_weights=areas, default=0)
    write_mesh_attribute(obj.data, ATTR_TERM_ID, "FACE", "INT", poly_tid)
    write_mesh_attribute(obj.data, ATTR_TERM_KIND, "FACE", "INT", poly_kind)
    obj["fym_structure_backend"] = res["backend"]
    obj["fym_term_kind_legend"] = json.dumps(mesh_bridge.INT_TO_TERM_KIND)
    return {"backend": res["backend"], "terms": len(res.get("terms", [])), "polygons": n_polys}


def compute_landmark_attributes(obj: bpy.types.Object, *, timeout_s: float = 120.0) -> dict[str, Any]:
    """Run ring landmark detection (spike subprocess with built-in persistence fallback) and write
    `fym_landmark` (POINT INT, 0=none, 1..K=landmark id) and `fym_landmark_kind` (POINT INT) onto `obj.data`."""
    verts, tris, _t2p, _ek, _n_polys = extract_triangulated_with_map(obj, evaluated=False)
    if len(tris) == 0:
        raise RuntimeError("mesh has no faces")

    with tempfile.TemporaryDirectory(prefix="fym_lm_op_", dir=_temp_root()) as td:
        src = os.path.join(td, "in.obj")
        mesh_bridge.write_obj(src, verts.tolist(), tris.tolist())
        res = mesh_bridge.run_ring_landmarks(src, timeout_s=timeout_s, temp_dir=td)

    v_lid = res["vertex_landmark_id"]
    v_lkind = res["vertex_landmark_kind"]
    if len(v_lid) != len(obj.data.vertices):
        raise RuntimeError(f"landmark vertex count {len(v_lid)} != mesh vertices {len(obj.data.vertices)}")
    write_mesh_attribute(obj.data, ATTR_LANDMARK, "POINT", "INT", v_lid)
    write_mesh_attribute(obj.data, ATTR_LANDMARK_KIND, "POINT", "INT", v_lkind)
    obj["fym_landmarks_backend"] = res["backend"]
    obj["fym_landmarks_json"] = json.dumps(res.get("landmarks", []))
    return {"backend": res["backend"], "landmarks": len(res.get("landmarks", [])), "vertices": len(v_lid)}


def write_protect_weighted_input(
    obj: bpy.types.Object,
    src: str,
    wp: str,
    *,
    protect_attr: str = ATTR_PROTECT,
    use_evaluated: bool = True,
    use_feature_creases: bool = False,
) -> None:
    """Write `obj` (evaluated if modifiers exist) as exact-welded triangles to the OBJ `src` and `protect_attr` mapped to
    them as the `--weights` JSON `wp` (shared by decimate_with_protect_attribute and the FYM-B4 Mesh panel)."""
    deps = bpy.context.evaluated_depsgraph_get() if use_evaluated else None
    ev = obj.evaluated_get(deps) if deps is not None else None
    me = ev.to_mesh() if ev is not None else obj.data
    try:
        verts, tris, t2p, edge_keys, n_polys = extract_mesh_triangulation(me)
        if len(tris) == 0:
            raise RuntimeError("mesh has no faces")
        poly_w = read_polygon_protect_weights(me, protect_attr, default=1.0)
        feat_info = read_mesh_attribute(me, ATTR_FEATURE) if use_feature_creases else None
        feat_edge_pairs: list[tuple[int, int]] = []
        if feat_info is not None and feat_info[0] == "EDGE":
            for ek, flag in zip(edge_keys, feat_info[2].tolist()):
                if flag:
                    feat_edge_pairs.append(ek)
    finally:
        if ev is not None:
            ev.to_mesh_clear()

    # Match tobj first-appearance order + TriMesh::weld(0.0) so face_weights / crease_edges align 1-to-1
    ord_v, ord_t, _n2o, orig_to_ord = mesh_bridge.tobj_first_appearance_remap(verts.tolist(), tris.tolist())
    w_verts, w_tris, w_t2p, v_remap = mesh_bridge.exact_weld_tris(ord_v, ord_t, t2p.tolist())
    tri_weights = mesh_bridge.expand_poly_to_tri_float(poly_w, w_t2p)

    mapped_creases: list[tuple[int, int]] | None = None
    if feat_edge_pairs:
        cset = set()
        for u, v in feat_edge_pairs:
            if u in orig_to_ord and v in orig_to_ord:
                ru, rv = v_remap[orig_to_ord[u]], v_remap[orig_to_ord[v]]
                if ru != rv:
                    cset.add((min(ru, rv), max(ru, rv)))
        mapped_creases = sorted(cset)

    mesh_bridge.write_obj(src, w_verts, w_tris)
    mesh_bridge.write_weights_json(wp, tri_weights, crease_edges=mapped_creases)


def decimate_with_protect_attribute(
    obj: bpy.types.Object,
    *,
    target_faces: int,
    protect_attr: str = ATTR_PROTECT,
    use_evaluated: bool = True,
    use_feature_creases: bool = False,
    crease_deg: float = 35.0,
    crease_weight: float = 100.0,
    output_name: str | None = None,
    timeout_s: float = 300.0,
    allow_open: bool = False,
) -> tuple[bpy.types.Object, dict[str, Any]]:
    """Export `obj` (evaluated if modifiers exist) + `protect_attr` mapped to exact-welded triangles as
    `--weights` JSON, run `fymesher decimate --weights`, and import the result as a NEW Blender object. Exit 3 (a
    closed input gave an open output) raises commands.WatertightError unless `allow_open` (`--allow-open`)."""
    with tempfile.TemporaryDirectory(prefix="fym_decw_", dir=_temp_root()) as td:
        src = os.path.join(td, "in.obj")
        wp = os.path.join(td, "weights.json")
        dst = os.path.join(td, "out.obj")
        write_protect_weighted_input(obj, src, wp, protect_attr=protect_attr, use_evaluated=use_evaluated,
                                     use_feature_creases=use_feature_creases)
        exe = mesh_bridge.find_cli()
        if not exe:
            raise RuntimeError("fymesher CLI not found (set FYMESHER_BIN or put `fymesher` on PATH)")
        rep, _res = commands.run_checked(
            [
                exe, "decimate", src, "-o", dst,
                "--target-faces", str(int(target_faces)),
                "--crease-deg", str(float(crease_deg)),
                "--crease-weight", str(float(crease_weight)),
                "--weights", wp,
            ] + (["--allow-open"] if allow_open else []),
            timeout_s=timeout_s,
        )
        rep = rep or {}
        out_v, out_f = mesh_bridge.read_poly_obj(dst)

    name = output_name or _unique_object_name(obj.name + "_fym_decimated")
    out_obj = _new_mesh_object(name, out_v, out_f, matrix_world=obj.matrix_world)
    out_obj["fym_decimate_report"] = json.dumps(rep)
    wt = commands.watertight_of(rep)
    out_obj["fymesher_watertight"] = json.dumps(wt or {}, sort_keys=True)
    out_obj["fymesher_watertight_summary"] = commands.watertight_summary(wt)
    return out_obj, rep


def collect_marked_edges(obj: bpy.types.Object, source: str) -> list[tuple[int, int]]:
    """Collect undirected vertex-index edge pairs from `obj` according to `source`:
    `SELECTED`, `SHARP`, `FREESTYLE`, or `FEATURE_ATTR`."""
    me = obj.data
    if source == "SELECTED":
        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(me)
            return [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select]
        return [(e.vertices[0], e.vertices[1]) for e in me.edges if e.select]

    if source == "SHARP":
        attr = me.attributes.get("sharp_edge")
        if attr is not None and attr.domain == "EDGE":
            flags = np.empty(len(me.edges), dtype=bool)
            attr.data.foreach_get("value", flags)
            return [(e.vertices[0], e.vertices[1]) for e, fl in zip(me.edges, flags.tolist()) if fl]
        return [(e.vertices[0], e.vertices[1]) for e in me.edges if getattr(e, "use_edge_sharp", False)]

    if source == "FREESTYLE":
        attr = me.attributes.get("freestyle_edge")
        if attr is not None and attr.domain == "EDGE":
            flags = np.empty(len(me.edges), dtype=bool)
            attr.data.foreach_get("value", flags)
            return [(e.vertices[0], e.vertices[1]) for e, fl in zip(me.edges, flags.tolist()) if fl]
        return [(e.vertices[0], e.vertices[1]) for e in me.edges if getattr(e, "use_freestyle_mark", False)]

    if source == "FEATURE_ATTR":
        info = read_mesh_attribute(me, ATTR_FEATURE)
        if info is None or info[0] != "EDGE":
            return []
        return [(e.vertices[0], e.vertices[1]) for e, fl in zip(me.edges, info[2].tolist()) if fl]

    raise ValueError(f"unknown edge source {source!r}")


def edges_to_guides(
    obj: bpy.types.Object,
    *,
    source: str = "SELECTED",
    keep: str = "exact",
    open_kind: str = "feature",
    clear_existing: bool = False,
    filepath: str = "",
) -> dict[str, Any]:
    """Convert selected / sharp / freestyle / `fym_feature` edges into guide loops (closed chains)
    and guide strokes (open chains), store them on `obj`, and optionally write `guides.json`."""
    edges = collect_marked_edges(obj, source)
    if not edges:
        raise RuntimeError(f"no edges found for source '{source}'")
    chains = mesh_bridge.decompose_edge_chains(edges)
    me = obj.data
    g = guides_io.empty_guides() if clear_existing else operators.get_guides(obj)
    n_loops = 0
    n_strokes = 0
    for vert_ids, closed in chains:
        pts = [tuple(me.vertices[i].co) for i in vert_ids]
        if closed and len(pts) >= 3:
            guides_io.add_loop(g, pts, keep=keep)
            n_loops += 1
        elif len(pts) >= 2:
            guides_io.add_stroke(g, open_kind, pts, closed=False)
            n_strokes += 1
    operators.set_guides(obj, g)
    full = operators.build_guides(obj)
    s = guides_io.dumps(full)
    obj["fymesher_guides_full"] = s
    if filepath:
        with open(bpy.path.abspath(filepath), "w", encoding="utf-8") as fh:
            fh.write(s)
    return {"source": source, "edges": len(edges), "loops_added": n_loops, "strokes_added": n_strokes}


# ---------------------------------------------------------------------------------------------------------------------
# Blender Operators


class FYM_OT_attr_visibility(bpy.types.Operator):
    """Run fymesher visibility and write `fym_visibility` (FACE FLOAT) + `fym_component` (FACE INT) onto original polygons"""

    bl_idname = "fymesher.attr_visibility"
    bl_label = "Visibility -> Attributes"
    bl_options = {"REGISTER", "UNDO"}

    dirs: bpy.props.IntProperty(name="Directions", default=64, min=2, max=4096)
    seed: bpy.props.IntProperty(name="Seed", default=20261201, min=0)
    write_components: bpy.props.BoolProperty(name="Also write fym_component", default=True)

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            s = compute_visibility_attributes(obj, dirs=self.dirs, seed=self.seed,
                                              write_components=self.write_components)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fym_visibility written on {s['polygons']} polys (mean={s['mean_score']})")
        return {"FINISHED"}


class FYM_OT_attr_features(bpy.types.Operator):
    """Run fymesher features and write `fym_feature` (EDGE BOOLEAN) onto original mesh edges"""

    bl_idname = "fymesher.attr_features"
    bl_label = "Features -> Attribute"
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[("dihedral", "Dihedral", "Single-edge dihedral angle"), ("voting", "Voting", "Multi-ring normal voting")],
        default="dihedral",
    )
    angle_deg: bpy.props.FloatProperty(name="Angle (deg)", default=35.0, min=0.0, max=180.0)

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            s = compute_feature_attributes(obj, mode=self.mode, angle_deg=self.angle_deg)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fym_feature: {s['feature_edges']}/{s['mesh_edges']} edges marked")
        return {"FINISHED"}


class FYM_OT_attr_components(bpy.types.Operator):
    """Compute edge-connected shell IDs and write `fym_component` (FACE INT) onto original polygons"""

    bl_idname = "fymesher.attr_components"
    bl_label = "Components -> Attribute"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            s = compute_component_attributes(obj)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fym_component: {s['components']} component(s) on {s['polygons']} polys")
        return {"FINISHED"}


class FYM_OT_attr_structure(bpy.types.Operator):
    """Run structure region fitting and write `fym_term_id` + `fym_term_kind` (FACE INT) onto original polygons"""

    bl_idname = "fymesher.attr_structure"
    bl_label = "Structure Labels -> Attributes"
    bl_options = {"REGISTER", "UNDO"}

    angle_deg: bpy.props.FloatProperty(name="Crease angle (deg)", default=35.0, min=0.0, max=180.0)

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            s = compute_structure_attributes(obj, angle_deg=self.angle_deg)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"structure ({s['backend']}): {s['terms']} term(s) on {s['polygons']} polys")
        return {"FINISHED"}


class FYM_OT_attr_landmarks(bpy.types.Operator):
    """Run ring landmark detection and write `fym_landmark` + `fym_landmark_kind` (POINT INT) onto vertices"""

    bl_idname = "fymesher.attr_landmarks"
    bl_label = "Ring Landmarks -> Attribute"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            s = compute_landmark_attributes(obj)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"landmarks ({s['backend']}): {s['landmarks']} landmark(s) on {s['vertices']} verts")
        return {"FINISHED"}


class FYM_OT_attr_init_protect(bpy.types.Operator):
    """Initialise or update `fym_protect` (FACE FLOAT) on the active mesh (optionally boosting selected faces)"""

    bl_idname = "fymesher.attr_init_protect"
    bl_label = "Init / Set fym_protect"
    bl_options = {"REGISTER", "UNDO"}

    base_weight: bpy.props.FloatProperty(name="Base weight", default=1.0, min=0.0)
    selected_weight: bpy.props.FloatProperty(name="Selected weight", default=10.0, min=0.0)
    use_face_selection: bpy.props.BoolProperty(name="Boost selected faces", default=True)

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        me = obj.data
        vals = [
            float(self.selected_weight) if (self.use_face_selection and p.select) else float(self.base_weight)
            for p in me.polygons
        ]
        write_mesh_attribute(me, ATTR_PROTECT, "FACE", "FLOAT", vals)
        self.report({"INFO"}, f"fym_protect written on {len(vals)} polys")
        return {"FINISHED"}


class FYM_OT_decimate_with_weights(bpy.types.Operator):
    """Decimate active mesh using `fym_protect` (evaluated, including Geometry Nodes modifiers) as `--weights`, writing a new object"""

    bl_idname = "fymesher.decimate_with_weights"
    bl_label = "Decimate with fym_protect"
    bl_options = {"REGISTER", "UNDO"}

    target_faces: bpy.props.IntProperty(name="Target faces", default=1000, min=4)
    protect_attr: bpy.props.StringProperty(name="Protect attribute", default=ATTR_PROTECT)
    use_evaluated: bpy.props.BoolProperty(name="Use evaluated modifiers", default=True)
    use_feature_creases: bpy.props.BoolProperty(name="Pass fym_feature as creases", default=False)
    crease_deg: bpy.props.FloatProperty(name="Crease angle (deg)", default=35.0, min=0.0, max=180.0)
    crease_weight: bpy.props.FloatProperty(name="Crease weight", default=100.0, min=0.0)
    output_name: bpy.props.StringProperty(name="Output object name", default="")
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)")

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            out_obj, rep = decimate_with_protect_attribute(
                obj,
                target_faces=self.target_faces,
                protect_attr=self.protect_attr,
                use_evaluated=self.use_evaluated,
                use_feature_creases=self.use_feature_creases,
                crease_deg=self.crease_deg,
                crease_weight=self.crease_weight,
                output_name=self.output_name or None,
                allow_open=self.allow_open,
            )
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"decimated -> {out_obj.name} ({len(out_obj.data.polygons)} tris); "
                              f"{out_obj['fymesher_watertight_summary']}")
        return {"FINISHED"}


class FYM_OT_edges_to_guides(bpy.types.Operator):
    """Export selected, sharp, freestyle, or `fym_feature` edges into fymesher guide loops & feature strokes"""

    bl_idname = "fymesher.edges_to_guides"
    bl_label = "Edges / Marks -> Guide Loops"
    bl_options = {"REGISTER", "UNDO"}

    source: bpy.props.EnumProperty(
        name="Edge source",
        items=[
            ("SELECTED", "Selected edges", "Currently selected edges"),
            ("SHARP", "Sharp edges", "Edges marked Sharp (sharp_edge)"),
            ("FREESTYLE", "Freestyle edges", "Edges marked Freestyle (freestyle_edge)"),
            ("FEATURE_ATTR", "fym_feature attr", "Edges where fym_feature is True"),
        ],
        default="SELECTED",
    )
    keep: bpy.props.EnumProperty(name="Loop keep", items=operators.KEEP_ITEMS, default="exact")
    open_kind: bpy.props.EnumProperty(name="Open chain kind", items=operators.KIND_ITEMS, default="feature")
    clear_existing: bpy.props.BoolProperty(name="Clear existing guides", default=False)
    filepath: bpy.props.StringProperty(name="Optional guides JSON path", subtype="FILE_PATH", default="")

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            res = edges_to_guides(
                obj,
                source=self.source,
                keep=self.keep,
                open_kind=self.open_kind,
                clear_existing=self.clear_existing,
                filepath=self.filepath,
            )
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{res['source']}: +{res['loops_added']} loops, +{res['strokes_added']} strokes")
        return {"FINISHED"}


class FYM_OT_add_geo_group(bpy.types.Operator):
    """Attach one of fymesher's native Geometry Nodes helper groups to the active mesh"""

    bl_idname = "fymesher.add_geo_group"
    bl_label = "Add Fymesher GeoNodes Group"
    bl_options = {"REGISTER", "UNDO"}

    group: bpy.props.EnumProperty(
        name="Group",
        items=[
            ("VISUALISE", "Visualise Attribute", "Colour faces by a scalar fym_* attribute (red->yellow->green)"),
            ("SELECT_LABEL", "Select by Label", "Select / isolate faces where fym_term_id / fym_component == Label"),
            ("BUILD_PROTECT", "Build fym_protect", "Compute fym_protect from visibility < x OR painted mask"),
        ],
        default="VISUALISE",
    )

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        mod = geo_groups.attach_geo_group(obj, self.group)
        self.report({"INFO"}, f"Attached Geometry Nodes modifier '{mod.name}' ({mod.node_group.name})")
        return {"FINISHED"}


_classes = (
    FYM_OT_attr_visibility,
    FYM_OT_attr_features,
    FYM_OT_attr_components,
    FYM_OT_attr_structure,
    FYM_OT_attr_landmarks,
    FYM_OT_attr_init_protect,
    FYM_OT_decimate_with_weights,
    FYM_OT_edges_to_guides,
    FYM_OT_add_geo_group,
)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
