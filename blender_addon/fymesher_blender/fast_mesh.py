"""FYM-B6: Blender mesh <-> numpy buffers with `foreach_get` / `foreach_set` in each attribute's native dtype (float32
/ int32 / bool: a plain memcpy in Blender's RNA layer; a float64 / int64 buffer goes through a per-element conversion).

Export side: `tri_arrays` (positions + triangles: the CLI's geometry input), `mesh_data` (the whole mesh, lossless:
polygons, edges, corner edges and every non-internal attribute: UV maps, colour attributes, `sharp_edge`, `uv_seam`,
`sharp_face`, `material_index`, `custom_normal`, user attributes), `glb_mesh` (what the attribute boxes send).
Import side: `new_mesh` (MeshData -> bpy mesh: polygons stay polygons) and `mesh_from_glb`.

Which mesh is read (`source_mesh`): the EVALUATED mesh (modifiers applied, as the viewport shows it) when the object
has enabled viewport modifiers and `evaluated` is True, else `obj.data` itself (no copy). Coordinates: object space
(local); `glb_mesh` adds the world matrix as the GLB node matrix (world, as the glTF exporter did).
"""

from __future__ import annotations

import contextlib
import time

import bpy
import numpy as np

from . import fast_io
from .fast_io import ATTR_TYPES, Attr, GlbMesh, MeshData

TOPOLOGY = ("position", ".edge_verts", ".corner_vert", ".corner_edge")
STAGES: list[dict] = []  # FYM-B6: (stage, seconds, n) of the last bridge calls, newest last (measurement + tests)


def _stage(name, t0, n=0):
    STAGES.append({"stage": name, "seconds": time.perf_counter() - t0, "n": int(n)})
    del STAGES[:-200]


def has_modifiers(obj) -> bool:
    return any(m.show_viewport for m in getattr(obj, "modifiers", []))


@contextlib.contextmanager
def source_mesh(obj, evaluated: bool = True):
    """Yield the mesh to export: obj.data (no modifiers / evaluated False) or a temporary evaluated copy."""
    t0 = time.perf_counter()
    if not evaluated or not has_modifiers(obj):
        _stage("mesh_access", t0)
        yield obj.data
        return
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    _stage("mesh_access", t0, len(me.polygons))
    try:
        yield me
    finally:
        ev.to_mesh_clear()


def _get(coll, field, n, dtype, comps=1):
    a = np.empty(n * comps, dtype=dtype)
    if n:
        coll.foreach_get(field, a)
    return a.reshape(n, comps) if comps > 1 else a


def _attr_get(a, n) -> np.ndarray:
    dt, comps, field = ATTR_TYPES[a.data_type]
    if a.data_type == "BOOLEAN":
        return _get(a.data, field, n, bool, comps).view(np.uint8)
    try:
        return _get(a.data, field, n, dt, comps)
    except (TypeError, ValueError):  # RNA refuses this buffer type: go through int32 / float32
        wide = np.float32 if np.dtype(dt).kind == "f" else np.int32
        return _get(a.data, field, n, wide, comps).astype(dt)


def _attr_set(a, values: np.ndarray) -> None:
    dt, _comps, field = ATTR_TYPES[a.data_type]
    if a.data_type == "BOOLEAN":
        a.data.foreach_set(field, np.ascontiguousarray(values, dtype=np.uint8).view(bool).reshape(-1))
        return
    try:
        a.data.foreach_set(field, np.ascontiguousarray(values, dtype=dt).reshape(-1))
    except (TypeError, ValueError):
        wide = np.float32 if np.dtype(dt).kind == "f" else np.int32
        a.data.foreach_set(field, np.ascontiguousarray(values, dtype=wide).reshape(-1))


def positions(me) -> np.ndarray:
    return _get(me.attributes["position"].data, "vector", len(me.vertices), np.float32, 3)


def poly_sizes(me) -> np.ndarray:
    return _get(me.polygons, "loop_total", len(me.polygons), np.int32)


def corner_verts(me) -> np.ndarray:
    return _get(me.attributes[".corner_vert"].data, "value", len(me.loops), np.int32)


def tri_loops(me, sizes=None) -> np.ndarray:
    """(T, 3) loop (corner) indices of the triangulation: the corners themselves when every polygon is a triangle
    (= loop_triangles for triangles), else Blender's loop_triangles."""
    sizes = poly_sizes(me) if sizes is None else sizes
    if len(sizes) == 0 or (int(sizes.min()) == 3 and int(sizes.max()) == 3):
        return np.arange(len(me.loops), dtype=np.int32).reshape(-1, 3)
    t0 = time.perf_counter()
    me.calc_loop_triangles()
    lt = _get(me.loop_triangles, "loops", len(me.loop_triangles), np.int32, 3)
    _stage("triangulate", t0, len(lt))
    return lt


def tri_polys(me, sizes=None) -> np.ndarray:
    sizes = poly_sizes(me) if sizes is None else sizes
    if len(sizes) == 0 or (int(sizes.min()) == 3 and int(sizes.max()) == 3):
        return np.arange(len(sizes), dtype=np.int32)
    me.calc_loop_triangles()
    return _get(me.loop_triangles, "polygon_index", len(me.loop_triangles), np.int32)


def tri_arrays(me) -> tuple[np.ndarray, np.ndarray]:
    """(positions (V, 3) float32, triangles (T, 3) int32): the same triangles as loop_triangles."""
    t0 = time.perf_counter()
    pos = positions(me)
    cv = corner_verts(me)
    sizes = poly_sizes(me)
    _stage("attr_read", t0, len(cv))
    tris = cv[tri_loops(me, sizes)]
    return pos, tris


def mesh_data(me, materials=None) -> MeshData:
    """The whole mesh, lossless (see module doc)."""
    t0 = time.perf_counter()
    md = MeshData(positions(me), corner_verts(me), poly_sizes(me))
    md.edges = _get(me.attributes[".edge_verts"].data, "value", len(me.edges), np.int32, 2)
    md.corner_edges = _get(me.attributes[".corner_edge"].data, "value", len(me.loops), np.int32)
    n_of = {"POINT": len(me.vertices), "EDGE": len(me.edges), "FACE": len(me.polygons), "CORNER": len(me.loops)}
    for a in me.attributes:
        if a.name in TOPOLOGY or a.name.startswith(".") or a.data_type not in ATTR_TYPES or a.domain not in n_of:
            continue
        md.attrs.append(Attr(a.name, a.domain, a.data_type, _attr_get(a, n_of[a.domain])))
    mats = me.materials if materials is None else materials
    md.materials = [m.name if m is not None else "" for m in mats]
    uv_active = me.uv_layers.active
    uv_render = next((u for u in me.uv_layers if u.active_render), None)
    ca = me.color_attributes
    md.meta.update({
        "uv_active": uv_active.name if uv_active else None,
        "uv_render": uv_render.name if uv_render else None,
        "color_active": ca.active_color.name if ca.active_color is not None else None,
        "color_default": ca.default_color_name or None,
    })
    _stage("attr_read", t0, len(md.corner_verts))
    return md


def active_color(me):
    ca = me.color_attributes
    return ca.active_color if ca.active_color is not None else (ca[0] if len(ca) else None)


def glb_mesh(obj, me, *, matrix=True) -> GlbMesh:
    """What the attribute boxes send: triangles, per-corner UV maps (up to 4, the CLI's TEXCOORD_0..3), the active
    colour attribute (linear RGBA per corner), corner normals, material per triangle, the world matrix."""
    t0 = time.perf_counter()
    pos = positions(me)
    cv = corner_verts(me)
    sizes = poly_sizes(me)
    tl = tri_loops(me, sizes)
    t1 = time.perf_counter()
    corners = tl.reshape(-1)
    tris = cv[tl]
    nl = len(me.loops)
    uvs = []
    for layer in list(me.uv_layers)[:4]:
        a = me.attributes.get(layer.name)
        uv = _get(a.data, "vector", nl, np.float32, 2) if a is not None else _get(layer.uv, "vector", nl, np.float32, 2)
        uvs.append(uv[corners])
    col = None
    c = active_color(me)
    if c is not None:
        n = len(me.vertices) if c.domain == "POINT" else nl
        vals = _get(c.data, "color", n, np.float32, 4)
        col = vals[cv[corners]] if c.domain == "POINT" else vals[corners]
    nrm = _get(me.corner_normals, "vector", nl, np.float32, 3)[corners] if nl else None
    mi_attr = me.attributes.get("material_index")
    if mi_attr is not None and mi_attr.domain == "FACE":
        pmat = _get(mi_attr.data, "value", len(me.polygons), np.int32)
        tri_poly = (np.arange(len(sizes), dtype=np.int32) if len(tl) == len(sizes) else tri_polys(me, sizes))
        tmat = pmat[tri_poly]
    else:
        tmat = np.zeros(len(tl), dtype=np.int32)
    mats = []
    for m in obj.data.materials:
        bc = list(m.diffuse_color) if m is not None else [1, 1, 1, 1]
        mats.append({"name": m.name if m is not None else "", "base_color": bc})
    if mats:
        tmat = np.clip(tmat, 0, len(mats) - 1)
    g = GlbMesh(pos, tris.astype(np.int32), tmat.astype(np.int32), mats, uvs, col, nrm,
                np.array(obj.matrix_world, dtype=np.float64) if matrix else None)
    STAGES.append({"stage": "attr_read", "seconds": time.perf_counter() - t1 + (t1 - t0), "n": len(corners)})
    return g


# ---------------------------------------------------------------------------------------------------------------------
# import


def _set(coll, field, arr):
    if len(arr):
        coll.foreach_set(field, np.ascontiguousarray(arr).reshape(-1))


def new_mesh(name, md: MeshData, *, materials=None, validate_degenerate=True):
    """MeshData -> a new bpy mesh with foreach_set (polygons stay polygons; edges / corner edges / every attribute of a
    lossless MeshData are restored bit for bit). `materials`: name -> bpy material resolver (default: the material of
    that exact name in this file, a new one when missing)."""
    t0 = time.perf_counter()
    fast_io.check_topology(md)
    me = bpy.data.meshes.new(name)
    try:
        return _fill_mesh(me, t0, md, materials, validate_degenerate)
    except BaseException:
        _discard_mesh(me)
        raise


def _discard_mesh(me) -> None:
    """Remove a mesh this module allocated when a later step failed (no leaked name.001 datablock); never masks the
    original exception."""
    try:
        bpy.data.meshes.remove(me)
    except Exception:
        pass


def _fill_mesh(me, t0, md, materials, validate_degenerate):
    nv, nl, nf = len(md.positions), len(md.corner_verts), len(md.poly_sizes)
    me.vertices.add(nv)
    _set(me.attributes["position"].data, "vector", np.asarray(md.positions, dtype=np.float32))
    exact_edges = md.edges is not None and md.corner_edges is not None
    if exact_edges:
        me.edges.add(len(md.edges))
        _set(me.attributes[".edge_verts"].data, "value", np.asarray(md.edges, dtype=np.int32))
    me.loops.add(nl)
    _set(me.attributes[".corner_vert"].data, "value", np.asarray(md.corner_verts, dtype=np.int32))
    if exact_edges:
        _set(me.attributes[".corner_edge"].data, "value", np.asarray(md.corner_edges, dtype=np.int32))
    me.polygons.add(nf)
    _set(me.polygons, "loop_start", md.loop_starts)
    me.update(calc_edges=not exact_edges)
    _stage("mesh_build", t0, nf)
    t1 = time.perf_counter()
    for a in md.attrs:
        if a.data_type not in ATTR_TYPES:
            continue
        if a.name == "custom_normal" and a.data_type == "INT16_2D":
            ex = me.attributes.get("custom_normal")
            if ex is not None:
                me.attributes.remove(ex)
        attr = me.attributes.get(a.name)
        if attr is None or attr.domain != a.domain or attr.data_type != a.data_type:
            if attr is not None:
                me.attributes.remove(attr)
            attr = me.attributes.new(a.name, a.data_type, a.domain)
        _attr_set(attr, a.values)
    _restore_meta(me, md.meta)
    by_name = materials if materials is not None else bpy.data.materials.get  # the container: same names, same file
    for nm in md.materials:
        me.materials.append(_material(nm, None, by_name) if nm else None)
    if validate_degenerate and fast_io.degenerate_polys(md):
        me.validate(verbose=False, clean_customdata=False)
    _stage("attr_write", t1, nl)
    return me


def _restore_meta(me, meta):
    names = [u.name for u in me.uv_layers]
    if meta.get("uv_active") in names:
        me.uv_layers.active_index = names.index(meta["uv_active"])
    if meta.get("uv_render") in names:
        me.uv_layers[meta["uv_render"]].active_render = True
    ca = me.color_attributes
    if meta.get("color_active") and meta["color_active"] in ca:
        ca.active_color_name = meta["color_active"]
    if meta.get("color_default") and meta["color_default"] in ca:
        ca.render_color_index = ca.find(meta["color_default"])


def _material(name, base_color, resolver):
    """The resolver's material, else a material this bridge made before with that name (tag `fymesher_bridge`), else
    a new one (the base colour on diffuse_color and, when it has one, the Principled BSDF)."""
    if resolver is not None:
        m = resolver(name)
        if m is not None:
            return m
    m = bpy.data.materials.get(name)
    if m is not None and m.get("fymesher_bridge"):
        return m
    m = bpy.data.materials.new(name)
    m["fymesher_bridge"] = True
    if base_color is not None:
        c = [float(x) for x in (list(base_color) + [1.0] * 4)[:4]]
        m.diffuse_color = c
        try:
            for nd in m.node_tree.nodes if m.node_tree else []:
                if nd.type == "BSDF_PRINCIPLED":
                    nd.inputs["Base Color"].default_value = c
        except (AttributeError, KeyError, TypeError):
            pass
    return m


def mesh_from_glb(name, g: GlbMesh, *, materials=None, uv_names=None, color_name="Color", normals=True):
    """GlbMesh -> bpy mesh: triangles (welded positions), UV maps (`uv_names` or UVMap, UVMap.001 ...), the colour as a
    FLOAT_COLOR corner attribute, custom normals from NORMAL, one material slot per glTF material."""
    md = MeshData(g.positions, fast_io.indices_to_int32(g.tris), np.full(len(g.tris), 3, dtype=np.int32))
    for i, uv in enumerate(g.uvs):
        nm = uv_names[i] if uv_names and i < len(uv_names) and uv_names[i] else ("UVMap" if i == 0 else f"UVMap.{i:03d}")
        md.attrs.append(Attr(nm, "CORNER", "FLOAT2", uv))
    if g.color is not None:
        md.attrs.append(Attr(color_name, "CORNER", "FLOAT_COLOR", g.color))
    if len(g.materials) > 1 or (g.materials and g.materials[0].get("name")):
        md.attrs.append(Attr("material_index", "FACE", "INT", g.tri_material.astype(np.int32)))
    me = new_mesh(name, md)
    try:
        t0 = time.perf_counter()
        for m in g.materials:
            me.materials.append(_material(m["name"], m.get("base_color"), materials) if m.get("name") else None)
        if g.color is not None:
            me.color_attributes.active_color_name = color_name
        if normals and g.normals is not None and len(g.normals):
            sf = me.attributes.get("sharp_face")
            if sf is not None:
                me.attributes.remove(sf)  # smooth shading, as the glTF importer does when NORMAL is present
            set_corner_normals(me, g.normals)
        _stage("attr_write", t0, len(g.tris))
        return me
    except BaseException:
        _discard_mesh(me)
        raise


def set_corner_normals(me, normals) -> None:
    """Custom normals per corner: a FLOAT_VECTOR `custom_normal` corner attribute (Blender 5's free normals: a memcpy,
    kept bit for bit), else normals_split_custom_set (older Blender: about 5.6 s per million corners)."""
    n = np.ascontiguousarray(normals, dtype=np.float32).reshape(-1)
    ex = me.attributes.get("custom_normal")
    if ex is not None:
        me.attributes.remove(ex)
    try:
        a = me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
        a.data.foreach_set("vector", n)
        me.update()
        if me.has_custom_normals:
            return
        me.attributes.remove(me.attributes["custom_normal"])
    except (RuntimeError, TypeError, KeyError):
        pass
    me.normals_split_custom_set(n.reshape(-1, 3))


def link_object(name, me, coll):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob
