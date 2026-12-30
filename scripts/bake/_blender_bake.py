"""Blender side of scripts/bake/bake.py. Run only by bake.py:

    blender -b --factory-startup -P _blender_bake.py -- <job.json>

The job file carries every path and number (nothing is interpolated into python source). The script bakes
selected-to-active (high objects selected, the low mesh active) with Cycles on the CPU, writes the PNG maps and
`low_baked.glb` into job["stage"], and a result JSON to job["result"]. On any error it writes {"error": "..."}
there and exits 1.
"""
import gc
import json
import math
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

try:
    _HERE = str(Path(__file__).resolve().parent)
except NameError:  # -P without __file__: bake.py runs us from its own directory
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)
import bake_mem as bm  # noqa: E402


class BakeError(Exception):
    pass


_TRACE = None


def trace(stage_name):
    """Opt-in memory trace (job["trace"] = path): one line 'stage rss_mb hwm_mb' per call, from /proc/self/status."""
    if not _TRACE:
        return
    rss = hwm = 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) // 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) // 1024
    with open(_TRACE, "a") as f:
        f.write(f"{stage_name} {rss} {hwm}\n")


def argv_after_dashes():
    a = sys.argv
    return a[a.index("--") + 1:] if "--" in a else []


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_model(path, ext=None):
    before = set(bpy.data.objects)
    ext = (ext or Path(path).suffix).lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        raise BakeError(f"unsupported extension {ext}")
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise BakeError(f"{Path(path).name}: no mesh objects after import")
    # bake world transforms into the mesh data, drop parents / empties;
    # snapshot world matrices first (handles mesh-parented-to-mesh) and make instanced
    # (multi-user) mesh datablocks single-user so transform_apply never aborts.
    world_mats = [o.matrix_world.copy() for o in meshes]
    for o, mw in zip(meshes, world_mats):
        if o.data is not None and o.data.users > 1:
            o.data = o.data.copy()
        o.parent = None
        o.matrix_world = mw
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return meshes


def _active_output(nt):
    outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    act = [n for n in outs if getattr(n, "is_active_output", False)]
    return (act or outs or [None])[0]


def _principled(mat):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return None
    return next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def _src(bsdf, name):
    """(linked from-socket or None, default value) of a Principled input."""
    inp = bsdf.inputs[name]
    if inp.links:
        return inp.links[0].from_socket, None
    v = inp.default_value
    try:
        v = tuple(v)
    except TypeError:
        v = float(v)
    return None, v


def _feed(nt, src, value, dst_socket):
    if src is not None:
        nt.links.new(src, dst_socket)
    elif isinstance(value, tuple):
        dst_socket.default_value = value
    else:
        dst_socket.default_value = (value, value, value, 1.0) if dst_socket.type == "RGBA" else value


# Values a material without a Principled BSDF (glTF unlit, custom shaders) or a face without a material bakes as.
NON_PRINCIPLED = {"alpha": 1.0, "metallic": 0.0, "roughness": 1.0, "emission": (0.0, 0.0, 0.0)}


def wire_pass(kind, nt, bsdf, em, emission_scale=1.0):
    """Feed the Emission node `em` with the channel `kind` of the material's Principled BSDF (`bsdf`; None = not a
    Principled material). Returns False when the material is to be left as it is (base colour of a non-Principled
    material: the old behaviour, its own shader is baked by the EMIT pass)."""
    if kind == "basecolor":
        if bsdf is None:
            return False
        src, val = _src(bsdf, "Base Color")
        _feed(nt, src, val, em.inputs["Color"])
    elif kind == "alpha":
        if bsdf is None:
            _feed(nt, None, NON_PRINCIPLED["alpha"], em.inputs["Color"])
        else:
            src, val = _src(bsdf, "Alpha")
            _feed(nt, src, val, em.inputs["Color"])
    elif kind == "metalrough":
        cc = nt.nodes.new("ShaderNodeCombineColor")
        cc.mode = "RGB"
        cc.inputs["Red"].default_value = 1.0
        if bsdf is None:
            cc.inputs["Green"].default_value = NON_PRINCIPLED["roughness"]
            cc.inputs["Blue"].default_value = NON_PRINCIPLED["metallic"]
        else:
            for sock, name in (("Green", "Roughness"), ("Blue", "Metallic")):
                src, val = _src(bsdf, name)
                _feed(nt, src, val, cc.inputs[sock])
        nt.links.new(cc.outputs["Color"], em.inputs["Color"])
    elif kind == "emission":
        if bsdf is None:
            em.inputs["Color"].default_value = NON_PRINCIPLED["emission"] + (1.0,)
            em.inputs["Strength"].default_value = 1.0
        else:
            src, val = _src(bsdf, "Emission Color")
            _feed(nt, src, val, em.inputs["Color"])
            ssrc, sval = _src(bsdf, "Emission Strength")
            if ssrc is not None:
                mul = nt.nodes.new("ShaderNodeMath")
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = 1.0 / emission_scale
                nt.links.new(ssrc, mul.inputs[0])
                nt.links.new(mul.outputs["Value"], em.inputs["Strength"])
            else:
                em.inputs["Strength"].default_value = float(sval) / emission_scale
    else:
        raise BakeError(f"unknown emission pass {kind}")
    return True


class EmitOverride:
    """While active, every high material's surface is an Emission shader fed with one channel (wire_pass); faces
    without a material get a temporary constant material. Everything is restored on exit (node links, temporary
    nodes, material slots), so passes can follow each other in any order."""

    def __init__(self, highs, kind, emission_scale=1.0):
        self.highs, self.kind, self.scale = highs, kind, emission_scale
        self.created = []   # (node_tree, node)
        self.relink = []    # (node_tree, output socket, previous from-socket or None)
        self.slots = []     # (obj, None) appended slot | (obj, [materials])
        self.tmp_mat = None

    def _tmp_material(self):
        if self.tmp_mat is None:
            m = bpy.data.materials.new("_bake_pass_const")
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.clear()
            em = nt.nodes.new("ShaderNodeEmission")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            wire_pass(self.kind if self.kind != "basecolor" else "alpha", nt, None, em, self.scale)
            if self.kind == "basecolor":
                em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            self.tmp_mat = m
        return self.tmp_mat

    def __enter__(self):
        seen = set()
        for h in self.highs:
            if len(h.material_slots) == 0:
                h.data.materials.append(self._tmp_material())
                self.slots.append((h, None))
                continue
            if any(s.material is None for s in h.material_slots):
                self.slots.append((h, [s.material for s in h.material_slots]))
                for s in h.material_slots:
                    if s.material is None:
                        s.material = self._tmp_material()
            for s in h.material_slots:
                mat = s.material
                if mat is None or mat.as_pointer() in seen or mat is self.tmp_mat:
                    continue
                seen.add(mat.as_pointer())
                if not mat.use_nodes:
                    mat.use_nodes = True  # a node-less material: Blender gives it a default Principled tree
                nt = mat.node_tree
                out = _active_output(nt)
                if out is None:
                    out = nt.nodes.new("ShaderNodeOutputMaterial")
                    self.created.append((nt, out))
                em = nt.nodes.new("ShaderNodeEmission")
                before = set(nt.nodes)
                if not wire_pass(self.kind, nt, _principled(mat), em, self.scale):
                    nt.nodes.remove(em)
                    continue
                self.created.extend((nt, n) for n in set(nt.nodes) - before)
                self.created.append((nt, em))
                sock = out.inputs["Surface"]
                self.relink.append((nt, sock, sock.links[0].from_socket if sock.links else None))
                nt.links.new(em.outputs["Emission"], sock)
        return self

    def __exit__(self, *exc):
        for nt, sock, prev in self.relink:
            for lk in list(sock.links):
                nt.links.remove(lk)
            if prev is not None:
                nt.links.new(prev, sock)
        for nt, n in reversed(self.created):
            try:
                nt.nodes.remove(n)
            except (RuntimeError, ReferenceError):
                pass
        for h, orig in self.slots:
            if orig is None:
                h.data.materials.clear()
            else:
                for s, mat in zip(h.material_slots, orig):
                    s.material = mat
        if self.tmp_mat is not None:
            bpy.data.materials.remove(self.tmp_mat)
        return False


def _unique_mats(highs):
    """Materials of the high objects (by datablock pointer), plus None when some face / object has none."""
    out, seen = [], set()
    for h in highs:
        if len(h.material_slots) == 0:
            if None not in seen:
                seen.add(None)
                out.append(None)
            continue
        for s in h.material_slots:
            key = s.material.as_pointer() if s.material is not None else None
            if key not in seen:
                seen.add(key)
                out.append(s.material)
    return out


def resolve_double_sided(mode, highs):
    """Baked material doubleSided flag: 'on' -> True, 'off' -> False, 'auto' -> False only when every high material
    exists and is single-sided (use_backface_culling True on import)."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    mats = _unique_mats(highs)
    if not mats:
        return True
    return not all(m is not None and bool(m.use_backface_culling) for m in mats)


def static_value(highs, kind, emission_scale=1.0):
    """The one value every high material gives the channel `kind` WITHOUT any texture or node input (metalrough:
    (metallic, roughness); emission: linear (r, g, b) after strength; alpha: a float), or None when some material
    drives it from a node (then the channel has to be baked) or the materials differ."""
    vals = set()
    for mat in _unique_mats(highs):
        b = _principled(mat)
        if b is None:
            v = {"metalrough": (NON_PRINCIPLED["metallic"], NON_PRINCIPLED["roughness"]),
                 "emission": NON_PRINCIPLED["emission"], "alpha": NON_PRINCIPLED["alpha"]}[kind]
        elif kind == "metalrough":
            (sm, vm), (sr, vr) = _src(b, "Metallic"), _src(b, "Roughness")
            if sm is not None or sr is not None:
                return None
            v = (vm, vr)
        elif kind == "emission":
            (sc, vc), (ss, vs) = _src(b, "Emission Color"), _src(b, "Emission Strength")
            if ss is None and vs == 0.0:
                v = (0.0, 0.0, 0.0)
            elif sc is not None or ss is not None:
                return None
            else:
                v = tuple(c * vs / emission_scale for c in vc[:3])
        else:
            s_, va = _src(b, "Alpha")
            if s_ is not None:
                return None
            v = va
        vals.add(tuple(round(x, 4) for x in v) if isinstance(v, tuple) else round(v, 4))
    return vals.pop() if len(vals) == 1 else None


def emission_scale_of(highs):
    """Largest unlinked Emission Strength (>= 1): the emission map is baked as colour x strength / scale (so an 8-bit
    texture does not clip a strength of e.g. 5) and the scale is exported as the emissive strength."""
    sc, linked = 1.0, False
    for mat in _unique_mats(highs):
        b = _principled(mat)
        if b is None:
            continue
        s_, v = _src(b, "Emission Strength")
        if s_ is not None:
            linked = True
        else:
            sc = max(sc, float(v))
    return sc, linked


def join_objects(objs):
    if len(objs) == 1:
        return objs[0]
    # Unify active UV layer names before join so Blender merges them into one layer.
    for o in objs:
        layer = o.data.uv_layers.active
        if layer is not None and layer.name != "UVMap":
            if "UVMap" in o.data.uv_layers:
                o.data.uv_layers["UVMap"].name = "_uv_old"
            layer.name = "UVMap"
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def triangulate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    m = obj.modifiers.new("tri", "TRIANGULATE")
    m.quad_method = "BEAUTY"
    m.ngon_method = "BEAUTY"
    bpy.ops.object.modifier_apply(modifier=m.name)


def bbox_diag(objs):
    pts = []
    for o in objs:
        a = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", a)
        pts.append(a.reshape(-1, 3))
    p = np.concatenate(pts)
    return float(np.linalg.norm(p.max(0) - p.min(0))), p.min(0), p.max(0)


def smart_unwrap(obj, size, margin_px):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    while len(obj.data.uv_layers):
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=max(0.002, 2.0 * margin_px / size))
    bpy.ops.object.mode_set(mode="OBJECT")


def uv_stats(obj):
    layer = obj.data.uv_layers.active
    if layer is None:
        return None
    a = np.empty(len(layer.data) * 2, dtype=np.float32)
    layer.data.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    return a.min(0), a.max(0)


def make_target_material(obj, image):
    """Single material on the low mesh with an active Image Texture node -> bake target."""
    old = [m for m in obj.data.materials if m is not None and m.name.startswith("bake_target")]
    obj.data.materials.clear()
    for m in old:
        if m.users == 0:
            bpy.data.materials.remove(m)
    mat = bpy.data.materials.new("bake_target")
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    for n in nt.nodes:
        n.select = False
    tex.select = True
    nt.nodes.active = tex
    obj.data.materials.append(mat)


def tile_active(umask, tri_boxes, size, x0, y0, w, h, single):
    """A tile needs a Cycles call when a UV triangle can touch it (UV mask halo OR exact UV triangle AABB)."""
    if single:
        return True
    if umask[max(0, y0 - 1):min(size, y0 + h + 1), max(0, x0 - 1):min(size, x0 + w + 1)].any():
        return True
    return bm.tile_active_tris(tri_boxes, x0, y0, w, h)


def set_tile_uv(low, uv0, size, tile, x0, y0):
    """Point the active UV layer at tile (x0, y0): uv' = (uv * size - (x0, y0)) / tile, so the tile image is the
    unit square. A uniform scale + shift keeps the tangent frame, so tangent-space normals are unchanged."""
    layer = low.data.uv_layers.active
    a = ((uv0.astype(np.float64) * size - np.array([x0, y0], dtype=np.float64)) / tile).astype(np.float32)
    layer.data.foreach_set("uv", a.ravel())


CONST_LSB = 1  # a baked channel whose hit texels span <= this many 8-bit steps is one constant (-> glTF factor)
EMIT_PASSES = ("mask", "basecolor", "alpha", "metalrough", "emission")
SRGB_MAPS = ("basecolor", "emission")


def bake_map(low, highs, name, job, cage, uv0, umask, tri_boxes, dst, src_ch=slice(0, 3)):
    """Bake one map tile by tile (every Cycles call sees one tile x tile image, never the whole map).

    name == "mask": `dst` is the (size, size) bool hit mask. Otherwise `dst` is a (size, size, k) uint8 map (or view)
    that receives the channels `src_ch` of the baked RGBA tile."""
    size = job["size"]
    tile = min(job.get("tile", bm.DEFAULT_TILE), size)
    grid = bm.tile_grid(size, tile)
    single = len(grid) == 1
    srgb = name in SRGB_MAPS
    image = bpy.data.images.new(f"bake_{name}", tile, tile, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    image.generated_color = (0.0, 0.0, 0.0, 0.0)
    image.alpha_mode = "STRAIGHT"
    make_target_material(low, image)
    bpy.ops.object.select_all(action="DESELECT")
    for h in highs:
        h.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    kw = dict(use_selected_to_active=True, cage_extrusion=cage["extrusion"], max_ray_distance=cage["max_ray_distance"],
              margin=0, margin_type="EXTEND", use_clear=True, target="IMAGE_TEXTURES")
    px = np.empty(tile * tile * 4, dtype=np.float32)
    try:
        for (x0, y0, w, h) in grid:
            if not tile_active(umask, tri_boxes, size, x0, y0, w, h, single):
                continue
            if not single:
                set_tile_uv(low, uv0, size, tile, x0, y0)
            if name in EMIT_PASSES:
                bpy.ops.object.bake(type="EMIT", **kw)
            elif name == "normal":
                bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT",
                                    normal_r="POS_X", normal_g="POS_Y", normal_b="POS_Z", **kw)
            else:
                bpy.ops.object.bake(type="AO", **kw)
            trace(f"{name}_tile_{x0}_{y0}_baked")
            image.pixels.foreach_get(px)
            t4 = px.reshape(tile, tile, 4)
            if name == "mask":
                dst[y0:y0 + h, x0:x0 + w] = t4[:h, :w, 3] > 0.5
            else:
                dst[y0:y0 + h, x0:x0 + w] = bm.quantize_unit(t4[:h, :w, src_ch])
    finally:
        if not single:
            set_tile_uv(low, uv0, size, size, 0, 0)  # exact: uv * size / size
        bpy.data.images.remove(image)
        del px


def uv_mask_and_overlap(low, size):
    """Texels covered by the low mesh's UV triangles, UV overlap count, and per-triangle UV AABBs.
    Uses a uint8 bitmask (1 B/texel) converted in place to a zero-copy bool view so peak memory stays unchanged."""
    me = low.data
    layer = me.uv_layers.active
    nl = len(me.loops)
    uv = np.empty(nl * 2, dtype=np.float32)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    flags = np.zeros((size, size), dtype=np.uint8)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", tris)
    tris = tris.reshape(-1, 3)
    tris_px = uv[tris] * size  # texel units, y up (row 0 = bottom, same as bpy pixels)
    bm.raster_triangles_flags(flags, tris_px)
    n_uv = 0
    n_overlap = 0
    for a in range(0, size, bm.STRIP_ROWS):
        blk = flags[a:a + bm.STRIP_ROWS]
        n_uv += int((blk & 1).sum())
        n_overlap += int(((blk & 4) != 0).sum())
        blk &= 1
    umask = flags.view(bool)
    if len(tris_px):
        tri_boxes = np.column_stack([
            tris_px[:, :, 0].min(axis=1),
            tris_px[:, :, 0].max(axis=1),
            tris_px[:, :, 1].min(axis=1),
            tris_px[:, :, 1].max(axis=1),
        ])
    else:
        tri_boxes = np.empty((0, 4), dtype=np.float64)
    return umask, n_overlap, n_uv, tri_boxes


def check_normal_orientation(low, highs, max_dist, max_samples=2048):
    """Build a small BVH on `low` (the reduced mesh) and sample up to `max_samples` faces across `highs`
    to detect whether low mesh normals oppose the high mesh (flipped normals / inverted cage direction)."""
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(low, deps)
    low_polys = low.data.polygons
    total_hi = sum(len(h.data.polygons) for h in highs)
    if total_hi == 0 or len(low_polys) == 0:
        return 0.0, 0
    stride = max(1, total_hi // max_samples)
    matched = 0
    opposed = 0
    for h in highs:
        polys = h.data.polygons
        for i in range(0, len(polys), stride):
            p = polys[i]
            loc, norm, idx, dist = bvh.find_nearest(p.center, max_dist)
            if idx is None:
                continue
            matched += 1
            if p.normal.dot(low_polys[idx].normal) < 0.0:
                opposed += 1
    del bvh
    return (100.0 * opposed / matched if matched else 0.0), matched


def inverted_normal_pct(rgb_u8, hit):
    """Fraction of hit texels whose tangent-space normal has B < 128 (N_z < 0, pointing inward), strip-by-strip."""
    n_hit = 0
    n_inv = 0
    for a in range(0, hit.shape[0], bm.STRIP_ROWS):
        m = hit[a:a + bm.STRIP_ROWS]
        k = int(m.sum())
        if k:
            n_hit += k
            n_inv += int((rgb_u8[a:a + bm.STRIP_ROWS, :, 2][m] < 128).sum())
    return 100.0 * n_inv / n_hit if n_hit else 0.0


NEUTRAL = {"normal": (0.5, 0.5, 1.0), "ao": (1.0, 1.0, 1.0)}


def coverage(hit, umask, size):
    n_uv = int(umask.sum())
    n_cov = 0
    for a in range(0, size, bm.STRIP_ROWS):
        n_cov += int((hit[a:a + bm.STRIP_ROWS] & umask[a:a + bm.STRIP_ROWS]).sum())
    return 100.0 * float(n_cov) / max(n_uv, 1), n_uv


def finish_map(name, out, hit, umask, job, stage, png_name=None, post=None):
    """Fill misses, apply the deterministic gutter in place on `out` (size, size, 3) uint8 (row strips), write the
    PNG (a streamed TGA loaded back into Blender and saved by Blender's PNG encoder, so the bytes are the ones the
    old whole-image path produced) and free the Blender image."""
    size = job["size"]
    n_uv = int(umask.sum())
    n_cov = 0
    for a in range(0, size, bm.STRIP_ROWS):
        n_cov += int((hit[a:a + bm.STRIP_ROWS] & umask[a:a + bm.STRIP_ROWS]).sum())
    # texels the rays hit but that lie outside the UV mask are kept (they are gutter-side pixels): count honestly
    cov = 100.0 * float(n_cov) / max(n_uv, 1)
    if name in ("basecolor", "metalrough", "emission"):
        mean = bm.mean_of_hits(out, hit)
        fill_val = bm.quantize_unit(mean if mean is not None else (0.5,) * out.shape[2])
    else:
        fill_val = bm.quantize_unit(NEUTRAL.get(name, (0, 0, 0)))
    bm.fill_misses(out, hit, fill_val)
    n_hit = int(hit.sum())
    added = bm.dilate_strips(out, hit, job["margin_px"])
    if post is not None:
        post(out)
    trace(f"{name}_dilated")
    tga = str(Path(stage) / f"_{name}.tga")
    bm.write_tga_rgb(tga, out)
    img = bpy.data.images.load(tga)
    # The colour space must be the one the old path used (Non-Color for normal / AO: an sRGB-tagged 8-bit image is
    # converted when saved and the bytes change). Setting it drops the loaded buffer; `img.size` re-acquires the
    # 8-bit buffer without the float copy that `pixels` would build (16 B / texel: +4 GB at 16384 px).
    img.colorspace_settings.name = "sRGB" if name in SRGB_MAPS else "Non-Color"
    if out.shape[2] == 4:
        img.alpha_mode = "STRAIGHT"
    img.size[0]
    trace(f"{name}_loaded")
    img.file_format = "PNG"
    png_name = png_name or f"{name}.png"
    path = str(Path(stage) / png_name)
    img.filepath_raw = path
    img.save()
    trace(f"{name}_png")
    bpy.data.images.remove(img)
    os.unlink(tga)
    return {
        "coverage_pct": round(cov, 3),
        "ray_miss_pct": round(100.0 - cov, 3),
        "uv_texels": n_uv,
        "gutter_texels_added": int(added),
        "png": png_name,
    }, path


# FYM-KL2 step 4 (b): nearest-point fallback for texels whose cage ray misses (faces the low invents over gaps, 60-80
# degrees to the source normal: KL1's measured cause). For every missed texel inside the low's UV mask: its point on the
# low (barycentric in the low's UV triangle, world space), the NEAREST high point (mathutils BVHTree.find_nearest over
# every high object) and a PROBE: a micro triangle just above that point, facing away from the high along the high's
# normal there, whose UV triangle covers exactly that texel's centre. The probe object is baked like the low (same
# Cycles passes, short cage: its rays start PROBE_EPS above the high point and end PROBE_EPS below it), so each missed
# texel gets the high's material value at the nearest point, for every colour channel the bake already evaluates.
PROBE_EPS_REL = 1e-4
PROBE_INSET = 0.02


def _texel_points(low, size, want):
    """(rows, cols, world points) of the texels `want` (size x size bool) whose centre lies in a low UV triangle."""
    me = low.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    loops = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    vidx = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", vidx)
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)[loops].reshape(-1, 3, 2) * size - 0.5  # texel-centre units
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    mw = np.array(low.matrix_world, dtype=np.float64)
    co = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    xyz = co[vidx].reshape(-1, 3, 3)
    taken = np.zeros_like(want)
    rows, cols, pts = [], [], []
    for t in range(nt):
        a, b, c = uv[t]
        x0, x1 = int(max(np.floor(min(a[0], b[0], c[0])), 0)), int(min(np.ceil(max(a[0], b[0], c[0])), size - 1))
        y0, y1 = int(max(np.floor(min(a[1], b[1], c[1])), 0)), int(min(np.ceil(max(a[1], b[1], c[1])), size - 1))
        if x1 < x0 or y1 < y0:
            continue
        sub = want[y0:y1 + 1, x0:x1 + 1] & ~taken[y0:y1 + 1, x0:x1 + 1]
        if not sub.any():
            continue
        yy, xx = np.nonzero(sub)
        yy, xx = yy + y0, xx + x0
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-18:
            continue
        l1 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        l2 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not inside.any():
            continue
        yy, xx = yy[inside], xx[inside]
        w = np.stack([l1[inside], l2[inside], l3[inside]], axis=1)
        taken[yy, xx] = True
        rows.append(yy)
        cols.append(xx)
        pts.append(w @ xyz[t])
    if not rows:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 3))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(pts)


def make_fallback(low, highs, hd, size, want):
    """The probe object for the texels `want` (see above) + its UV mask, UV layer copy and triangle boxes."""
    rows, cols, pts = _texel_points(low, size, want)
    trees = [(BVHTree.FromObject(h, bpy.context.evaluated_depsgraph_get()), np.array(h.matrix_world),
              np.linalg.inv(np.array(h.matrix_world)), h.data) for h in highs]
    eps = PROBE_EPS_REL * hd
    verts, uvs, keep = [], [], 0
    ang = np.array([0.0, 2.0943951, 4.1887902])
    r_uv = 0.75 / size
    from mathutils import Vector
    for i in range(len(rows)):
        pw = pts[i]
        best = None
        for t, hm, hmi, hd_ in trees:
            ploc = hmi[:3, :3] @ pw + hmi[:3, 3]
            loc, nrm, idx, _d = t.find_nearest(Vector(ploc))
            if loc is None:
                continue
            lw = hm[:3, :3] @ np.array(loc) + hm[:3, 3]
            if idx is not None and 0 <= idx < len(hd_.polygons):
                # the nearest point is often ON a boundary edge (a gap's rim): a ray aimed exactly at an edge can slip
                # past it, so aim a little inside the face (PROBE_INSET of the way to its centre)
                cw = hm[:3, :3] @ np.array(hd_.polygons[idx].center) + hm[:3, 3]
                lw = lw + PROBE_INSET * (cw - lw)
            nw = np.linalg.inv(hm[:3, :3]).T @ np.array(nrm)
            d = float(np.linalg.norm(lw - pw))
            if best is None or d < best[0]:
                best = (d, lw, nw)
        if best is None:
            continue
        _d, q, n = best
        nn = np.linalg.norm(n)
        if nn < 1e-20:
            continue
        n = n / nn
        tt = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        tt /= np.linalg.norm(tt)
        bb = np.cross(n, tt)
        c = q + eps * n
        cu = np.array([(cols[i] + 0.5) / size, (rows[i] + 0.5) / size])
        for k in range(3):  # counter-clockwise around n: the face normal is +n (away from the high, like the low's)
            verts.append(c + eps * (np.cos(ang[k]) * tt + np.sin(ang[k]) * bb))
            uvs.append(cu + r_uv * np.array([np.cos(ang[k]), np.sin(ang[k])]))
        keep += 1
    me = bpy.data.meshes.new("_fallback_probes")
    if keep:
        me.vertices.add(3 * keep)
        me.vertices.foreach_set("co", np.asarray(verts, dtype=np.float32).ravel())
        me.loops.add(3 * keep)
        me.loops.foreach_set("vertex_index", np.arange(3 * keep, dtype=np.int32))
        me.polygons.add(keep)
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * keep, 3, dtype=np.int32))
        me.polygons.foreach_set("loop_total", np.full(keep, 3, dtype=np.int32))
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32).ravel())
    me.update()
    fb = bpy.data.objects.new("_fallback_probes", me)
    bpy.context.scene.collection.objects.link(fb)
    del trees, verts
    if not keep:  # nothing missed (or nothing located): no probes, nothing to bake (an empty mesh has no UV layer)
        return {"obj": fb, "uv0": None, "umask": None, "tri_boxes": None, "cage": None,
                "texels_wanted": int(len(rows)), "probes": 0}
    uv0 = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
    umask, _ov, _n, tri_boxes = uv_mask_and_overlap(fb, size)
    cage = {"mode": "fallback", "extrusion": eps, "max_ray_distance": 3.0 * eps}
    return {"obj": fb, "uv0": uv0, "umask": umask, "tri_boxes": tri_boxes, "cage": cage,
            "texels_wanted": int(len(rows)), "probes": int(keep)}


def _hit_with_fb(hit, fb_new):
    """The texels with a value: the low's ray hits plus (FYM-KL2) the nearest-point fallback texels."""
    return hit if fb_new is None else (hit | fb_new)


def _own_rays(info, hit, umask):
    """finish_map counted the fallback texels as covered: put the low's own ray coverage back (honest ray_miss_pct)."""
    cov, _n = coverage(hit, umask, umask.shape[0])
    info["coverage_pct"] = round(cov, 3)
    info["ray_miss_pct"] = round(100.0 - cov, 3)
    return info


def bake_hit_mask(low, highs, job, cage, uv0, umask, tri_boxes):
    """Bake the 1-sample ray-hit mask first without disturbing high materials, so each map can be baked & freed one at a time."""
    mask_mat = bpy.data.materials.new("_bake_mask_emit")
    mask_mat.use_nodes = True
    nt = mask_mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    saved = []
    for h in highs:
        if len(h.material_slots) == 0:
            saved.append((h, None))
            h.data.materials.append(mask_mat)
        else:
            saved.append((h, [s.material for s in h.material_slots]))
            for s in h.material_slots:
                s.material = mask_mat
    try:
        sc = bpy.context.scene
        prev_samples = sc.cycles.samples
        sc.cycles.samples = 1
        try:
            hit = np.zeros((job["size"], job["size"]), dtype=bool)
            bake_map(low, highs, "mask", job, cage, uv0, umask, tri_boxes, hit)
            return hit
        finally:
            sc.cycles.samples = prev_samples
    finally:
        for h, orig in saved:
            if orig is None:
                h.data.materials.clear()
            else:
                for s, mat in zip(h.material_slots, orig):
                    s.material = mat
        bpy.data.materials.remove(mask_mat)


def _gltf_output_group(nt):
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gnode = nt.nodes.new("ShaderNodeGroup")
    gnode.node_tree = grp
    return gnode


def _load(path, colorspace):
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = colorspace
    return img


def build_export_material(low, paths, mat_info=None):
    """The one Principled material of the baked low mesh, wired the way Blender's glTF exporter maps it onto the glTF
    slots: base colour (+ alpha), normal, metallicRoughness (Separate Color G / B), occlusion (glTF Material Output
    group; the ORM image itself with --orm), emissive (+ KHR_materials_emissive_strength above 1)."""
    mi = mat_info or {}
    low.data.materials.clear()
    mat = bpy.data.materials.new("baked")
    mat.use_nodes = True
    mat.use_backface_culling = not bool(mi.get("double_sided", True))
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if "basecolor" in paths:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load(paths["basecolor"], "sRGB")
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        mode = mi.get("alpha_mode")
        if mode == "BLEND":
            t.image.alpha_mode = "STRAIGHT"
            nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
            mat.surface_render_method = "BLENDED"
        elif mode == "MASK":
            # the node pattern Blender's glTF importer builds for alphaMode MASK: 1 - (alpha < cutoff)
            t.image.alpha_mode = "STRAIGHT"
            lt = nt.nodes.new("ShaderNodeMath")
            lt.operation = "LESS_THAN"
            lt.inputs[1].default_value = float(mi.get("alpha_cutoff", 0.5))
            sub = nt.nodes.new("ShaderNodeMath")
            sub.operation = "SUBTRACT"
            sub.inputs[0].default_value = 1.0
            nt.links.new(t.outputs["Alpha"], lt.inputs[0])
            nt.links.new(lt.outputs["Value"], sub.inputs[1])
            nt.links.new(sub.outputs["Value"], bsdf.inputs["Alpha"])
            mat.surface_render_method = "DITHERED"
    if "normal" in paths:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load(paths["normal"], "Non-Color")
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    sep = None
    if "metalrough" in paths:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load(paths["metalrough"], "Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    else:
        if mi.get("metallic_factor") is not None:
            bsdf.inputs["Metallic"].default_value = mi["metallic_factor"]
        if mi.get("roughness_factor") is not None:
            bsdf.inputs["Roughness"].default_value = mi["roughness_factor"]
    if mi.get("orm") and sep is not None:
        nt.links.new(sep.outputs["Red"], _gltf_output_group(nt).inputs["Occlusion"])
    elif "ao" in paths:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load(paths["ao"], "Non-Color")
        nt.links.new(t.outputs["Color"], _gltf_output_group(nt).inputs["Occlusion"])
    if "emission" in paths:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load(paths["emission"], "sRGB")
        nt.links.new(t.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(mi.get("emissive_strength", 1.0))
    elif mi.get("emissive_factor") is not None:
        bsdf.inputs["Emission Color"].default_value = tuple(mi["emissive_factor"]) + (1.0,)
        bsdf.inputs["Emission Strength"].default_value = float(mi.get("emissive_strength", 1.0))
    low.data.materials.append(mat)


def main():
    job_path = argv_after_dashes()[0]
    job = json.loads(Path(job_path).read_text())
    global _TRACE
    _TRACE = job.get("trace")
    result = {"blender_version": bpy.app.version_string}
    try:
        run(job, result)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        result = {"error": f"{type(e).__name__}: {e}"}
        Path(job["result"]).write_text(json.dumps(result))
        sys.exit(1)
    Path(job["result"]).write_text(json.dumps(result, indent=1))


def run(job, result):
    stage = job["stage"]
    trace("start")
    reset_scene()
    highs = import_model(job["high"], ext=job.get("high_ext"))
    trace("import_high")
    for h in highs:
        triangulate(h)
    result["high_faces"] = int(sum(len(h.data.polygons) for h in highs))
    low = join_objects(import_model(job["low"], ext=job.get("low_ext")))
    triangulate(low)
    trace("import_low")
    result["low_faces"] = len(low.data.polygons)
    warnings = []
    if job["unwrap_smart"]:
        smart_unwrap(low, job["size"], job["margin_px"])
    st = uv_stats(low)
    if st is None:
        raise BakeError("low mesh has no UV layer")
    if float(st[0].min()) < -1e-5 or float(st[1].max()) > 1.0 + 1e-5:
        raise BakeError(
            "low mesh UVs are outside [0, 1]; run `fymesher uv` on the low mesh first "
            "(or repack them into [0, 1]; --unwrap smart only runs when the low mesh has no UVs)"
        )

    hd, hmin, hmax = bbox_diag(highs)
    ld, lmin, lmax = bbox_diag([low])
    ratio = ld / hd if hd > 0 else 0.0
    if not (0.8 <= ratio <= 1.25):
        warnings.append(f"low / high bounding-box diagonal ratio is {ratio:.3f}: the models may not share one frame")
    if job["cage"] == "auto":
        ext, mode = 0.02 * hd, "auto"
    else:
        ext, mode = float(job["cage"]), "explicit"
    cage = {"mode": mode, "extrusion": ext, "max_ray_distance": 2.0 * ext, "high_bbox_diagonal": hd,
            "low_bbox_diagonal": ld}
    result["cage"] = cage

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = job["samples"]
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.seed = job["seed"]
    sc.cycles.use_animated_seed = False
    sc.world = bpy.data.worlds.new("w")
    sc.world.light_settings.distance = max(0.1 * hd, 1e-6)  # AO distance

    layer0 = low.data.uv_layers.active
    uv0 = np.empty(len(layer0.data) * 2, dtype=np.float32)
    layer0.data.foreach_get("uv", uv0)
    uv0 = uv0.reshape(-1, 2)
    umask, uv_overlap_texels, n_uv, tri_boxes = uv_mask_and_overlap(low, job["size"])
    uv_overlap_pct = round(100.0 * float(uv_overlap_texels) / max(n_uv, 1), 3)
    result["uv_overlap_texels"] = int(uv_overlap_texels)
    result["uv_overlap_pct"] = uv_overlap_pct
    if uv_overlap_texels > 0:
        warnings.append(
            f"low mesh has overlapping UVs: {uv_overlap_texels} texels ({uv_overlap_pct:.3f}%) covered by multiple triangles"
        )
    opposed_pct, matched_n = check_normal_orientation(low, highs, max(cage["max_ray_distance"], 0.05 * hd))
    normal_flip_warned = False
    if matched_n >= 4 and opposed_pct > 25.0:
        warnings.append(
            f"low and high normals oppose on {opposed_pct:.1f}% of matched faces: "
            "low mesh normals may be flipped (cage direction inverted)"
        )
        normal_flip_warned = True
    trace("uv_mask")
    # Bake the 1-sample ray-hit mask first using a temporary Emission override (original high materials restored
    # right after), so each requested map can be baked, dilated, saved, and freed one at a time.
    mask_hit = bake_hit_mask(low, highs, job, cage, uv0, umask, tri_boxes)
    gc.collect()
    trace("hit_mask")
    fb = None
    fb_new = None
    if job.get("miss_fallback") == "nearest":
        fb = make_fallback(low, highs, hd, job["size"], ~mask_hit & umask)
        if fb["probes"]:
            hit2 = bake_hit_mask(fb["obj"], highs, job, fb["cage"], fb["uv0"], fb["umask"], fb["tri_boxes"])
            fb_new = hit2 & ~mask_hit & umask
            del hit2
        else:
            fb_new = np.zeros_like(mask_hit)
        fb["obj"].hide_render = True  # out of the AO rays of the low's own bakes (only colour passes use it)
        n_fb = int(fb_new.sum())
        result["miss_fallback"] = {"mode": "nearest", "missed_texels_located": fb["texels_wanted"],
                                   "probes": fb["probes"], "cage": fb["cage"],
                                   "fallback_texels": n_fb,
                                   "maps": ["basecolor", "alpha", "metalrough", "emission"]}
        gc.collect()
        trace("fallback_mask")

    def fb_bake(name, px, src_ch=slice(0, 3)):
        """FYM-KL2: the snapped copy's bake of `name` into the texels the low's rays missed (no-op without it)."""
        if fb is None or not fb_new.any():
            return
        px2 = np.zeros_like(px)
        fb["obj"].hide_render = False
        try:
            bake_map(fb["obj"], highs, name, job, fb["cage"], fb["uv0"], fb["umask"], fb["tri_boxes"], px2,
                     src_ch=src_ch)
        finally:
            fb["obj"].hide_render = True
        px[fb_new] = px2[fb_new]
        del px2

    def fb_info(info, used):
        """ray_miss_pct / coverage_pct stay the low's own rays; fallback_pct = texels filled by the nearest point."""
        if fb is not None:
            n_uv_l = max(int(umask.sum()), 1)
            info["fallback_pct"] = round(100.0 * int(fb_new.sum()) / n_uv_l, 3) if used else 0.0
        return info

    # Order matters: normal / AO bake from the high materials as imported (a normal map on the high shows in the
    # baked normal); the channel passes after them each swap the high surfaces for an Emission shader fed with one
    # channel (EmitOverride) and restore them afterwards.
    result["maps"] = {}
    paths = {}
    size = job["size"]
    force = bool(job.get("force_textures"))
    orm = bool(job.get("orm"))
    ds_mode = job.get("double_sided", "auto")
    mat_info = {"orm": orm, "double_sided": resolve_double_sided(ds_mode, highs)}
    ao_r = None
    cov_pct, n_uv_all = coverage(mask_hit, umask, size)

    def factor_info():
        return {"coverage_pct": round(cov_pct, 3), "ray_miss_pct": round(100.0 - cov_pct, 3), "uv_texels": n_uv_all,
                "gutter_texels_added": 0, "png": None}

    for name in ("normal", "ao"):
        if name in job["maps"]:
            px = np.zeros((size, size, 3), dtype=np.uint8)
            bake_map(low, highs, name, job, cage, uv0, umask, tri_boxes, px)
            if name == "normal" and not normal_flip_warned:
                inv_pct = inverted_normal_pct(px, mask_hit)
                if inv_pct > 25.0:
                    warnings.append(
                        f"baked normal map has {inv_pct:.1f}% inverted-Z texels (B < 128): "
                        "low mesh normals may be flipped (cage direction inverted)"
                    )
                    normal_flip_warned = True
            info, p = finish_map(name, px, mask_hit, umask, job, stage)
            fb_info(info, False)
            if name == "ao" and orm:
                ao_r = px[:, :, 0].copy()  # 1 B / texel, kept for the ORM red channel
            del px
            gc.collect()
            trace(f"done_{name}")
            result["maps"][name] = info
            paths[name] = p

    alpha = job.get("alpha")
    if "basecolor" in job["maps"]:
        nch = 4 if alpha else 3
        px = np.zeros((size, size, nch), dtype=np.uint8)
        with EmitOverride(highs, "basecolor"):
            bake_map(low, highs, "basecolor", job, cage, uv0, umask, tri_boxes, px[:, :, :3])
            if fb is not None:
                v3 = np.ascontiguousarray(px[:, :, :3])
                fb_bake("basecolor", v3)
                px[:, :, :3] = v3
                del v3
        if alpha:
            with EmitOverride(highs, "alpha"):
                bake_map(low, highs, "alpha", job, cage, uv0, umask, tri_boxes, px[:, :, 3:4], src_ch=slice(0, 1))
                if fb is not None:
                    v1 = np.ascontiguousarray(px[:, :, 3:4])
                    fb_bake("alpha", v1, src_ch=slice(0, 1))
                    px[:, :, 3:4] = v1
                    del v1
            trace("alpha_baked")
            mat_info["alpha_mode"] = alpha["mode"]
            if alpha["mode"] == "MASK":
                mat_info["alpha_cutoff"] = float(alpha.get("cutoff") if alpha.get("cutoff") is not None else 0.5)
            elif alpha["mode"] == "BLEND":
                # FYM-BK4: one BLEND material among opaque ones must not make the whole atlas BLEND: the mode of the
                # one baked material follows the baked alpha (OPAQUE / MASK 0.5 / BLEND); MASK-only sources unchanged
                dec = bm.alpha_mode_from_histogram(bm.alpha_histogram(px[:, :, 3], mask_hit))
                dec["source_mode"] = "BLEND"
                result["alpha_decision"] = dec
                mat_info["alpha_mode"] = dec["mode"]
                if dec["mode"] == "MASK":
                    mat_info["alpha_cutoff"] = float(dec["cutoff"])
        info, p = finish_map("basecolor", px, _hit_with_fb(mask_hit, fb_new), umask, job, stage)
        fb_info(_own_rays(info, mask_hit, umask), True)
        if alpha:
            info["alpha"] = {"mode": mat_info["alpha_mode"], "cutoff": mat_info.get("alpha_cutoff")}
            if "alpha_decision" in result:
                info["alpha"]["decision"] = result["alpha_decision"]
        del px
        gc.collect()
        trace("done_basecolor")
        result["maps"]["basecolor"] = info
        paths["basecolor"] = p

    if "metalrough" in job["maps"]:
        png_name = "orm.png" if orm else "metallicRoughness.png"
        static = static_value(highs, "metalrough")
        need_tex = force or orm
        info = None
        if static is not None and not need_tex:
            mat_info["metallic_factor"], mat_info["roughness_factor"] = float(static[0]), float(static[1])
            info = dict(factor_info(), constant=True, source="factors",
                        factor={"metallic": float(static[0]), "roughness": float(static[1])})
        else:
            px = np.zeros((size, size, 3), dtype=np.uint8)
            with EmitOverride(highs, "metalrough"):
                bake_map(low, highs, "metalrough", job, cage, uv0, umask, tri_boxes, px)
                fb_bake("metalrough", px)
            rng = bm.channel_range(px, mask_hit)
            const = rng is not None and int((rng[1][1:] - rng[0][1:]).max()) <= CONST_LSB
            if const and not need_tex:
                mean = bm.mean_of_hits(px, mask_hit)
                mat_info["metallic_factor"], mat_info["roughness_factor"] = float(mean[2]), float(mean[1])
                info = dict(factor_info(), constant=True, source="baked",
                            factor={"metallic": round(float(mean[2]), 4), "roughness": round(float(mean[1]), 4)})
            else:
                def _put_ao(a):
                    if ao_r is not None:
                        a[:, :, 0] = ao_r
                info, p = finish_map("metalrough", px, _hit_with_fb(mask_hit, fb_new), umask, job, stage,
                                     png_name=png_name, post=_put_ao)
                fb_info(_own_rays(info, mask_hit, umask), True)
                info.update(constant=bool(const), source="baked", factor=None)
                paths["metalrough"] = p
            del px
            gc.collect()
        trace("done_metalrough")
        result["maps"]["metalrough"] = info
    del ao_r

    if "emission" in job["maps"]:
        scale, strength_linked = emission_scale_of(highs)
        if strength_linked:
            warnings.append("an emission strength is driven by a node: baked emission above 1 is clipped")
        static = static_value(highs, "emission", scale)
        info = None
        if static is not None and not force:
            lin = tuple(float(c) for c in static)
            if max(lin) > 0.0:
                mat_info["emissive_factor"], mat_info["emissive_strength"] = lin, scale
            info = dict(factor_info(), constant=True, source="factors",
                        factor=(list(lin) if max(lin) > 0.0 else None), strength=scale)
        else:
            px = np.zeros((size, size, 3), dtype=np.uint8)
            with EmitOverride(highs, "emission", scale):
                bake_map(low, highs, "emission", job, cage, uv0, umask, tri_boxes, px)
                fb_bake("emission", px)
            rng = bm.channel_range(px, mask_hit)
            const = rng is not None and int((rng[1] - rng[0]).max()) <= CONST_LSB
            if const and not force:
                mean = bm.mean_of_hits(px, mask_hit)
                lin = tuple(round(bm.srgb_to_linear(c), 5) for c in mean)
                black = int(rng[1].max()) <= CONST_LSB
                if not black:
                    mat_info["emissive_factor"], mat_info["emissive_strength"] = lin, scale
                info = dict(factor_info(), constant=True, source="baked", factor=(None if black else list(lin)),
                            strength=scale)
            else:
                info, p = finish_map("emission", px, _hit_with_fb(mask_hit, fb_new), umask, job, stage)
                fb_info(_own_rays(info, mask_hit, umask), True)
                info.update(constant=bool(const), source="baked", factor=None, strength=scale)
                mat_info["emissive_strength"] = scale
                paths["emission"] = p
            del px
            gc.collect()
        trace("done_emission")
        result["maps"]["emission"] = info

    # Preserve the requested map ordering in result["maps"].
    result["maps"] = {m: result["maps"][m] for m in job["maps"]}
    result["warnings"] = warnings
    result["material"] = {
        "metallic_factor": mat_info.get("metallic_factor"), "roughness_factor": mat_info.get("roughness_factor"),
        "metallic_roughness_texture": Path(paths["metalrough"]).name if "metalrough" in paths else None,
        "occlusion_texture": ("orm.png" if (orm and "metalrough" in paths)
                              else (Path(paths["ao"]).name if "ao" in paths else None)),
        "emissive_factor": (list(mat_info["emissive_factor"]) if mat_info.get("emissive_factor") else None),
        "emissive_strength": mat_info.get("emissive_strength"),
        "emissive_texture": Path(paths["emission"]).name if "emission" in paths else None,
        "alpha_mode": mat_info.get("alpha_mode", "OPAQUE"), "alpha_cutoff": mat_info.get("alpha_cutoff"),
        "double_sided": bool(mat_info.get("double_sided", True)), "double_sided_mode": ds_mode,
    }
    if "alpha_decision" in result:
        result["material"]["alpha_decision"] = result.pop("alpha_decision")
    del umask, mask_hit, tri_boxes

    if fb is not None:
        bpy.data.objects.remove(fb["obj"], do_unlink=True)
    for h in highs:
        bpy.data.objects.remove(h, do_unlink=True)
    low.data.materials.clear()
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    gc.collect()

    trace("before_export")
    build_export_material(low, paths, mat_info)
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.export_scene.gltf(filepath=str(Path(stage) / "low_baked.glb"), export_format="GLB", use_selection=True,
                              export_image_format="AUTO")
    trace("glb_export")


if __name__ == "__main__":
    main()
