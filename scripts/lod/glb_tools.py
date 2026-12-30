"""FYM-LOD1: small GLB helpers for make_lods.py (pure python, no numpy).

- read_glb / write_glb: the JSON chunk and the BIN chunk of a binary glTF 2.0 file.
- texture_bytes: bytes of every image a GLB embeds (what ships with the LOD).
- transplant_materials: `fymesher run ... --attributes` writes the output materials with their NAMES and base-colour
  factors only, no textures (FYM-LOD1 finding). This copies the INPUT's material definitions (textures, samplers,
  images, extensions) into the output GLB, matched by material name (else by index when the counts agree), so the
  keep-UV LOD ships its textures. Image bytes are appended to the output's BIN chunk; external image files of a .glb
  input are refused (a .glb input embeds them).
"""
from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any

MAGIC, VERSION = 0x46546C67, 2
CHUNK_JSON, CHUNK_BIN = 0x4E4F534A, 0x004E4942


class GlbError(ValueError):
    """One-line message."""


def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = Path(path).read_bytes()
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != MAGIC:
        raise GlbError(f"{Path(path).name}: not a binary glTF (.glb) file")
    off, js, bins = 12, None, b""
    while off + 8 <= len(data):
        ln, ty = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + ln]
        if ty == CHUNK_JSON and js is None:
            js = json.loads(chunk.decode("utf-8"))
        elif ty == CHUNK_BIN and not bins:
            bins = bytes(chunk)
        off += 8 + ln
    if js is None:
        raise GlbError(f"{Path(path).name}: GLB without a JSON chunk")
    return js, bins


def write_glb(path: Path, js: dict[str, Any], bins: bytes) -> None:
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    bb = bytes(bins) + b"\0" * (-len(bins) % 4)
    total = 12 + 8 + len(jb) + (8 + len(bb) if bb else 0)
    out = struct.pack("<III", MAGIC, VERSION, total) + struct.pack("<II", len(jb), CHUNK_JSON) + jb
    if bb:
        out += struct.pack("<II", len(bb), CHUNK_BIN) + bb
    Path(path).write_bytes(out)


def texture_bytes(path: Path) -> int:
    """Bytes of the images embedded in a GLB (bufferView images; data: URIs counted by their length)."""
    js, _ = read_glb(path)
    tot = 0
    for im in js.get("images", []):
        if "bufferView" in im:
            tot += int(js["bufferViews"][im["bufferView"]]["byteLength"])
        elif str(im.get("uri", "")).startswith("data:"):
            tot += len(im["uri"])
    return tot


def scene_triangles(path: Path) -> int:
    """Triangles of the default scene with every node INSTANCE counted (a mesh used by 4 wheel nodes counts 4 times),
    the way `fymesher` loads a glTF. (scripts/bake/model_probe.py counts each mesh once.) Triangle-list primitives only."""
    js, _ = read_glb(path)
    nodes, meshes, accs = js.get("nodes", []), js.get("meshes", []), js.get("accessors", [])

    def mesh_tris(mi: int) -> int:
        t = 0
        for pr in meshes[mi].get("primitives", []):
            if pr.get("mode", 4) != 4 or "POSITION" not in pr.get("attributes", {}):
                continue
            a = accs[pr["indices"]] if "indices" in pr else accs[pr["attributes"]["POSITION"]]
            t += int(a["count"]) // 3
        return t

    scenes = js.get("scenes") or [{"nodes": list(range(len(nodes)))}]
    roots = scenes[js.get("scene", 0)].get("nodes", [])
    total, stack, seen = 0, list(roots), 0
    while stack:
        seen += 1
        if seen > 10 * max(1, len(nodes)) + 10:  # a node cycle in a broken file: stop, do not loop forever
            raise GlbError(f"{Path(path).name}: node hierarchy has a cycle")
        n = nodes[stack.pop()]
        if "mesh" in n:
            total += mesh_tris(n["mesh"])
        stack.extend(n.get("children", []))
    return total


def _texture_refs(node: Any, out: list[dict]) -> None:
    """Collect every textureInfo dict (a dict with an integer 'index' under a key ending in 'Texture'/'texture')."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, dict) and k.lower().endswith("texture") and isinstance(v.get("index"), int):
                out.append(v)
            _texture_refs(v, out)
    elif isinstance(node, list):
        for v in node:
            _texture_refs(v, out)


def _ext_names(node: Any, acc: set[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "extensions" and isinstance(v, dict):
                acc.update(v.keys())
            _ext_names(v, acc)
    elif isinstance(node, list):
        for v in node:
            _ext_names(v, acc)


def transplant_materials(src_glb: Path, dst_glb: Path, out_glb: Path) -> dict[str, Any]:
    """Write `out_glb` = `dst_glb` with its materials replaced by the matching materials of `src_glb`.

    Returns a report: matched (by name / index), unmatched names, images copied, warnings."""
    sj, sb = read_glb(src_glb)
    dj, db = read_glb(dst_glb)
    dj = copy.deepcopy(dj)
    s_mats = sj.get("materials", [])
    d_mats = dj.get("materials", [])
    by_name = {m.get("name"): i for i, m in enumerate(s_mats) if m.get("name") is not None}
    rep: dict[str, Any] = {"materials_out": len(d_mats), "by_name": 0, "by_index": 0, "unmatched": [],
                           "images_copied": 0, "image_bytes": 0, "warnings": []}
    if not d_mats:
        rep["warnings"].append("output has no materials: nothing transplanted")
        return _finish(out_glb, dj, db, rep)
    dst_refs: list[dict] = []
    _texture_refs(d_mats, dst_refs)
    if dst_refs and (dj.get("textures") or dj.get("images")):
        rep["skipped"] = True
        Path(out_glb).write_bytes(Path(dst_glb).read_bytes())
        return rep
    bins = bytearray(db)
    if not dj.get("buffers"):
        dj["buffers"] = [{"byteLength": 0}]
    dj.setdefault("bufferViews", [])
    tex_map: dict[int, int] = {}
    img_map: dict[int, int] = {}
    smp_map: dict[int, int] = {}
    # the output's own textures / images / samplers are dropped (it has none today); new ones are appended
    dj["textures"], dj["images"], dj["samplers"] = [], [], []

    def copy_image(si: int) -> int:
        if si in img_map:
            return img_map[si]
        im = dict(sj["images"][si])
        if "bufferView" in im:
            bv = sj["bufferViews"][im["bufferView"]]
            o = bv.get("byteOffset", 0)
            raw = sb[o: o + bv["byteLength"]]
            bins.extend(b"\0" * (-len(bins) % 4))
            dj["bufferViews"].append({"buffer": 0, "byteOffset": len(bins), "byteLength": len(raw)})
            bins.extend(raw)
            im["bufferView"] = len(dj["bufferViews"]) - 1
            rep["image_bytes"] += len(raw)
        elif not str(im.get("uri", "")).startswith("data:"):
            raise GlbError(f"{Path(src_glb).name}: image {si} is an external file; only embedded images are carried")
        dj["images"].append(im)
        img_map[si] = len(dj["images"]) - 1
        rep["images_copied"] += 1
        return img_map[si]

    def copy_texture(ti: int) -> int:
        if ti in tex_map:
            return tex_map[ti]
        t = copy.deepcopy(sj["textures"][ti])
        if "source" in t:
            t["source"] = copy_image(t["source"])
        for ext in (t.get("extensions") or {}).values():
            if isinstance(ext, dict) and isinstance(ext.get("source"), int):
                ext["source"] = copy_image(ext["source"])
        if "sampler" in t:
            s = t["sampler"]
            if s not in smp_map:
                dj["samplers"].append(copy.deepcopy(sj["samplers"][s]))
                smp_map[s] = len(dj["samplers"]) - 1
            t["sampler"] = smp_map[s]
        dj["textures"].append(t)
        tex_map[ti] = len(dj["textures"]) - 1
        return tex_map[ti]

    new_mats = []
    for i, m in enumerate(d_mats):
        si = by_name.get(m.get("name"))
        if si is not None:
            rep["by_name"] += 1
        elif len(s_mats) == len(d_mats):
            si = i
            rep["by_index"] += 1
        else:
            rep["unmatched"].append(m.get("name"))
            new_mats.append(m)
            continue
        nm = copy.deepcopy(s_mats[si])
        refs: list[dict] = []
        _texture_refs(nm, refs)
        for r in refs:
            r["index"] = copy_texture(r["index"])
            if r.get("texCoord", 0) != 0:
                rep["warnings"].append(f"material {nm.get('name')!r}: a texture used TEXCOORD_{r['texCoord']}, "
                                       "which the keep-UV output does not carry; mapped to TEXCOORD_0")
                r["texCoord"] = 0
            tt = (r.get("extensions") or {}).get("KHR_texture_transform")
            if isinstance(tt, dict) and tt.get("texCoord", 0) != 0:
                rep["warnings"].append(f"material {nm.get('name')!r}: KHR_texture_transform used TEXCOORD_{tt['texCoord']}, "
                                       "which the keep-UV output does not carry; mapped to TEXCOORD_0")
                tt["texCoord"] = 0
        new_mats.append(nm)
    dj["materials"] = new_mats
    for k in ("textures", "images", "samplers"):
        if not dj[k]:
            del dj[k]
    used: set[str] = set()
    _ext_names(dj.get("materials", []), used)
    _ext_names(dj.get("textures", []), used)
    for key in ("extensionsUsed", "extensionsRequired"):
        names = set(dj.get(key, [])) | {e for e in sj.get(key, []) if e in used}
        if names:
            dj[key] = sorted(names)
    dj["buffers"][0]["byteLength"] = len(bins)
    return _finish(out_glb, dj, bytes(bins), rep)


def _finish(out_glb: Path, js: dict, bins: bytes, rep: dict) -> dict:
    write_glb(out_glb, js, bins)
    rep["warnings"] = sorted(set(rep["warnings"]))
    return rep
