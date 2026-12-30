"""Pure-python (stdlib only) probe of a model file: does it have UVs, what range, does it have a base-colour
texture. Used by bake.py to refuse bad inputs BEFORE Blender is started. Reads glTF / GLB / OBJ only.

Everything here is bounded: files larger than MAX_BYTES are refused, accessor reads are capped, external files
(buffers, images, .mtl) must stay inside the model file's own directory.
"""
from __future__ import annotations

import base64
import os
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

MAX_BYTES = 2_000_000_000
MAX_UV_READ = 20_000_000

_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_NORM_DIV = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class ProbeError(Exception):
    """The model file cannot be read well enough to decide (one-line message)."""


def _inside(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError as e:
        raise ProbeError(f"{rel!r} points outside the model's directory") from e
    return p


def _load_gltf(path: Path) -> tuple[dict[str, Any], bytes | None]:
    if path.stat().st_size > MAX_BYTES:
        raise ProbeError(f"{path.name}: file too large")
    raw = path.read_bytes()
    if raw[:4] == b"glTF":
        if len(raw) < 20:
            raise ProbeError(f"{path.name}: truncated GLB")
        pos, jd, binc = 12, None, None
        while pos + 8 <= len(raw):
            ln, kind = struct.unpack_from("<II", raw, pos)
            if pos + 8 + ln > len(raw):
                raise ProbeError(f"{path.name}: truncated GLB chunk")
            body = raw[pos + 8 : pos + 8 + ln]
            if kind == 0x4E4F534A:
                jd = json.loads(body.decode("utf-8"))
            elif kind == 0x004E4942 and binc is None:
                binc = body
            pos += 8 + ((ln + 3) & ~3)
        if not isinstance(jd, dict):
            raise ProbeError(f"{path.name}: GLB has no valid JSON object chunk")
        return jd, binc
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as e:
        raise ProbeError(f"{path.name}: not valid glTF JSON") from e
    if not isinstance(doc, dict):
        raise ProbeError(f"{path.name}: glTF root must be a JSON object")
    return doc, None


def _buffer(
    doc: dict[str, Any], glb_bin: bytes | None, idx: int, base: Path, cache: dict[int, bytes],
    refs: set[Path] | None = None,
) -> bytes:
    if idx in cache:
        return cache[idx]
    bufs = doc.get("buffers", [])
    if idx < 0 or idx >= len(bufs):
        raise ProbeError("buffer index out of range")
    uri = bufs[idx].get("uri")
    if uri is None:
        if glb_bin is None:
            raise ProbeError("buffer without uri and no GLB binary chunk")
        data = glb_bin
    elif uri.startswith("data:"):
        data = base64.b64decode(uri.split(",", 1)[1])
    else:
        from urllib.parse import unquote

        p = _inside(base, unquote(uri))
        if not p.is_file():
            raise ProbeError(f"buffer file {uri!r} is missing")
        if p.stat().st_size > MAX_BYTES:
            raise ProbeError(f"buffer file {uri!r} is too large")
        if refs is not None:
            refs.add(p)
        data = p.read_bytes()
    cache[idx] = data
    return data


def _read_uv_range(doc, glb_bin, acc_idx, base, cache, refs=None):
    acc = doc["accessors"][acc_idx]
    if acc.get("type") != "VEC2":
        raise ProbeError("TEXCOORD_0 accessor is not VEC2")
    if "sparse" in acc:
        raise ProbeError("sparse TEXCOORD_0 accessors are not supported")
    count = int(acc["count"])
    if count <= 0:
        raise ProbeError("TEXCOORD_0 accessor is empty")
    if count > MAX_UV_READ:
        raise ProbeError("too many UV values to inspect")
    ct = int(acc["componentType"])
    if ct not in _COMP:
        raise ProbeError("unknown componentType")
    fmt, size = _COMP[ct]
    if "bufferView" not in acc:
        return (0.0, 0.0), (0.0, 0.0), count
    bv = doc["bufferViews"][acc["bufferView"]]
    buf = _buffer(doc, glb_bin, bv["buffer"], base, cache, refs=refs)
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0)) or 2 * size
    need = off + (count - 1) * stride + 2 * size
    if off < 0 or stride < 0 or need > len(buf):
        raise ProbeError("TEXCOORD_0 accessor runs past its buffer")
    norm = bool(acc.get("normalized"))
    div = _NORM_DIV.get(ct, 1.0) if norm else 1.0
    lo = [float("inf"), float("inf")]
    hi = [float("-inf"), float("-inf")]
    st = struct.Struct("<" + fmt * 2)
    for i in range(count):
        a, b = st.unpack_from(buf, off + i * stride)
        a /= div
        b /= div
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ProbeError("TEXCOORD_0 contains non-finite value")
        if a < lo[0]:
            lo[0] = a
        if a > hi[0]:
            hi[0] = a
        if b < lo[1]:
            lo[1] = b
        if b > hi[1]:
            hi[1] = b
    return tuple(lo), tuple(hi), count


# Material features the bake cannot carry (FYM-B4). Alpha MASK / BLEND, KHR_texture_transform, and multiple UV sets
# (texCoord != 0) are carried (Blender's glTF importer wires Mapping / UV Map nodes into Principled BSDF and Cycles
# bakes them); everything in _EXT_FEATURES plus vertex_colors is reported in bake_report.json `unbaked_features`.
_EXT_FEATURES = {
    "KHR_materials_transmission": "transmission",
    "KHR_materials_clearcoat": "clearcoat",
    "KHR_materials_sheen": "sheen",
    "KHR_materials_volume": "volume",
    "KHR_materials_iridescence": "iridescence",
    "KHR_materials_anisotropy": "anisotropy",
    "KHR_materials_specular": "specular",
    "KHR_materials_diffuse_transmission": "diffuse_transmission",
    "KHR_materials_dispersion": "dispersion",
    "KHR_materials_unlit": "unlit",
    "KHR_materials_pbrSpecularGlossiness": "specular_glossiness",
}
_TEX_SLOTS = (("pbrMetallicRoughness", "baseColorTexture"), ("pbrMetallicRoughness", "metallicRoughnessTexture"),
              (None, "normalTexture"), (None, "occlusionTexture"), (None, "emissiveTexture"))


def _texinfos(mat: dict[str, Any]):
    """Every textureInfo dict of a material (core slots and the ones inside material extensions)."""
    for parent, key in _TEX_SLOTS:
        holder = mat.get(parent) if parent else mat
        if isinstance(holder, dict) and isinstance(holder.get(key), dict):
            yield holder[key]
    stack = [v for v in (mat.get("extensions") or {}).values() if isinstance(v, dict)]
    while stack:
        d = stack.pop()
        for k, v in d.items():
            if isinstance(v, dict):
                if k.endswith("Texture") and "index" in v:
                    yield v
                else:
                    stack.append(v)


def _gltf_material_features(doc: dict[str, Any], prims: list[dict[str, Any]]) -> tuple[dict, dict, dict]:
    """(unbaked, alpha, carried) for the materials the triangle primitives use.
    unbaked: {material name: [feature, ...]}.
    alpha: {material name: {"mode": "MASK"|"BLEND", "cutoff": float}} (carried, not unbaked).
    carried: {feature: [material name, ...]} for carried features (texture_transform, multiple_uv_sets)."""
    mats = doc.get("materials", []) or []
    by_mat: dict[int | None, list[dict]] = {}
    for p in prims:
        by_mat.setdefault(p.get("material"), []).append(p)
    unbaked: dict[str, list[str]] = {}
    alpha: dict[str, dict] = {}
    carried: dict[str, list[str]] = {}
    seen_names: set[str] = set()
    for mi, plist in sorted(by_mat.items(), key=lambda kv: -1 if kv[0] is None else kv[0]):
        mat = mats[mi] if isinstance(mi, int) and 0 <= mi < len(mats) and isinstance(mats[mi], dict) else {}
        name = str(mat.get("name") or (f"material_{mi}" if mi is not None else "default"))
        if name in seen_names:
            name = f"{name}#{mi}"
        seen_names.add(name)
        feats: list[str] = []
        for ext, label in _EXT_FEATURES.items():
            if ext in (mat.get("extensions") or {}):
                feats.append(label)
        infos = list(_texinfos(mat))
        if any("KHR_texture_transform" in (ti.get("extensions") or {}) for ti in infos):
            carried.setdefault("texture_transform", []).append(name)
        if any(
            int(ti.get("texCoord", 0) or 0) != 0
            or int((((ti.get("extensions") or {}).get("KHR_texture_transform") or {}).get("texCoord", 0)) or 0) != 0
            for ti in infos
        ):
            carried.setdefault("multiple_uv_sets", []).append(name)
        if any("COLOR_0" in p.get("attributes", {}) for p in plist):
            feats.append("vertex_colors")
        mode = mat.get("alphaMode", "OPAQUE")
        if mode in ("MASK", "BLEND"):
            alpha[name] = {"mode": mode, "cutoff": float(mat.get("alphaCutoff", 0.5)) if mode == "MASK" else None}
        if feats:
            unbaked[name] = feats
    return unbaked, alpha, carried


def _probe_gltf(path: Path) -> dict[str, Any]:
    doc, glb_bin = _load_gltf(path)
    base = path.resolve().parent
    cache: dict[int, bytes] = {}
    refs: set[Path] = set()
    prims = [p for m in doc.get("meshes", []) for p in m.get("primitives", [])]
    prims = [p for p in prims if "POSITION" in p.get("attributes", {}) and p.get("mode", 4) == 4]
    if not prims:
        raise ProbeError(f"{path.name}: no triangle primitives")
    n_with = sum(1 for p in prims if "TEXCOORD_0" in p["attributes"])
    uv_lo, uv_hi, uv_n = None, None, 0
    for p in prims:
        if "TEXCOORD_0" not in p["attributes"]:
            continue
        lo, hi, n = _read_uv_range(doc, glb_bin, p["attributes"]["TEXCOORD_0"], base, cache, refs=refs)
        uv_n += n
        uv_lo = list(lo) if uv_lo is None else [min(uv_lo[k], lo[k]) for k in (0, 1)]
        uv_hi = list(hi) if uv_hi is None else [max(uv_hi[k], hi[k]) for k in (0, 1)]
    # Record all referenced external buffer and image files so callers never overwrite them.
    from urllib.parse import unquote

    for buf_entry in doc.get("buffers", []):
        uri = buf_entry.get("uri") if isinstance(buf_entry, dict) else None
        if uri and not str(uri).startswith("data:"):
            try:
                bp = _inside(base, unquote(str(uri)))
                if bp.is_file():
                    refs.add(bp)
            except ProbeError:
                pass
    for img_entry in doc.get("images", []):
        uri = img_entry.get("uri") if isinstance(img_entry, dict) else None
        if uri and not str(uri).startswith("data:"):
            try:
                ip = _inside(base, unquote(str(uri)))
                if ip.is_file():
                    refs.add(ip)
            except ProbeError:
                pass
    # base-colour texture on a material that a primitive actually uses
    tex_ok, tex_missing = False, False
    mats = doc.get("materials", [])
    for mi in sorted({p["material"] for p in prims if "material" in p}):
        mat_obj = mats[mi]
        if not isinstance(mat_obj, dict):
            continue
        pbr = mat_obj.get("pbrMetallicRoughness") or {}
        if not isinstance(pbr, dict):
            continue
        bct = pbr.get("baseColorTexture")
        if not isinstance(bct, dict):
            continue
        tex = doc.get("textures", [])[bct["index"]]
        src = tex.get("source")
        if src is None:
            for ext in tex.get("extensions", {}).values():
                if isinstance(ext, dict) and "source" in ext:
                    src = ext["source"]
        if src is None:
            tex_missing = True
            continue
        img = doc.get("images", [])[src]
        if "bufferView" in img or str(img.get("uri", "")).startswith("data:"):
            tex_ok = True
        elif "uri" in img:
            ip = _inside(base, unquote(img["uri"]))
            if ip.is_file():
                refs.add(ip)
                tex_ok = True
            else:
                tex_missing = True
    unbaked, alpha, carried = _gltf_material_features(doc, prims)
    mesh_faces: list[int] = []
    for m in doc.get("meshes", []):
        mf = 0
        for p in m.get("primitives", []):
            if "POSITION" not in p.get("attributes", {}) or p.get("mode", 4) != 4:
                continue
            try:
                ia = p.get("indices")
                acc = doc["accessors"][ia if ia is not None else p["attributes"]["POSITION"]]
                mf += int(acc["count"]) // 3
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        mesh_faces.append(mf)
    nodes = doc.get("nodes") or []
    if nodes:
        scenes = doc.get("scenes") or [{"nodes": list(range(len(nodes)))}]
        si = int(doc.get("scene", 0) or 0)
        roots = scenes[si].get("nodes", []) if 0 <= si < len(scenes) else []
        n_faces, stack, seen = 0, list(roots), 0
        limit = 10 * max(1, len(nodes)) + 10
        while stack:
            seen += 1
            if seen > limit:
                raise ProbeError(f"{path.name}: node hierarchy has a cycle")
            ni = stack.pop()
            if not (isinstance(ni, int) and 0 <= ni < len(nodes)):
                continue
            n = nodes[ni]
            if isinstance(n, dict):
                mi = n.get("mesh")
                if isinstance(mi, int) and 0 <= mi < len(mesh_faces):
                    n_faces += mesh_faces[mi]
                stack.extend(n.get("children", []))
    else:
        n_faces = sum(mesh_faces)
    return {
        "faces": n_faces,
        "kind": "glb" if glb_bin is not None or path.suffix.lower() == ".glb" else "gltf",
        "primitives": len(prims),
        "primitives_with_uv": n_with,
        "has_uv": n_with == len(prims),
        "uv_min": uv_lo,
        "uv_max": uv_hi,
        "uv_count": uv_n,
        "base_color_texture": tex_ok,
        "base_color_texture_missing_file": tex_missing and not tex_ok,
        "referenced_files": sorted(str(p) for p in refs),
        "unbaked_features": unbaked,
        "carried_features": carried,
        "alpha": alpha,
    }


def _obj_float(line: str) -> float:
    """The number after an MTL keyword ('d 0.5'); 1.0 for d / 0.0 for Tr when it does not parse."""
    parts = line.split()
    try:
        return float(parts[-1])
    except (ValueError, IndexError):
        return 1.0 if parts and parts[0].lower() == "d" else 0.0


# FYM-UX1g: MTL map statements are protected as references for every reading a reader could take (Blender: options,
# then the rest of the line; a last-token reader; each whole-token tail; the basename). The reading set is built from
# EVERY token; when a line has more than _MAX_MAP_TOKENS tokens the tail enumeration is not done and the probe reports
# `unchecked_references` (bake refuses) - it never silently drops tokens.
_MTL_MAP_KEYS = frozenset({"map_kd", "map_ka", "map_ks", "map_ns", "map_d", "map_ke", "map_bump", "bump", "map_refl",
                           "refl", "map_pr", "map_pm", "map_ps", "disp", "decal", "norm", "map_norm"})
_MAP_OPT_ARGS = {"-blendu": 1, "-blendv": 1, "-boost": 1, "-cc": 1, "-clamp": 1, "-imfchan": 1, "-texres": 1,
                 "-type": 1, "-bm": 1, "-mm": 2, "-o": 3, "-s": 3, "-t": 3}
_MAX_MAP_TOKENS = 256
# FYM-FIX222: file readings looked up for one model; above this the probe reports `unchecked_references`
_MAX_MAP_READINGS = 20_000


def _is_number(t: str) -> bool:
    try:
        float(t)
    except ValueError:
        return False
    return True


def _mtl_map_name(rest: str) -> str:
    """The file name of a map statement: the rest of the line after the options, double quotes removed."""
    toks = [(mt.start(), mt.group()) for mt in re.finditer(r"\S+", rest)]
    i = 0
    while i < len(toks) and toks[i][1] in _MAP_OPT_ARGS:
        n = _MAP_OPT_ARGS[toks[i][1]]
        i += 1
        if toks[i - 1][1] in ("-o", "-s", "-t"):
            k = 0
            while k < n and i < len(toks) and _is_number(toks[i][1]):
                i, k = i + 1, k + 1
        else:
            i = min(len(toks), i + n)
    name = rest[toks[i][0]:].strip().replace('"', "") if i < len(toks) else ""
    return name


def _mtl_map_readings(rest: str) -> tuple[list[str], bool]:
    """(every path reading to protect, complete). complete is False when the line has more than _MAX_MAP_TOKENS
    tokens: the Blender reading and the last-token reading are still returned, the other tails are not."""
    toks = [(mt.start(), mt.group()) for mt in re.finditer(r"\S+", rest)]
    complete = len(toks) <= _MAX_MAP_TOKENS
    name = _mtl_map_name(rest)
    readings: list[str] = []

    def add(r: str) -> None:
        for x in (r, r.replace("\\", "/")):  # FYM-FIX222: a Windows-written library names `maps\\n.png`
            if x and x not in readings:
                readings.append(x)

    for start, _ in (toks if complete else toks[:1]):
        tail = rest[start:].strip()
        for r in (tail, tail.replace('"', ""), tail.strip('"')):
            add(r)
    if toks:
        add(toks[-1][1])
        add(toks[-1][1].replace('"', ""))
    add(name)
    add(os.path.basename(name))
    return readings, complete


_MTLLIB_TOKEN = re.compile(r'"([^"]*)"(?!\S)|(\S+)')


def _mtllib_names(operand: str) -> tuple[list[str], bool]:
    """(names of an `mtllib` operand, any quoted), as attrs/obj.rs reads it: a quoted name is one name, a token
    starting with `#` outside quotes ends the list."""
    names: list[str] = []
    quoted = False
    for mt in _MTLLIB_TOKEN.finditer(operand):
        q, bare = mt.groups()
        if q is None and bare.startswith("#"):
            break
        quoted = quoted or q is not None
        if q or bare:
            names.append(q or bare)
    return names, quoted


def _resolve_ref(folder: Path, rel: str) -> Path | None:
    """folder / rel resolved when it names an existing file; None otherwise (also name too long, symlink loop)."""
    try:
        tp = (folder / rel).resolve()
        return tp if tp.is_file() else None
    except (RuntimeError, OSError, ValueError):
        return None


def _continued_lines(lines: list[str]) -> list[str]:
    """Logical lines of the `\\`-continued groups, joined with a space and without one (as sidecars.rs does)."""
    out: list[str] = []
    group: list[str] = []
    for line in [*lines, ""]:
        if line.endswith("\\"):
            group.append(line[:-1])
        elif group:
            group.append(line)
            out += [" ".join(group), "".join(group)]
            group = []
    return out


def _protect_library_refs(mp: Path, folder: Path, refs: set[Path], origins: dict[Path, str], budget: list[int]) -> None:
    """Add every existing file a map line of library `mp` names when resolved against `folder` (references only)."""
    lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines + _continued_lines(lines):
        s = line.strip()
        kw = s.lower().split(None, 1)[0] if s else ""
        if kw in _MTL_MAP_KEYS and budget[0] >= 0:
            readings = _mtl_map_readings(s[len(kw):])[0]
            budget[0] -= len(readings)
            if budget[0] < 0:
                return  # the caller reports it
            for r in readings:
                tp = _resolve_ref(folder, r)
                if tp is not None:
                    refs.add(tp)
                    origins.setdefault(tp, f"{mp.name}: {s.split(None, 1)[0]}")


def _probe_obj(path: Path) -> dict[str, Any]:
    if path.stat().st_size > MAX_BYTES:
        raise ProbeError(f"{path.name}: file too large")
    base = path.resolve().parent
    refs: set[Path] = set()
    origins: dict[Path, str] = {}  # referenced texture -> "<library>: <key>", for the refusal message
    vts: list[tuple[float, float]] = []
    used: set[int] = set()
    n_faces = n_faces_uv = 0
    mtllibs: list[str] = []
    group: list[str] = []  # physical lines of a `\\`-continued group

    def add_mtllib(logical: str) -> None:
        s = logical.strip()
        p = s.split(None, 1)
        if len(p) == 2 and p[0] == "mtllib":
            mtllibs.append(s[6:].strip())

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            phys = line.rstrip("\r\n")
            if phys.endswith("\\"):
                group.append(phys[:-1])
            elif group:  # FYM-FIX222: a continued `mtllib`, joined with a space and without one (as obj.rs does)
                group.append(phys)
                add_mtllib(" ".join(group))
                add_mtllib("".join(group))
                group = []
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            tag = p[0]
            if tag == "vt":
                try:
                    u = float(p[1])
                    v = float(p[2]) if len(p) > 2 else 0.0
                except (ValueError, IndexError) as e:
                    raise ProbeError(f"{path.name}: malformed vt line") from e
                if not (math.isfinite(u) and math.isfinite(v)):
                    raise ProbeError(f"{path.name}: vt contains non-finite value")
                vts.append((u, v))
            elif tag == "f":
                n_faces += 1
                has = True
                for tok in p[1:]:
                    parts = tok.split("/")
                    if len(parts) >= 2 and parts[1] != "":
                        k = int(parts[1])
                        used.add(k if k > 0 else len(vts) + 1 + k)
                    else:
                        has = False
                n_faces_uv += 1 if has else 0
            elif tag == "mtllib" and len(p) >= 2:
                mtllibs.append(s[6:].strip())
    if group:  # the file ends inside a continued line
        add_mtllib(" ".join(group))
        add_mtllib("".join(group))
    mtllibs = list(dict.fromkeys(mtllibs))
    uv_lo = uv_hi = None
    bad_ref = False
    if used:
        pts = []
        for k in used:
            if 1 <= k <= len(vts):
                pts.append(vts[k - 1])
            else:
                bad_ref = True
        if pts:
            uv_lo = [min(p[0] for p in pts), min(p[1] for p in pts)]
            uv_hi = [max(p[0] for p in pts), max(p[1] for p in pts)]
    if bad_ref:
        raise ProbeError(f"{path.name}: face refers to a vt that does not exist")
    tex_ok = missing = False
    unchecked: list[str] = []
    alpha: dict[str, dict] = {}
    # FYM-UX1g: besides the named library (rest of the mtllib line, classified as before) every whitespace token and
    # `<stem>.mtl` are scanned for references only. A line with more tokens than the cap is not enumerated: refuse.
    libs: dict[str, bool] = {m: True for m in mtllibs}  # name -> classify
    for m in mtllibs:
        toks = m.split()
        if len(toks) > _MAX_MAP_TOKENS:
            unchecked.append(f"an mtllib line names {len(toks)} tokens (more than {_MAX_MAP_TOKENS}); "
                             "its other readings were not checked")
            toks = toks[:1] + toks[-1:]
        else:
            # Blender also reads a double-quoted library as one path; the loader reads the quoted names of a list
            names, quoted = _mtllib_names(m)
            if quoted:
                libs.update(dict.fromkeys(names, True))
            if len(m) > 2 and m[0] == m[-1] == '"':  # FYM-FIX262: one quoted name that has a quote inside
                libs[m[1:-1]] = True
        for t in toks:
            libs.setdefault(t, False)
    # FYM-FIX222: a named library outside the folder is not read, so its textures cannot be protected: report it.
    # Every spelling looked up counts against the lookup cap.
    budget = [_MAX_MAP_READINGS]
    refused: dict[str, None] = {}
    checked: set[str] = set()
    commented: set[str] = set()  # tokens after `#`: protected, never refused
    for m in mtllibs:
        if budget[0] < 0:
            break
        toks = re.split(r"(?:^|\s)#", m, maxsplit=1)[0].split()
        if len(toks) > _MAX_MAP_TOKENS:
            toks = toks[:1] + toks[-1:]  # reported as unchecked above
            names = []
        else:
            names = _mtllib_names(m)[0]
        for name in (m, m.strip('"'), *toks, *(t.strip('"') for t in toks), *names):
            for spelling in (name, name.replace("\\", "/")):
                if spelling in checked or budget[0] < 0:
                    continue
                budget[0] -= 1
                if budget[0] < 0:
                    break
                checked.add(spelling)
                tp = _resolve_ref(base, spelling)
                if tp is not None and not tp.is_relative_to(base):
                    refused[name] = None
        # A token after `#` is never refused, but an inside library it names stays protected (as obj.rs does). Kept
        # apart from `checked`: a later line may name the same library outside a comment and must be refused then.
        toks = m.split()
        for t in toks if len(toks) <= _MAX_MAP_TOKENS else toks[:1] + toks[-1:]:
            if t not in checked and t not in commented and budget[0] >= 0:
                budget[0] -= 1
                if budget[0] >= 0:
                    commented.add(t)
    libs = {m: c for m, c in libs.items() if m in checked or m in commented}
    libs.setdefault(path.stem + ".mtl", False)
    seen: dict[Path, bool] = {}
    lex_done: dict[Path, set[Path]] = {}
    for m, classify in libs.items():
        try:
            mp = _inside(base, m)
            is_file = mp.is_file()
        except (ProbeError, RuntimeError, OSError):
            continue
        if is_file:
            # FYM-UX1j: the loader may also read the library's textures relative to the lexical directory of a
            # symlinked name (sidecars.rs does); protect those too, only while that directory stays inside base.
            lex = Path(os.path.normpath(base / m)).parent
            if lex != mp.parent and lex not in lex_done.setdefault(mp, set()) and lex.is_relative_to(base):
                lex_done[mp].add(lex)
                _protect_library_refs(mp, lex, refs, origins, budget)
        if not is_file or seen.get(mp) is True or (mp in seen and not classify):
            continue
        seen[mp] = classify
        refs.add(mp)
        cur = "default"
        lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
        joined = _continued_lines(lines)
        # the joined forms of continued lines come last: they add references only
        for i, line in enumerate(lines + joined):
            s = line.strip()
            physical = i < len(lines)
            low_s = s.lower()
            kw = low_s.split(None, 1)[0] if low_s else ""
            if physical and (low_s.startswith("newmtl ") or low_s == "newmtl"):
                cur = s[6:].strip() or "default"
            elif physical and classify and (low_s.startswith("map_d ") or (low_s.startswith("d ") and _obj_float(s) < 1.0)
                               or (low_s.startswith("tr ") and _obj_float(s) > 0.0)):
                alpha[cur] = {"mode": "BLEND", "cutoff": None}
            found: dict[str, Path] = {}  # this line's readings that name a file
            if kw in _MTL_MAP_KEYS and budget[0] >= 0:
                readings, complete = _mtl_map_readings(s[len(kw):])
                budget[0] -= len(readings)
                if budget[0] < 0:
                    readings = []
                if not complete:
                    unchecked.append(f"{mp.name}: a {kw} line (material {cur!r}) has more than {_MAX_MAP_TOKENS} "
                                     "tokens; its other readings were not checked")
                for r in readings:
                    tp = _resolve_ref(mp.parent, r)
                    if tp is not None:
                        found[r] = tp
                        refs.add(tp)  # protected whether the material is used or not
                        origins.setdefault(tp, f"{mp.name}: {s.split(None, 1)[0]}")
            if classify and re.match(r"(?i)^map_Kd\s", s) and not line.endswith("\\"):
                name = _mtl_map_name(s[len("map_Kd"):])  # FYM-FIX222: the whole operand, spaces included
                # both spellings are among the readings looked up above: no lookup beyond the cap
                tp = found.get(name) or found.get(name.replace("\\", "/"))
                if tp is not None and tp.is_relative_to(base):
                    refs.add(tp)
                    tex_ok = True
                else:
                    missing = True
    if budget[0] < 0:
        unchecked.append(f"the mtllib lines and material libraries name more than {_MAX_MAP_READINGS} file readings; "
                         "the rest were not checked")
    return {
        "kind": "obj",
        "faces": n_faces,
        "has_uv": n_faces > 0 and n_faces_uv == n_faces,
        "uv_min": uv_lo,
        "uv_max": uv_hi,
        "uv_count": len(used),
        "base_color_texture": tex_ok,
        "base_color_texture_missing_file": missing and not tex_ok,
        "referenced_files": sorted(str(p) for p in refs),
        "unbaked_features": {},
        "carried_features": {},
        "alpha": alpha,
        "reference_origins": {str(p): o for p, o in origins.items()},
        **({"unchecked_references": unchecked} if unchecked else {}),
        **({"refused_libraries": list(refused)} if refused else {}),
    }


def probe(path: Path) -> dict[str, Any]:
    """Return a dict describing the model; raises ProbeError when it cannot be read."""
    ext = path.suffix.lower()
    try:
        if ext in (".glb", ".gltf"):
            return _probe_gltf(path)
        if ext == ".obj":
            return _probe_obj(path)
    except ProbeError:
        raise
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, RecursionError, struct.error,
            UnicodeDecodeError) as e:
        raise ProbeError(f"{path.name}: cannot read ({type(e).__name__})") from e
    raise ProbeError(f"{path.name}: unsupported extension {ext!r} (use .glb, .gltf or .obj)")


_SLOT_PATHS = (("baseColorTexture", ("pbrMetallicRoughness", "baseColorTexture")),
               ("metallicRoughnessTexture", ("pbrMetallicRoughness", "metallicRoughnessTexture")),
               ("normalTexture", ("normalTexture",)), ("occlusionTexture", ("occlusionTexture",)),
               ("emissiveTexture", ("emissiveTexture",)))


def glb_material_slots(path: Path) -> list[dict[str, Any]]:
    """Second reader for a baked GLB (no Blender): per material the glTF texture slots -> image index, image name and
    PNG colour type, the factors and the alpha mode. Raises ProbeError when a texture / image / bufferView index does
    not resolve or an image is not embedded."""
    doc, glb_bin = _load_gltf(path)
    texs, imgs, views = doc.get("textures", []), doc.get("images", []), doc.get("bufferViews", [])
    out = []
    for mi, mat in enumerate(doc.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness") or {}
        slots: dict[str, Any] = {}
        for slot, keys in _SLOT_PATHS:
            node: Any = mat
            for k in keys:
                node = node.get(k) if isinstance(node, dict) else None
            if not isinstance(node, dict):
                continue
            ti = node.get("index")
            if not isinstance(ti, int) or not 0 <= ti < len(texs):
                raise ProbeError(f"material {mi} {slot}: texture index {ti!r} does not resolve")
            src = texs[ti].get("source")
            if not isinstance(src, int) or not 0 <= src < len(imgs):
                raise ProbeError(f"material {mi} {slot}: image index {src!r} does not resolve")
            img = imgs[src]
            bv = img.get("bufferView")
            if not isinstance(bv, int) or not 0 <= bv < len(views) or glb_bin is None:
                raise ProbeError(f"material {mi} {slot}: image {src} is not embedded")
            v = views[bv]
            off, ln = int(v.get("byteOffset", 0)), int(v["byteLength"])
            if off + ln > len(glb_bin):
                raise ProbeError(f"material {mi} {slot}: image {src} runs past the binary chunk")
            data = glb_bin[off:off + ln]
            color_type = data[25] if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 25 else None
            slots[slot] = {"texture": ti, "image": src, "name": img.get("name"), "mime": img.get("mimeType"),
                           "bytes": ln, "png_color_type": color_type, "texCoord": int(node.get("texCoord", 0))}
        out.append({
            "name": mat.get("name"), "slots": slots,
            "metallicFactor": float(pbr.get("metallicFactor", 1.0)),
            "roughnessFactor": float(pbr.get("roughnessFactor", 1.0)),
            "emissiveFactor": list(mat.get("emissiveFactor", [0.0, 0.0, 0.0])),
            "emissiveStrength": float(((mat.get("extensions") or {}).get("KHR_materials_emissive_strength") or {})
                                      .get("emissiveStrength", 1.0)),
            "alphaMode": mat.get("alphaMode", "OPAQUE"),
            "alphaCutoff": (float(mat.get("alphaCutoff", 0.5)) if mat.get("alphaMode") == "MASK" else None),
            "doubleSided": bool(mat.get("doubleSided", False)),
        })
    return out


def glb_image_bytes(path: Path, image_index: int) -> bytes:
    """The embedded bytes of one image of a GLB (tests / measurement only)."""
    doc, glb_bin = _load_gltf(path)
    v = doc["bufferViews"][doc["images"][image_index]["bufferView"]]
    off = int(v.get("byteOffset", 0))
    return glb_bin[off:off + int(v["byteLength"])]
