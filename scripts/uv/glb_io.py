"""Minimal GLB read / write for scripts/uv/unwrap.py (FYM-X1b): no third-party glTF package needed.

read_glb(path) -> Glb with the triangle primitives, their vertex attributes as numpy arrays and their world
transform. Glb.write_uv(path, prim_corner_uv, set_index) writes a copy in which every primitive's vertices are split
where the new UV needs it (a vertex keeps all its old attributes, incl. an existing TEXCOORD_0) and TEXCOORD_<n>
holds the new UV. The original binary chunk is kept as is (images, other meshes stay valid); new data is appended.
Unsupported on purpose (clear error): Draco / meshopt compression, sparse accessors, non-triangle modes.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TYPE_OF_NC = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}


class GlbError(ValueError):
    pass


@dataclass
class Prim:
    mesh: int
    prim: int
    attrs: dict[str, np.ndarray]           # name -> (nv, k) array in its stored dtype
    attr_meta: dict[str, dict]             # name -> {"componentType", "normalized"}
    faces: np.ndarray                      # (nf, 3) local vertex ids
    world: np.ndarray                      # 4 x 4


@dataclass
class Glb:
    gltf: dict
    bin: bytes
    prims: list[Prim] = field(default_factory=list)

    # ------------------------------------------------------------------ geometry for the unwrapper
    def welded(self):
        """World positions welded by exact equality over all primitives. Returns (V, F, corner_map) where
        corner_map[i] = (prim index, local face) of welded face i."""
        Ps, Fs, cmap = [], [], []
        off = 0
        for pi, p in enumerate(self.prims):
            P = p.attrs["POSITION"].astype(np.float64)
            Pw = (np.c_[P, np.ones(len(P))] @ p.world.T)[:, :3]
            Ps.append(Pw)
            Fs.append(p.faces + off)
            cmap += [(pi, f) for f in range(len(p.faces))]
            off += len(P)
        V = np.concatenate(Ps)
        F = np.concatenate(Fs)
        Vu, inv = np.unique(V, axis=0, return_inverse=True)
        return Vu, inv.reshape(-1)[F], cmap

    def uv_corners(self, set_index: int) -> np.ndarray | None:
        name = f"TEXCOORD_{set_index}"
        if not all(name in p.attrs for p in self.prims):
            return None
        uv = np.concatenate([_as_float(p.attrs[name], p.attr_meta[name])[p.faces] for p in self.prims])
        uv[..., 1] = 1.0 - uv[..., 1]  # glTF origin is top-left; ours (and Blender's) bottom-left
        return uv

    # ------------------------------------------------------------------ write
    def write_uv(self, path: str | Path, corner_uv: np.ndarray, set_index: int) -> None:
        g = json.loads(json.dumps(self.gltf))
        blob = bytearray(self.bin)
        g.setdefault("bufferViews", [])
        g.setdefault("accessors", [])
        name = f"TEXCOORD_{set_index}"

        def add(arr: np.ndarray, ctype: int, normalized: bool, target: int | None, minmax: bool = False) -> int:
            while len(blob) % 4:
                blob.append(0)
            arr = np.ascontiguousarray(arr)
            bv = {"buffer": 0, "byteOffset": len(blob), "byteLength": int(arr.nbytes)}
            if target:
                bv["target"] = target
            blob.extend(arr.tobytes())
            g["bufferViews"].append(bv)
            k = 1 if arr.ndim == 1 else arr.shape[1]
            acc = {"bufferView": len(g["bufferViews"]) - 1, "componentType": ctype, "count": int(len(arr)),
                   "type": TYPE_OF_NC[k]}
            if normalized:
                acc["normalized"] = True
            if minmax:
                acc["min"] = np.atleast_1d(arr.min(0)).astype(float).tolist()
                acc["max"] = np.atleast_1d(arr.max(0)).astype(float).tolist()
            g["accessors"].append(acc)
            return len(g["accessors"]) - 1

        off = 0
        for p in self.prims:
            nf = len(p.faces)
            uv = np.asarray(corner_uv[off:off + nf], np.float64).reshape(-1, 2)
            off += nf
            vid = p.faces.reshape(-1)
            # glTF UV origin is top-left: store v' = 1 - v
            key = np.c_[vid.astype(np.float64), uv]
            uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            inv = inv.reshape(-1)
            xref = vid[first]
            new_uv = np.c_[uv[first, 0], 1.0 - uv[first, 1]].astype(np.float32)
            gp = g["meshes"][p.mesh]["primitives"][p.prim]
            attrs = {}
            for an, arr in p.attrs.items():
                if an == name:
                    continue
                meta = p.attr_meta[an]
                attrs[an] = add(arr[xref], meta["componentType"], meta.get("normalized", False), 34962,
                                minmax=(an == "POSITION"))
            attrs[name] = add(new_uv, 5126, False, 34962)
            gp["attributes"] = attrs
            nvert = len(xref)
            if nvert < 65536:
                gp["indices"] = add(inv.astype(np.uint16), 5123, False, 34963)
            else:
                gp["indices"] = add(inv.astype(np.uint32), 5125, False, 34963)
            gp.pop("targets", None)  # morph targets are per-vertex too; not carried (stated in README)
        while len(blob) % 4:
            blob.append(0)
        g["buffers"] = [{"byteLength": len(blob)}]
        js = json.dumps(g, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
        out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
        Path(path).write_bytes(out)


def _as_float(arr: np.ndarray, meta: dict) -> np.ndarray:
    if arr.dtype == np.float32 or not meta.get("normalized"):
        return arr.astype(np.float64)
    return arr.astype(np.float64) / float(np.iinfo(arr.dtype).max)


def _read_accessor(g: dict, blob: bytes, i: int) -> np.ndarray:
    a = g["accessors"][i]
    if "sparse" in a:
        raise GlbError("sparse accessors are not supported")
    dt = np.dtype(CT[a["componentType"]])
    k = NC[a["type"]]
    n = a["count"]
    if "bufferView" not in a:
        return np.zeros((n, k), dt)
    bv = g["bufferViews"][a["bufferView"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * k
    raw = np.frombuffer(blob, np.uint8, count=stride * (n - 1) + dt.itemsize * k, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(n, dt.itemsize * k), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(dt).reshape(n, k)


def _node_matrix(nd: dict) -> np.ndarray:
    if "matrix" in nd:
        return np.array(nd["matrix"], float).reshape(4, 4).T
    T = np.eye(4)
    T[:3, 3] = nd.get("translation", [0, 0, 0])
    x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    S = np.diag(nd.get("scale", [1, 1, 1]))
    M = np.eye(4)
    M[:3, :3] = R @ S
    return T @ M


def read_glb(path: str | Path) -> Glb:
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise GlbError(f"{path}: not a binary glTF (.glb) file")
    _, ver, _ = struct.unpack_from("<III", data, 0)
    if ver != 2:
        raise GlbError(f"{path}: glTF version {ver}, need 2")
    jl, jt = struct.unpack_from("<II", data, 12)
    g = json.loads(data[20:20 + jl])
    blob = b""
    o = 20 + jl
    if o + 8 <= len(data):
        bl, _bt = struct.unpack_from("<II", data, o)
        blob = data[o + 8:o + 8 + bl]
    for ext in g.get("extensionsRequired", []):
        raise GlbError(f"{path}: required extension {ext} is not supported (decompress the file first)")
    if any(b.get("uri") for b in g.get("buffers", [])):
        raise GlbError(f"{path}: external buffers are not supported")
    # world matrix of the first node that uses each mesh
    world: dict[int, np.ndarray] = {}
    roots = g.get("scenes", [{}])[g.get("scene", 0)].get("nodes", list(range(len(g.get("nodes", [])))))
    stack = [(n, np.eye(4)) for n in roots]
    for _ in range(100000):
        if not stack:
            break
        n, P = stack.pop()
        nd = g["nodes"][n]
        M = P @ _node_matrix(nd)
        if "mesh" in nd and nd["mesh"] not in world:
            world[nd["mesh"]] = M
        stack += [(c, M) for c in nd.get("children", [])]
    gl = Glb(g, blob)
    for mi, mesh in enumerate(g.get("meshes", [])):
        for pi, pr in enumerate(mesh["primitives"]):
            if pr.get("mode", 4) != 4:
                raise GlbError(f"{path}: mesh {mi} primitive {pi} is not a triangle list (mode {pr.get('mode')})")
            attrs, meta = {}, {}
            for an, ai in pr["attributes"].items():
                attrs[an] = _read_accessor(g, blob, ai)
                meta[an] = {"componentType": g["accessors"][ai]["componentType"],
                            "normalized": g["accessors"][ai].get("normalized", False)}
            nv = len(attrs["POSITION"])
            idx = _read_accessor(g, blob, pr["indices"]).reshape(-1) if "indices" in pr else np.arange(nv)
            gl.prims.append(Prim(mi, pi, attrs, meta, idx.astype(np.int64).reshape(-1, 3), world.get(mi, np.eye(4))))
    if not gl.prims:
        raise GlbError(f"{path}: no triangle mesh")
    return gl
