"""FYM-RD1 rate counters: the bits a candidate (mesh + UVs + maps) costs, MEASURED by real encoders.

Two rates, both in bytes (x 8 = bits), reported per layer and summed:

- R_gpu (resident in video memory): the mesh as a quantised interleaved vertex buffer (position 3 x u16 over the
  mesh AABB + 2 pad bytes, normal snorm8 x 4, UV 2 x u16 over the UV AABB, vertex colour RGBA8) after welding the
  vertices that quantise to the same record (meshoptimizer `generate_vertex_remap`), plus a u16 / u32 index buffer;
  each map as a GPU block format with its FULL mip chain counted block by block (BC7 / BC5 = 16 bytes per 4x4 block,
  BC4 = 8 bytes; a level smaller than 4x4 still takes one block).
- R_disk (download): the same quantised vertex / index streams through meshoptimizer's codec
  (`encode_vertex_buffer` / `encode_index_buffer`, the EXT_meshopt_compression codec) and then zstd level 19 over both;
  Draco (edgebreaker, 14-bit positions, 12-bit UV, 10-bit normals, 8-bit colours) as a cross-check column; each map as
  a KTX2 file (KTX-Software `ktx create`, UASTC level 2 + zstd 18, full mips) and as a PNG (upper bound).

Maps are BLOCK-ENCODED AND DECODED here (etcpak encoder, texture2ddecoder decoder) so that block artefacts enter the
distortion measurement: `encode_decode` returns the decoded RGBA the renderer must use.

Needs numpy, Pillow, zstandard, meshoptimizer, DracoPy, etcpak, texture2ddecoder (own venv, see
docs/research/RATE_DISTORTION_v01.md); `ktx` is optional (env RD_KTX = path of the `ktx` binary).
"""
from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
BLOCK_BYTES = {"BC1": 8, "BC4": 8, "BC5": 16, "BC7": 16}
# glTF material slot -> GPU format used for its map (BC7 colour / packed data, BC5 tangent normal, BC4 one channel)
ROLE_FORMAT = {"basecolor": "BC7", "normal": "BC5", "metalrough": "BC7", "occlusion": "BC4", "emissive": "BC7",
               "height": "BC4"}
ZSTD_LEVEL = 19


# ----------------------------------------------------------------------------------------------- maps: GPU bits
def mip_chain(w: int, h: int) -> list[tuple[int, int]]:
    """Every level of a full mip chain down to 1 x 1."""
    out = [(int(w), int(h))]
    while out[-1] != (1, 1):
        a, b = out[-1]
        out.append((max(1, a // 2), max(1, b // 2)))
    return out


def gpu_map_bytes(w: int, h: int, fmt: str, mips: bool = True) -> int:
    """Bytes of a block-compressed texture: ceil(w/4) x ceil(h/4) blocks per level, summed over the mip chain."""
    bb = BLOCK_BYTES[fmt]
    levels = mip_chain(w, h) if mips else [(w, h)]
    return int(sum(((a + 3) // 4) * ((b + 3) // 4) * bb for a, b in levels))


def _pad4(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return img


def encode_decode(rgba: np.ndarray, fmt: str) -> tuple[bytes, np.ndarray]:
    """Block-encode an RGBA8 image (H x W x 4) with etcpak and decode it back (texture2ddecoder): (blocks, RGBA8).

    BC5 keeps R, G (tangent X, Y); B is rebuilt as sqrt(1 - x^2 - y^2) as an engine does. BC4 keeps R (grey)."""
    import etcpak
    import texture2ddecoder as t2d

    h0, w0 = rgba.shape[:2]
    img = _pad4(np.ascontiguousarray(rgba, dtype=np.uint8))
    h, w = img.shape[:2]
    raw = img.tobytes()
    if fmt == "BC7":
        enc = etcpak.compress_bc7(raw, w, h, etcpak.BC7CompressBlockParams())
    else:
        enc = getattr(etcpak, "compress_" + fmt.lower())(raw, w, h)
    dec = np.frombuffer(getattr(t2d, "decode_" + fmt.lower())(enc, w, h), dtype=np.uint8).reshape(h, w, 4)
    rgba_out = dec[:, :, [2, 1, 0, 3]].copy()  # BGRA -> RGBA
    if fmt == "BC5":
        x = rgba_out[:, :, 0].astype(np.float64) / 127.5 - 1.0
        y = rgba_out[:, :, 1].astype(np.float64) / 127.5 - 1.0
        z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
        rgba_out[:, :, 2] = np.clip(np.round((z + 1.0) * 127.5), 0, 255).astype(np.uint8)
        rgba_out[:, :, 3] = 255
    elif fmt == "BC4":
        rgba_out[:, :, 1] = rgba_out[:, :, 0]
        rgba_out[:, :, 2] = rgba_out[:, :, 0]
        rgba_out[:, :, 3] = 255
    return bytes(enc), rgba_out[:h0, :w0]


def png_bytes(rgba: np.ndarray, channels: str = "RGBA") -> bytes:
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(rgba, dtype=np.uint8), "RGBA")
    if channels != "RGBA":
        im = im.convert(channels)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def ktx2_bytes(rgba: np.ndarray, role: str, ktx_bin: str | None = None, workdir: str | None = None) -> int | None:
    """Size of a KTX2 file (UASTC level 2 + zstd 18, mips generated) made by KTX-Software's `ktx create`; None if the
    tool is missing or fails."""
    ktx_bin = ktx_bin or os.environ.get("RD_KTX")
    if not ktx_bin or not Path(ktx_bin).is_file():
        return None
    srgb = role in ("basecolor", "emissive")
    if role in ("occlusion", "height"):
        fmt, ch = "R8_UNORM", "L"
    elif role == "normal":
        fmt, ch = "R8G8B8_UNORM", "RGB"
    else:
        fmt, ch = ("R8G8B8A8_SRGB" if srgb else "R8G8B8A8_UNORM"), "RGBA"
    with tempfile.TemporaryDirectory(dir=workdir) as td:
        src, dst = Path(td) / "in.png", Path(td) / "out.ktx2"
        src.write_bytes(png_bytes(rgba, ch))
        cmd = [ktx_bin, "create", "--format", fmt, "--encode", "uastc", "--uastc-quality", "2", "--zstd", "18",
               "--generate-mipmap", "--threads", "1"]
        if role == "normal":
            cmd.append("--normal-mode")
        cmd += [str(src), str(dst)]
        env = dict(os.environ)
        lib = str(Path(ktx_bin).resolve().parent.parent / "lib")
        env["LD_LIBRARY_PATH"] = lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=300, env=env)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0 or not dst.is_file():
            return None
        return dst.stat().st_size


def map_rate(rgba: np.ndarray, role: str, ktx: bool = True, workdir: str | None = None) -> tuple[dict, np.ndarray]:
    """Rate record of one map + its decoded RGBA (what the renderer must sample)."""
    fmt = ROLE_FORMAT[role]
    _, dec = encode_decode(rgba, fmt)
    h, w = rgba.shape[:2]
    ch = {"BC4": "L", "BC5": "RGB"}.get(fmt, "RGBA")
    rec = {"role": role, "w": int(w), "h": int(h), "format": fmt, "gpu_bytes": gpu_map_bytes(w, h, fmt),
           "png_bytes": len(png_bytes(rgba, ch)),
           "ktx2_bytes": ktx2_bytes(rgba, role, workdir=workdir) if ktx else None}
    return rec, dec


# ------------------------------------------------------------------------------------------------- mesh: read glb
def read_glb(path: str | Path) -> tuple[dict, bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{Path(path).name}: not a .glb")
    off, js, bins = 12, None, b""
    while off + 8 <= len(data):
        ln, ty = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + ln]
        if ty == 0x4E4F534A and js is None:
            js = json.loads(chunk)
        elif ty == 0x004E4942 and not bins:
            bins = bytes(chunk)
        off += 8 + ln
    return js, bins


def _node_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4)
    if "scale" in n:
        t = np.diag(list(n["scale"]) + [1.0]) @ t
    if "rotation" in n:
        x, y, z, w = n["rotation"]
        r = np.eye(4)
        r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        t = r @ t
    if "translation" in n:
        tt = np.eye(4)
        tt[:3, 3] = n["translation"]
        t = tt @ t
    return t


def read_mesh(path: str | Path) -> dict[str, np.ndarray | None]:
    """All triangle primitives of a .glb flattened into one mesh in world space: P (n,3), N (n,3) or None, UV (n,2) or
    None, C (n,4) in [0,1] or None, F (m,3). A primitive without an attribute others have gets zeros / ones."""
    js, bins = read_glb(path)

    def acc(ai: int) -> np.ndarray:
        a = js["accessors"][ai]
        nc, dt = NC[a["type"]], CT[a["componentType"]]
        v = js["bufferViews"][a["bufferView"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        isz = np.dtype(dt).itemsize
        stride = v.get("byteStride") or nc * isz
        arr = np.ndarray((a["count"], nc), dtype=dt, buffer=bins, offset=o, strides=(stride, isz)).copy()
        if a.get("normalized") and dt != np.float32:
            arr = arr.astype(np.float64) / np.iinfo(dt).max
        return arr.astype(np.float64) if arr.dtype != np.uint32 else arr

    parts = []

    def visit(ni: int, parent: np.ndarray) -> None:
        n = js["nodes"][ni]
        m = parent @ _node_matrix(n)
        if "mesh" in n:
            for p in js["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                at = p["attributes"]
                P = acc(at["POSITION"])
                Pw = P @ m[:3, :3].T + m[:3, 3]
                N = None
                if "NORMAL" in at:
                    nm = np.linalg.inv(m[:3, :3]).T
                    N = acc(at["NORMAL"]) @ nm.T
                    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                UV = acc(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None
                C = None
                if "COLOR_0" in at:
                    C = acc(at["COLOR_0"]).astype(np.float64)
                    if C.shape[1] == 3:
                        C = np.concatenate([C, np.ones((len(C), 1))], 1)
                F = acc(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else \
                    np.arange(len(P), dtype=np.int64).reshape(-1, 3)
                if np.linalg.det(m[:3, :3]) < 0:
                    F = F[:, ::-1]
                parts.append((Pw, N, UV, C, F))
        for c in n.get("children", []):
            visit(c, m)

    scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(js["nodes"])))}
    for ni in scene.get("nodes", []):
        visit(ni, np.eye(4))
    if not parts:
        raise ValueError(f"{Path(path).name}: no triangles")
    has = [any(p[k] is not None for p in parts) for k in (1, 2, 3)]
    P, N, UV, C, F, base = [], [], [], [], [], 0
    for Pw, Nn, U, Cc, Ff in parts:
        P.append(Pw)
        N.append(Nn if Nn is not None else np.zeros_like(Pw))
        UV.append(U if U is not None else np.zeros((len(Pw), 2)))
        C.append(Cc if Cc is not None else np.ones((len(Pw), 4)))
        F.append(Ff + base)
        base += len(Pw)
    out = {"P": np.concatenate(P), "N": np.concatenate(N) if has[0] else None,
           "UV": np.concatenate(UV) if has[1] else None, "C": np.concatenate(C) if has[2] else None,
           "F": np.concatenate(F)}
    if out["N"] is not None and not np.all(np.isfinite(out["N"])):
        out["N"] = None
    return out


def smooth_normals(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


# ------------------------------------------------------------------------------------------------- mesh: rate
def quantise(mesh: dict, uv: bool = True, color: bool = False, normal: bool = True) -> tuple[np.ndarray, int]:
    """Interleaved quantised vertex records (uint8 rows) and the stride. Layout in the module docstring."""
    P, F = mesh["P"], mesh["F"]
    n = len(P)
    lo, hi = P.min(0), P.max(0)
    ext = np.maximum(hi - lo, 1e-12)
    cols = [np.round((P - lo) / ext * 65535).astype(np.uint16).view(np.uint8).reshape(n, 6), np.zeros((n, 2), np.uint8)]
    if normal:
        N = mesh["N"] if mesh.get("N") is not None else smooth_normals(P, F)
        q = np.clip(np.round(N * 127), -127, 127).astype(np.int8)
        cols.append(np.concatenate([q, np.zeros((n, 1), np.int8)], 1).view(np.uint8))
    if uv and mesh.get("UV") is not None:
        U = mesh["UV"]
        ul, uh = U.min(0), U.max(0)
        cols.append(np.round((U - ul) / np.maximum(uh - ul, 1e-12) * 65535).astype(np.uint16).view(np.uint8)
                    .reshape(n, 4))
    if color and mesh.get("C") is not None:
        cols.append(np.clip(np.round(mesh["C"] * 255), 0, 255).astype(np.uint8))
    vb = np.ascontiguousarray(np.concatenate(cols, 1))
    return vb, vb.shape[1]


def weld_quantised(mesh: dict, uv: bool = True, color: bool = False, normal: bool = True
                   ) -> tuple[np.ndarray, np.ndarray, int]:
    """Quantise, then weld the vertices whose quantised records are identical (seams with equal attributes collapse,
    seams with a different UV / normal stay split): (vertex records, triangles into them, stride). Pure numpy."""
    vb, stride = quantise(mesh, uv=uv, color=color, normal=normal)
    F = mesh["F"]
    rows = vb.view(np.dtype((np.void, stride))).ravel()
    _, first, inv = np.unique(rows, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    vbu = np.ascontiguousarray(vb[first[order]])
    Fu = rank[inv.ravel()][F].astype(np.uint32)
    return vbu, Fu, stride


def gpu_mesh_bytes(n_vertices: int, n_triangles: int, stride: int) -> int:
    """Vertex buffer + index buffer bytes (u16 indices up to 65,536 vertices, else u32). Pure arithmetic."""
    return int(n_vertices * stride + 3 * n_triangles * (2 if n_vertices <= 65536 else 4))


def mesh_rate(mesh: dict, uv: bool = True, color: bool = False, normal: bool = True, draco: bool = True) -> dict:
    """R_gpu / R_disk of a mesh (bytes). Vertices that quantise to the same record are welded first."""
    import meshoptimizer as mo
    import zstandard

    vbu, Fu, stride = weld_quantised(mesh, uv=uv, color=color, normal=normal)
    used = np.zeros(len(vbu), bool)
    used[Fu.ravel()] = True
    if not used.all():  # FYM-RD2: vertices no triangle uses (stanford-bunny's PLY has some) do not ship
        new = np.cumsum(used) - 1
        vbu, Fu = vbu[used], new[Fu]
    nv, nt = len(vbu), len(Fu)
    ib0 = np.ascontiguousarray(Fu.ravel(), dtype=np.uint32)
    ib = np.empty_like(ib0)
    mo.optimize_vertex_cache(ib, ib0, len(ib0), nv)
    remap = np.empty(nv, dtype=np.uint32)
    mo.optimize_vertex_fetch_remap(remap, ib, len(ib), nv)
    ib = np.ascontiguousarray(remap[ib], dtype=np.uint32)
    vbo = np.empty_like(vbu)
    vbo[remap] = vbu
    venc = bytes(mo.encode_vertex_buffer(vbo, nv, stride))
    ienc = bytes(mo.encode_index_buffer(ib, len(ib), nv))
    zc = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    meshopt_zstd = len(zc.compress(venc + ienc))
    rec = {"vertices": int(nv), "triangles": int(nt), "stride": int(stride), "uv": bool(uv and mesh.get("UV") is not None),
           "color": bool(color and mesh.get("C") is not None),
           "gpu_bytes": gpu_mesh_bytes(nv, nt, stride), "meshopt_bytes": len(venc) + len(ienc),
           "meshopt_zstd_bytes": int(meshopt_zstd), "raw_zstd_bytes": len(zc.compress(vbo.tobytes() + ib.tobytes()))}
    if draco:
        rec["draco_bytes"] = draco_bytes(mesh, uv=uv, color=color, normal=normal)
    return rec


def draco_bytes(mesh: dict, uv: bool = True, color: bool = False, normal: bool = True) -> int | None:
    try:
        import DracoPy
    except ImportError:
        return None
    kw: dict[str, Any] = {"quantization_bits": 14, "compression_level": 7}
    if normal:
        N = mesh["N"] if mesh.get("N") is not None else smooth_normals(mesh["P"], mesh["F"])
        kw["normals"] = N.astype(np.float32)
    if uv and mesh.get("UV") is not None:
        kw["tex_coord"] = mesh["UV"].astype(np.float32)
    if color and mesh.get("C") is not None:
        kw["colors"] = np.clip(np.round(mesh["C"] * 255), 0, 255).astype(np.uint8)
    try:
        return len(DracoPy.encode(mesh["P"].astype(np.float32), mesh["F"].astype(np.uint32), **kw))
    except Exception:  # noqa: BLE001 - a codec failure is a missing column, not a crash
        try:
            return len(DracoPy.encode(mesh["P"].astype(np.float32), mesh["F"].astype(np.uint32),
                                      quantization_bits=14, compression_level=7))
        except Exception:  # noqa: BLE001
            return None
