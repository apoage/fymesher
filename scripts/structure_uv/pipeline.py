"""FYM-FS2: mesh + program terms -> UV0 (readable, instances stacked) + UV1 (unique, packed) + per-chart report."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from structure_uv import charts as CH
from structure_uv import layout as LY
from structure_uv import residual as RS
from structure_uv import terms as TM


# ---------------------------------------------------------------- mesh IO

def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """OBJ / GLB / glTF -> welded (exact duplicate positions merged) V, F. Faces keep their order."""
    import trimesh
    sc = trimesh.load(str(path), force="scene", process=False)
    Vs, Fs, off = [], [], 0
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        Vg = np.asarray(g.vertices, float) @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
        Vs.append(Vg)
        Fs.append(np.asarray(g.faces, np.int64) + off)
        off += len(Vg)
    if not Fs:
        raise ValueError(f"{path}: no triangles")
    return load_mesh_arrays(np.vstack(Vs), np.vstack(Fs))


def load_mesh_arrays(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld exact duplicate positions (faces keep their order; degenerate faces dropped)."""
    uq, inv = np.unique(np.asarray(V, float), axis=0, return_inverse=True)
    F = inv.reshape(-1)[np.asarray(F, np.int64)]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return uq, F[keep]


def find_cli(explicit: str | None = None) -> str | None:
    for c in (explicit, os.environ.get("FYMESHER_BIN"), shutil.which("fymesher")):
        if c and Path(c).is_file():
            return c
    return None


def visibility(V: np.ndarray, F: np.ndarray, cli: str | None) -> tuple[np.ndarray, str]:
    """Per-face visibility from `fymesher visibility --scores` (input face order); ones when no CLI is found."""
    if cli is None:
        return np.ones(len(F)), "none (no fymesher CLI: every face weighs 1)"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        obj = Path(td) / "m.obj"
        with open(obj, "w") as fh:
            fh.write("".join(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in V))
            fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
        sj = Path(td) / "s.json"
        r = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", cli, "visibility", str(obj), "--scores", str(sj)],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not sj.exists():
            return np.ones(len(F)), f"none (fymesher visibility exit {r.returncode})"
        d = json.loads(sj.read_text())
        s = np.asarray(d.get("score", d.get("scores")) if isinstance(d, dict) else d, float)
        if len(s) != len(F):
            return np.ones(len(F)), "none (score count mismatch)"
        return s, "fymesher visibility --scores (64 dirs)"


# ---------------------------------------------------------------- the step

def unwrap(V: np.ndarray, F: np.ndarray, terms: list[dict[str, Any]], vis: np.ndarray, *, unique: bool = False,
           texel_density: float | None = None, tex_size: int = 1024, margin_px: float = 4.0,
           residual_backend: str = "auto") -> dict[str, Any]:
    m = len(F)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    groups = TM.group_instances(terms, unique=unique)
    owner, patch = CH.classify(V, F, terms, diag)
    ch = CH.build_term_charts(V, F, terms, groups, owner, patch, vis)
    uvm = ch["uv"]
    structured = (owner >= 0) & np.all(np.isfinite(uvm.reshape(m, -1)), axis=1)
    owner = np.where(structured, owner, -1)
    uvm = LY.weld_corners(F, uvm, owner)
    gid_of = ch["gid_of"]
    member_idx = {tid: i for g in groups for i, tid in enumerate(g)}
    # ---- residual: placeholder unwrap, islands at unit density
    rf = np.nonzero(~structured)[0]
    res_backend = "none"
    res_uv = np.zeros((0, 3, 2))
    if len(rf):
        Vr, Fr = RS.residual_submesh(V, F, rf)
        res_uv, res_backend = RS.placeholder_unwrap(Vr, Fr, residual_backend)
        isl_r = LY.islands(Fr, res_uv, np.zeros(len(Fr), int))
        for i in range(int(isl_r.max()) + 1):
            fi = np.nonzero(isl_r == i)[0]
            res_uv[fi] = LY.normalise_density(Vr, Fr, fi, res_uv[fi])
            # place each residual island at the origin (lower-left of its bbox)
            res_uv[fi] -= res_uv[fi].reshape(-1, 2).min(0)
        uvm[rf] = res_uv
    else:
        isl_r = np.zeros(0, int)
    # ---- UV0 blocks
    blocks = []
    face_block_off = np.zeros((m, 2))
    face_block = np.full(m, -1)
    for gi, g in enumerate(groups):
        t0 = terms[g[0]]
        keys = [k for (gg, k) in ch["domains"] if gg == gi]
        doms = {k: ch["domains"][(gi, k)] for k in keys}
        # make the domains include the actual faces (searched terms may poke out of the analytic domain a little)
        for k in keys:
            fk = [f for tid in g for f in ch["by_tp"].get((tid, k), np.zeros(0, int)).tolist()]
            if fk:
                P = uvm[fk].reshape(-1, 2)
                mn, mx = P.min(0), P.max(0)
                doms[k] = doms[k] + [np.array([[mn[0], mn[1]], [mx[0], mn[1]], [mx[0], mx[1]], [mn[0], mx[1]]])]
        has_faces = any(len(ch["by_tp"].get((tid, k), [])) for tid in g for k in keys)
        if not has_faces:
            continue
        off = LY.block_layout(t0["type"], keys, doms, margin=0.0)
        polys = []
        for k in keys:
            polys += [d + off[k] for d in doms[k]]
            for tid in g:
                fk = ch["by_tp"].get((tid, k), np.zeros(0, int))
                face_block_off[fk] = off[k]
        bi = len(blocks)
        for tid in g:
            fk = np.nonzero(owner == tid)[0]
            face_block[fk] = bi
        blocks.append({"group": gi, "polys": polys})
    # margins inside a block: patches that are not adjacent in 3D get a gap of one margin (relayout with the margin
    # once the atlas scale is known: two passes)
    res_items = []
    for i in range(int(isl_r.max()) + 1 if len(isl_r) else 0):
        fi = rf[isl_r == i]
        P = uvm[fi].reshape(-1, 2)
        mn, mx = P.min(0), P.max(0)
        res_items.append({"faces": fi, "polys": [np.array([[mn[0], mn[1]], [mx[0], mn[1]], [mx[0], mx[1]], [mn[0], mx[1]]])]})
    res_items.sort(key=lambda r: (-(np.ptp(r["polys"][0][:, 0]) * np.ptp(r["polys"][0][:, 1])), int(r["faces"].min())))
    side = None if texel_density is None else tex_size / float(texel_density)
    lay = LY.layout_uv0(blocks, res_items, margin_px, tex_size, side=side)
    gap = margin_px / tex_size * lay["S"]
    # second pass with in-block margins at the found scale
    for b in blocks:
        g = groups[b["group"]]
        t0 = terms[g[0]]
        keys = [k for (gg, k) in ch["domains"] if gg == b["group"]]
        doms = {k: ch["domains"][(b["group"], k)] for k in keys}
        for k in keys:
            fk = [f for tid in g for f in ch["by_tp"].get((tid, k), np.zeros(0, int)).tolist()]
            if fk:
                P = uvm[fk].reshape(-1, 2)
                mn, mx = P.min(0), P.max(0)
                doms[k] = doms[k] + [np.array([[mn[0], mn[1]], [mx[0], mn[1]], [mx[0], mx[1]], [mn[0], mx[1]]])]
        off = LY.block_layout(t0["type"], keys, doms, margin=gap)
        b["polys"] = [d + off[k] for k in keys for d in doms[k]]
        for k in keys:
            for tid in g:
                fk = ch["by_tp"].get((tid, k), np.zeros(0, int))
                face_block_off[fk] = off[k]
    lay = LY.layout_uv0(blocks, res_items, margin_px, tex_size, side=side)
    S = lay["S"]
    uv0 = np.zeros((m, 3, 2))
    for bi, b in enumerate(blocks):
        fb = np.nonzero(face_block == bi)[0]
        uv0[fb] = (uvm[fb] + face_block_off[fb][:, None, :] + lay["offsets_blocks"][bi]) / S
        b["offset"] = lay["offsets_blocks"][bi]
    for ri, r in enumerate(res_items):
        uv0[r["faces"]] = (uvm[r["faces"]] + lay["offsets_residual"][ri]) / S
    # ---- UV1: every island unique, packed
    ikey = np.where(structured, owner, -1)
    isl1 = LY.islands(F, uvm, ikey)
    n1 = int(isl1.max()) + 1
    items = [uvm[isl1 == i] for i in range(n1)]
    placed, s1 = LY.pack_uv1(items, margin_px=2, G=512)
    uv1 = np.zeros((m, 3, 2))
    for i in range(n1):
        uv1[isl1 == i] = placed[i]
    # ---- stacking declaration (for the metrics) and the chart report
    stack_key = np.full(m, -1)
    copy_idx = np.zeros(m, int)
    for f in np.nonzero(structured)[0]:
        stack_key[f] = gid_of[int(owner[f])]
        copy_idx[f] = member_idx[int(owner[f])]
    stack_key[~structured] = len(groups)
    _, A3 = CH.face_normals(V, F)
    charts_rep = []
    for i in range(n1):
        fi = np.nonzero(isl1 == i)[0]
        tid = int(owner[fi[0]])
        a3 = float(A3[fi].sum())
        a2 = float(np.abs(CH._signed(uvm[fi])).sum())
        from structure_uv.uv_metrics import jacobian_sv
        s_1, s_2 = jacobian_sv(V, F[fi], uvm[fi])
        gl = math.sqrt(a3 / max(a2, 1e-300))
        l2 = math.sqrt(float((A3[fi] * ((s_1 * gl) ** 2 + (s_2 * gl) ** 2) / 2).sum() / max(a3, 1e-300)))
        if tid >= 0:
            t = terms[tid]
            keys = sorted({str(patch[f]) for f in fi})
            cls = f"{t['type']}:{'cross' if t['type'] == 'box' else '+'.join(keys)}"
            grp = gid_of[tid]
        else:
            cls, grp = "residual", None
        charts_rep.append({"chart": i, "term": tid if tid >= 0 else None, "class": cls, "faces": int(len(fi)),
                           "area3d": a3, "uv0_area": float(np.abs(CH._signed(uv0[fi])).sum()),
                           "uv1_area": float(np.abs(CH._signed(uv1[fi])).sum()), "stretch_L2": l2,
                           "instance_group": grp, "stacked": bool(grp is not None and len(groups[grp]) > 1),
                           "mirrored": bool(tid >= 0 and terms[tid].get("mirrored")),
                           "unfolded": bool(tid >= 0 and any(ch["unfolded"].get((tid, str(patch[f])), False) for f in fi[:1]))})
    term_rep = []
    for t in terms:
        fi = owner == t["id"]
        term_rep.append({"term": t["id"], "type": t["type"], "op": t["op"], "instance_group": gid_of[t["id"]],
                         "prototype": groups[gid_of[t["id"]]][0], "mirrored": bool(t.get("mirrored")),
                         "faces": int(fi.sum()), "area3d": float(A3[fi].sum()),
                         "seams": {k[1]: round(v, 6) for k, v in ch["seams"].items() if k[0] == t["id"] and not k[1].startswith("_")}})
    tot = float(A3.sum())
    return {
        "uv0": uv0, "uv1": uv1, "uv_metric": uvm, "owner": owner, "patch": patch, "groups": groups, "terms": terms,
        "stack_key": stack_key, "copy_idx": copy_idx, "island1": isl1, "structured": structured,
        "report": {
            "faces": m, "structured_faces": int(structured.sum()), "explained_area_share": float(A3[structured].sum() / max(tot, 1e-300)),
            "terms": term_rep, "instance_groups": [list(map(int, g)) for g in groups], "unique": unique,
            "uv0": {"atlas_side_model_units": S, "texels_per_unit": tex_size / S, "tex_size": tex_size, "margin_px": margin_px,
                    "overflow": bool(lay["overflow"]), "residual_band_top_v": lay["residual_top"]},
            "uv1": {"texels_per_unit": s1 * tex_size, "islands": n1},
            "residual_backend": res_backend, "residual_faces": int(len(rf)),
            "charts": charts_rep,
        },
    }


# ---------------------------------------------------------------- GLB

def write_glb(path: Path, V: np.ndarray, F: np.ndarray, uv0: np.ndarray, uv1: np.ndarray) -> dict[str, int]:
    """Vertices split per unique (position, uv0, uv1); glTF UV convention (v down: stored 1 - v). No material."""
    m = len(F)
    keyarr = np.concatenate([F.reshape(-1, 1).astype(float), uv0.reshape(-1, 2), uv1.reshape(-1, 2)], 1)
    uq, inv = np.unique(np.round(keyarr, 12), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    vid = uq[:, 0].astype(int)
    P = V[vid].astype(np.float32)
    T0 = np.column_stack([uq[:, 1], 1.0 - uq[:, 2]]).astype(np.float32)
    T1 = np.column_stack([uq[:, 3], 1.0 - uq[:, 4]]).astype(np.float32)
    I = inv.astype(np.uint32)
    blobs = [P.tobytes(), T0.tobytes(), T1.tobytes(), I.tobytes()]
    offs, cur = [], 0
    for b in blobs:
        offs.append(cur)
        cur += (len(b) + 3) // 4 * 4
    binb = b"".join(b + b"\0" * ((len(b) + 3) // 4 * 4 - len(b)) for b in blobs)
    js = {
        "asset": {"version": "2.0", "generator": "fymesher scripts/structure_uv (FYM-FS2)"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "structure_uv"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2}, "indices": 3, "mode": 4}]}],
        "buffers": [{"byteLength": len(binb)}],
        "bufferViews": [{"buffer": 0, "byteOffset": offs[0], "byteLength": len(blobs[0]), "target": 34962},
                        {"buffer": 0, "byteOffset": offs[1], "byteLength": len(blobs[1]), "target": 34962},
                        {"buffer": 0, "byteOffset": offs[2], "byteLength": len(blobs[2]), "target": 34962},
                        {"buffer": 0, "byteOffset": offs[3], "byteLength": len(blobs[3]), "target": 34963}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3", "min": P.min(0).tolist(), "max": P.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(T0), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5126, "count": len(T1), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(I), "type": "SCALAR"}],
    }
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * ((4 - len(jb) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(binb)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(jb), 0x4E4F534A))
        fh.write(jb)
        fh.write(struct.pack("<II", len(binb), 0x004E4942))
        fh.write(binb)
    return {"vertices": int(len(P)), "triangles": int(m)}


def read_glb_uv(path: Path) -> dict[str, np.ndarray]:
    """Read back what write_glb wrote (tests): positions, TEXCOORD_0/1 (v flipped back), indices."""
    b = Path(path).read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    js = json.loads(b[20:20 + jl])
    binb = b[20 + jl + 8:]
    out = {}
    for name, ai in (("P", 0), ("T0", 1), ("T1", 2), ("I", 3)):
        acc = js["accessors"][ai]
        bv = js["bufferViews"][acc["bufferView"]]
        dt = np.float32 if acc["componentType"] == 5126 else np.uint32
        k = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[acc["type"]]
        a = np.frombuffer(binb[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]], dtype=dt).reshape(-1, k) if k > 1 else \
            np.frombuffer(binb[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]], dtype=dt)
        out[name] = a
    for k in ("T0", "T1"):
        out[k] = np.column_stack([out[k][:, 0], 1.0 - out[k][:, 1]])
    return out
