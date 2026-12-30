#!/usr/bin/env python3
"""Build the FYM-T2 template library under templates/<id>/ (+ external cache & synthetic tests).

Every committed templates/<id>/ directory is verified to be:
  - 100% pure manifold quads (nm=0, tris=0, ngons=0) across all 3 LODs (LODs are vertex-NESTED only for the two
    procedural primitives; every organic template carries a nearest-vertex map coarse -> LOD2, not exact nesting),
  - verified open licence (CC0-1.0 or MIT),
  - strictly under 2 MB (< 2,000,000 bytes) per template directory (large PCA shape bases or raw
    sources stay under ~/.cache/fymesher-bench-templates/ and are referenced in manifest.json).

Templates built (in brief priority order):
  1. human_head          (USC-ICT ICT-FaceKit, MIT)
  2. human_body          (MakeHuman base.obj, CC0-1.0)
  3. hand                (Blender Studio Human Base Meshes v1.4.1 Hand - Realistic, CC0-1.0)
  4. stylized_head       (Blender Studio Human Base Meshes v1.4.1 GEO-head_stylized, CC0-1.0)
  5. quadruped_body      (OpenGameArt rigged-horse, CC0-1.0)
  6. animal_head         (OpenGameArt rigged-horse head+muzzle+ears submesh, CC0-1.0)
  7. foot                (Blender Studio Human Base Meshes v1.4.1 Foot - Realistic, CC0-1.0)
  8. primitive_capsule   (Procedural artist-topology quad-sphere capsule, CC0-1.0)
  9. primitive_rounded_box (Procedural artist-topology beveled quad cube, CC0-1.0)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from build_templates import (
    BODY_JOINT_TREE,
    _compute_skinning_weights,
    _extract_body_joint_loops,
    _extract_makehuman_joints,
    _map_fine_indices_to_lod,
    _read_obj_verts_only,
    _retessellate_and_noise,
    build_synthetic_bodies,
    lbs_pose_body,
)
from common import (
    REPO_ROOT,
    quads_to_tris,
    read_obj_polygons,
    write_obj_polygons,
)
from fetch_templates import DEFAULT_CACHE_DIR, ensure_all_raw_sources
from library import MAX_COMMITTED_TEMPLATE_BYTES
from quad_lod import QuadLodLevel, decimate_quad_chords


def _blender_to_canonical(V: np.ndarray) -> np.ndarray:
    """Right-handed rotation (det=+1): Blender (+X right, -Y fwd, +Z up) -> (+X, +Y up, +Z fwd)."""
    return np.column_stack([V[:, 0], V[:, 2], -V[:, 1]]).astype(np.float64)


def _normalize_canonical(V: np.ndarray, *, center_x_zero: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    lo = V.min(axis=0)
    hi = V.max(axis=0)
    center = 0.5 * (lo + hi)
    if center_x_zero:
        center[0] = 0.5 * (lo[0] + hi[0])
    diag = float(np.linalg.norm(hi - lo))
    return (V - center) / max(diag, 1e-12), center, diag


def _pack_groups(fine_groups: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(fine_groups) + 1, dtype=np.int32)
    flat: list[int] = []
    for gi, g in enumerate(fine_groups):
        offsets[gi] = len(flat)
        flat.extend(int(x) for x in g)
    offsets[-1] = len(flat)
    return offsets, np.asarray(flat, dtype=np.int32)


def _write_compact_obj(path: Path, V: np.ndarray, Q: np.ndarray, header: str) -> None:
    """Compact 6-decimal pure-quad OBJ keeping committed template directories well under 2 MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ln in header.splitlines():
            f.write(f"# {ln}\n")
        for x, y, z in V:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c, d in Q:
            f.write(f"f {int(a)+1} {int(b)+1} {int(c)+1} {int(d)+1}\n")


def _extract_ring_loop(
    V: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    slab: float,
    radius: float,
    *,
    mask: np.ndarray | None = None,
) -> list[int]:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    rel = V - np.asarray(center, dtype=np.float64)
    proj = np.abs(rel @ ax)
    perp = np.linalg.norm(rel - (rel @ ax)[:, None] * ax, axis=1)
    sel = (proj <= slab) & (perp <= radius)
    if mask is not None:
        sel &= mask
    idx = np.flatnonzero(sel)
    if len(idx) < 4:
        return [int(i) for i in idx]
    ref = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ax, ref)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    ang = np.arctan2(rel[idx] @ v, rel[idx] @ u)
    return [int(i) for i in idx[np.argsort(ang)]]


def _extract_boundary_loop(Q: np.ndarray) -> list[int]:
    ec: dict[tuple[int, int], int] = defaultdict(int)
    for q in Q:
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            ec[(min(a, b), max(a, b))] += 1
    adj: dict[int, list[int]] = defaultdict(list)
    for (a, b), c in ec.items():
        if c == 1:
            adj[a].append(b)
            adj[b].append(a)
    if not adj:
        return []
    start = min(adj)
    loop = [start]
    prev = -1
    cur = start
    while len(loop) <= len(adj):
        nbs = [x for x in adj[cur] if x != prev]
        if not nbs or nbs[0] == start:
            break
        prev, cur = cur, nbs[0]
        loop.append(cur)
    return loop


def _compute_generic_skinning_weights(
    V: np.ndarray,
    Q: np.ndarray,
    joint_pos: np.ndarray,
    parents: list[int],
    bones: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    sigma: float = 0.025,
    diff_lambda: float = 4.5,
    side_labels: list[str] | None = None,
) -> np.ndarray:
    """Manifold-diffused LBS skinning weights (N, J) for any articulated pure-quad template."""
    n_v = len(V)
    n_j = len(joint_pos)
    dists = np.full((n_v, n_j), 1e9, dtype=np.float64)
    for owner_j, p0, p1 in bones:
        ab = p1 - p0
        ab2 = float(np.dot(ab, ab)) + 1e-12
        t = np.clip(np.sum((V - p0) * ab, axis=1) / ab2, 0.0, 1.0)
        proj = p0 + t[:, None] * ab
        d = np.linalg.norm(V - proj, axis=1)
        if side_labels is not None:
            sl = side_labels[owner_j]
            if sl == "L":
                d = np.where(V[:, 0] < -0.005, d + 1.0, d)
            elif sl == "R":
                d = np.where(V[:, 0] > 0.005, d + 1.0, d)
        dists[:, owner_j] = np.minimum(dists[:, owner_j], d)

    shifted = -(dists - dists.min(axis=1, keepdims=True)) / max(sigma, 1e-6)
    W0 = np.exp(np.clip(shifted, -40.0, 0.0))
    W0 /= np.maximum(W0.sum(axis=1, keepdims=True), 1e-12)

    rows, cols = [], []
    for k in range(4):
        u = Q[:, k]
        v = Q[:, (k + 1) % 4]
        rows.extend([u, v])
        cols.extend([v, u])
    r_arr = np.concatenate(rows)
    c_arr = np.concatenate(cols)
    A = sparse.coo_matrix((np.ones(len(r_arr)), (r_arr, c_arr)), shape=(n_v, n_v)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A
    M = sparse.eye(n_v, format="csc") + diff_lambda * L.tocsc()
    W = spsolve(M, W0)
    W = np.clip(W, 0.0, 1.0)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return W.astype(np.float64)


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _save_template_dir(
    templates_root: Path,
    external_cache: Path,
    *,
    tid: str,
    manifest_fields: dict[str, Any],
    lods: list[QuadLodLevel],
    loops_hi: dict[str, list[int]],
    meta_extra: dict[str, Any],
    lod_extras: list[dict[str, Any]] | None = None,
    external_shape_basis: tuple[np.ndarray, list[str]] | None = None,
) -> dict[str, Any]:
    tdir = templates_root / tid
    tdir.mkdir(parents=True, exist_ok=True)

    lod_entries = []
    meta_dict: dict[str, Any] = dict(meta_extra)

    for k, lv in enumerate(lods):
        fname = f"lod{k}.obj"
        _write_compact_obj(
            tdir / fname,
            lv.V,
            lv.Q,
            header=f"FYM-T2 Template {tid} {lv.name} ({manifest_fields['licence']}) Q={len(lv.Q)}",
        )
        offsets, flat = _pack_groups(lv.fine_groups)
        loops_k = {ln: _map_fine_indices_to_lod(idxs, lv) for ln, idxs in loops_hi.items()}
        meta_dict[f"lod{k}_rep_fine"] = lv.rep_fine_idx.astype(np.int32)
        meta_dict[f"lod{k}_grp_offsets"] = offsets
        meta_dict[f"lod{k}_grp_flat"] = flat
        meta_dict[f"lod{k}_loops_json"] = np.array(json.dumps(loops_k))
        if lod_extras is not None and k < len(lod_extras):
            for ek, ev in lod_extras[k].items():
                meta_dict[f"lod{k}_{ek}"] = ev
        lod_entries.append({
            "name": lv.name,
            "file": fname,
            "verts": int(len(lv.V)),
            "quads": int(len(lv.Q)),
            "tris_equiv": int(2 * len(lv.Q)),
        })

    np.savez_compressed(tdir / "meta.npz", **meta_dict)

    ext_assets: dict[str, Any] = dict(manifest_fields.get("external_assets", {}))
    if external_shape_basis is not None:
        sb_arr, sb_names = external_shape_basis
        ext_rel = f"compiled/{tid}/shape_basis.npz"
        ext_dst = external_cache / ext_rel
        ext_dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ext_dst,
            shape_basis=sb_arr.astype(np.float32),
            mode_names=np.array(sb_names),
        )
        ext_assets["shape_basis"] = ext_rel
        ext_assets["fetch_script"] = "scripts/spikes/template/build_library.py"

    # Enforce strict < 2 MB committed directory budget; overflow meta.npz to external cache only if needed
    storage = "committed"
    manifest_doc = {
        "schema": "fymesher.template/1",
        "id": tid,
        **manifest_fields,
        "storage": storage,
        "external_assets": ext_assets,
        "lods": lod_entries,
        "feature_loops": {k: [int(i) for i in v] for k, v in loops_hi.items()},
    }
    (tdir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")

    sz = _dir_size_bytes(tdir)
    if sz >= MAX_COMMITTED_TEMPLATE_BYTES:
        # Move largest LOD2 OBJ to external cache and mark storage = "hybrid_external_lod2"
        ext_dir = external_cache / "compiled" / tid
        ext_dir.mkdir(parents=True, exist_ok=True)
        lod2_p = tdir / f"lod{len(lods)-1}.obj"
        if lod2_p.is_file():
            ext_lod2 = ext_dir / lod2_p.name
            ext_lod2.write_bytes(lod2_p.read_bytes())
            lod2_p.unlink()
            ext_assets["lod2_obj"] = f"compiled/{tid}/{lod2_p.name}"
            ext_assets["fetch_script"] = "scripts/spikes/template/build_library.py"
            manifest_doc["storage"] = "external_lod2"
            manifest_doc["external_assets"] = ext_assets
            (tdir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")
            sz = _dir_size_bytes(tdir)

    assert sz < MAX_COMMITTED_TEMPLATE_BYTES, f"template {tid} exceeds 2 MB: {sz} bytes"
    return {
        "id": tid,
        "class": manifest_doc["class"],
        "licence": manifest_doc["licence"],
        "storage": manifest_doc["storage"],
        "committed_bytes": sz,
        "lods": [(lv["name"], lv["quads"]) for lv in lod_entries],
    }


# ---------------------------------------------------------------------------
# 1. Human Head (ICT-FaceKit, MIT)
# ---------------------------------------------------------------------------
def _build_human_head(ict_dir: Path, templates_root: Path, external_cache: Path, n_identity: int = 20) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(ict_dir / "generic_neutral_mesh.obj", max_faces=11144)
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    n_v = len(V_raw)
    V_hi, center, diag = _normalize_canonical(V_raw)

    modes = []
    mode_names = []
    for i in range(n_identity):
        vi = _read_obj_verts_only(ict_dir / f"identity{i:03d}.obj", n_v)
        modes.append((vi - V_raw) / diag)
        mode_names.append(f"identity{i:03d}")
    v_jaw = _read_obj_verts_only(ict_dir / "jawOpen.obj", n_v)
    modes.append((v_jaw - V_raw) / diag)
    mode_names.append("jawOpen")
    shape_basis = np.stack(modes, axis=0)

    vinfo = json.loads((ict_dir / "vertex_indices.json").read_text(encoding="utf-8"))
    lm68 = [int(i) for i in vinfo["idx_to_landmark_verts"] if int(i) < n_v]
    fit_verts = [int(i) for i in vinfo["idx_to_fitting_verts"] if int(i) < n_v]

    loops_hi = {
        "eye_R": lm68[36:42] + [lm68[36]],
        "eye_L": lm68[42:48] + [lm68[42]],
        "mouth_outer": lm68[48:60] + [lm68[48]],
        "nose_bridge": lm68[27:31],
        "nose_base": lm68[31:36],
        "brow_R": lm68[17:22],
        "brow_L": lm68[22:27],
        "jaw": lm68[0:17],
    }

    lods = decimate_quad_chords(V_hi, Q_hi, [11144, 3000, 1200], feature_priority_verts=lm68, symmetric_x=True)

    face_core_hi = np.zeros(n_v, dtype=bool)
    face_core_hi[fit_verts] = True
    face_core_hi |= (V_hi[:, 2] > 0.05) & (V_hi[:, 1] > -0.25)
    central_face_hi = (np.abs(V_hi[:, 0]) < 0.22) & (V_hi[:, 1] > -0.22) & (V_hi[:, 1] < 0.28) & (V_hi[:, 2] > 0.14)
    head_only_hi = V_hi[:, 1] > -0.26
    chin_y = float(V_hi[lm68[8], 1])
    face_front_hi = face_core_hi & (V_hi[:, 1] >= chin_y - 0.015) & (V_hi[:, 2] >= 0.09)

    lod_extras = []
    for lv in lods:
        lod_extras.append({
            "face_core": np.array([bool(np.any(face_core_hi[g])) for g in lv.fine_groups], dtype=bool),
            "central_face": np.array([bool(np.any(central_face_hi[g])) for g in lv.fine_groups], dtype=bool),
            "head_only": np.array([bool(np.any(head_only_hi[g])) for g in lv.fine_groups], dtype=bool),
        })

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="human_head",
        manifest_fields={
            "class": "human_head",
            "description": "Realistic human head + face + neck (USC-ICT ICT-FaceKit) with 21 identity/jaw PCA modes",
            "source": "USC-ICT ICT-FaceKit generic_neutral_mesh.obj [0:11144]",
            "source_url": "https://github.com/USC-ICT/ICT-FaceKit",
            "licence": "MIT",
            "licence_verified": "Read primary LICENSE (MIT License, Copyright 2020 USC ICT)",
            "attribution": "USC Institute for Creative Technologies (ICT-FaceKit)",
            "canonical_axes": {"up": "+Y", "forward": "+Z", "symmetry": "X=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": None,
            "fit_mode": "pca_head",
            "gate_profile": "human_head",
            "expects": {
                "pca_ratio_2": [0.22, 1.0],
                "pca_ratio_3": [0.16, 0.95],
                "max_components": 8,
                "max_boundary_edge_share": 0.05,
                "max_crease_share_35deg": 0.16,
                "bilateral_sym_p85_max": 0.18,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": True,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "lm68_hi": np.asarray(lm68, dtype=np.int32),
            "face_front_hi": face_front_hi,
            "nose_idx_hi": np.array(lm68[30], dtype=np.int32),
            "mouth_idx_hi": np.asarray(lm68[48:60], dtype=np.int32),
        },
        lod_extras=lod_extras,
        external_shape_basis=(shape_basis, mode_names),
    )


# ---------------------------------------------------------------------------
# 2. Human Body (MakeHuman base.obj, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_human_body(mh_obj: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(mh_obj, group="body")
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    V_hi, center, diag = _normalize_canonical(V_raw)

    joint_names, parents, joint_pos = _extract_makehuman_joints(mh_obj, center, diag)
    W_hi = _compute_skinning_weights(V_hi, Q_hi, joint_pos, parents)
    loops_hi = _extract_body_joint_loops(V_hi, joint_pos, joint_names)
    feat_verts = [i for lp in loops_hi.values() for i in lp]

    lods = decimate_quad_chords(V_hi, Q_hi, [13378, 3700, 1400], feature_priority_verts=feat_verts, symmetric_x=True)

    lod_extras = []
    for lv in lods:
        W_k = np.array([W_hi[g].mean(axis=0) for g in lv.fine_groups], dtype=np.float16)
        W_k_f32 = W_k.astype(np.float32)
        W_k_f32 /= np.maximum(W_k_f32.sum(axis=1, keepdims=True), 1e-12)
        lod_extras.append({"W": W_k_f32.astype(np.float16)})

    dof_specs = [
        {"joint": "spine_low", "axes": [0, 1, 2], "lim_deg": 22.0},
        {"joint": "spine_high", "axes": [0, 1, 2], "lim_deg": 18.0},
        {"joint": "neck", "axes": [0, 1, 2], "lim_deg": 28.0},
        {"joint": "l_shoulder", "axes": [0, 1, 2], "lim_deg": 42.0},
        {"joint": "r_shoulder", "axes": [0, 1, 2], "lim_deg": 42.0},
        {"joint": "l_elbow", "axes": [1, 2], "lim_deg": 45.0},
        {"joint": "r_elbow", "axes": [1, 2], "lim_deg": 45.0},
        {"joint": "l_hip", "axes": [0, 1, 2], "lim_deg": 42.0},
        {"joint": "r_hip", "axes": [0, 1, 2], "lim_deg": 42.0},
        {"joint": "l_knee", "axes": [0], "lim_deg": 45.0},
        {"joint": "r_knee", "axes": [0], "lim_deg": 45.0},
    ]

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="human_body",
        manifest_fields={
            "class": "human_body",
            "description": "Watertight full human body (MakeHuman base.obj) with 17-joint LBS rig",
            "source": "MakeHuman data/3dobjs/base.obj group 'body'",
            "source_url": "https://github.com/makehumancommunity/makehuman",
            "licence": "CC0-1.0",
            "licence_verified": "Read primary LICENSE.md (all MakeHuman assets CC0-1.0)",
            "attribution": "MakeHuman Community (CC0-1.0 assets)",
            "canonical_axes": {"up": "+Y", "forward": "+Z", "symmetry": "X=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": {
                "names": joint_names,
                "parents": parents,
                "positions": [[round(float(c), 5) for c in p] for p in joint_pos],
            },
            "fit_mode": "lbs_body",
            "gate_profile": "human_body",
            "expects": {
                "pca_ratio_2": [0.20, 0.72],
                "pca_ratio_3": [0.11, 0.45],
                "max_components": 8,
                "max_boundary_edge_share": 0.02,
                "max_crease_share_35deg": 0.16,
                "bilateral_sym_p85_max": 0.14,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "joint_names": np.array(joint_names),
            "joint_parents": np.asarray(parents, dtype=np.int32),
            "joint_pos": joint_pos.astype(np.float64),
            "dof_specs_json": np.array(json.dumps(dof_specs)),
        },
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 3. Hand (Blender Studio Human Base Meshes v1.4.1, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_hand(extracted_dir: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(extracted_dir / "hand_raw.obj")
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    # Convert Blender Z-up to canonical (+Y wrist->up, -Y fingertips; flip 180 deg around Z so fingertips point +Y!)
    V_c = _blender_to_canonical(V_raw)
    # Rotate 180 around Z (proper det=+1): (-x, -y, z) -> wrist at -Y, fingertips at +Y, palm normal +Z!
    V_c = np.column_stack([-V_c[:, 0], -V_c[:, 1], V_c[:, 2]])
    V_hi, _, _ = _normalize_canonical(V_c, center_x_zero=False)

    # Extract anatomical hand loops: wrist ring, palm knuckle band, thumb & fingers
    y_min, y_max = float(V_hi[:, 1].min()), float(V_hi[:, 1].max())
    x_min, x_max = float(V_hi[:, 0].min()), float(V_hi[:, 0].max())
    y_span = y_max - y_min
    x_span = x_max - x_min

    # Identify thumb side (which X side extends further near mid-Y)
    mid_band = (V_hi[:, 1] > y_min + 0.35 * y_span) & (V_hi[:, 1] < y_min + 0.70 * y_span)
    thumb_side = 1.0 if abs(V_hi[mid_band, 0].max()) >= abs(V_hi[mid_band, 0].min()) else -1.0

    loops_hi = {
        "wrist": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.20 * y_span, 0.0]), np.array([0, 1, 0]), 0.020, 0.30),
        "palm_knuckles": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.58 * y_span, 0.0]), np.array([0, 1, 0]), 0.022, 0.35),
        "finger_mid": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.78 * y_span, 0.0]), np.array([0, 1, 0]), 0.020, 0.35),
        "thumb_base": _extract_ring_loop(
            V_hi,
            np.array([thumb_side * 0.20 * x_span, y_min + 0.50 * y_span, 0.0]),
            np.array([thumb_side, 0.6, 0.0]),
            0.025,
            0.14,
        ),
    }
    feat_verts = [i for lp in loops_hi.values() for i in lp]

    # Simple 3-joint kinematic rig (wrist -> palm -> fingers_curl + thumb_abduct) so hand adapts to open/relaxed poses!
    p_wrist = np.array([0.0, y_min + 0.12 * y_span, 0.0])
    p_palm = np.array([0.0, y_min + 0.45 * y_span, 0.0])
    p_knuckle = np.array([0.0, y_min + 0.60 * y_span, 0.0])
    p_thumb = np.array([thumb_side * 0.22 * x_span, y_min + 0.44 * y_span, 0.02])
    joint_names = ["wrist", "palm", "fingers", "thumb"]
    parents = [-1, 0, 1, 1]
    joint_pos = np.vstack([p_wrist, p_palm, p_knuckle, p_thumb])
    bones = [
        (0, p_wrist, p_palm),
        (1, p_palm, p_knuckle),
        (2, p_knuckle, np.array([0.0, y_max, 0.0])),
        (3, p_thumb, np.array([thumb_side * 0.48 * x_span, y_min + 0.66 * y_span, 0.04])),
    ]
    W_hi = _compute_generic_skinning_weights(V_hi, Q_hi, joint_pos, parents, bones, sigma=0.04, diff_lambda=6.0)

    # Core mask excludes the flat wrist cap end (bottom 15% of forearm stub)
    core_hi = V_hi[:, 1] >= (y_min + 0.16 * y_span)

    lods = decimate_quad_chords(V_hi, Q_hi, [len(Q_hi), 1300, 520], feature_priority_verts=feat_verts, symmetric_x=False)
    lod_extras = []
    for lv in lods:
        W_k = np.array([W_hi[g].mean(axis=0) for g in lv.fine_groups], dtype=np.float32)
        W_k /= np.maximum(W_k.sum(axis=1, keepdims=True), 1e-12)
        lod_extras.append({
            "W": W_k.astype(np.float16),
            "core_mask": np.array([bool(np.any(core_hi[g])) for g in lv.fine_groups], dtype=bool),
        })

    dof_specs = [
        {"joint": "palm", "axes": [0, 2], "lim_deg": 25.0},
        {"joint": "fingers", "axes": [0], "lim_deg": 35.0},
        {"joint": "thumb", "axes": [0, 1, 2], "lim_deg": 35.0},
    ]

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="hand",
        manifest_fields={
            "class": "hand",
            "description": "Realistic human hand with wrist, palm, thumb, and 5 articulated fingers (Blender Studio CC0)",
            "source": "Blender Studio Human Base Meshes v1.4.1 'Hand - Realistic' (Multires lv1)",
            "source_url": "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip",
            "licence": "CC0-1.0",
            "licence_verified": "Read embedded README + asset_data.license='CC0' (author Dan Ulrich)",
            "attribution": "Blender Studio Human Base Meshes (CC0-1.0)",
            "canonical_axes": {"up": "+Y (fingertips)", "forward": "+Z (palm)", "symmetry": "chiral"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": False, "handedness": "chiral_mirror_ok"},
            "skeleton_joints": {
                "names": joint_names,
                "parents": parents,
                "positions": [[round(float(c), 5) for c in p] for p in joint_pos],
            },
            "fit_mode": "lbs_hand",
            "gate_profile": "hand",
            "expects": {
                "pca_ratio_2": [0.30, 0.78],
                "pca_ratio_3": [0.14, 0.44],
                "max_components": 4,
                "max_boundary_edge_share": 0.05,
                "max_crease_share_35deg": 0.18,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "joint_names": np.array(joint_names),
            "joint_parents": np.asarray(parents, dtype=np.int32),
            "joint_pos": joint_pos.astype(np.float64),
            "dof_specs_json": np.array(json.dumps(dof_specs)),
        },
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 4. Stylized / Cartoon Head (Blender Studio Human Base Meshes v1.4.1, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_stylized_head(extracted_dir: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(extracted_dir / "stylized_head_raw.obj")
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    V_c = _blender_to_canonical(V_raw)
    V_hi, _, _ = _normalize_canonical(V_c, center_x_zero=True)
    n_v = len(V_hi)

    # Locate anatomical regions on stylized head (+Y up, +Z forward, X=0 symmetry)
    y_min, y_max = float(V_hi[:, 1].min()), float(V_hi[:, 1].max())
    z_max = float(V_hi[:, 2].max())
    y_span = y_max - y_min

    # Nose tip: most protruding +Z vertex near midline in middle third of face
    mid_mask = (np.abs(V_hi[:, 0]) < 0.03) & (V_hi[:, 1] > y_min + 0.35 * y_span) & (V_hi[:, 1] < y_min + 0.65 * y_span)
    nose_idx = int(np.flatnonzero(mid_mask)[np.argmax(V_hi[mid_mask, 2])])
    nose_p = V_hi[nose_idx]

    # Mouth region: midline & horizontal band directly below nose
    mouth_mask = (
        (np.abs(V_hi[:, 0]) < 0.11)
        & (V_hi[:, 1] >= nose_p[1] - 0.14 * y_span)
        & (V_hi[:, 1] <= nose_p[1] - 0.04 * y_span)
        & (V_hi[:, 2] > nose_p[2] - 0.12)
    )
    mouth_idx = np.flatnonzero(mouth_mask).astype(np.int32)

    # Large cartoon eye sockets: bilateral pockets just above nose level
    eye_y = nose_p[1] + 0.09 * y_span
    eye_L_mask = (V_hi[:, 0] > 0.04) & (V_hi[:, 0] < 0.22) & (np.abs(V_hi[:, 1] - eye_y) < 0.08) & (V_hi[:, 2] > 0.10)
    eye_R_mask = (V_hi[:, 0] < -0.04) & (V_hi[:, 0] > -0.22) & (np.abs(V_hi[:, 1] - eye_y) < 0.08) & (V_hi[:, 2] > 0.10)

    loops_hi = {
        "eye_L": _extract_ring_loop(V_hi, np.array([0.12, eye_y, 0.20]), np.array([0, 0, 1]), 0.04, 0.09, mask=eye_L_mask),
        "eye_R": _extract_ring_loop(V_hi, np.array([-0.12, eye_y, 0.20]), np.array([0, 0, 1]), 0.04, 0.09, mask=eye_R_mask),
        "mouth_outer": _extract_ring_loop(V_hi, np.array([0.0, nose_p[1] - 0.09 * y_span, nose_p[2] - 0.03]), np.array([0, 0, 1]), 0.04, 0.11, mask=mouth_mask),
        "nose_bridge": [int(i) for i in np.flatnonzero((np.abs(V_hi[:, 0]) < 0.025) & (V_hi[:, 1] >= nose_p[1]) & (V_hi[:, 1] <= eye_y + 0.03) & (V_hi[:, 2] > 0.18))],
        "neck_ring": _extract_boundary_loop(Q_hi),
    }
    feat_verts = [i for lp in loops_hi.values() for i in lp]

    # Build 5 smooth anatomical proportion modes (width, height, muzzle/face depth, jaw taper, cranium dome)
    modes = [
        np.column_stack([V_hi[:, 0], np.zeros(n_v), np.zeros(n_v)]) * 0.18,
        np.column_stack([np.zeros(n_v), V_hi[:, 1], np.zeros(n_v)]) * 0.18,
        np.column_stack([np.zeros(n_v), np.zeros(n_v), V_hi[:, 2]]) * 0.18,
        np.column_stack([V_hi[:, 0] * np.clip(-V_hi[:, 1] * 2.0, 0.0, 1.0), np.zeros(n_v), np.zeros(n_v)]) * 0.22,
        np.column_stack([V_hi[:, 0], V_hi[:, 1], V_hi[:, 2]]) * np.clip((V_hi[:, 1] - 0.05) * 2.0, 0.0, 1.0)[:, None] * 0.18,
    ]
    mode_names = ["width", "height", "depth", "jaw_taper", "cranium_scale"]
    shape_basis = np.stack(modes, axis=0)

    face_core_hi = (V_hi[:, 2] > 0.04) & (V_hi[:, 1] > y_min + 0.18 * y_span)
    central_face_hi = (np.abs(V_hi[:, 0]) < 0.24) & (V_hi[:, 1] > nose_p[1] - 0.18) & (V_hi[:, 1] < nose_p[1] + 0.24) & (V_hi[:, 2] > 0.12)
    head_only_hi = V_hi[:, 1] > (y_min + 0.14 * y_span)
    face_front_hi = face_core_hi & (V_hi[:, 2] > 0.09)

    lods = decimate_quad_chords(V_hi, Q_hi, [len(Q_hi), 1650, 680], feature_priority_verts=feat_verts, symmetric_x=True)
    lod_extras = []
    for lv in lods:
        lod_extras.append({
            "face_core": np.array([bool(np.any(face_core_hi[g])) for g in lv.fine_groups], dtype=bool),
            "central_face": np.array([bool(np.any(central_face_hi[g])) for g in lv.fine_groups], dtype=bool),
            "head_only": np.array([bool(np.any(head_only_hi[g])) for g in lv.fine_groups], dtype=bool),
        })

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="stylized_head",
        manifest_fields={
            "class": "stylized_head",
            "description": "Stylised cartoon human head (large eyes, short nose/muzzle; Blender Studio CC0)",
            "source": "Blender Studio Human Base Meshes v1.4.1 'GEO-head_stylized' (bottom neck cap opened)",
            "source_url": "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip",
            "licence": "CC0-1.0",
            "licence_verified": "Read embedded README (all assets CC0-1.0; author Julien Kaspar)",
            "attribution": "Blender Studio Human Base Meshes (CC0-1.0)",
            "canonical_axes": {"up": "+Y", "forward": "+Z", "symmetry": "X=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": None,
            "fit_mode": "head_generic",
            "gate_profile": "stylized_head",
            "expects": {
                "pca_ratio_2": [0.22, 1.0],
                "pca_ratio_3": [0.16, 0.95],
                "max_components": 8,
                "max_boundary_edge_share": 0.05,
                "max_crease_share_35deg": 0.16,
                "bilateral_sym_p85_max": 0.16,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": True,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "shape_basis": shape_basis.astype(np.float32),
            "mode_names": np.array(mode_names),
            "face_front_hi": face_front_hi,
            "nose_idx_hi": np.array(nose_idx, dtype=np.int32),
            "mouth_idx_hi": mouth_idx,
        },
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 5. Quadruped Body (OpenGameArt rigged-horse, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_quadruped_body(extracted_dir: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(extracted_dir / "quadruped_horse_raw.obj")
    Q_raw = np.asarray(F_raw, dtype=np.int32)
    V_c = _blender_to_canonical(V_raw)
    V_raw_n, center, diag = _normalize_canonical(V_c, center_x_zero=True)

    # First chord-decimate from 14,782Q -> [7400, 2600, 950] for fast fitting and compact < 2 MB footprint!
    lods_all = decimate_quad_chords(V_raw_n, Q_raw, [7400, 4200, 2300], symmetric_x=True)
    # Re-index lineage relative to LOD2 (the 7,400Q top LOD of this template)
    V_hi = lods_all[2].V
    Q_hi = lods_all[2].Q
    # Rebuild exact LODs starting from LOD2 so fine_groups index LOD2 cleanly!
    lods = decimate_quad_chords(V_hi, Q_hi, [len(Q_hi), 4200, 2200], symmetric_x=True)

    # Extract 13-joint quadruped skeleton from riggedHorse.blend armature
    rig = json.loads((extracted_dir / "quadruped_horse_rig.json").read_text(encoding="utf-8"))
    bmap = {b["name"]: (_blender_to_canonical(np.array([b["head"]]))[0] - center) / diag for b in rig["bones"]}
    tmap = {b["name"]: (_blender_to_canonical(np.array([b["tail"]]))[0] - center) / diag for b in rig["bones"]}

    # Notice in riggedHorse.blend: Bone_L is on -X (right side in +Z fwd) and Bone_R is on +X
    # Map cleanly to anatomical quadruped joint tree
    joint_spec = [
        ("pelvis", -1, bmap["Bone"], ""),
        ("chest", 0, bmap["Bone.001"], ""),
        ("neck", 1, 0.5 * (bmap["Bone.001"] + bmap["Bone.002"]), ""),
        ("head", 2, bmap["Bone.002"], ""),
        ("fl_upper", 1, bmap["Bone_R.001"], "L"),
        ("fl_lower", 4, bmap["Bone_R.002"], "L"),
        ("fr_upper", 1, bmap["Bone_L.001"], "R"),
        ("fr_lower", 6, bmap["Bone_L.002"], "R"),
        ("bl_upper", 0, bmap["Bone_L.004"], "L"),
        ("bl_lower", 8, bmap["Bone_L.005"], "L"),
        ("br_upper", 0, bmap["Bone_R.004"], "R"),
        ("br_lower", 10, bmap["Bone_R.005"], "R"),
        ("tail", 0, bmap["Bone.004"], ""),
    ]
    joint_names = [x[0] for x in joint_spec]
    parents = [x[1] for x in joint_spec]
    joint_pos = np.asarray([x[2] for x in joint_spec], dtype=np.float64)
    side_labels = [x[3] for x in joint_spec]
    jmap = {n: i for i, n in enumerate(joint_names)}

    bones: list[tuple[int, np.ndarray, np.ndarray]] = []
    for j, p in enumerate(parents):
        if p >= 0:
            bones.append((p, joint_pos[p], joint_pos[j]))
    # End-effector extensions for head, 4 hooves, tail
    bones.append((jmap["head"], joint_pos[jmap["head"]], tmap["Bone.002"]))
    bones.append((jmap["fl_lower"], joint_pos[jmap["fl_lower"]], tmap["Bone_R.002"]))
    bones.append((jmap["fr_lower"], joint_pos[jmap["fr_lower"]], tmap["Bone_L.002"]))
    bones.append((jmap["bl_lower"], joint_pos[jmap["bl_lower"]], tmap["Bone_L.005"]))
    bones.append((jmap["br_lower"], joint_pos[jmap["br_lower"]], tmap["Bone_R.005"]))
    bones.append((jmap["tail"], joint_pos[jmap["tail"]], tmap["Bone.004"]))

    W_hi = _compute_generic_skinning_weights(
        V_hi, Q_hi, joint_pos, parents, bones, sigma=0.032, diff_lambda=5.0, side_labels=side_labels
    )

    loops_hi = {
        "neck": _extract_ring_loop(V_hi, joint_pos[jmap["neck"]], joint_pos[jmap["head"]] - joint_pos[jmap["chest"]], 0.025, 0.14),
        "chest": _extract_ring_loop(V_hi, joint_pos[jmap["chest"]], np.array([0, 0, 1]), 0.025, 0.25),
        "waist": _extract_ring_loop(V_hi, 0.5 * (joint_pos[jmap["pelvis"]] + joint_pos[jmap["chest"]]), np.array([0, 0, 1]), 0.025, 0.25),
        "fl_knee": _extract_ring_loop(V_hi, joint_pos[jmap["fl_lower"]], np.array([0, 1, 0]), 0.022, 0.08),
        "fr_knee": _extract_ring_loop(V_hi, joint_pos[jmap["fr_lower"]], np.array([0, 1, 0]), 0.022, 0.08),
        "bl_hock": _extract_ring_loop(V_hi, joint_pos[jmap["bl_lower"]], np.array([0, 1, 0]), 0.022, 0.08),
        "br_hock": _extract_ring_loop(V_hi, joint_pos[jmap["br_lower"]], np.array([0, 1, 0]), 0.022, 0.08),
    }

    lod_extras = []
    for lv in lods:
        W_k = np.array([W_hi[g].mean(axis=0) for g in lv.fine_groups], dtype=np.float32)
        W_k /= np.maximum(W_k.sum(axis=1, keepdims=True), 1e-12)
        lod_extras.append({"W": W_k.astype(np.float16)})

    dof_specs = [
        {"joint": "chest", "axes": [0, 1, 2], "lim_deg": 20.0},
        {"joint": "neck", "axes": [0, 1, 2], "lim_deg": 35.0},
        {"joint": "head", "axes": [0, 1, 2], "lim_deg": 35.0},
        {"joint": "fl_upper", "axes": [0, 2], "lim_deg": 38.0},
        {"joint": "fl_lower", "axes": [0], "lim_deg": 40.0},
        {"joint": "fr_upper", "axes": [0, 2], "lim_deg": 38.0},
        {"joint": "fr_lower", "axes": [0], "lim_deg": 40.0},
        {"joint": "bl_upper", "axes": [0, 2], "lim_deg": 38.0},
        {"joint": "bl_lower", "axes": [0], "lim_deg": 40.0},
        {"joint": "br_upper", "axes": [0, 2], "lim_deg": 38.0},
        {"joint": "br_lower", "axes": [0], "lim_deg": 40.0},
        {"joint": "tail", "axes": [0, 1], "lim_deg": 35.0},
    ]

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="quadruped_body",
        manifest_fields={
            "class": "quadruped_body",
            "description": "Standing quadruped body (horse/dog class, OpenGameArt CC0) with 13-joint LBS rig",
            "source": "OpenGameArt 'rigged-horse' (riggedHorse.blend 'Plane', 1-level Catmull-Clark)",
            "source_url": "https://opengameart.org/content/rigged-horse",
            "licence": "CC0-1.0",
            "licence_verified": "Read primary OGA page (creativecommons.org/publicdomain/zero/1.0)",
            "attribution": "OpenGameArt rigged-horse (CC0-1.0)",
            "canonical_axes": {"up": "+Y", "forward": "+Z (head)", "symmetry": "X=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": {
                "names": joint_names,
                "parents": parents,
                "positions": [[round(float(c), 5) for c in p] for p in joint_pos],
            },
            "fit_mode": "lbs_quadruped",
            "gate_profile": "quadruped_body",
            "expects": {
                "pca_ratio_2": [0.28, 0.78],
                "pca_ratio_3": [0.14, 0.55],
                "max_components": 6,
                "max_boundary_edge_share": 0.03,
                "max_crease_share_35deg": 0.22,
                "bilateral_sym_p85_max": 0.16,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "joint_names": np.array(joint_names),
            "joint_parents": np.asarray(parents, dtype=np.int32),
            "joint_pos": joint_pos.astype(np.float64),
            "dof_specs_json": np.array(json.dumps(dof_specs)),
        },
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 6. Animal Head with Muzzle + Ears (OpenGameArt rigged-horse submesh, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_animal_head(extracted_dir: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(extracted_dir / "animal_head_raw.obj")
    Q_raw = np.asarray(F_raw, dtype=np.int32)
    V_c = _blender_to_canonical(V_raw)
    V_n, _, _ = _normalize_canonical(V_c, center_x_zero=True)

    lods_all = decimate_quad_chords(V_n, Q_raw, [4300, 2400, 1200], symmetric_x=True)
    V_hi = lods_all[2].V
    Q_hi = lods_all[2].Q
    lods = decimate_quad_chords(V_hi, Q_hi, [len(Q_hi), 2400, 1200], symmetric_x=True)
    n_v = len(V_hi)

    z_max = float(V_hi[:, 2].max())
    y_max = float(V_hi[:, 1].max())
    y_min = float(V_hi[:, 1].min())
    muzzle_tip = int(np.argmax(V_hi[:, 2]))

    loops_hi = {
        "muzzle_ring": _extract_ring_loop(V_hi, np.array([0.0, V_hi[muzzle_tip, 1] + 0.05, z_max - 0.12]), np.array([0, -0.4, 0.9]), 0.035, 0.22),
        "brow_ring": _extract_ring_loop(V_hi, np.array([0.0, 0.12, 0.10]), np.array([0, 0, 1]), 0.04, 0.28),
        "ear_L": _extract_ring_loop(V_hi, np.array([0.14, y_max - 0.14, -0.04]), np.array([0, 1, 0]), 0.04, 0.12, mask=V_hi[:, 0] > 0.04),
        "ear_R": _extract_ring_loop(V_hi, np.array([-0.14, y_max - 0.14, -0.04]), np.array([0, 1, 0]), 0.04, 0.12, mask=V_hi[:, 0] < -0.04),
        "neck_ring": _extract_boundary_loop(Q_hi),
    }

    # 4 low-DOF proportion modes (muzzle length, muzzle width, ear height, overall width)
    muzzle_w = np.clip((V_hi[:, 2] - 0.05) * 2.5, 0.0, 1.0)
    ear_w = np.clip((V_hi[:, 1] - (y_max - 0.28)) * 3.5, 0.0, 1.0)
    modes = [
        np.column_stack([np.zeros(n_v), np.zeros(n_v), muzzle_w]) * 0.22,
        np.column_stack([V_hi[:, 0] * muzzle_w, np.zeros(n_v), np.zeros(n_v)]) * 0.25,
        np.column_stack([np.zeros(n_v), ear_w, np.zeros(n_v)]) * 0.20,
        np.column_stack([V_hi[:, 0], np.zeros(n_v), np.zeros(n_v)]) * 0.20,
    ]
    shape_basis = np.stack(modes, axis=0)
    mode_names = ["muzzle_length", "muzzle_width", "ear_height", "head_width"]

    face_core_hi = V_hi[:, 2] > -0.10
    central_face_hi = (V_hi[:, 2] > 0.02) & (V_hi[:, 1] > y_min + 0.18 * (y_max - y_min))
    head_only_hi = np.ones(n_v, dtype=bool)

    lod_extras = []
    for lv in lods:
        lod_extras.append({
            "face_core": np.array([bool(np.any(face_core_hi[g])) for g in lv.fine_groups], dtype=bool),
            "central_face": np.array([bool(np.any(central_face_hi[g])) for g in lv.fine_groups], dtype=bool),
            "head_only": np.array([bool(np.any(head_only_hi[g])) for g in lv.fine_groups], dtype=bool),
        })

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="animal_head",
        manifest_fields={
            "class": "animal_head",
            "description": "Quadruped animal head with muzzle, brow, and upright ears (OpenGameArt CC0)",
            "source": "OpenGameArt 'rigged-horse' head+muzzle+ears submesh (Bone.002+Bone.001_L/R, 1-level CC)",
            "source_url": "https://opengameart.org/content/rigged-horse",
            "licence": "CC0-1.0",
            "licence_verified": "Read primary OGA page (creativecommons.org/publicdomain/zero/1.0)",
            "attribution": "OpenGameArt rigged-horse (CC0-1.0)",
            "canonical_axes": {"up": "+Y (ears)", "forward": "+Z (muzzle)", "symmetry": "X=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": None,
            "fit_mode": "animal_head",
            "gate_profile": "animal_head",
            "expects": {
                "pca_ratio_2": [0.28, 0.90],
                "pca_ratio_3": [0.18, 0.72],
                "max_components": 8,
                "max_boundary_edge_share": 0.06,
                "max_crease_share_35deg": 0.22,
                "bilateral_sym_p85_max": 0.18,
                "max_genus": 12,
                "require_closed": False,
                "supports_partial": True,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={
            "shape_basis": shape_basis.astype(np.float32),
            "mode_names": np.array(mode_names),
            "face_front_hi": face_core_hi,
        },
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 7. Foot / Shoe-like (Blender Studio Human Base Meshes v1.4.1, CC0-1.0)
# ---------------------------------------------------------------------------
def _build_foot(extracted_dir: Path, templates_root: Path, external_cache: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(extracted_dir / "foot_raw.obj")
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    V_c = _blender_to_canonical(V_raw)
    V_hi, _, _ = _normalize_canonical(V_c, center_x_zero=False)

    y_min, y_max = float(V_hi[:, 1].min()), float(V_hi[:, 1].max())
    z_min, z_max = float(V_hi[:, 2].min()), float(V_hi[:, 2].max())
    y_span = y_max - y_min
    z_span = z_max - z_min

    loops_hi = {
        "ankle": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.55 * y_span, z_min + 0.28 * z_span]), np.array([0, 1, 0]), 0.022, 0.25),
        "arch": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.18 * y_span, z_min + 0.50 * z_span]), np.array([0, 0, 1]), 0.025, 0.25),
        "ball": _extract_ring_loop(V_hi, np.array([0.0, y_min + 0.15 * y_span, z_min + 0.72 * z_span]), np.array([0, 0, 1]), 0.025, 0.25),
    }
    feat_verts = [i for lp in loops_hi.values() for i in lp]
    core_hi = V_hi[:, 1] <= (y_max - 0.12 * y_span)

    lods = decimate_quad_chords(V_hi, Q_hi, [len(Q_hi), 2800, 1200], feature_priority_verts=feat_verts, symmetric_x=False)
    lod_extras = [
        {"core_mask": np.array([bool(np.any(core_hi[g])) for g in lv.fine_groups], dtype=bool)}
        for lv in lods
    ]

    return _save_template_dir(
        templates_root,
        external_cache,
        tid="foot",
        manifest_fields={
            "class": "foot",
            "description": "Realistic human foot with ankle, arch, heel, and toes (Blender Studio CC0)",
            "source": "Blender Studio Human Base Meshes v1.4.1 'Foot - Realistic' (Multires lv1)",
            "source_url": "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip",
            "licence": "CC0-1.0",
            "licence_verified": "Read embedded README + asset_data.license='CC0' (author Dan Ulrich)",
            "attribution": "Blender Studio Human Base Meshes (CC0-1.0)",
            "canonical_axes": {"up": "+Y (ankle)", "forward": "+Z (toes)", "symmetry": "chiral"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": False, "handedness": "chiral_mirror_ok"},
            "skeleton_joints": None,
            "fit_mode": "rigid_nicp",
            "gate_profile": "foot",
            "expects": {
                "pca_ratio_2": [0.28, 0.85],
                "pca_ratio_3": [0.16, 0.55],
                "max_components": 4,
                "max_boundary_edge_share": 0.04,
                "max_crease_share_35deg": 0.18,
                "max_genus": 0,
                "require_closed": False,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={},
        lod_extras=lod_extras,
    )


# ---------------------------------------------------------------------------
# 8 & 9. Procedural Artist-Topology Primitives (Capsule & Rounded Box, CC0-1.0)
# ---------------------------------------------------------------------------
def _make_cube_grid(nx: int, ny: int, nz: int) -> tuple[np.ndarray, np.ndarray]:
    """Build watertight outward-oriented quad grid of a box [-1,1]x[-ny/nx, ny/nx]x[-1,1] (0 duplicate verts)."""
    # Map integer grid coordinates (ix, iy, iz) on the boundary of [0..nx]x[0..ny]x[0..nz]
    v_map: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        idx = v_map.get(k)
        if idx is None:
            idx = len(verts)
            v_map[k] = idx
            verts.append([
                -1.0 + 2.0 * ix / nx,
                -float(ny) / nx + 2.0 * (float(ny) / nx) * iy / ny,
                -1.0 + 2.0 * iz / nz,
            ])
        return idx

    quads: list[list[int]] = []
    # +X face (ix = nx): outward (+1, 0, 0) => (dy) x (dz) = (+y) x (+z) = +x -> (j,k), (j+1,k), (j+1,k+1), (j,k+1)
    for j in range(ny):
        for k in range(nz):
            quads.append([vid(nx, j, k), vid(nx, j + 1, k), vid(nx, j + 1, k + 1), vid(nx, j, k + 1)])
    # -X face (ix = 0): outward (-1, 0, 0)
    for j in range(ny):
        for k in range(nz):
            quads.append([vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k)])
    # +Y face (iy = ny): outward (0, +1, 0) => (+z) x (+x) = +y
    for i in range(nx):
        for k in range(nz):
            quads.append([vid(i, ny, k), vid(i, ny, k + 1), vid(i + 1, ny, k + 1), vid(i + 1, ny, k)])
    # -Y face (iy = 0): outward (0, -1, 0)
    for i in range(nx):
        for k in range(nz):
            quads.append([vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1)])
    # +Z face (iz = nz): outward (0, 0, +1) => (+x) x (+y) = +z
    for i in range(nx):
        for j in range(ny):
            quads.append([vid(i, j, nz), vid(i + 1, j, nz), vid(i + 1, j + 1, nz), vid(i, j + 1, nz)])
    # -Z face (iz = 0): outward (0, 0, -1)
    for i in range(nx):
        for j in range(ny):
            quads.append([vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0)])

    return np.asarray(verts, dtype=np.float64), np.asarray(quads, dtype=np.int32)


def _map_grid_to_capsule(V_grid: np.ndarray, radius: float = 0.25, half_h: float = 0.25) -> np.ndarray:
    """Equal-angle quad-sphere mapping from box [-1,1]x[-2,2]x[-1,1] onto watertight capsule."""
    out = np.empty_like(V_grid)
    for i, (u, v, w) in enumerate(V_grid):
        # Equal-angle cube-sphere warp keeps quad areas nearly uniform!
        tu = math.tan(0.25 * math.pi * u)
        tw = math.tan(0.25 * math.pi * w)
        if abs(v) <= 1.0 + 1e-12:
            r2 = math.hypot(tu, tw)
            out[i] = [radius * tu / max(r2, 1e-12), half_h * v, radius * tw / max(r2, 1e-12)]
        else:
            sgn = 1.0 if v > 0 else -1.0
            vp = v - sgn * 1.0  # in [-1, 1]
            tv = math.tan(0.25 * math.pi * vp)
            nrm = math.sqrt(tu * tu + tv * tv + tw * tw)
            out[i] = [radius * tu / nrm, sgn * half_h + radius * tv / nrm, radius * tw / nrm]
    V_n, _, _ = _normalize_canonical(out, center_x_zero=True)
    return V_n


def _map_grid_to_rounded_box(
    V_grid: np.ndarray,
    half_ext: tuple[float, float, float] = (0.42, 0.34, 0.26),
    fillet_r: float = 0.08,
) -> np.ndarray:
    """Project cube grid onto exact circular-fillet rounded box with clean supporting edge loops."""
    hx, hy, hz = half_ext
    # Scale [-1,1]^3 -> [-hx,hx] x [-hy,hy] x [-hz,hz]
    P = V_grid * np.array([hx, hy, hz], dtype=np.float64)
    inner_ext = np.array([hx - fillet_r, hy - fillet_r, hz - fillet_r], dtype=np.float64)
    inner = np.clip(P, -inner_ext, inner_ext)
    diff = P - inner
    lens = np.linalg.norm(diff, axis=1, keepdims=True)
    # On flat face interiors diff lies purely along face normal (len == fillet_r),
    # on edges/corners normalizing diff produces exact circular/spherical fillets!
    P_round = np.where(lens > 1e-12, inner + fillet_r * diff / np.maximum(lens, 1e-12), P)
    V_n, _, _ = _normalize_canonical(P_round, center_x_zero=True)
    return V_n


def _build_dyadic_lods(levels: list[tuple[np.ndarray, np.ndarray]]) -> list[QuadLodLevel]:
    """Construct QuadLodLevel objects with nearest-fine lineage for nested procedural quad meshes."""
    from scipy.spatial import cKDTree

    V_hi = levels[-1][0]
    tree_hi = cKDTree(V_hi)
    out: list[QuadLodLevel] = []
    for k, (V_k, Q_k) in enumerate(levels):
        if k == len(levels) - 1:
            groups = [[i] for i in range(len(V_hi))]
            reps = np.arange(len(V_hi), dtype=np.int32)
        else:
            # Partition fine vertices to nearest coarse vertex -> complete cover of LOD2
            tree_k = cKDTree(V_k)
            _, owners = tree_k.query(V_hi, workers=1)
            groups = [[] for _ in range(len(V_k))]
            for fi, ci in enumerate(owners.tolist()):
                groups[ci].append(fi)
            _, reps = tree_hi.query(V_k, workers=1)
            for ci, g in enumerate(groups):
                if not g:
                    groups[ci] = [int(reps[ci])]
        out.append(QuadLodLevel(name=f"LOD{k}", V=V_k, Q=Q_k, fine_groups=groups, rep_fine_idx=reps.astype(np.int32)))
    return out


def _build_primitive_capsule(templates_root: Path, external_cache: Path) -> dict[str, Any]:
    levels = []
    for n in (4, 8, 16):
        Vg, Qg = _make_cube_grid(n, 2 * n, n)
        Vc = _map_grid_to_capsule(Vg, radius=0.25, half_h=0.25)
        levels.append((Vc, Qg))
    lods = _build_dyadic_lods(levels)
    V_hi = lods[2].V
    loops_hi = {
        "equator": _extract_ring_loop(V_hi, np.array([0.0, 0.0, 0.0]), np.array([0, 1, 0]), 0.015, 0.40),
        "cap_top_ring": _extract_ring_loop(V_hi, np.array([0.0, 0.21, 0.0]), np.array([0, 1, 0]), 0.018, 0.40),
        "cap_bot_ring": _extract_ring_loop(V_hi, np.array([0.0, -0.21, 0.0]), np.array([0, 1, 0]), 0.018, 0.40),
    }
    return _save_template_dir(
        templates_root,
        external_cache,
        tid="primitive_capsule",
        manifest_fields={
            "class": "primitive_capsule",
            "description": "Sanity primitive: watertight quad-sphere capsule with equal-angle artist quad topology",
            "source": "Procedural quad-sphere capsule (scripts/spikes/template/build_library.py)",
            "source_url": "local:scripts/spikes/template/build_library.py",
            "licence": "CC0-1.0",
            "licence_verified": "Original procedural sanity primitive dedicated CC0-1.0",
            "attribution": "fymesher FYM-T2 (CC0-1.0)",
            "canonical_axes": {"up": "+Y (major axis)", "forward": "+Z", "symmetry": "X=0,Y=0,Z=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": None,
            "fit_mode": "primitive",
            "gate_profile": "primitive",
            "expects": {
                "pca_ratio_2": [0.22, 0.92],
                "pca_ratio_3": [0.22, 0.92],
                "max_components": 1,
                "max_boundary_edge_share": 0.005,
                "max_crease_share_35deg": 0.08,
                "bilateral_sym_p85_max": 0.04,
                "max_genus": 0,
                "require_closed": True,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={},
    )


def _build_primitive_rounded_box(templates_root: Path, external_cache: Path) -> dict[str, Any]:
    levels = []
    for n in (6, 12, 24):
        Vg, Qg = _make_cube_grid(n, n, n)
        Vb = _map_grid_to_rounded_box(Vg)
        levels.append((Vb, Qg))
    lods = _build_dyadic_lods(levels)
    V_hi = lods[2].V
    loops_hi = {
        "mid_ring_y": _extract_ring_loop(V_hi, np.array([0.0, 0.0, 0.0]), np.array([0, 1, 0]), 0.015, 0.60),
        "mid_ring_x": _extract_ring_loop(V_hi, np.array([0.0, 0.0, 0.0]), np.array([1, 0, 0]), 0.015, 0.60),
        "mid_ring_z": _extract_ring_loop(V_hi, np.array([0.0, 0.0, 0.0]), np.array([0, 0, 1]), 0.015, 0.60),
    }
    return _save_template_dir(
        templates_root,
        external_cache,
        tid="primitive_rounded_box",
        manifest_fields={
            "class": "primitive_rounded_box",
            "description": "Sanity primitive: watertight filleted rounded box with supporting edge-loop quad topology",
            "source": "Procedural beveled quad cube (scripts/spikes/template/build_library.py)",
            "source_url": "local:scripts/spikes/template/build_library.py",
            "licence": "CC0-1.0",
            "licence_verified": "Original procedural sanity primitive dedicated CC0-1.0",
            "attribution": "fymesher FYM-T2 (CC0-1.0)",
            "canonical_axes": {"up": "+Y", "forward": "+Z", "symmetry": "X=0,Y=0,Z=0"},
            "symmetry_plane": {"axis": "x", "offset": 0.0, "bilateral": True, "handedness": None},
            "skeleton_joints": None,
            "fit_mode": "primitive",
            "gate_profile": "primitive",
            "expects": {
                "pca_ratio_2": [0.22, 1.0],
                "pca_ratio_3": [0.18, 1.0],
                "max_components": 1,
                "max_boundary_edge_share": 0.005,
                "max_crease_share_35deg": 0.25,
                "bilateral_sym_p85_max": 0.04,
                "max_genus": 0,
                "require_closed": True,
                "supports_partial": False,
            },
        },
        lods=lods,
        loops_hi=loops_hi,
        meta_extra={},
    )


# ---------------------------------------------------------------------------
# Synthetic re-tessellated & posed copies for EVERY library template
# ---------------------------------------------------------------------------
def build_synthetic_library_tests(
    templates_root: Path,
    external_cache: Path,
    synth_dir: Path,
    *,
    fymesher_bin: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate 1 independently re-tessellated, posed, morphed, noisy SYNTHETIC test mesh per class
    (plus T1's 3 synthetic bodies so T1 regression tests run unchanged)."""
    from library import discover_manifests, load_library_template

    synth_dir.mkdir(parents=True, exist_ok=True)
    manifests = {m.id: m for m in discover_manifests(templates_root)}
    records: list[dict[str, Any]] = []

    # 1. Keep T1's exact 3 synthetic posed bodies (using human_body template)
    body_tpl = load_library_template(manifests["human_body"], external_cache=external_cache)
    # Write a tiny temp body_npz compatible with T1's build_synthetic_bodies
    tmp_body_npz = synth_dir / "_body_ref.npz"
    np.savez_compressed(
        tmp_body_npz,
        lod2_V=body_tpl.lods[2]["V"],
        lod2_Q=body_tpl.lods[2]["Q"],
        lod2_W=body_tpl.lods[2]["W"],
        joint_names=np.array(body_tpl.joint_names),
        joint_parents=np.asarray(body_tpl.joint_parents, dtype=np.int32),
        joint_pos=body_tpl.joint_pos,
    )
    t1_bodies = build_synthetic_bodies(tmp_body_npz, synth_dir, fymesher_bin=fymesher_bin)
    tmp_body_npz.unlink(missing_ok=True)
    for rec in t1_bodies:
        rec["true_class"] = "human_body"
        records.append(rec)

    # 2. One synthetic posed + morphed + independently re-tessellated mesh per remaining template class
    specs = [
        ("human_head", "synth_human_head", (1.03, 0.98, 1.04), (35.0, -110.0, 22.0), 14.5, (1.2, -3.4, 0.7), 0.0010, 401),
        ("hand", "synth_hand", (0.96, 1.05, 1.02), (-48.0, 74.0, 128.0), 2.4, (-0.5, 0.8, 1.1), 0.0011, 402),
        ("stylized_head", "synth_stylized_head", (1.06, 0.97, 1.03), (22.0, 145.0, -34.0), 3.1, (0.3, 1.4, -0.9), 0.0010, 403),
        ("quadruped_body", "synth_quadruped_body", (1.04, 0.98, 1.06), (-18.0, 125.0, 11.0), 4.2, (-1.1, 0.3, 2.0), 0.0012, 404),
        ("animal_head", "synth_animal_head", (0.97, 1.04, 1.07), (44.0, -68.0, 19.0), 1.9, (0.6, -0.7, 0.4), 0.0010, 405),
        ("foot", "synth_foot", (1.05, 0.96, 1.03), (72.0, 38.0, -115.0), 2.8, (0.2, -0.4, 0.6), 0.0011, 406),
        ("primitive_capsule", "synth_capsule", (0.92, 1.16, 0.92), (53.0, -37.0, 81.0), 3.7, (-0.3, 0.9, -0.5), 0.0005, 407),
        ("primitive_rounded_box", "synth_rounded_box", (1.18, 0.88, 1.04), (-29.0, 61.0, -43.0), 2.1, (0.8, -0.2, 0.3), 0.0005, 408),
    ]

    for tid, sid, sxyz, rot_deg, scale, trans, noise_rel, seed in specs:
        if tid not in manifests:
            continue
        tpl = load_library_template(manifests[tid], external_cache=external_cache)
        V2 = tpl.lods[2]["V"].copy()
        Q2 = tpl.lods[2]["Q"]

        # Apply class-appropriate smooth parametric morph/pose before re-tessellation
        if tid == "human_head" and tpl.shape_basis is not None:
            V2 = V2 + 0.75 * tpl.shape_basis[0] - 0.55 * tpl.shape_basis[1] + 0.35 * tpl.shape_basis[2]
        elif tid in ("stylized_head", "animal_head") and tpl.shape_basis is not None:
            V2 = V2 + 0.40 * tpl.shape_basis[0] - 0.30 * tpl.shape_basis[1]
        elif tid == "quadruped_body" and tpl.joint_names is not None:
            jmap = {n: i for i, n in enumerate(tpl.joint_names)}
            rv = np.zeros((len(tpl.joint_names), 3), dtype=np.float64)
            rv[jmap["neck"]] = np.deg2rad([10.0, 12.0, 0.0])
            rv[jmap["head"]] = np.deg2rad([-8.0, 10.0, 0.0])
            rv[jmap["fl_upper"]] = np.deg2rad([-14.0, 0.0, 0.0])
            rv[jmap["fr_upper"]] = np.deg2rad([12.0, 0.0, 0.0])
            rv[jmap["bl_upper"]] = np.deg2rad([10.0, 0.0, 0.0])
            rv[jmap["br_upper"]] = np.deg2rad([-12.0, 0.0, 0.0])
            V2 = lbs_pose_body(V2, tpl.joint_pos, tpl.joint_parents, tpl.lods[2]["W"], rv)
        elif tid == "hand" and tpl.joint_names is not None:
            jmap = {n: i for i, n in enumerate(tpl.joint_names)}
            rv = np.zeros((len(tpl.joint_names), 3), dtype=np.float64)
            rv[jmap["fingers"]] = np.deg2rad([16.0, 0.0, 0.0])
            rv[jmap["thumb"]] = np.deg2rad([10.0, -12.0, 8.0])
            V2 = lbs_pose_body(V2, tpl.joint_pos, tpl.joint_parents, tpl.lods[2]["W"], rv)
            # Also mirror X (opposite handedness!) to verify chiral matching works on both hands!
            V2[:, 0] = -V2[:, 0]
            Q2 = Q2[:, [0, 3, 2, 1]]

        V2 = V2 * np.asarray(sxyz, dtype=np.float64)[None, :]
        # Open-boundary meshes (human_head, stylized_head, animal_head) use subdivision+jitter instead of
        # voxel surface-nets (voxelization needs closed shells); closed templates use fymesher voxel when available!
        is_open = tid in ("human_head", "stylized_head", "animal_head")
        V_s, F_s = _retessellate_and_noise(
            V2,
            Q2,
            noise_rel=noise_rel,
            rot_euler_deg=rot_deg,
            scale=scale,
            trans=trans,
            seed=seed,
            fymesher_bin=None if is_open else fymesher_bin,
        )
        out_obj = synth_dir / f"{sid}.obj"
        write_obj_polygons(out_obj, V_s, F_s, header=f"FYM-T2 SYNTHETIC test for {tid} (re-tessellated + posed)")
        records.append({
            "id": sid,
            "true_class": tid,
            "synthetic": True,
            "path": str(out_obj),
            "verts": int(len(V_s)),
            "tris": int(len(F_s)),
            "used_voxel": (not is_open) and (fymesher_bin is not None and fymesher_bin.is_file()),
        })

    (synth_dir / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Build FYM-T2 template library under templates/ and synthetic test copies.")
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--templates-root", type=Path, default=REPO_ROOT / "templates")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--synth-dir", type=Path, default=tmp / "synthetic_library")
    ap.add_argument("--fymesher-bin", type=Path, default=tmp / "fymesher")
    ap.add_argument("--skip-synth", action="store_true")
    args = ap.parse_args()

    raw_paths = ensure_all_raw_sources(args.cache_dir)
    extracted_dir = args.cache_dir / "extracted"
    need_extract = not all(
        (extracted_dir / fn).is_file()
        for fn in ("hand_raw.obj", "foot_raw.obj", "stylized_head_raw.obj", "quadruped_horse_raw.obj", "animal_head_raw.obj")
    )
    if need_extract:
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "300",
            "blender", "-b", "--factory-startup",
            "-P", str(SPIKE_DIR / "blender_extract_templates.py"),
            "--", str(raw_paths["raw_dir"]), str(extracted_dir),
        ]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise RuntimeError(f"blender_extract_templates failed with exit {rc}")

    args.templates_root.mkdir(parents=True, exist_ok=True)
    built = [
        _build_human_head(raw_paths["ict_dir"], args.templates_root, args.cache_dir),
        _build_human_body(raw_paths["mh_obj"], args.templates_root, args.cache_dir),
        _build_hand(extracted_dir, args.templates_root, args.cache_dir),
        _build_stylized_head(extracted_dir, args.templates_root, args.cache_dir),
        _build_quadruped_body(extracted_dir, args.templates_root, args.cache_dir),
        _build_animal_head(extracted_dir, args.templates_root, args.cache_dir),
        _build_foot(extracted_dir, args.templates_root, args.cache_dir),
        _build_primitive_capsule(args.templates_root, args.cache_dir),
        _build_primitive_rounded_box(args.templates_root, args.cache_dir),
    ]
    index_doc = {
        "schema": "fymesher.template_library/1",
        "count": len(built),
        "external_cache_default": "~/.cache/fymesher-bench-templates",
        "fetch_script": "scripts/spikes/template/fetch_templates.py",
        "build_script": "scripts/spikes/template/build_library.py",
        "templates": built,
    }
    (args.templates_root / "index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")

    synth_recs = []
    if not args.skip_synth:
        fbin = args.fymesher_bin if args.fymesher_bin.is_file() else None
        synth_recs = build_synthetic_library_tests(args.templates_root, args.cache_dir, args.synth_dir, fymesher_bin=fbin)

    print(json.dumps({"built": built, "synthetic_count": len(synth_recs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
