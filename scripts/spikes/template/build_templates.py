"""Build open-licensed 3-LOD pure-quad head & body templates and 3 synthetic posed bodies.

Templates (kept under $TMPDIR/templates/ — raw downloads never committed):
  1. Head: USC-ICT ICT-FaceKit (MIT License) Head+Face+Neck [0:11144], 100% pure quads,
     20 linear identity PCA shape modes + jawOpen expression, 68 iBUG landmark indices,
     3 clean pure-quad LODs via symmetric dual-chord collapse.
  2. Body: MakeHuman base.obj `g body` (CC0 1.0 Universal), 13,378 pure quads (watertight),
     16-joint kinematic LBS rig built from MakeHuman's embedded joint-* groups,
     3 watertight pure-quad LODs via symmetric dual-chord collapse.

Synthetic full bodies (clearly labelled SYNTHETIC, saved under $TMPDIR/synthetic_bodies/):
  3 posed, proportion-morphed, noisy, independently re-tessellated (marching-cubes / triangulated
  + random 3D rotation/translation/scale) bodies for full-body registration testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import (
    compute_vertex_normals,
    quads_to_tris,
    read_obj_polygons,
    write_obj_polygons,
)
from quad_lod import QuadLodLevel, decimate_quad_chords

ICT_BASE_URL = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel"
MH_BASE_URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj"


def _ensure_downloads(raw_dir: Path, n_identity: int = 20) -> tuple[Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    ict_dir = raw_dir / "ict"
    ict_dir.mkdir(parents=True, exist_ok=True)

    mh_path = raw_dir / "makehuman_base.obj"
    if not mh_path.exists() or mh_path.stat().st_size < 100_000:
        urllib.request.urlretrieve(MH_BASE_URL, mh_path)

    ict_files = (
        ["generic_neutral_mesh.obj", "vertex_indices.json", "jawOpen.obj", "mouthClose.obj"]
        + [f"identity{i:03d}.obj" for i in range(n_identity)]
    )

    def _fetch(name: str) -> None:
        p = ict_dir / name
        if p.exists() and p.stat().st_size > 1000:
            return
        urllib.request.urlretrieve(f"{ICT_BASE_URL}/{name}", p)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_fetch, ict_files))
    return ict_dir, mh_path


def _read_obj_verts_only(path: Path, n_verts: int) -> np.ndarray:
    vs = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(vs) >= n_verts:
                    break
    return np.asarray(vs, dtype=np.float64)


def _map_fine_indices_to_lod(fine_indices: list[int], lod: QuadLodLevel) -> list[int]:
    """Map fine-LOD vertex indices to coarse-LOD vertex indices via exact merge lineage."""
    f2c: dict[int, int] = {}
    for ci, grp in enumerate(lod.fine_groups):
        for fi in grp:
            f2c[fi] = ci
    out = []
    seen = set()
    for fi in fine_indices:
        ci = f2c.get(int(fi))
        if ci is not None and ci not in seen:
            seen.add(ci)
            out.append(ci)
    return out


def _build_head_template(ict_dir: Path, out_dir: Path, n_identity: int = 20) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(ict_dir / "generic_neutral_mesh.obj", max_faces=11144)
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    assert Q_hi.shape == (11144, 4), f"unexpected ICT quad shape {Q_hi.shape}"
    n_v = len(V_raw)

    # Canonicalize: center at mean, scale so bbox diagonal = 1.0 (keeps +Y up, +Z forward, +X left)
    center = 0.5 * (V_raw.min(axis=0) + V_raw.max(axis=0))
    diag = float(np.linalg.norm(V_raw.max(axis=0) - V_raw.min(axis=0)))
    V_hi = (V_raw - center) / diag

    # Load linear identity PCA shape basis + jawOpen expression
    modes = []
    mode_names = []
    for i in range(n_identity):
        vi = _read_obj_verts_only(ict_dir / f"identity{i:03d}.obj", n_v)
        delta = (vi - V_raw) / diag
        modes.append(delta)
        mode_names.append(f"identity{i:03d}")
    # Also add jawOpen expression (scaled mildly so optimization can adapt slightly open mouths)
    v_jaw = _read_obj_verts_only(ict_dir / "jawOpen.obj", n_v)
    modes.append((v_jaw - V_raw) / diag)
    mode_names.append("jawOpen")
    shape_basis = np.stack(modes, axis=0)  # (K, N, 3)

    with open(ict_dir / "vertex_indices.json", "r", encoding="utf-8") as f:
        vinfo = json.load(f)
    lm68 = [int(i) for i in vinfo["idx_to_landmark_verts"] if int(i) < n_v]
    fit_verts = [int(i) for i in vinfo["idx_to_fitting_verts"] if int(i) < n_v]

    # Semantic facial feature loops (from iBUG 68 landmarks)
    feature_loops_hi = {
        "eye_R": lm68[36:42] + [lm68[36]],
        "eye_L": lm68[42:48] + [lm68[42]],
        "mouth_outer": lm68[48:60] + [lm68[48]],
        "nose_bridge": lm68[27:31],
        "nose_base": lm68[31:36],
        "brow_R": lm68[17:22],
        "brow_L": lm68[22:27],
        "jaw": lm68[0:17],
    }

    # Build 3 clean pure-quad LODs (coarsest -> finest)
    # Soft-prioritize facial landmark vertices so eye/mouth/nose loops stay well resolved
    lods = decimate_quad_chords(
        V_hi,
        Q_hi,
        [11144, 3000, 1200],
        feature_priority_verts=lm68,
        symmetric_x=True,
    )

    # Core facial mask on LOD2: front face vertices (ICT fitting verts + nose/brows/forehead/chin)
    face_core_hi = np.zeros(n_v, dtype=bool)
    face_core_hi[fit_verts] = True
    # Also ensure front forehead/face above jaw & z > 0.02 is included
    face_core_hi |= (V_hi[:, 2] > 0.05) & (V_hi[:, 1] > -0.25)
    # High-relief central face mask (eyes + nose + mouth + brow + chin)
    central_face_hi = (
        (np.abs(V_hi[:, 0]) < 0.22)
        & (V_hi[:, 1] > -0.22)
        & (V_hi[:, 1] < 0.28)
        & (V_hi[:, 2] > 0.14)
    )
    # Cranium + face mask (excludes lower shoulders/base of neck below y < -0.26)
    head_only_hi = V_hi[:, 1] > -0.26

    # Save .npz + .obj files for each LOD
    npz_data: dict[str, Any] = {
        "template_type": np.array("head"),
        "source": np.array("USC-ICT ICT-FaceKit generic_neutral_mesh.obj [0:11144]"),
        "license": np.array("MIT"),
        "shape_basis": shape_basis.astype(np.float32),
        "mode_names": np.array(mode_names),
        "lm68_hi": np.asarray(lm68, dtype=np.int32),
        "face_core_hi": face_core_hi,
        "central_face_hi": central_face_hi,
        "head_only_hi": head_only_hi,
        "feature_loops_hi_json": np.array(json.dumps(feature_loops_hi)),
        "n_lods": np.array(len(lods), dtype=np.int32),
    }

    lod_meta = []
    for k, lv in enumerate(lods):
        obj_p = out_dir / f"head_{lv.name}.obj"
        write_obj_polygons(
            obj_p,
            lv.V,
            lv.Q,
            header=f"FYM-T1 Head Template {lv.name} (ICT-FaceKit MIT) Q={len(lv.Q)}",
        )
        # Map masks and feature loops to this LOD
        fc_k = np.array([bool(np.any(face_core_hi[g])) for g in lv.fine_groups], dtype=bool)
        cf_k = np.array([bool(np.any(central_face_hi[g])) for g in lv.fine_groups], dtype=bool)
        ho_k = np.array([bool(np.any(head_only_hi[g])) for g in lv.fine_groups], dtype=bool)
        loops_k = {ln: _map_fine_indices_to_lod(idxs, lv) for ln, idxs in feature_loops_hi.items()}
        # Store fine_groups flattened with offsets so npz loads without pickle!
        offsets = np.zeros(len(lv.fine_groups) + 1, dtype=np.int32)
        flat = []
        for gi, g in enumerate(lv.fine_groups):
            offsets[gi] = len(flat)
            flat.extend(g)
        offsets[-1] = len(flat)

        npz_data[f"lod{k}_V"] = lv.V.astype(np.float64)
        npz_data[f"lod{k}_Q"] = lv.Q.astype(np.int32)
        npz_data[f"lod{k}_rep_fine"] = lv.rep_fine_idx.astype(np.int32)
        npz_data[f"lod{k}_grp_offsets"] = offsets
        npz_data[f"lod{k}_grp_flat"] = np.asarray(flat, dtype=np.int32)
        npz_data[f"lod{k}_face_core"] = fc_k
        npz_data[f"lod{k}_central_face"] = cf_k
        npz_data[f"lod{k}_head_only"] = ho_k
        npz_data[f"lod{k}_loops_json"] = np.array(json.dumps(loops_k))
        lod_meta.append({"lod": lv.name, "verts": len(lv.V), "quads": len(lv.Q), "tris_equiv": 2 * len(lv.Q), "obj": str(obj_p)})

    np.savez_compressed(out_dir / "head_ict.npz", **npz_data)
    return {"name": "head_ict", "license": "MIT", "lods": lod_meta, "n_modes": len(modes)}


# 16-joint kinematic chain for MakeHuman CC0 full-body template
BODY_JOINT_TREE = [
    ("pelvis", -1, "joint-pelvis"),
    ("spine_low", 0, "joint-spine-3"),
    ("spine_high", 1, "joint-spine-1"),
    ("neck", 2, "joint-neck"),
    ("head", 3, "joint-head"),
    ("l_shoulder", 2, "joint-l-shoulder"),
    ("l_elbow", 5, "joint-l-elbow"),
    ("l_wrist", 6, "joint-l-hand"),
    ("r_shoulder", 2, "joint-r-shoulder"),
    ("r_elbow", 8, "joint-r-elbow"),
    ("r_wrist", 9, "joint-r-hand"),
    ("l_hip", 0, "joint-l-upper-leg"),
    ("l_knee", 11, "joint-l-knee"),
    ("l_ankle", 12, "joint-l-ankle"),
    ("r_hip", 0, "joint-r-upper-leg"),
    ("r_knee", 14, "joint-r-knee"),
    ("r_ankle", 15, "joint-r-ankle"),
]


def _extract_makehuman_joints(mh_path: Path, center: np.ndarray, diag: float) -> tuple[list[str], list[int], np.ndarray]:
    vs = []
    g_verts: dict[str, set[int]] = defaultdict(set)
    cur = None
    with open(mh_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("g "):
                cur = line[2:].strip()
            elif line.startswith("f ") and cur and cur.startswith("joint-"):
                for t in line.split()[1:]:
                    g_verts[cur].add(int(t.split("/")[0]) - 1)
    V_all = np.asarray(vs, dtype=np.float64)
    names, parents, coords = [], [], []
    for jname, parent, grp in BODY_JOINT_TREE:
        pts = V_all[list(g_verts[grp])]
        names.append(jname)
        parents.append(parent)
        coords.append((pts.mean(axis=0) - center) / diag)
    return names, parents, np.asarray(coords, dtype=np.float64)


def _compute_skinning_weights(V: np.ndarray, Q: np.ndarray, joint_pos: np.ndarray, parents: list[int]) -> np.ndarray:
    """Compute smooth manifold-diffused LBS skinning weights (N, J) via bone-segment distance + Laplacian heat."""
    n_v = len(V)
    n_j = len(joint_pos)
    # Build bones: each joint j (except root, plus virtual tip extensions for head/hands/feet)
    # Assign each bone segment (parent -> child) weight to the parent joint (standard LBS!)
    bones: list[tuple[int, np.ndarray, np.ndarray]] = []
    for j, p in enumerate(parents):
        if p >= 0:
            bones.append((p, joint_pos[p], joint_pos[j]))
    # Add end-effector bones for head, wrists, ankles so extremities move rigidly with end joint
    # head -> head + up
    jmap = {name: i for i, (name, _, _) in enumerate(BODY_JOINT_TREE)}
    bones.append((jmap["head"], joint_pos[jmap["head"]], joint_pos[jmap["head"]] + np.array([0.0, 0.08, 0.0])))
    for side in ("l", "r"):
        w = jmap[f"{side}_wrist"]
        e = jmap[f"{side}_elbow"]
        d_arm = joint_pos[w] - joint_pos[e]
        bones.append((w, joint_pos[w], joint_pos[w] + 0.55 * d_arm))
        a = jmap[f"{side}_ankle"]
        bones.append((a, joint_pos[a], joint_pos[a] + np.array([0.0, -0.04, 0.07])))

    # Point-to-segment distance for each bone, with anatomical side separation for arms/legs
    dists = np.full((n_v, n_j), 1e9, dtype=np.float64)
    for owner_j, p0, p1 in bones:
        ab = p1 - p0
        ab2 = float(np.dot(ab, ab)) + 1e-12
        t = np.clip(np.sum((V - p0) * ab, axis=1) / ab2, 0.0, 1.0)
        proj = p0 + t[:, None] * ab
        d = np.linalg.norm(V - proj, axis=1)
        # Prevent left/right legs or arms from bleeding across the midline
        owner_name = BODY_JOINT_TREE[owner_j][0]
        if owner_name.startswith("l_"):
            d = np.where(V[:, 0] < -0.005, d + 1.0, d)
        elif owner_name.startswith("r_"):
            d = np.where(V[:, 0] > 0.005, d + 1.0, d)
        # Prevent torso from bleeding into far arms & arms from bleeding into torso
        if "shoulder" in owner_name or "elbow" in owner_name or "wrist" in owner_name:
            d = np.where(V[:, 1] < joint_pos[jmap["pelvis"], 1] - 0.05, d + 0.5, d)
        dists[:, owner_j] = np.minimum(dists[:, owner_j], d)

    # Sharp softmax seed -> smooth heat diffusion over the mesh graph!
    inv_sigma = 1.0 / 0.022
    shifted = -(dists - dists.min(axis=1, keepdims=True)) * inv_sigma
    W0 = np.exp(np.clip(shifted, -40.0, 0.0))
    W0 /= np.maximum(W0.sum(axis=1, keepdims=True), 1e-12)

    # Build normalized graph Laplacian for manifold diffusion (prevents cross-gap bleeding!)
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
    # Implicit diffusion (I + lambda * L) W = W0
    M = sparse.eye(n_v, format="csc") + 4.5 * L.tocsc()
    W = spsolve(M, W0)
    W = np.clip(W, 0.0, 1.0)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return W.astype(np.float64)


def lbs_pose_body(
    V_rest: np.ndarray,
    joint_pos: np.ndarray,
    parents: list[int],
    W: np.ndarray,
    joint_rotvecs: np.ndarray,
) -> np.ndarray:
    """Apply Linear Blend Skinning given per-joint axis-angle rotations (J, 3) in radians."""
    n_j = len(joint_pos)
    G = np.zeros((n_j, 4, 4), dtype=np.float64)
    for j in range(n_j):
        R_loc = Rotation.from_rotvec(joint_rotvecs[j]).as_matrix()
        p = parents[j]
        T_loc = np.eye(4, dtype=np.float64)
        T_loc[:3, :3] = R_loc
        if p < 0:
            T_loc[:3, 3] = joint_pos[j]
            G[j] = T_loc
        else:
            T_loc[:3, 3] = joint_pos[j] - joint_pos[p]
            G[j] = G[p] @ T_loc

    # Skinning transforms relative to rest pose: M_j = G_j @ T_rest_j^{-1}
    M = np.zeros((n_j, 4, 4), dtype=np.float64)
    for j in range(n_j):
        T_inv = np.eye(4, dtype=np.float64)
        T_inv[:3, 3] = -joint_pos[j]
        M[j] = G[j] @ T_inv

    # Blended transform per vertex: V_out = sum_j W_{i,j} (M_j [v_i; 1])
    V_h = np.hstack([V_rest, np.ones((len(V_rest), 1), dtype=np.float64)])
    # (N, J) @ (J, 12) -> (N, 12)
    M_flat = M[:, :3, :].reshape(n_j, 12)
    T_v = (W @ M_flat).reshape(len(V_rest), 3, 4)
    V_out = np.einsum("nij,nj->ni", T_v, V_h)
    return V_out


def _extract_body_joint_loops(V: np.ndarray, joint_pos: np.ndarray, joint_names: list[str]) -> dict[str, list[int]]:
    """Find vertex rings near major anatomical joints (neck, shoulders, elbows, waist, hips, knees)."""
    jmap = {n: joint_pos[i] for i, n in enumerate(joint_names)}
    loops: dict[str, list[int]] = {}
    specs = [
        ("neck", jmap["neck"], np.array([0.0, 1.0, 0.0]), 0.015, 0.08),
        ("waist", 0.5 * (jmap["pelvis"] + jmap["spine_low"]), np.array([0.0, 1.0, 0.0]), 0.016, 0.14),
        ("l_shoulder", jmap["l_shoulder"], np.array([1.0, 0.0, 0.0]), 0.018, 0.10),
        ("r_shoulder", jmap["r_shoulder"], np.array([1.0, 0.0, 0.0]), 0.018, 0.10),
        ("l_elbow", jmap["l_elbow"], jmap["l_wrist"] - jmap["l_shoulder"], 0.016, 0.08),
        ("r_elbow", jmap["r_elbow"], jmap["r_wrist"] - jmap["r_shoulder"], 0.016, 0.08),
        ("l_knee", jmap["l_knee"], np.array([0.0, 1.0, 0.0]), 0.016, 0.08),
        ("r_knee", jmap["r_knee"], np.array([0.0, 1.0, 0.0]), 0.016, 0.08),
    ]
    for name, c, axis, slab, rad in specs:
        ax = axis / (np.linalg.norm(axis) + 1e-12)
        rel = V - c
        proj = np.abs(rel @ ax)
        perp = np.linalg.norm(rel - (rel @ ax)[:, None] * ax, axis=1)
        idx = np.flatnonzero((proj < slab) & (perp < rad))
        if len(idx) >= 4:
            # Sort angularly around the loop axis
            u = np.cross(ax, np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0]))
            u /= np.linalg.norm(u)
            v = np.cross(ax, u)
            ang = np.arctan2(rel[idx] @ v, rel[idx] @ u)
            order = idx[np.argsort(ang)]
            loops[name] = [int(i) for i in order]
    return loops


def _build_body_template(mh_path: Path, out_dir: Path) -> dict[str, Any]:
    V_raw, F_raw = read_obj_polygons(mh_path, group="body")
    Q_hi = np.asarray(F_raw, dtype=np.int32)
    assert Q_hi.shape == (13378, 4), f"unexpected MakeHuman quad shape {Q_hi.shape}"

    center = 0.5 * (V_raw.min(axis=0) + V_raw.max(axis=0))
    diag = float(np.linalg.norm(V_raw.max(axis=0) - V_raw.min(axis=0)))
    V_hi = (V_raw - center) / diag

    joint_names, parents, joint_pos = _extract_makehuman_joints(mh_path, center, diag)
    W_hi = _compute_skinning_weights(V_hi, Q_hi, joint_pos, parents)
    loops_hi = _extract_body_joint_loops(V_hi, joint_pos, joint_names)
    feat_verts = [i for lp in loops_hi.values() for i in lp]

    # Build 3 clean watertight pure-quad LODs
    lods = decimate_quad_chords(
        V_hi,
        Q_hi,
        [13378, 3700, 1400],
        feature_priority_verts=feat_verts,
        symmetric_x=True,
    )

    npz_data: dict[str, Any] = {
        "template_type": np.array("body"),
        "source": np.array("MakeHuman data/3dobjs/base.obj group 'body'"),
        "license": np.array("CC0-1.0"),
        "joint_names": np.array(joint_names),
        "joint_parents": np.asarray(parents, dtype=np.int32),
        "joint_pos": joint_pos.astype(np.float64),
        "weights_hi": W_hi.astype(np.float32),
        "feature_loops_hi_json": np.array(json.dumps(loops_hi)),
        "n_lods": np.array(len(lods), dtype=np.int32),
    }

    lod_meta = []
    for k, lv in enumerate(lods):
        obj_p = out_dir / f"body_{lv.name}.obj"
        write_obj_polygons(
            obj_p,
            lv.V,
            lv.Q,
            header=f"FYM-T1 Body Template {lv.name} (MakeHuman CC0) Q={len(lv.Q)}",
        )
        # Average fine skinning weights per merged coarse vertex group
        W_k = np.array([W_hi[g].mean(axis=0) for g in lv.fine_groups], dtype=np.float32)
        W_k /= np.maximum(W_k.sum(axis=1, keepdims=True), 1e-12)
        loops_k = {ln: _map_fine_indices_to_lod(idxs, lv) for ln, idxs in loops_hi.items()}

        offsets = np.zeros(len(lv.fine_groups) + 1, dtype=np.int32)
        flat = []
        for gi, g in enumerate(lv.fine_groups):
            offsets[gi] = len(flat)
            flat.extend(g)
        offsets[-1] = len(flat)

        npz_data[f"lod{k}_V"] = lv.V.astype(np.float64)
        npz_data[f"lod{k}_Q"] = lv.Q.astype(np.int32)
        npz_data[f"lod{k}_W"] = W_k
        npz_data[f"lod{k}_rep_fine"] = lv.rep_fine_idx.astype(np.int32)
        npz_data[f"lod{k}_grp_offsets"] = offsets
        npz_data[f"lod{k}_grp_flat"] = np.asarray(flat, dtype=np.int32)
        npz_data[f"lod{k}_loops_json"] = np.array(json.dumps(loops_k))
        lod_meta.append({"lod": lv.name, "verts": len(lv.V), "quads": len(lv.Q), "tris_equiv": 2 * len(lv.Q), "obj": str(obj_p)})

    np.savez_compressed(out_dir / "body_makehuman.npz", **npz_data)
    return {"name": "body_makehuman", "license": "CC0-1.0", "lods": lod_meta, "n_joints": len(joint_names)}


def _retessellate_and_noise(
    V: np.ndarray,
    Q: np.ndarray,
    *,
    noise_rel: float,
    rot_euler_deg: tuple[float, float, float],
    scale: float,
    trans: tuple[float, float, float],
    seed: int,
    fymesher_bin: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce a scan-like noisy mesh with a COMPLETELY DIFFERENT triangle tessellation + arbitrary 3D pose.

    If `fymesher_bin` is available, uses `fymesher voxel --cell` (surface-nets voxel remesh) to
    guarantee 0% topological correlation with the template; otherwise subdivides, edge-flips, and
    jitters tangentially + adds normal scan noise.
    """
    import subprocess
    import tempfile

    F_tri = quads_to_tris(Q)
    rng = np.random.default_rng(seed)

    # Apply random 3D rigid transform + scale first
    R = Rotation.from_euler("xyz", rot_euler_deg, degrees=True).as_matrix()
    V_posed = (V @ R.T) * scale + np.asarray(trans, dtype=np.float64)

    V_out, F_out = V_posed, F_tri
    used_voxel = False
    if fymesher_bin is not None and fymesher_bin.is_file():
        with tempfile.TemporaryDirectory(prefix="fym_synth_", dir=os.environ.get("TMPDIR")) as td:
            src_obj = Path(td) / "src.obj"
            dst_obj = Path(td) / "vox.obj"
            write_obj_polygons(src_obj, V_posed, F_tri)
            diag = float(np.linalg.norm(V_posed.max(0) - V_posed.min(0)))
            # ~50k-70k triangle scan-like voxel remesh (completely independent connectivity!)
            cell = diag * 0.0042
            rc = subprocess.run(
                [str(fymesher_bin), "voxel", str(src_obj), "-o", str(dst_obj), "--cell", f"{cell:.6f}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ).returncode
            if rc == 0 and dst_obj.is_file():
                from common import load_input_trimesh
                V_out, F_out = load_input_trimesh(dst_obj)
                used_voxel = True

    if not used_voxel:
        # Fallback independent tessellation: 1-to-4 Loop-like midpoint subdivision + tangential vertex jitter
        # (different vertex count, different connectivity, pure triangles)
        e_map: dict[tuple[int, int], int] = {}
        new_vs = list(V_posed)
        new_fs = []
        for a, b, c in F_tri:
            mids = []
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                k = (u, v) if u < v else (v, u)
                mi = e_map.get(k)
                if mi is None:
                    mi = len(new_vs)
                    e_map[k] = mi
                    # Slight off-center split (0.42..0.58) breaks all template symmetry & quad grid alignment!
                    w = 0.42 + 0.16 * rng.random()
                    new_vs.append(w * V_posed[u] + (1.0 - w) * V_posed[v])
                mids.append(mi)
            m01, m12, m20 = mids
            new_fs.extend([[a, m01, m20], [m01, b, m12], [m20, m12, c], [m01, m12, m20]])
        V_out = np.asarray(new_vs, dtype=np.float64)
        F_out = np.asarray(new_fs, dtype=np.int32)

    # Add realistic scan noise along surface normals
    diag_out = float(np.linalg.norm(V_out.max(0) - V_out.min(0)))
    vn = compute_vertex_normals(V_out, F_out)
    noise = rng.normal(0.0, noise_rel * diag_out, size=(len(V_out), 1))
    V_out = V_out + vn * noise
    return V_out, F_out


def build_synthetic_bodies(
    body_npz_path: Path,
    out_dir: Path,
    *,
    fymesher_bin: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate 3 posed, morphed, noisy, independently re-tessellated SYNTHETIC body meshes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(body_npz_path, allow_pickle=False)
    V_rest = data["lod2_V"]
    Q_rest = data["lod2_Q"]
    W = data["lod2_W"].astype(np.float64)
    joint_names = list(data["joint_names"])
    parents = list(data["joint_parents"])
    joint_pos = data["joint_pos"]
    jmap = {n: i for i, n in enumerate(joint_names)}

    specs = [
        {
            "id": "synth_body_01_apose",
            "desc": "SYNTHETIC relaxed A-pose + taller/slimmer morph + scan noise + arbitrary 3D rotation",
            "scale_xyz": (0.94, 1.05, 0.95),
            "angles_deg": {
                "l_shoulder": (0, 0, -14),
                "r_shoulder": (0, 0, 14),
                "l_elbow": (0, 12, -5),
                "r_elbow": (0, -12, 5),
                "neck": (5, 4, 0),
                "l_hip": (-3, 0, -3),
                "r_hip": (-3, 0, 3),
                "l_knee": (6, 0, 0),
                "r_knee": (6, 0, 0),
            },
            "rot_euler_deg": (12.0, 138.0, -7.0),
            "scale": 1.78,
            "trans": (0.4, -0.2, 0.9),
            "noise_rel": 0.0012,
            "seed": 101,
        },
        {
            "id": "synth_body_02_contrapposto",
            "desc": "SYNTHETIC contrapposto weight-shift + head turn + wider athletic build + scan noise",
            "scale_xyz": (1.07, 0.97, 1.06),
            "angles_deg": {
                "spine_low": (3, 7, -4),
                "spine_high": (-2, 5, 3),
                "neck": (4, -14, 5),
                "l_shoulder": (6, 4, -18),
                "r_shoulder": (-4, -6, 12),
                "l_elbow": (0, 22, -8),
                "r_elbow": (0, -16, 6),
                "l_hip": (-10, 4, -5),
                "r_hip": (6, -3, 4),
                "l_knee": (18, 0, 0),
                "r_knee": (4, 0, 0),
            },
            "rot_euler_deg": (-82.0, 25.0, 40.0),
            "scale": 168.0,
            "trans": (-12.0, 5.0, 3.0),
            "noise_rel": 0.0015,
            "seed": 202,
        },
        {
            "id": "synth_body_03_stride",
            "desc": "SYNTHETIC walking stride + slightly raised arms + fuller torso morph + scan noise",
            "scale_xyz": (1.03, 1.00, 1.10),
            "angles_deg": {
                "spine_low": (5, -8, 2),
                "neck": (-3, 8, -3),
                "l_shoulder": (-15, 8, -10),
                "r_shoulder": (14, -8, 12),
                "l_elbow": (0, 18, -6),
                "r_elbow": (0, -24, 8),
                "l_hip": (-18, 0, -2),
                "r_hip": (15, 0, 2),
                "l_knee": (14, 0, 0),
                "r_knee": (22, 0, 0),
            },
            "rot_euler_deg": (95.0, -52.0, 15.0),
            "scale": 0.92,
            "trans": (1.1, 0.7, -0.5),
            "noise_rel": 0.0014,
            "seed": 303,
        },
    ]

    records = []
    for sp in specs:
        sx, sy, sz = sp["scale_xyz"]
        # Smooth anatomical proportion warp
        V_m = V_rest.copy()
        V_m[:, 0] *= sx
        V_m[:, 1] *= sy
        V_m[:, 2] *= sz
        # Add subtle torso/chest/hip organic variation
        belly = np.exp(-((V_m[:, 1] - 0.06) / 0.14) ** 2)
        V_m[:, 2] += 0.012 * (sz - 1.0) * belly * np.sign(V_m[:, 2])
        j_m = joint_pos.copy()
        j_m[:, 0] *= sx
        j_m[:, 1] *= sy
        j_m[:, 2] *= sz

        rotvecs = np.zeros((len(joint_names), 3), dtype=np.float64)
        for jn, (rx, ry, rz) in sp["angles_deg"].items():
            rotvecs[jmap[jn]] = np.deg2rad([rx, ry, rz])
        V_posed = lbs_pose_body(V_m, j_m, parents, W, rotvecs)

        V_scan, F_scan = _retessellate_and_noise(
            V_posed,
            Q_rest,
            noise_rel=sp["noise_rel"],
            rot_euler_deg=sp["rot_euler_deg"],
            scale=sp["scale"],
            trans=sp["trans"],
            seed=sp["seed"],
            fymesher_bin=fymesher_bin,
        )
        out_obj = out_dir / f"{sp['id']}.obj"
        write_obj_polygons(
            out_obj,
            V_scan,
            F_scan,
            header=f"FYM-T1 {sp['desc']} (derived from MakeHuman CC0, re-tessellated)",
        )
        records.append({
            "id": sp["id"],
            "synthetic": True,
            "path": str(out_obj),
            "verts": len(V_scan),
            "tris": len(F_scan),
            "desc": sp["desc"],
        })
    (out_dir / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FYM-T1 open quad templates and synthetic body test meshes.")
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--raw-dir", type=Path, default=tmp / "templates_raw")
    ap.add_argument("--out-dir", type=Path, default=tmp / "templates")
    ap.add_argument("--synth-dir", type=Path, default=tmp / "synthetic_bodies")
    ap.add_argument("--fymesher-bin", type=Path, default=tmp / "fymesher")
    args = ap.parse_args()

    ict_dir, mh_path = _ensure_downloads(args.raw_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    head_meta = _build_head_template(ict_dir, args.out_dir)
    body_meta = _build_body_template(mh_path, args.out_dir)
    fbin = args.fymesher_bin if args.fymesher_bin.is_file() else None
    synth_meta = build_synthetic_bodies(args.out_dir / "body_makehuman.npz", args.synth_dir, fymesher_bin=fbin)

    summary = {"head": head_meta, "body": body_meta, "synthetic_bodies": synth_meta, "used_voxel_retess": fbin is not None}
    (args.out_dir / "templates_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
