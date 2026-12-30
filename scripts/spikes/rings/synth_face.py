"""Procedural synthetic schematic face with exact analytical ground-truth landmarks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from common import make_mesh_data, save_obj_tri


def _smooth_bump(d: np.ndarray, radius: float, power: float = 2.0) -> np.ndarray:
    u = np.clip(d / radius, 0.0, 1.0)
    # C2 compactly supported radial bump
    w = (1.0 - u ** power)
    return np.where(u < 1.0, w ** 3, 0.0)


def build_synthetic_face(subdivisions: int = 5) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a watertight genus-0 schematic head (ellipsoid + 2 eye sockets + mouth slit + nose + 2 ears).

    Returns (V, F, gt_info) where gt_info holds exact surface coordinates, types, and radii in both
    world and normalized (bbox-diagonal) frames.
    """
    ico = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    U = np.asarray(ico.vertices, dtype=np.float64)
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    F = np.asarray(ico.faces, dtype=np.int64)

    # Base head ellipsoid: slightly taller in Y, narrower in X, gentle chin taper
    rx, ry, rz = 0.80, 1.04, 0.88
    P = np.column_stack([U[:, 0] * rx, U[:, 1] * ry, U[:, 2] * rz])
    # Subtle jaw/chin taper on lower half
    jaw = np.clip(-U[:, 1], 0.0, 1.0)
    P[:, 0] *= (1.0 - 0.16 * (jaw ** 1.6))
    P[:, 2] *= (1.0 - 0.06 * (jaw ** 2.0))

    # Outward base directions on unit sphere
    def unit_dir(x: float, y: float, z: float) -> np.ndarray:
        v = np.array([x, y, z], dtype=np.float64)
        return v / np.linalg.norm(v)

    d_eye_L = unit_dir(-0.34, 0.20, 0.92)
    d_eye_R = unit_dir(+0.34, 0.20, 0.92)
    d_mouth = unit_dir(0.00, -0.35, 0.935)
    d_nose = unit_dir(0.00, -0.05, 0.998)
    d_ear_L = unit_dir(-0.985, 0.03, -0.15)
    d_ear_R = unit_dir(+0.985, 0.03, -0.15)

    # Angular distances on unit sphere
    ang_eye_L = np.arccos(np.clip(U @ d_eye_L, -1.0, 1.0))
    ang_eye_R = np.arccos(np.clip(U @ d_eye_R, -1.0, 1.0))
    ang_ear_L = np.arccos(np.clip(U @ d_ear_L, -1.0, 1.0))
    ang_ear_R = np.arccos(np.clip(U @ d_ear_R, -1.0, 1.0))

    # 1. Eye sockets: deep smooth orbital depressions + gentle brow/orbital rim
    eye_rad = 0.24
    eye_depth = 0.21
    disp_eye_L = -eye_depth * _smooth_bump(ang_eye_L, eye_rad, 2.0)
    disp_eye_R = -eye_depth * _smooth_bump(ang_eye_R, eye_rad, 2.0)
    # Subtle orbital rim ring around each eye
    rim_L = 0.025 * np.exp(-((ang_eye_L - 0.22) / 0.06) ** 2)
    rim_R = 0.025 * np.exp(-((ang_eye_R - 0.22) / 0.06) ** 2)
    P += (disp_eye_L + rim_L)[:, None] * d_eye_L[None, :]
    P += (disp_eye_R + rim_R)[:, None] * d_eye_R[None, :]

    # 2. Mouth slit: anisotropic horizontal concavity + soft lip rim
    # Project onto local tangent frame at d_mouth
    t_x = np.array([1.0, 0.0, 0.0])
    t_y = np.cross(d_mouth, t_x)
    t_y /= np.linalg.norm(t_y)
    # Only on front hemisphere
    front = np.clip(U @ d_mouth, 0.0, 1.0)
    du = (U @ t_x)
    dv = (U @ t_y)
    mouth_ellip = np.sqrt((du / 0.30) ** 2 + (dv / 0.13) ** 2)
    mouth_mask = (front > 0.3).astype(np.float64)
    disp_mouth = -0.19 * _smooth_bump(mouth_ellip, 1.0, 2.0) * mouth_mask
    lip_rim = 0.035 * np.exp(-((mouth_ellip - 0.95) / 0.25) ** 2) * mouth_mask
    P += (disp_mouth + lip_rim)[:, None] * d_mouth[None, :]

    # 3. Nose bridge & tip protrusion
    du_n = U @ np.array([1.0, 0.0, 0.0])
    dv_n = U[:, 1] - (-0.05)
    # Tapered vertical bridge (narrower at top, wider/higher at tip)
    nose_front = (U[:, 2] > 0.4).astype(np.float64)
    nose_ellip = np.sqrt((du_n / 0.14) ** 2 + ((dv_n - 0.05) / 0.22) ** 2)
    tip_weight = np.clip(1.0 - (dv_n + 0.06) / 0.32, 0.25, 1.15)
    disp_nose = 0.23 * _smooth_bump(nose_ellip, 1.0, 2.0) * tip_weight * nose_front
    P += disp_nose[:, None] * d_nose[None, :]

    # 4. Protruding ears (elongated vertically, slightly swept back)
    def ear_disp(d_ear: np.ndarray, sign_x: float) -> np.ndarray:
        side = (U @ d_ear > 0.3).astype(np.float64)
        # Local coords on side of head: y vertical, z front-back
        dy_e = (U[:, 1] - d_ear[1]) / 0.25
        dz_e = (U[:, 2] - d_ear[2]) / 0.16
        r_e = np.sqrt(dy_e ** 2 + dz_e ** 2)
        out_dir = unit_dir(sign_x * 0.94, 0.05, -0.32)
        # Cupped ear: strong outward protrusion + slight front hollow
        bump = 0.28 * _smooth_bump(r_e, 1.0, 2.0) * side
        return bump[:, None] * out_dir[None, :]

    P += ear_disp(d_ear_L, -1.0)
    P += ear_disp(d_ear_R, +1.0)

    # Compute exact GT landmark positions on the generated mesh (nearest vertices to analytical rays)
    md = make_mesh_data(P, F)
    lm_specs = [
        ("eye_L", "socket", d_eye_L, 0.075, "eye_R"),
        ("eye_R", "socket", d_eye_R, 0.075, "eye_L"),
        ("mouth", "socket", d_mouth, 0.085, None),
        ("nose", "protrusion", unit_dir(0.0, -0.07, 0.997), 0.055, None),
        ("ear_L", "protrusion", d_ear_L, 0.070, "ear_R"),
        ("ear_R", "protrusion", d_ear_R, 0.070, "ear_L"),
    ]
    landmarks = []
    for name, kind, dvec, r_rel, pair in lm_specs:
        v_idx = int(np.argmax(U @ dvec))
        landmarks.append({
            "name": name,
            "kind": kind,
            "pos_world": md.V[v_idx].tolist(),
            "pos_norm": md.Vn[v_idx].tolist(),
            "radius_norm": r_rel,
            "paired_with": pair,
            "vertex_index": v_idx,
        })

    gt_info = {
        "model": "synth_face",
        "subdivisions": subdivisions,
        "vertices": len(md.V),
        "faces": len(md.F),
        "diag": md.diag,
        "center": md.center.tolist(),
        "symmetry_plane": {"normal": [1.0, 0.0, 0.0], "offset": 0.0},
        "landmarks": landmarks,
    }
    return md.V, md.F, gt_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic schematic face + analytical GT JSON.")
    ap.add_argument("--out-obj", type=Path, required=True)
    ap.add_argument("--out-gt", type=Path, required=True)
    ap.add_argument("--subdivisions", type=int, default=5)
    args = ap.parse_args()

    V, F, gt = build_synthetic_face(subdivisions=args.subdivisions)
    save_obj_tri(args.out_obj, V, F)
    args.out_gt.parent.mkdir(parents=True, exist_ok=True)
    args.out_gt.write_text(json.dumps(gt, indent=2))
    print(f"Wrote {args.out_obj} (V={len(V)}, F={len(F)}) and {args.out_gt} ({len(gt['landmarks'])} GT landmarks)")


if __name__ == "__main__":
    main()
