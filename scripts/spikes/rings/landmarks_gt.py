"""Pre-run modeller-labelled ground-truth topology landmarks for all 9 test models.

IMPORTANT METHODOLOGICAL NOTE:
All annotations below were authored from visual inspection of the input meshes BEFORE
implementing or running any automated landmark detector. Each entry specifies the
anatomical feature a character modeller would surround with concentric edge rings
(eye sockets, mouth, nose/snout, ears, horns, limb/tail bases), using front-view
normalized coordinates snapped onto the actual mesh surface.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from common import PUBLIC_MODELS, load_clean_mesh
from synth_face import build_synthetic_face


# Format per annotation:
# (name, kind ['socket'|'protrusion'], approx_norm_xyz, side_axis, side_sign, radius_norm, paired_with)
# When snapping onto the mesh, we filter vertices in a front/local cone along side_axis*side_sign
# (if side_axis is not None) and snap to the closest vertex in the orthogonal 2D plane (or full 3D).
PRE_RUN_LABELS: dict[str, list[tuple[str, str, tuple[float, float, float], int | None, float, float, str | None]]] = {
    "lincoln_mask": [
        ("eye_L", "socket", (-0.072, 0.052, 0.16), 2, +1.0, 0.055, "eye_R"),
        ("eye_R", "socket", (+0.072, 0.052, 0.16), 2, +1.0, 0.055, "eye_L"),
        ("nose", "protrusion", (0.000, 0.012, 0.28), 2, +1.0, 0.050, None),
        ("mouth", "socket", (0.000, -0.092, 0.25), 2, +1.0, 0.065, None),
        ("ear_L", "protrusion", (-0.235, -0.105, -0.05), 0, -1.0, 0.060, "ear_R"),
        ("ear_R", "protrusion", (+0.235, -0.105, -0.05), 0, +1.0, 0.060, "ear_L"),
    ],
    "helen_bust": [
        ("eye_L", "socket", (-0.092, 0.300, 0.15), 2, +1.0, 0.032, "eye_R"),
        ("eye_R", "socket", (-0.004, 0.304, 0.15), 2, +1.0, 0.032, "eye_L"),
        ("nose", "protrusion", (-0.050, 0.255, 0.21), 2, +1.0, 0.028, None),
        ("mouth", "socket", (-0.045, 0.198, 0.17), 2, +1.0, 0.040, None),
    ],
    "nerdy_bear": [
        ("ear_L", "protrusion", (-0.115, 0.320, -0.02), 1, +1.0, 0.065, "ear_R"),
        ("ear_R", "protrusion", (+0.145, 0.320, -0.02), 1, +1.0, 0.065, "ear_L"),
        ("eye_L", "socket", (-0.065, 0.185, -0.15), 2, -1.0, 0.050, "eye_R"),
        ("eye_R", "socket", (+0.090, 0.185, -0.15), 2, -1.0, 0.050, "eye_L"),
        ("snout", "protrusion", (+0.015, 0.115, -0.21), 2, -1.0, 0.055, None),
        ("mouth", "socket", (+0.015, 0.060, -0.15), 2, -1.0, 0.045, None),
        ("foot_L", "protrusion", (-0.180, -0.340, -0.08), 1, -1.0, 0.060, "foot_R"),
        ("foot_R", "protrusion", (+0.190, -0.340, -0.08), 1, -1.0, 0.060, "foot_L"),
    ],
    "armadillo": [
        ("ear_L", "protrusion", (-0.072, 0.315, -0.08), 1, +1.0, 0.045, "ear_R"),
        ("ear_R", "protrusion", (+0.072, 0.315, -0.08), 1, +1.0, 0.045, "ear_L"),
        ("eye_L", "socket", (-0.032, 0.215, -0.14), 2, -1.0, 0.025, "eye_R"),
        ("eye_R", "socket", (+0.032, 0.215, -0.14), 2, -1.0, 0.025, "eye_L"),
        ("snout", "protrusion", (0.000, 0.175, -0.19), 2, -1.0, 0.035, None),
        ("mouth", "socket", (0.000, 0.150, -0.16), 2, -1.0, 0.028, None),
        ("hand_L", "protrusion", (-0.255, 0.215, -0.20), 0, -1.0, 0.065, "hand_R"),
        ("hand_R", "protrusion", (+0.255, 0.215, -0.20), 0, +1.0, 0.065, "hand_L"),
        ("foot_L", "protrusion", (-0.145, -0.315, -0.03), 1, -1.0, 0.065, "foot_R"),
        ("foot_R", "protrusion", (+0.145, -0.315, -0.03), 1, -1.0, 0.065, "foot_L"),
        ("tail", "protrusion", (0.000, -0.110, +0.23), 2, +1.0, 0.045, None),
    ],
    "spar3d_fox": [
        ("ear_L", "protrusion", (-0.045, 0.345, -0.05), 1, +1.0, 0.065, "ear_R"),
        ("ear_R", "protrusion", (+0.230, 0.345, -0.05), 1, +1.0, 0.065, "ear_L"),
        ("eye_L", "socket", (+0.025, 0.195, -0.11), 2, -1.0, 0.040, "eye_R"),
        ("eye_R", "socket", (+0.165, 0.195, -0.11), 2, -1.0, 0.040, "eye_L"),
        ("snout", "protrusion", (+0.095, 0.100, -0.19), 2, -1.0, 0.055, None),
        ("paw_L", "protrusion", (+0.035, -0.340, -0.13), 1, -1.0, 0.045, "paw_R"),
        ("paw_R", "protrusion", (+0.155, -0.340, -0.13), 1, -1.0, 0.045, "paw_L"),
        ("tail", "protrusion", (-0.265, -0.300, 0.10), 0, -1.0, 0.075, None),
    ],
    "crane_spot": [
        ("horn_L", "protrusion", (-0.068, 0.315, -0.18), 1, +1.0, 0.035, "horn_R"),
        ("horn_R", "protrusion", (+0.068, 0.315, -0.18), 1, +1.0, 0.035, "horn_L"),
        ("ear_L", "protrusion", (-0.155, 0.235, -0.17), 0, -1.0, 0.045, "ear_R"),
        ("ear_R", "protrusion", (+0.155, 0.235, -0.17), 0, +1.0, 0.045, "ear_L"),
        ("snout", "protrusion", (0.000, 0.065, -0.33), 2, -1.0, 0.085, None),
        ("leg_FL", "protrusion", (-0.090, -0.310, -0.07), 1, -1.0, 0.050, "leg_FR"),
        ("leg_FR", "protrusion", (+0.090, -0.310, -0.07), 1, -1.0, 0.050, "leg_FL"),
        ("leg_BL", "protrusion", (-0.090, -0.310, +0.23), 1, -1.0, 0.050, "leg_BR"),
        ("leg_BR", "protrusion", (+0.090, -0.310, +0.23), 1, -1.0, 0.050, "leg_BL"),
        ("tail", "protrusion", (0.000, -0.020, +0.32), 2, +1.0, 0.035, None),
    ],
    "coast_rocks": [],
    "gopro_clamp": [],
}


def snap_label_to_surface(
    Vn: np.ndarray,
    approx_xyz: tuple[float, float, float],
    side_axis: int | None,
    side_sign: float,
) -> int:
    """Snap a pre-run visual annotation to the nearest visible surface vertex."""
    p = np.asarray(approx_xyz, dtype=np.float64)
    if side_axis is not None:
        # Prefer vertices within a 2D window in the other two axes, maximizing depth along side_axis*side_sign
        other = [i for i in range(3) if i != side_axis]
        d2 = np.linalg.norm(Vn[:, other] - p[other], axis=1)
        cand = np.where(d2 < 0.035)[0]
        if len(cand) > 0:
            # Among candidates near the 2D projection, pick the one closest in 3D weighted toward side_sign
            d3 = np.linalg.norm(Vn[cand] - p, axis=1) - 0.35 * side_sign * (Vn[cand, side_axis] - p[side_axis])
            return int(cand[int(np.argmin(d3))])
    return int(np.argmin(np.linalg.norm(Vn - p, axis=1)))


def build_all_gt(synth_obj_path: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1. Synthetic face (analytical GT)
    V_s, F_s, gt_s = build_synthetic_face(subdivisions=5)
    out["synth_face"] = gt_s

    # 2. Public models
    for name, meta in PUBLIC_MODELS.items():
        if name == "synth_face":
            continue
        md = load_clean_mesh(meta["path"], keep_largest_component=True)
        lms = []
        for lm_name, kind, xyz, s_ax, s_sgn, r_norm, pair in PRE_RUN_LABELS[name]:
            vi = snap_label_to_surface(md.Vn, xyz, s_ax, s_sgn)
            lms.append({
                "name": lm_name,
                "kind": kind,
                "pos_world": md.V[vi].tolist(),
                "pos_norm": md.Vn[vi].tolist(),
                "radius_norm": r_norm,
                "paired_with": pair,
                "vertex_index": vi,
            })
        out[name] = {
            "model": name,
            "role": meta["role"],
            "expect_accept": meta["expect_accept"],
            "vertices": len(md.V),
            "faces": len(md.F),
            "diag": md.diag,
            "center": md.center.tolist(),
            "landmarks": lms,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and optionally verify pre-run ground-truth landmarks.")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--verify-png", type=Path, default=None)
    args = ap.parse_args()

    gt = build_all_gt()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(gt, indent=2))
    for k, v in gt.items():
        print(f"{k:14s}: {len(v['landmarks']):2d} GT landmarks ({[l['name'] for l in v['landmarks']]})")

    if args.verify_png is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pos_models = ["synth_face", "lincoln_mask", "helen_bust", "nerdy_bear", "armadillo", "spar3d_fox", "crane_spot"]
        fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=120)
        for ax, name in zip(axes.flat, pos_models):
            if name == "synth_face":
                V, F, _ = build_synthetic_face(5)
                from common import make_mesh_data
                md = make_mesh_data(V, F)
                view_sgn = +1
            else:
                md = load_clean_mesh(PUBLIC_MODELS[name]["path"], keep_largest_component=True)
                view_sgn = +1 if name in ("lincoln_mask", "helen_bust") else -1
            step = max(1, len(md.F) // 45000)
            Fs = md.F[::step]
            fc = md.Vn[Fs].mean(axis=1)
            fn = md.FN[::step]
            order = np.argsort(view_sgn * fc[:, 2])
            ldir = np.array([0.2, 0.3, view_sgn], dtype=np.float64)
            ldir /= np.linalg.norm(ldir)
            shade = np.clip(0.12 + 0.88 * np.abs(fn[order] @ ldir), 0, 1)
            ax.scatter(fc[order, 0], fc[order, 1], c=shade, cmap="gray", s=1.0, linewidths=0, rasterized=True)
            for lm in gt[name]["landmarks"]:
                p = lm["pos_norm"]
                col = "#00d4ff" if lm["kind"] == "socket" else "#ff5522"
                ax.scatter([p[0]], [p[1]], c=col, s=55, edgecolors="black", linewidths=0.8, zorder=5)
                ax.text(p[0] + 0.012, p[1] + 0.012, lm["name"], fontsize=7, color="yellow",
                        bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"), zorder=6)
            ax.set_aspect("equal")
            ax.set_xlim(-0.36, 0.36)
            ax.set_ylim(-0.42, 0.44)
            ax.set_title(f"{name} ({len(gt[name]['landmarks'])} GT)", fontsize=9)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0.1, 0.5, "Blue = socket\nOrange = protrusion\nPre-run modeller GT", fontsize=12)
        plt.tight_layout()
        args.verify_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.verify_png, dpi=120)
        plt.close(fig)
        print(f"Saved GT verification plot: {args.verify_png}")


if __name__ == "__main__":
    main()
