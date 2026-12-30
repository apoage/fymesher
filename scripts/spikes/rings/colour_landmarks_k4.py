"""FYM-K4 Step 5: Opt-in consensus colour landmarks from texture (imports scripts/spikes/uv/ read-only).

For textured models with smooth/painted features (closed eyes, painted eyes/pupils, nose tips,
painted mouths), combines:
  1. Compact colour regions from `scripts/spikes/uv/texture_landmarks.py` (`analyze_texture_signal`), and
  2. Persistent local CIE L*a*b* dark-spot / high-Delta-E extrema on the surface (catching compact
     painted eyes & noses that region-merging may absorb).

Filters strictly to **symmetry-consensus** candidates (bilaterally paired across K1's symmetry plane
Pi, OR strictly midline on Pi with strong perceptual contrast >= 22 Delta-E), deduplicates against
existing geometric landmarks, and returns new `Landmark` entries to merge into K4's layout when opted in.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

RINGS_DIR = Path(__file__).resolve().parent
UV_DIR = RINGS_DIR.parent / "uv"
for _p in (str(RINGS_DIR), str(UV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import MeshData, build_positive_laplacian, heat_diffuse, vertex_adjacency_list
from landmarks import Landmark, extract_persistent_extrema, pair_landmarks_across_symmetry
from mesh_io import load_rich_mesh
from texture_landmarks import analyze_texture_signal, sample_surface_lab
from uv_common import build_edge_topology


def extract_consensus_colour_landmarks(
    md: MeshData,
    raw_mesh_path: str | Path | None,
    sym: dict[str, Any],
    existing_landmarks: list[Landmark],
    *,
    min_dedup_dist: float = 0.055,
    max_add: int = 4,
) -> dict[str, Any]:
    """Extract opt-in symmetry-consensus colour landmarks from `raw_mesh_path`'s baseColor texture.

    Never alters `existing_landmarks`; returns added colour landmarks + merged list + diagnostics.
    """
    if raw_mesh_path is None or not Path(raw_mesh_path).exists():
        return {
            "used": False,
            "reason": "no_raw_mesh_path",
            "added_landmarks": [],
            "merged_landmarks": list(existing_landmarks),
            "stats": {},
        }

    rm = load_rich_mesh(raw_mesh_path)
    if not rm.has_texture:
        return {
            "used": False,
            "reason": "mesh_has_no_texture",
            "added_landmarks": [],
            "merged_landmarks": list(existing_landmarks),
            "stats": {"has_texture": False},
        }

    # 1. Run UV spike's texture landmark analyzer directly on the textured RichMesh
    topo = build_edge_topology(rm.F)
    tex_sig = analyze_texture_signal(rm, topo)
    _, _, rm_v_lab = sample_surface_lab(rm)

    # Transfer CIE Lab onto working mesh `md` via exact closest-point transfer
    rm_tree = cKDTree(rm.V)
    _, nn_rm = rm_tree.query(md.V, k=1)
    v_lab = rm_v_lab[nn_rm]  # (N_md, 3)

    # 2. Compute smooth local Lab background and perceptual local contrast fields on `md`
    L_psd, M = build_positive_laplacian(md.Vn, md.F)
    lab_bg = np.column_stack([heat_diffuse(L_psd, M, v_lab[:, c], sigma=0.055) for c in range(3)])
    lab_fine = np.column_stack([heat_diffuse(L_psd, M, v_lab[:, c], sigma=0.012) for c in range(3)])

    # Dark-spot contrast (positive where locally much darker than surrounding skin/fur: painted eyes, nose, mouth!)
    dark_contrast = np.maximum(lab_bg[:, 0] - lab_fine[:, 0], 0.0)
    # Full CIE Lab colour salience (catches bright/saturated painted spots too)
    chroma_contrast = np.linalg.norm(lab_fine - lab_bg, axis=1)

    nbrs = vertex_adjacency_list(md.F, len(md.Vn))
    v_area = np.zeros(len(md.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(v_area, md.F[:, k], md.FA / 3.0)

    raw_cands: list[Landmark] = []
    md_tree = cKDTree(md.Vn)

    # Source A: UV spike `color_landmarks` (compact color-only Felzenszwalb regions)
    for clm in tex_sig.get("color_landmarks", []):
        if not clm.get("is_color_only", False):
            continue
        pw = np.asarray(clm["pos_world"], dtype=np.float64)
        pn = (pw - md.center) / max(md.diag, 1e-12)
        _, vi = md_tree.query(pn, k=1)
        vi = int(vi)
        de = float(clm.get("delta_e", 0.0))
        rad = float(np.clip(clm.get("radius_norm", 0.035), 0.022, 0.065))
        if de < 14.0 or rad > 0.065:
            continue
        raw_cands.append(Landmark(
            id=f"col_reg_{len(raw_cands)}",
            kind="socket",
            vertex=vi,
            pos_norm=md.Vn[vi].tolist(),
            pos_world=md.V[vi].tolist(),
            radius_norm=rad,
            persistence_rel=min(1.0, de / 35.0),
            confidence=min(1.0, 0.55 + 0.012 * de),
            source_field="colour(uv_seg)",
        ))

    # Source B: Persistent local dark-spot Lab extrema (catches small dark painted eyes/noses/lips!)
    dark_ext = extract_persistent_extrema(
        dark_contrast, nbrs, md.Vn, v_area,
        mode="max", min_pers_rel=0.22, min_sep=0.055, max_keep=10,
    )
    for c in dark_ext:
        vi = int(c["vertex"])
        dL = float(dark_contrast[vi])
        if dL < 16.0:
            continue
        p = md.Vn[vi]
        if any(float(np.linalg.norm(p - np.asarray(ex.pos_norm))) < 0.048 for ex in raw_cands):
            continue
        raw_cands.append(Landmark(
            id=f"col_dark_{len(raw_cands)}",
            kind="socket",
            vertex=vi,
            pos_norm=md.Vn[vi].tolist(),
            pos_world=md.V[vi].tolist(),
            radius_norm=float(np.clip(c["radius_norm"], 0.024, 0.055)),
            persistence_rel=float(c["persistence_rel"]),
            confidence=min(1.0, 0.50 + 0.012 * dL),
            source_field="colour(lab_dark)",
        ))

    # Source C: Persistent general Lab chroma-contrast extrema (for bright painted eyes/markings)
    col_ext = extract_persistent_extrema(
        chroma_contrast, nbrs, md.Vn, v_area,
        mode="max", min_pers_rel=0.28, min_sep=0.060, max_keep=8,
    )
    for c in col_ext:
        vi = int(c["vertex"])
        de = float(chroma_contrast[vi])
        if de < 22.0:
            continue
        p = md.Vn[vi]
        if any(float(np.linalg.norm(p - np.asarray(ex.pos_norm))) < 0.052 for ex in raw_cands):
            continue
        raw_cands.append(Landmark(
            id=f"col_lab_{len(raw_cands)}",
            kind="socket",
            vertex=vi,
            pos_norm=md.Vn[vi].tolist(),
            pos_world=md.V[vi].tolist(),
            radius_norm=float(np.clip(c["radius_norm"], 0.024, 0.055)),
            persistence_rel=float(c["persistence_rel"]),
            confidence=min(1.0, 0.48 + 0.010 * de),
            source_field="colour(lab_de)",
        ))

    # 3. Symmetry-consensus filter: keep ONLY paired colour landmarks or high-contrast midline landmarks
    #    that are NOT already covered by an existing geometric landmark!
    raw_cands = pair_landmarks_across_symmetry(raw_cands, sym, midline_tol=0.028, pair_tol=0.085)

    def _near_existing(pos_n: np.ndarray) -> bool:
        return any(
            float(np.linalg.norm(pos_n - np.asarray(lm.pos_norm, dtype=np.float64))) < min_dedup_dist
            for lm in existing_landmarks
        )

    by_id = {c.id: c for c in raw_cands}
    seen: set[str] = set()
    units: list[tuple[float, list[Landmark]]] = []
    for c in raw_cands:
        if c.id in seen:
            continue
        if c.symmetry_role == "paired" and c.paired_with and c.paired_with in by_id:
            o = by_id[c.paired_with]
            seen.add(c.id); seen.add(o.id)
            if _near_existing(np.asarray(c.pos_norm)) or _near_existing(np.asarray(o.pos_norm)):
                continue
            sc = 1.5 * (c.confidence + o.confidence) + (c.persistence_rel + o.persistence_rel)
            units.append((sc, [c, o]))
        elif c.symmetry_role == "midline" and c.confidence >= 0.72:
            seen.add(c.id)
            if _near_existing(np.asarray(c.pos_norm)):
                continue
            units.append((c.confidence + c.persistence_rel, [c]))

    units.sort(key=lambda x: x[0], reverse=True)
    added: list[Landmark] = []
    for _, grp in units:
        if len(added) + len(grp) <= max_add:
            added.extend(grp)

    # Re-index merged list cleanly and refresh symmetry pairing
    merged = [Landmark(**{k: v for k, v in lm.__dict__.items()}) for lm in existing_landmarks]
    for idx, clm in enumerate(added):
        clm.id = f"C{idx}_col"
        merged.append(clm)
    merged = pair_landmarks_across_symmetry(merged, sym, midline_tol=0.026, pair_tol=0.085)

    return {
        "used": True,
        "added_landmarks": added,
        "merged_landmarks": merged,
        "stats": {
            "has_texture": True,
            "n_uv_color_landmarks": len(tex_sig.get("color_landmarks", [])),
            "n_raw_candidates": len(raw_cands),
            "n_added_consensus": len(added),
            "added_ids": [a.id for a in added],
            "added_sources": [a.source_field for a in added],
            "added_roles": [a.symmetry_role for a in added],
            "added_pos_norm": [np.round(a.pos_norm, 3).tolist() for a in added],
        },
    }
