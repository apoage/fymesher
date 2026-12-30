"""Convert FYM-K1 detected landmarks, harmonic rings, spokes, and symmetry plane into fymesher guides JSON (v1).

Schema reference: crates/fymesher-core/src/guides.rs & docs/API.md §3 (version: 1, deny_unknown_fields).
All emitted coordinates are in the input mesh's world units and frame.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from common import MeshData, load_clean_mesh
from landmarks import (
    Landmark,
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from rings_layout import (
    build_global_harmonic_layout,
    build_local_rings_and_spokes,
    resample_closed_loop,
)
from scalar_fields import compute_all_scalar_fields


# Priority tiers (higher integer = kept longer by guided.rs::released_at and imprinted earlier).
# Innermost rings (r0) sit in [410..509]; r1 in [310..409]; r2 in [210..309]; r3 in [110..209]; soft rings at 0.
_TIER_BASE_R0: dict[tuple[str, str], int] = {
    ("socket", "paired"): 500,      # eyes / paired orbital sockets (highest priority)
    ("socket", "midline"): 480,     # mouth / midline sockets
    ("protrusion", "paired"): 460,  # ears / horns / paired limb bases
    ("protrusion", "midline"): 440, # nose / snout / tail
    ("socket", "unpaired"): 420,
    ("protrusion", "unpaired"): 410,
}

_RING_LEVELS = (0.85, 0.62, 0.40, 0.20)


def _norm_to_world(pts_norm: np.ndarray, md: MeshData) -> np.ndarray:
    return np.asarray(pts_norm, dtype=np.float64) * md.diag + md.center[None, :]


def _polyline_length(pts: np.ndarray, closed: bool) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    total = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if closed and len(pts) >= 3:
        total += float(np.linalg.norm(pts[0] - pts[-1]))
    return total


def _resample_open_polyline(pts: np.ndarray, min_pts: int = 4, max_pts: int = 24, step_norm: float = 0.012) -> np.ndarray:
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seglens > 1e-12])
    pts_c = pts[keep]
    if len(pts_c) < 2:
        return np.asarray(pts[:2], dtype=np.float64)
    diffs = np.diff(pts_c, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-12:
        return pts_c[:2]
    n_out = int(np.clip(round(total / max(step_norm, 1e-6)) + 1, min_pts, max_pts))
    targets = np.linspace(0.0, total, n_out)
    out = np.zeros((n_out, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(targets, cum, pts_c[:, k])
    return out


def _symmetry_to_axis_aligned(sym: dict[str, Any], md: MeshData) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Map K1's arbitrary plane (n · Vn = d_norm) to Guides v1 axis-aligned symmetry {axis, offset, tolerance}."""
    n = np.asarray(sym["normal"], dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-12:
        return None, {"tilt_deg": 90.0, "emitted": False, "reason": "degenerate_normal"}
    n = n / n_len
    d_norm = float(sym["offset"])
    # World plane: n · V_world = d_norm * diag + n · center
    d_world = d_norm * md.diag + float(np.dot(n, md.center))

    ax_idx = int(np.argmax(np.abs(n)))
    axis_name = ("x", "y", "z")[ax_idx]
    cos_tilt = float(np.clip(abs(n[ax_idx]), 0.0, 1.0))
    tilt_deg = math.degrees(math.acos(cos_tilt))

    # Intersection of the detected plane with the line through md.center along axis `ax_idx`:
    # p_norm[ax_idx] = d_norm / n[ax_idx], other coords = 0 -> p_world[ax_idx] = center[ax_idx] + d_norm * diag / n[ax_idx]
    offset_world = float(md.center[ax_idx] + (d_norm * md.diag) / n[ax_idx])
    tol_world = float(1e-3 * md.diag)

    sym_meta = {
        "detected_normal": [round(float(x), 6) for x in n],
        "detected_offset_norm": round(d_norm, 6),
        "detected_offset_world": round(d_world, 6),
        "asym_med_norm": round(float(sym.get("asym_med", 0.0)), 6),
        "axis_aligned_axis": axis_name,
        "axis_aligned_offset_world": round(offset_world, 6),
        "tilt_deg": round(tilt_deg, 3),
        "emitted": tilt_deg <= 15.0,
    }
    if tilt_deg > 15.0:
        sym_meta["reason"] = f"tilt_{tilt_deg:.1f}deg_gt_15"
        return None, sym_meta
    sym_block = {
        "axis": axis_name,
        "offset": round(offset_world, 8),
        "tolerance": round(tol_world, 8),
    }
    return sym_block, sym_meta


def _landmark_priorities(landmarks: list[Landmark]) -> dict[str, int]:
    """Assign deterministic anatomical priority for each landmark's innermost ring (r0).

    Bilateral pairs receive the EXACT same priority so lock-share release treats partners coherently.
    Higher integer = higher priority (kept longer by guided.rs::released_at).
    """
    by_id = {lm.id: lm for lm in landmarks}
    # Group into bilateral pair units or singletons for shared sub-ranking
    units: list[tuple[tuple[str, str], float, list[Landmark]]] = []
    seen: set[str] = set()
    for lm in landmarks:
        if lm.id in seen:
            continue
        tier = (lm.kind, lm.symmetry_role)
        if lm.paired_with and lm.paired_with in by_id and by_id[lm.paired_with].id not in seen:
            partner = by_id[lm.paired_with]
            seen.add(lm.id)
            seen.add(partner.id)
            score = 0.5 * (lm.persistence_rel + partner.persistence_rel) + 0.5 * (lm.confidence + partner.confidence)
            units.append((tier, score, [lm, partner]))
        else:
            seen.add(lm.id)
            score = lm.persistence_rel + lm.confidence
            units.append((tier, score, [lm]))

    # Rank units within each tier descending by score -> sub-rank in [0..9]
    by_tier: dict[tuple[str, str], list[tuple[float, list[Landmark]]]] = {}
    for tier, score, grp in units:
        by_tier.setdefault(tier, []).append((score, grp))

    out: dict[str, int] = {}
    for tier, items in by_tier.items():
        base = _TIER_BASE_R0.get(tier, 100)
        items.sort(key=lambda x: (-x[0], x[1][0].id))
        n = len(items)
        for rank_idx, (_, grp) in enumerate(items):
            sub = max(0, min(9, (n - 1 - rank_idx))) if n <= 10 else max(0, 9 - int(9 * rank_idx / max(n - 1, 1)))
            for lm in grp:
                out[lm.id] = int(base + sub)
    return out


def build_guides_from_k1(
    md: MeshData,
    sym: dict[str, Any],
    landmarks: list[Landmark],
    local: dict[str, Any],
    layout: dict[str, Any] | None = None,
    *,
    model_name: str = "mesh",
    exact_rings_per_landmark: int = 2,
    soft_rings_per_landmark: int = 1,
    spokes_per_landmark: int = 4,
    include_symmetry: bool = True,
    include_poles: bool = False,
    include_density: bool = False,
    density_scale: float = 0.55,
    emit_exact_as_feature_strokes: bool = False,
    keep_at_lod: int | None = None,
    min_ring_sep_norm: float = 0.012,
    spoke_weight: float = 1.0,
) -> dict[str, Any]:
    """Build a valid fymesher Guides v1 dict from K1 landmarks, local rings/spokes, and symmetry."""
    r0_prios = _landmark_priorities(landmarks)
    local_rings: dict[str, list[np.ndarray]] = local["local_rings"]
    local_spokes: dict[str, list[np.ndarray]] = local["local_spokes"]

    # Collect r0 point clouds per landmark for collision detection against other landmarks' outer rings
    r0_trees: dict[str, cKDTree] = {}
    for lm in landmarks:
        rlist = local_rings.get(lm.id, [])
        if rlist and len(rlist[0]) >= 3:
            r0_trees[lm.id] = cKDTree(rlist[0])

    # Build loop entries (and optionally feature strokes if requested for knob-search ablation)
    loop_entries: list[tuple[int, int, str, dict[str, Any], dict[str, Any]]] = []
    # tuple: (sort_exact_first, -priority, id, guide_obj, meta_obj)
    stroke_entries: list[dict[str, Any]] = []
    ring_meta_list: list[dict[str, Any]] = []

    max_rings = max(0, exact_rings_per_landmark + soft_rings_per_landmark)
    for lm in landmarks:
        rlist = local_rings.get(lm.id, [])
        if not rlist:
            continue
        p0 = r0_prios[lm.id]
        role_tag = {"paired": "pair", "midline": "mid", "unpaired": "unp"}.get(lm.symmetry_role, "unp")

        for r_idx, pts_norm in enumerate(rlist[:max_rings]):
            if len(pts_norm) < 3:
                continue
            perim_norm = _polyline_length(pts_norm, closed=True)
            if perim_norm < 1e-3:
                continue

            # Uniform arc-length resampling in normalized coords (smooth tangents, compact JSON)
            n_samp = int(np.clip(round(perim_norm / 0.008), 16, 48))
            pts_res_norm = resample_closed_loop(pts_norm, n_samp)
            pts_world = _norm_to_world(pts_res_norm, md)

            want_exact = r_idx < exact_rings_per_landmark
            downgraded_overlap = False
            if want_exact and r_idx > 0:
                # Downgrade outer collar ring to soft if it collides with another landmark's innermost ring
                for other_id, tree in r0_trees.items():
                    if other_id == lm.id:
                        continue
                    d_other, _ = tree.query(pts_res_norm, k=1)
                    if float(np.min(d_other)) < min_ring_sep_norm:
                        want_exact = False
                        downgraded_overlap = True
                        break

            keep_str = "exact" if want_exact else "soft"
            if want_exact:
                prio = p0 - 100 * r_idx
            else:
                prio = max(0, (p0 // 10) - 10 * r_idx)

            lid = f"{lm.id}_{role_tag}_r{r_idx}"
            meta_rec = {
                "id": lid,
                "landmark_id": lm.id,
                "landmark_kind": lm.kind,
                "symmetry_role": lm.symmetry_role,
                "paired_with": lm.paired_with,
                "ring_index": r_idx,
                "harmonic_level": _RING_LEVELS[r_idx] if r_idx < len(_RING_LEVELS) else None,
                "keep": keep_str,
                "priority": prio,
                "perim_norm": round(perim_norm, 5),
                "perim_world": round(perim_norm * md.diag, 6),
                "radius_norm": round(float(lm.radius_norm), 5),
                "downgraded_overlap": downgraded_overlap,
                "emitted_as": "feature_stroke" if (want_exact and emit_exact_as_feature_strokes) else "loop",
            }

            pts_list = [[round(float(x), 7) for x in p] for p in pts_world]
            if want_exact and emit_exact_as_feature_strokes:
                stroke_entries.append({
                    "id": lid,
                    "kind": "feature",
                    "points": pts_list,
                    "closed": True,
                    "weight": 10.0,
                    "source": "auto",
                })
                ring_meta_list.append(meta_rec)
            else:
                loop_obj: dict[str, Any] = {
                    "id": lid,
                    "points": pts_list,
                    "keep": keep_str,
                    "extra_loops": 0,
                    "source": "auto",
                    "priority": prio,
                }
                if want_exact and keep_at_lod is not None:
                    loop_obj["keep_at_lod"] = int(keep_at_lod)
                loop_entries.append((0 if want_exact else 1, -prio, lid, loop_obj, meta_rec))

        # Radial spokes as flow strokes (orthogonal to concentric rings -> consistent 4-RoSy cross-field)
        if spokes_per_landmark > 0:
            sps = local_spokes.get(lm.id, [])
            if sps:
                step_sp = max(1, len(sps) // spokes_per_landmark)
                chosen = sps[::step_sp][:spokes_per_landmark]
                for s_idx, sp_norm in enumerate(chosen):
                    if len(sp_norm) < 2:
                        continue
                    sp_len = _polyline_length(sp_norm, closed=False)
                    if sp_len < 0.006:
                        continue
                    sp_res = _resample_open_polyline(sp_norm, min_pts=4, max_pts=20, step_norm=0.012)
                    sp_world = _norm_to_world(sp_res, md)
                    stroke_entries.append({
                        "id": f"{lm.id}_{role_tag}_sp{s_idx}",
                        "kind": "flow",
                        "points": [[round(float(x), 7) for x in p] for p in sp_world],
                        "closed": False,
                        "weight": float(spoke_weight),
                        "source": "auto",
                    })

    # Sort loops: exact first, highest priority first (both released_at & imprint respect priority order)
    loop_entries.sort(key=lambda x: (x[0], x[1], x[2]))
    loops_out = [x[3] for x in loop_entries]
    ring_meta_list = [x[4] for x in loop_entries] + ring_meta_list

    # Poles from global harmonic Morse saddles (optional; valence 5 E-poles)
    poles_out: list[dict[str, Any]] = []
    if include_poles and layout is not None:
        for sd in layout.get("saddles", []):
            pw = sd.get("pos_world")
            if pw is None and sd.get("pos_norm") is not None:
                pw = (np.asarray(sd["pos_norm"], dtype=np.float64) * md.diag + md.center).tolist()
            if pw is not None:
                poles_out.append({
                    "position": [round(float(x), 7) for x in pw],
                    "valence": 5,
                    "source": "auto",
                })

    # Optional local density refinement spheres around landmarks (smaller quad edge around eyes/mouth/ears)
    density_out: list[dict[str, Any]] = []
    if include_density:
        for lm in landmarks:
            r_w = float(max(0.025, 1.35 * lm.radius_norm) * md.diag)
            f_w = float(0.8 * r_w)
            density_out.append({
                "id": f"dens_{lm.id}",
                "shape": "sphere",
                "center": [round(float(x), 7) for x in lm.pos_world],
                "radius": round(r_w, 7),
                "scale": round(float(density_scale), 4),
                "falloff": round(f_w, 7),
                "source": "auto",
            })

    sym_block, sym_meta = _symmetry_to_axis_aligned(sym, md)

    guides: dict[str, Any] = {
        "version": 1,
        "strokes": stroke_entries,
        "loops": loops_out,
        "density": density_out,
        "poles": poles_out,
        "meta": {
            "generator": "scripts/spikes/rings/rings_to_guides.py",
            "lane": "FYM-K2",
            "model": model_name,
            "mesh_center_world": [round(float(x), 7) for x in md.center],
            "mesh_diag_world": round(float(md.diag), 7),
            "n_landmarks": len(landmarks),
            "n_exact_loops": sum(1 for l in loops_out if l["keep"] == "exact"),
            "n_soft_loops": sum(1 for l in loops_out if l["keep"] == "soft"),
            "n_feature_strokes": sum(1 for s in stroke_entries if s["kind"] == "feature"),
            "n_flow_strokes": sum(1 for s in stroke_entries if s["kind"] == "flow"),
            "symmetry_info": sym_meta,
            "landmarks": [lm.to_public_dict() for lm in landmarks],
            "rings": ring_meta_list,
        },
    }
    if include_symmetry and sym_block is not None:
        guides["symmetry"] = sym_block

    return guides


def validate_guides_cli(fymesher_bin: str | Path, guides_path: str | Path) -> tuple[int, dict[str, Any] | str]:
    """Run `fymesher validate-guides <path>` and return (exit_code, parsed_json_or_stderr)."""
    res = subprocess.run(
        [str(fymesher_bin), "validate-guides", str(guides_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        try:
            return 0, json.loads(res.stdout)
        except json.JSONDecodeError:
            return 0, res.stdout.strip()
    return res.returncode, (res.stderr or res.stdout).strip()


def run_mesh_to_guides(
    input_path: str | Path,
    fymesher_bin: str | Path,
    out_guides: str | Path,
    work_dir: Path,
    *,
    model_name: str | None = None,
    exact_rings: int = 2,
    soft_rings: int = 1,
    spokes: int = 4,
    include_symmetry: bool = True,
    include_poles: bool = False,
    include_density: bool = False,
    density_scale: float = 0.55,
    emit_exact_as_feature_strokes: bool = False,
    min_ring_sep_norm: float = 0.012,
    spoke_weight: float = 1.0,
    force_accept: bool = False,
) -> dict[str, Any]:
    """Full standalone pipeline: mesh -> K1 landmarks + harmonic rings -> guides.json -> validate-guides."""
    input_path = Path(input_path)
    out_guides = Path(out_guides)
    work_dir.mkdir(parents=True, exist_ok=True)
    name = model_name or input_path.stem

    md = load_clean_mesh(input_path, keep_largest_component=True)
    fields = compute_all_scalar_fields(md, fymesher_bin, work_dir, tag=name)
    sym = detect_bilateral_symmetry(md)
    gate_metrics = compute_organic_gate_metrics(md)
    per_field = extract_landmarks_per_field(md, fields, sym)
    fused_lms = per_field["fused"]
    accepted, decline_reasons = evaluate_decline_gate(gate_metrics, sym, fused_lms)

    if not accepted and not force_accept:
        return {
            "model": name,
            "accepted": False,
            "decline_reasons": decline_reasons,
            "guides_path": None,
            "validate_rc": None,
        }

    local = build_local_rings_and_spokes(md, fields["L_psd"], fused_lms)
    layout = build_global_harmonic_layout(md, fields["L_psd"], fused_lms)
    guides = build_guides_from_k1(
        md,
        sym,
        fused_lms,
        local,
        layout,
        model_name=name,
        exact_rings_per_landmark=exact_rings,
        soft_rings_per_landmark=soft_rings,
        spokes_per_landmark=spokes,
        include_symmetry=include_symmetry,
        include_poles=include_poles,
        include_density=include_density,
        density_scale=density_scale,
        emit_exact_as_feature_strokes=emit_exact_as_feature_strokes,
        min_ring_sep_norm=min_ring_sep_norm,
        spoke_weight=spoke_weight,
    )

    out_guides.parent.mkdir(parents=True, exist_ok=True)
    out_guides.write_text(json.dumps(guides, indent=2))
    vrc, vout = validate_guides_cli(fymesher_bin, out_guides)
    return {
        "model": name,
        "accepted": True,
        "decline_reasons": [],
        "guides_path": str(out_guides),
        "validate_rc": vrc,
        "validate_out": vout,
        "md": md,
        "sym": sym,
        "landmarks": fused_lms,
        "local": local,
        "layout": layout,
        "guides": guides,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert K1 ring landmarks into fymesher guides JSON (v1).")
    ap.add_argument("input", type=Path, help="Input triangle mesh (.obj/.glb/.gltf)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output guides.json path")
    ap.add_argument("--fymesher-bin", type=Path, required=True, help="Path to fymesher CLI binary")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for visibility cache")
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument("--exact-rings", type=int, default=2, help="Exact concentric rings per landmark (default 2: r0+r1)")
    ap.add_argument("--soft-rings", type=int, default=1, help="Additional soft concentric rings per landmark (default 1: r2)")
    ap.add_argument("--spokes", type=int, default=4, help="Radial flow-stroke spokes per landmark (default 4)")
    ap.add_argument("--no-symmetry", action="store_true", help="Do not emit symmetry block")
    ap.add_argument("--include-poles", action="store_true", help="Emit valence-5 poles at global Morse saddles")
    ap.add_argument("--include-density", action="store_true", help="Emit density spheres around landmarks")
    ap.add_argument("--density-scale", type=float, default=0.55)
    ap.add_argument("--exact-as-feature-strokes", action="store_true", help="Emit exact rings as closed feature strokes")
    ap.add_argument("--force-accept", action="store_true")
    args = ap.parse_args()

    res = run_mesh_to_guides(
        args.input,
        args.fymesher_bin,
        args.out,
        args.work_dir,
        model_name=args.model_name,
        exact_rings=args.exact_rings,
        soft_rings=args.soft_rings,
        spokes=args.spokes,
        include_symmetry=not args.no_symmetry,
        include_poles=args.include_poles,
        include_density=args.include_density,
        density_scale=args.density_scale,
        emit_exact_as_feature_strokes=args.exact_as_feature_strokes,
        force_accept=args.force_accept,
    )
    if not res["accepted"]:
        print(f"DECLINED {res['model']}: {res['decline_reasons']}", file=sys.stderr)
        raise SystemExit(2)
    if res["validate_rc"] != 0:
        print(f"INVALID GUIDES ({res['validate_rc']}): {res['validate_out']}", file=sys.stderr)
        raise SystemExit(res["validate_rc"])
    meta = res["guides"]["meta"]
    print(
        f"OK {res['model']}: landmarks={meta['n_landmarks']} exact_loops={meta['n_exact_loops']} "
        f"soft_loops={meta['n_soft_loops']} flow_strokes={meta['n_flow_strokes']} "
        f"sym={meta['symmetry_info']['axis_aligned_axis']}@{meta['symmetry_info']['axis_aligned_offset_world']:.4f} "
        f"(tilt={meta['symmetry_info']['tilt_deg']}deg) -> {args.out}"
    )


if __name__ == "__main__":
    main()
