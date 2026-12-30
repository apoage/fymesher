"""Standalone ring-landmarks topology solver CLI (Part B full pipeline: detect -> rings -> layout -> quad mesh)."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import load_clean_mesh, save_obj_poly
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from mesher import emit_ring_landmark_quad_mesh
from rings_layout import build_global_harmonic_layout, build_local_rings_and_spokes
from scalar_fields import compute_all_scalar_fields


def solve_ring_landmarks(
    input_path: str | Path,
    fymesher_bin: str | Path,
    budget_tris: int = 5000,
    out_obj: Path | None = None,
    work_dir: Path | None = None,
    force_accept: bool = False,
) -> dict[str, Any]:
    """Run full FYM-K1 pipeline on a single mesh. Returns complete structured report + optional geometry."""
    t0 = time.time()
    own_tmp = None
    if work_dir is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="rings_arm_")
        work_dir = Path(own_tmp.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    md = load_clean_mesh(input_path, keep_largest_component=True)
    fields = compute_all_scalar_fields(md, fymesher_bin, work_dir, tag=Path(input_path).stem)
    sym = detect_bilateral_symmetry(md)
    gate_metrics = compute_organic_gate_metrics(md)
    per_field = extract_landmarks_per_field(md, fields, sym)
    fused_lms = per_field["fused"]
    accepted, decline_reasons = evaluate_decline_gate(gate_metrics, sym, fused_lms)

    report: dict[str, Any] = {
        "input": str(input_path),
        "vertices_in": len(md.V),
        "faces_in": len(md.F),
        "diag": md.diag,
        "center": md.center.tolist(),
        "budget_tris": budget_tris,
        "accepted": bool(accepted),
        "decline_reasons": decline_reasons,
        "gate_metrics": gate_metrics,
        "symmetry": sym,
        "sdf_miss_rate": round(float(fields["sdf"]["miss_rate"]), 4),
        "vis_source": fields["vis_ao"]["source"],
        "geo_method": fields["geo_centroid"]["method"],
        "per_field_landmarks": {
            fn: [lm.to_public_dict() for lm in lms] for fn, lms in per_field.items()
        },
        "landmarks": [lm.to_public_dict() for lm in fused_lms],
    }

    if not accepted and not force_accept:
        report["wall_s"] = round(time.time() - t0, 3)
        if own_tmp is not None:
            own_tmp.cleanup()
        return {"report": report, "md": md, "local": None, "layout": None, "mesh": None}

    # Steps 2 & 3: Local rings + spokes, Global harmonic field + Morse-Smale merge tree
    local = build_local_rings_and_spokes(md, fields["L_psd"], fused_lms)
    layout = build_global_harmonic_layout(md, fields["L_psd"], fused_lms)

    # Step 4: Budget-controlled all-quad mesh emission
    mesh_out = emit_ring_landmark_quad_mesh(md, fused_lms, layout, budget_tris=budget_tris)

    if out_obj is not None:
        save_obj_poly(out_obj, mesh_out["V_world"], mesh_out["quads"])

    # Compute bilateral mirror asymmetry of emitted quad mesh vertices across detected symmetry plane
    from scipy.spatial import cKDTree
    V_n = mesh_out["V_norm"]
    n_sym = np.asarray(sym["normal"], dtype=np.float64)
    d_sym = float(sym["offset"])
    signed = V_n @ n_sym - d_sym
    V_ref = V_n - 2.0 * signed[:, None] * n_sym[None, :]
    d_sym_q, _ = cKDTree(V_n).query(V_ref, k=1)

    report["encirclement"] = local["encirclement"]
    report["layout_summary"] = {
        "n_landmarks": len(fused_lms),
        "n_saddles": len(layout["saddles"]),
        "is_open_sink": bool(layout["is_open_sink"]),
        "saddles": layout["saddles"],
        "layout_sym_med_norm": round(float(np.median(d_sym_q)), 5),
        "layout_sym_p90_norm": round(float(np.percentile(d_sym_q, 90.0)), 5),
    }
    report["mesh_metrics"] = {
        k: v for k, v in mesh_out["metrics"].items()
        if k not in ("pole_positions", "pole_valences")
    }
    report["saddle_pole_count"] = len(mesh_out["saddle_pole_indices"])
    report["out_obj"] = str(out_obj) if out_obj is not None else None
    report["wall_s"] = round(time.time() - t0, 3)

    if own_tmp is not None:
        own_tmp.cleanup()
    return {"report": report, "md": md, "local": local, "layout": layout, "mesh": mesh_out}


def main() -> None:
    ap = argparse.ArgumentParser(description="FYM-K1 Ring-Landmarks standalone solver.")
    ap.add_argument("input", type=Path)
    ap.add_argument("--budget", type=int, default=5000, help="Triangle-equivalent budget (1 quad = 2 tris)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output quad OBJ path (not written if declined)")
    ap.add_argument("--report", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    args = ap.parse_args()

    res = solve_ring_landmarks(
        input_path=args.input,
        fymesher_bin=args.fymesher_bin,
        budget_tris=args.budget,
        out_obj=args.out,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(res["report"], indent=2))
    rep = res["report"]
    if rep["accepted"]:
        mm = rep["mesh_metrics"]
        print(
            f"ACCEPT {args.input.name}: K={len(rep['landmarks'])} sad={rep['layout_summary']['n_saddles']} "
            f"Q={mm['quads']} SJ={mm['sj_mean']:.3f} irr={mm['irregular_interior']}({mm['irregular_share']*100:.1f}%) "
            f"wall={rep['wall_s']:.2f}s -> {args.out}"
        )
    else:
        print(f"DECLINE {args.input.name}: {rep['decline_reasons']} wall={rep['wall_s']:.2f}s")


if __name__ == "__main__":
    main()
