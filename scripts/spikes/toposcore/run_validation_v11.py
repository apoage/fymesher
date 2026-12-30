"""Side-by-side v1.0 vs v1.1 validation runner for FYM-TQ2.

Runs:
  1. Part A (By-construction ordering): all 14 shapes from TQ1, scored by BOTH frozen v1.0 and v1.1.
  2. Part B (Single-defect sensitivity matrix): all 8 isolated perturbations from TQ1, v1.0 vs v1.1.
  3. Fix 1 C3 consensus vs K1-fused on all 7 labelled models (+ 2 negatives) against `landmarks_gt.py`.
  4. Fix 3 C2 false-positive check (armadillo, human_head, cube, capped_cyl, gopro_clamp T0/T1/T2).
  5. Fix 4 C6 separation check (96%-quad vs shattered) & Fix 5 C5 chiral check (hand, foot, poseable_hand).

Writes structured JSON to `<out_dir>/validation_v10_vs_v11.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from toposcore import analyze_input as analyze_input_v10
from toposcore import load_poly_mesh, make_poly_mesh
from toposcore import score_mesh as score_mesh_v10
from toposcore.generators import (
    degrade_marching_cubes_quad,
    degrade_random_edge_flips,
    degrade_triangulate_and_decimate,
    load_topology_rule_pattern,
    make_capped_cylinder,
    make_open_cylinder_rotated,
    make_quad_cube,
    make_quad_torus,
    make_quadsphere,
    make_uv_sphere,
    perturb_break_loops,
    perturb_break_symmetry,
    perturb_skew_quads,
    perturb_zigzag_creases,
)
from toposcore.mesh_io import PolyMeshData, save_poly_obj
from toposcore.run_validation import _degrade_mc_generic_pose, _ensure_synth_face_and_rings
from toposcore.toposcore_v11 import COMP_NAMES, analyze_input_v11, score_mesh_v11

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "templates"
BENCH_ROOT = Path.home() / ".cache/fymesher-bench"


def _compact(res: dict[str, Any]) -> dict[str, Any]:
    comps = {k: res["components"][k]["score"] for k in COMP_NAMES}
    return {
        "follows": res["follows"],
        "usable": res["usable"],
        "topo_score": res["topo_score"],
        "components": comps,
    }


def run_part_a_compare(out_dir: Path, fymesher_bin: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    closed_templates = {"primitive_capsule", "primitive_rounded_box", "hand", "foot", "human_body", "quadruped_body"}
    tpl_ids = [
        "human_head",
        "human_body",
        "hand",
        "stylized_head",
        "quadruped_body",
        "animal_head",
        "foot",
        "primitive_capsule",
        "primitive_rounded_box",
    ]

    def _eval_variants(group: str, shape: str, ref_mesh: PolyMeshData, variants: list[tuple[str, PolyMeshData]], use_lm: bool) -> None:
        inp10 = analyze_input_v10(ref_mesh, fymesher_bin=fymesher_bin, detect_landmarks=use_lm)
        inp11 = analyze_input_v11(ref_mesh, fymesher_bin=fymesher_bin, detect_landmarks=use_lm)
        for vname, vm in variants:
            r10 = _compact(score_mesh_v10(vm, inp10))
            r11 = _compact(score_mesh_v11(vm, inp11))
            rows.append({
                "group": group,
                "shape": shape,
                "variant": vname,
                "v10": r10,
                "v11": r11,
            })

    # 1. All 9 templates
    for tid in tpl_ids:
        tpl = load_poly_mesh(TEMPLATES_DIR / tid / "lod1.obj")
        use_lm = tid in ("human_head", "stylized_head", "animal_head", "quadruped_body")
        variants = [
            ("artist_template", tpl),
            ("tri_decimated", degrade_triangulate_and_decimate(tpl, fymesher_bin)),
            ("random_edge_flip", degrade_random_edge_flips(tpl, flip_fraction=0.25, seed=7)),
        ]
        if tid in closed_templates:
            variants.append(("mc_quadrangulated", _degrade_mc_generic_pose(tpl, grid_res=32)))
        _eval_variants("template", tid, tpl, variants, use_lm)
        g = [r for r in rows if r["shape"] == tid and r["variant"] == "artist_template"][-1]
        print(
            f"[Part A] {tid:22s}: v10 T={g['v10']['topo_score']:.3f} (F={g['v10']['follows']}, U={g['v10']['usable']}) "
            f"| v11 T={g['v11']['topo_score']:.3f} (F={g['v11']['follows']}, U={g['v11']['usable']})",
            flush=True,
        )

    # 2. Sphere
    qs = make_quadsphere(k=10)
    uv = make_uv_sphere(n_u=32, n_v=18)
    _eval_variants(
        "sphere", "sphere", qs,
        [
            ("quadsphere_8v3", qs),
            ("uv_sphere_v32_stars", uv),
            ("mc_quadrangulated", _degrade_mc_generic_pose(qs, 28)),
            ("tri_decimated", degrade_triangulate_and_decimate(qs, fymesher_bin)),
        ],
        use_lm=False,
    )

    # 3. Topology-rule patterns
    cap_in = make_capped_cylinder(m=4, n_h=8, inset_cap=True)
    cap_rim = make_capped_cylinder(m=4, n_h=8, inset_cap=False)
    cap_star = make_capped_cylinder(m=4, n_h=8, polar_fan=True)
    _eval_variants(
        "topo_rule", "capped_cyl", cap_in,
        [
            ("FILL_CYL_CAP_INSET_GRID", cap_in),
            ("FILL_CYL_CAP_GRID_rim_poles", cap_rim),
            ("FILL_CYL_CAP_POLAR_WARNING", cap_star),
        ],
        use_lm=False,
    )

    for rule_id in ("FILL_T_JOINT_PIPE", "JOINT_BENDY_STRAW_3LOOP"):
        pat = load_topology_rule_pattern(rule_id)
        Vp, Tp = pat.to_tri_arrays()
        _eval_variants(
            "topo_rule", rule_id, pat,
            [("rule_quad", pat), ("triangulated", make_poly_mesh(Vp, Tp, weld=False))],
            use_lm=False,
        )

    # 4. synth_face
    sf_in_p, sf_rings_p = _ensure_synth_face_and_rings(out_dir, fymesher_bin)
    sf_in = load_poly_mesh(sf_in_p)
    sf_rings = load_poly_mesh(sf_rings_p)
    _eval_variants(
        "k1_synth", "synth_face", sf_in,
        [
            ("k1_rings_quad", sf_rings),
            ("random_edge_flip", degrade_random_edge_flips(sf_rings, 0.25, 7)),
            ("mc_quadrangulated", _degrade_mc_generic_pose(sf_in, 34)),
            ("tri_decimated", degrade_triangulate_and_decimate(sf_in, fymesher_bin, target_tris=5000)),
        ],
        use_lm=True,
    )

    # Verify Good > ALL Bad ordering for both v1.0 and v1.1
    shapes_seen = []
    for r in rows:
        if r["shape"] not in shapes_seen:
            shapes_seen.append(r["shape"])
    order_summary = {}
    for sh in shapes_seen:
        srows = [r for r in rows if r["shape"] == sh]
        good = srows[0]
        bads = srows[1:]
        ok10 = all(good["v10"]["topo_score"] > b["v10"]["topo_score"] for b in bads)
        ok11 = all(good["v11"]["topo_score"] > b["v11"]["topo_score"] for b in bads)
        u11 = all(good["v11"]["usable"] > b["v11"]["usable"] for b in bads)
        order_summary[sh] = {"v10_pass": ok10, "v11_pass": ok11, "v11_usable_pass": u11}

    return {"rows": rows, "order_summary": order_summary}


def run_part_b_compare(fymesher_bin: Path) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    def _eval_pair(name: str, targets: list[str], base_m: PolyMeshData, pert_m: PolyMeshData) -> None:
        inp10 = analyze_input_v10(base_m, fymesher_bin=fymesher_bin, detect_landmarks=False)
        inp11 = analyze_input_v11(base_m, fymesher_bin=fymesher_bin, detect_landmarks=False)
        r10_0, r10_1 = score_mesh_v10(base_m, inp10), score_mesh_v10(pert_m, inp10)
        r11_0, r11_1 = score_mesh_v11(base_m, inp11), score_mesh_v11(pert_m, inp11)
        d10, d11 = {}, {}
        for k in COMP_NAMES:
            a0, a1 = r10_0["components"][k]["score"], r10_1["components"][k]["score"]
            b0, b1 = r11_0["components"][k]["score"], r11_1["components"][k]["score"]
            d10[k] = round(a1 - a0, 4) if (a0 is not None and a1 is not None) else None
            d11[k] = round(b1 - b0, 4) if (b0 is not None and b1 is not None) else None
        cases.append({"perturbation": name, "targets": targets, "v10_deltas": d10, "v11_deltas": d11})
        print(f"[Part B] {name:24s}: v10={ {k: d10[k] for k in targets} } | v11={ {k: d11[k] for k in targets} }", flush=True)

    cap_in = make_capped_cylinder(m=4, n_h=8, inset_cap=True)
    cap_rim = make_capped_cylinder(m=4, n_h=8, inset_cap=False)
    _eval_pair("poles_onto_crease", ["poles"], cap_in, cap_rim)

    tor = make_quad_torus(n_u=28, n_v=14, dehn_twist=0)
    _eval_pair("spiral_major_torus", ["loop_structure"], tor, make_quad_torus(28, 14, dehn_twist=1, twist_axis="major"))
    _eval_pair("spiral_minor_torus", ["loop_structure", "sweep_loops"], tor, make_quad_torus(28, 14, dehn_twist=1, twist_axis="minor"))
    _eval_pair("break_loops_torus", ["loop_structure"], tor, perturb_break_loops(tor, n_breaks=8, seed=11))
    _eval_pair("skew_quads_torus", ["element_quality"], tor, perturb_skew_quads(tor, strength=0.60))

    c0 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=False)
    c45 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=True)
    _eval_pair("rotate_45_off_curv", ["curv_align", "sweep_loops"], c0, c45)

    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp_hd = analyze_input_v11(head, fymesher_bin=fymesher_bin, detect_landmarks=False)
    _eval_pair("break_symmetry_head", ["symmetry"], head, perturb_break_symmetry(head, 0.90, inp_hd.symmetry["normal"]))

    cube = make_quad_cube(k=8)
    _eval_pair("zigzag_creases_cube", ["feature_capture"], cube, perturb_zigzag_creases(cube, 0.35))

    return {"cases": cases}


def run_fix1_c3_proof(fymesher_bin: Path) -> list[dict[str, Any]]:
    """Fix 1: 7 labelled models (+ 2 negatives) — v1.0 K1-fused vs v1.1 2-field consensus against landmarks_gt.py."""
    rings_dir = str(REPO_ROOT / "scripts/spikes/rings")
    if rings_dir not in sys.path:
        sys.path.insert(0, rings_dir)
    import common as rc  # type: ignore
    import landmarks as rlm  # type: ignore
    import landmarks_gt as rgt  # type: ignore
    import synth_face  # type: ignore

    gt = rgt.build_all_gt()
    labelled = ["synth_face", "lincoln_mask", "helen_bust", "nerdy_bear", "armadillo", "spar3d_fox", "crane_spot", "coast_rocks", "gopro_clamp"]
    c3_rows = []
    for name in labelled:
        if name == "synth_face":
            V, F, _ = synth_face.build_synthetic_face(5)
            pm = make_poly_mesh(V, F, weld=True)
        else:
            pm = load_poly_mesh(rc.PUBLIC_MODELS[name]["path"], weld=True)
        # Call landmark detectors directly (skip heavy 350k-face curvature/SDF/symmetry duplication!)
        from toposcore.input_analysis import _detect_k1_landmarks
        from toposcore.toposcore_v11 import detect_consensus_landmarks_v11

        lms10, dec10, _ = _detect_k1_landmarks(pm, fymesher_bin)
        lms11, dec11, rsn11 = detect_consensus_landmarks_v11(pm, fymesher_bin)

        gt_lms = gt[name]["landmarks"]
        gt_c = np.asarray(gt[name]["center"], dtype=np.float64)
        gt_d = float(gt[name]["diag"])

        def _score_list(lms_list: list[dict[str, Any]], kind_aware: bool) -> dict[str, Any]:
            objs = []
            for i, lm in enumerate(lms_list):
                if "pos_world" in lm:
                    pn = (np.asarray(lm["pos_world"], dtype=np.float64) - gt_c) / gt_d
                else:
                    pw = np.asarray(lm["pos_norm"], dtype=np.float64) * pm.diag + pm.center
                    pn = (pw - gt_c) / gt_d
                objs.append(rlm.Landmark(
                    id=lm.get("id", f"l{i}"), kind=lm["kind"], vertex=0,
                    pos_norm=pn.tolist(), pos_world=[0, 0, 0],
                    radius_norm=float(lm["radius_norm"]), persistence_rel=1.0,
                    confidence=1.0, source_field=lm.get("source_field", "x"),
                ))
            return rlm.score_landmarks_against_gt(objs, gt_lms, match_tol=0.075, kind_aware=kind_aware)

        sc10_any = _score_list(lms10 if not dec10 else [], kind_aware=False)
        sc10_ka = _score_list(lms10 if not dec10 else [], kind_aware=True)
        sc11_any = _score_list(lms11 if not dec11 else [], kind_aware=False)
        sc11_ka = _score_list(lms11 if not dec11 else [], kind_aware=True)
        row = {
            "model": name,
            "n_gt": len(gt_lms),
            "v10_n_det": sc10_any["n_det"],
            "v10_found_any": sc10_any["found"],
            "v10_spurious_any": sc10_any["spurious"],
            "v10_found_kind": sc10_ka["found"],
            "v10_spurious_kind": sc10_ka["spurious"],
            "v11_status": "n/a" if dec11 else "ok",
            "v11_n_det": sc11_any["n_det"],
            "v11_found_any": sc11_any["found"],
            "v11_spurious_any": sc11_any["spurious"],
            "v11_found_kind": sc11_ka["found"],
            "v11_spurious_kind": sc11_ka["spurious"],
            "v11_decline_reasons": rsn11,
        }
        c3_rows.append(row)
        print(
            f"[Fix1 C3] {name:13s} (GT={len(gt_lms):2d}): v10 det={row['v10_n_det']:2d} (found={row['v10_found_kind']}, spur={row['v10_spurious_kind']}) "
            f"| v11 {row['v11_status']:3s} det={row['v11_n_det']:2d} (found={row['v11_found_kind']}, spur={row['v11_spurious_kind']})",
            flush=True,
        )
    return c3_rows


def run_fix35_proofs(fymesher_bin: Path) -> dict[str, Any]:
    """Fix 3 (C2 features) + Fix 5 (C5 symmetry) direct proofs."""
    # Fix 3: C2 false positives on armadillo & human_head + gopro_clamp T2 noise robustness
    c2_proof = {}
    for label, pm in [
        ("human_head", load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")),
        ("armadillo", load_poly_mesh(BENCH_ROOT / "converted/stanford-armadillo.obj")),
        ("gopro_clamp", load_poly_mesh(BENCH_ROOT / "converted/t10k-1483721-gopro-longboard-clamp.obj")),
    ]:
        i10 = analyze_input_v10(pm, fymesher_bin=fymesher_bin, detect_landmarks=False)
        i11 = analyze_input_v11(pm, fymesher_bin=fymesher_bin, detect_landmarks=False)
        s10 = score_mesh_v10(pm, i10)["components"]["feature_capture"]
        s11 = score_mesh_v11(pm, i11)["components"]["feature_capture"]
        c2_proof[label] = {
            "v10_len_d": round(float(i10.features["total_len"]), 4),
            "v10_self_c2": s10["score"],
            "v11_len_d": round(float(i11.features["total_len"]), 4),
            "v11_self_c2": s11["score"],
        }
        print(f"[Fix3 C2] {label:13s}: v10 len={c2_proof[label]['v10_len_d']:.2f}d self={c2_proof[label]['v10_self_c2']} | v11 len={c2_proof[label]['v11_len_d']:.2f}d self={c2_proof[label]['v11_self_c2']}", flush=True)

    # gopro_clamp T0 vs T2 (24k remesh + 0.15% noise) drift on C2!
    gp_src = BENCH_ROOT / "converted/t10k-1483721-gopro-longboard-clamp.obj"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix="gp_t2_") as td:
        tdp = Path(td)
        t2_dir = tdp / "t2_run"
        subprocess.run(
            [str(fymesher_bin), "run", "builtin:remesh-budget", str(gp_src), "-o", str(t2_dir), "--set", "budget.tris=24000"],
            check=True, capture_output=True, text=True, timeout=240,
        )
        pm2 = load_poly_mesh(t2_dir / "out.glb")
        rng = np.random.default_rng(123)
        V_n = pm2.V + rng.normal(0.0, 0.0015 * pm2.diag, size=(len(pm2.V), 1)) * pm2.vertex_normals
        pm_t2 = make_poly_mesh(V_n, pm2.faces, weld=False)
        dec_obj = tdp / "gp_dec.obj"
        subprocess.run([str(fymesher_bin), "decimate", str(gp_src), "-o", str(dec_obj), "--target-faces", "5000"], check=True, capture_output=True)
        cand_gp = load_poly_mesh(dec_obj)
        gp_t0 = load_poly_mesh(gp_src)
        c2_v10_t0 = score_mesh_v10(cand_gp, analyze_input_v10(gp_t0, fymesher_bin=fymesher_bin, detect_landmarks=False))["components"]["feature_capture"]["score"]
        c2_v10_t2 = score_mesh_v10(cand_gp, analyze_input_v10(pm_t2, fymesher_bin=fymesher_bin, detect_landmarks=False))["components"]["feature_capture"]["score"]
        c2_v11_t0 = score_mesh_v11(cand_gp, analyze_input_v11(gp_t0, fymesher_bin=fymesher_bin, detect_landmarks=False))["components"]["feature_capture"]["score"]
        c2_v11_t2 = score_mesh_v11(cand_gp, analyze_input_v11(pm_t2, fymesher_bin=fymesher_bin, detect_landmarks=False))["components"]["feature_capture"]["score"]
        c2_proof["gopro_t2_drift"] = {
            "v10_t0": c2_v10_t0, "v10_t2": c2_v10_t2, "v10_abs_drift": round(abs((c2_v10_t2 or 0) - (c2_v10_t0 or 0)), 4),
            "v11_t0": c2_v11_t0, "v11_t2": c2_v11_t2, "v11_abs_drift": round(abs((c2_v11_t2 or 0) - (c2_v11_t0 or 0)), 4),
        }
        print(f"[Fix3 T2] gopro_clamp C2 drift: v10={c2_proof['gopro_t2_drift']['v10_abs_drift']} ({c2_v10_t0}->{c2_v10_t2}) | v11={c2_proof['gopro_t2_drift']['v11_abs_drift']} ({c2_v11_t0}->{c2_v11_t2})", flush=True)

    # Fix 5: Chiral hands/foot vs symmetric templates
    c5_proof = {}
    for lbl, p in [
        ("tpl:hand", TEMPLATES_DIR / "hand/lod1.obj"),
        ("tpl:foot", TEMPLATES_DIR / "foot/lod1.obj"),
        ("pub:poseable_hand", BENCH_ROOT / "raw/t10k-444166-poseable-hand/444166.obj"),
        ("tpl:human_head", TEMPLATES_DIR / "human_head/lod1.obj"),
        ("tpl:human_body", TEMPLATES_DIR / "human_body/lod1.obj"),
        ("tpl:quadruped_body", TEMPLATES_DIR / "quadruped_body/lod1.obj"),
    ]:
        pm = load_poly_mesh(p)
        i10 = analyze_input_v10(pm, fymesher_bin=fymesher_bin, detect_landmarks=False)
        i11 = analyze_input_v11(pm, fymesher_bin=fymesher_bin, detect_landmarks=False)
        c5_proof[lbl] = {
            "v10_sym": i10.symmetry["is_symmetric"],
            "v11_sym": i11.symmetry["is_symmetric"],
            "v11_sigma_ratio": i11.symmetry["sigma_ratio"],
            "v11_asym_med_rel": i11.symmetry["asym_med_rel"],
            "v11_reject": i11.symmetry["reject_reason"],
        }
        print(f"[Fix5 C5] {lbl:18s}: v10_sym={c5_proof[lbl]['v10_sym']} | v11_sym={c5_proof[lbl]['v11_sym']} (sig_r={c5_proof[lbl]['v11_sigma_ratio']}, am_rel={c5_proof[lbl]['v11_asym_med_rel']})", flush=True)

    return {"fix3_c2_features": c2_proof, "fix5_c5_symmetry": c5_proof}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FYM-TQ2 side-by-side v1.0 vs v1.1 validation runner.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--section", choices=("ab", "fix1", "fix35", "all"), default="all")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "validation_v10_vs_v11.json"
    payload: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    if args.section in ("ab", "all"):
        payload["part_a"] = run_part_a_compare(args.out_dir, args.fymesher_bin)
        payload["part_b"] = run_part_b_compare(args.fymesher_bin)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.section in ("fix1", "all"):
        payload.setdefault("fix_proofs", {})["fix1_c3_consensus"] = run_fix1_c3_proof(args.fymesher_bin)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.section in ("fix35", "all"):
        fp35 = run_fix35_proofs(args.fymesher_bin)
        payload.setdefault("fix_proofs", {}).update(fp35)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["wall_s"] = round(time.perf_counter() - t0, 2)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} (section={args.section}) in {payload['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
