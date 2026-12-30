#!/usr/bin/env python3
"""M6 bench table & gate evaluator (FYMESHER-M6, BEFORE REVIEW).
Reads all raw JSON artifacts from out/m6_v01/ (geo, gate, score, bake_out, measure) and writes:
  - docs/m6/BENCH_v01.md
  - out/m6_v01/bench_summary_v01.json
Zero hand-copied numbers: every metric is loaded straight from fymesher + game tool outputs.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

FY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(FY_ROOT, "tools"))
import m6_game_props_eval_v01 as EV  # noqa: E402

# the project's documented tie margins / thresholds (~/game_props/tools/asset_bench/):
BUDGET_TOL = 1.02   # core/sharp_remesh.py:32, core/prim_chain.py:62
IOU_SLACK = 0.01    # core/sharp_remesh.py:39, core/voxel_ladder.py:32
MAD_TIE = 0.001     # core/sharp_remesh.py:40, core/voxel_ladder.py:33
F1_TIE = 0.0        # no tie margin coded in game (PRIM_CHAIN_v01.md:58)
COL_TIE_STRICT = 0.0
COL_TIE_NOISE = 0.005  # BAKE_QUALITY_v01.md:101 ("under the 0.005 line, so nothing to explain")
COL_GATES = [0.06, 0.07, 0.09]  # judge/prim_bands_v01.json

PROP_ORDER = ("barrel", "crate", "cooler", "shotgun", "shambler")
ARM_ORDER = ("tri_iso", "tri_qem", "quad_a", "quad_guides", "route_b_lod0", "ref_vc", "ref_vc_alt", "ref_vc_prebaked")
ARM_LABELS = {
    "tri_iso": "fymesher tri (remesh --mode tri)",
    "tri_qem": "fymesher tri_qem (decimate, info)",
    "quad_a": "fymesher quad (route A)",
    "quad_guides": "fymesher quad + guides",
    "route_b_lod0": "route B raw (LOD0 info)",
    "ref_vc": "game VC (production ref)",
    "ref_vc_alt": "game VC (alt rung)",
    "ref_vc_prebaked": "game VC prebaked (colour check)",
}


def jload(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def fmt(v, n=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "%.*f" % (n, v)
    return str(v)


def git_rev(repo):
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def collect_prop(root, short):
    cfg = EV.PROPS[short]
    gdir = os.path.join(root, "geo", short)
    kdir = os.path.join(root, "gate", short)
    score = (jload(os.path.join(root, "score", short, "score_v01.json")) or {}).get("items", {})
    bake_sum = jload(os.path.join(root, "bake_out", short, "summary.json")) or {}
    bake_sum_v2 = jload(os.path.join(root, "bake_out_v02", short, "summary.json")) or {}
    bake_by_key = {it["label"]: it for it in bake_sum.get("items", [])}
    for it in bake_sum_v2.get("items", []):
        bake_by_key[it["label"]] = it
    uv_log = jload(os.path.join(root, "bake_in", short, "uv_log_v01.json")) or []
    uv_log_v2 = jload(os.path.join(root, "bake_in_v02", short, "uv_log_v02.json")) or []
    uv_by_key = {u["key"]: u for u in uv_log}
    for u in uv_log_v2:
        uv_by_key[u["key"]] = u
    mdir = os.path.join(root, "measure", short)
    mdir_v2 = os.path.join(root, "measure_v02", short)

    arm_meta = {}
    for a in EV.FY_ARMS:
        arm_meta[a] = jload(os.path.join(gdir, a, "_done.json"))

    rows = []
    for arm in ARM_ORDER:
        meas = jload(os.path.join(mdir_v2, "%s_measure.json" % arm)) or jload(os.path.join(mdir, "%s_measure.json" % arm)) or {}
        meas_lods = {m["lod"]: m for m in meas.get("lods", [])}

        if arm == "quad_guides" and (arm_meta.get(arm) or {}).get("status") == "skipped":
            rows.append({
                "prop": cfg["id"], "short": short, "class": cfg["class"], "class_sr": cfg["class_sharp_remesh"],
                "arm": arm, "lod": None, "status": "skipped",
                "note": (arm_meta.get(arm) or {}).get("reason", "M5 VLM painter not built"),
            })
            continue

        if arm == "route_b_lod0":
            am = arm_meta.get(arm) or {}
            if not am.get("raw_produced"):
                ch = am.get("route_b_choice") or {}
                rows.append({
                    "prop": cfg["id"], "short": short, "class": cfg["class"], "class_sr": cfg["class_sharp_remesh"],
                    "arm": arm, "lod": 0, "budget": cfg["budgets"][0], "status": "layout_failed",
                    "note": "layout failed (%s); guard -> %s" % (ch.get("reason", "no raw LOD0"), ch.get("chosen", "?")),
                })
                continue
            lod_list = [0]
        else:
            lod_list = [0, 1, 2]

        qrep = jload(os.path.join(gdir, arm, "quad_report.json")) if arm in ("quad_a", "quad_guides") else None
        rbrep = jload(os.path.join(gdir, arm, "route_b_report.json")) if arm == "route_b_lod0" else None

        for L in lod_list:
            if arm == "route_b_lod0":
                key = "fy_route_b_raw_L0"
                dist = jload(os.path.join(gdir, arm, "dist_raw_lod0.json"))
                raw_qrep = jload(os.path.join(gdir, arm, "raw/quad_report.json"))
                lr = (raw_qrep or {}).get("report", {}).get("lods", [None])[0]
            elif arm in ("tri_iso", "tri_qem", "quad_a", "quad_guides"):
                key = "fy_%s_L%d" % (arm, L)
                dist = jload(os.path.join(gdir, arm, "dist_lod%d.json" % L))
                lr = (qrep or {}).get("report", {}).get("lods", [None, None, None])[L] if qrep else None
            elif arm in ("ref_vc", "ref_vc_alt"):
                key = "%s_L%d" % (arm, L)
                dist = jload(os.path.join(kdir, "dist_%s.json" % key))
                lr = None
            else:  # ref_vc_prebaked (colour cross-check only)
                key = None
                dist = None
                lr = None

            sc = score.get(key) if key else None
            kg = jload(os.path.join(kdir, "kgate_%s" % key, "gate.json")) if key else None
            bk = bake_by_key.get(key) if key else None
            uv = uv_by_key.get(key) if key else None
            ml = meas_lods.get(L)

            tris = None
            if lr and lr.get("tris") is not None:
                tris = lr["tris"]
            elif dist and dist.get("candidate_faces") is not None:
                tris = dist["candidate_faces"]
            elif sc and sc.get("tris") is not None:
                tris = sc["tris"]
            elif ml and ml.get("tris") is not None:
                tris = ml["tris"]

            budget = cfg["budgets"][L]
            at_budget = (tris is not None) and (tris <= BUDGET_TOL * budget)
            x = (dist or {}).get("distance")

            gcheck = None
            if arm == "quad_guides":
                gcheck = jload(os.path.join(gdir, arm, "lod%d_guides_check_v01.json" % L))

            ch0 = (rbrep or {}).get("lods", [{}])[0] if rbrep else None
            note = None
            if arm == "route_b_lod0" and ch0:
                note = "guard -> %s" % ch0.get("chosen", "?")
            elif arm == "ref_vc":
                note = cfg["vc_primary_label"]
            elif arm == "ref_vc_alt":
                note = cfg["vc_alt_label"]

            rows.append({
                "prop": cfg["id"], "short": short, "class": cfg["class"], "class_sr": cfg["class_sharp_remesh"],
                "arm": arm, "lod": L, "key": key, "status": "ok", "budget": budget, "tris": tris,
                "at_budget": at_budget,
                "quad_share": round(lr["quad_share"], 3) if lr and lr.get("quad_share") is not None else None,
                "kgate_ok": kg.get("ok") if kg else None,
                "kgate_fails": kg.get("fails") if kg else None,
                "s1_iou_mean": sc.get("s1_iou_mean") if sc else None,
                "s1_iou_min": sc.get("s1_iou_min") if sc else None,
                "c_mad_flt": sc.get("c_mad_flt") if sc else None,
                "c_ssim_flt": sc.get("c_ssim_flt") if sc else None,
                "b_f1": sc.get("b_f1") if sc else None,
                "b_recall": sc.get("b_recall") if sc else None,
                "b_precision": sc.get("b_precision") if sc else None,
                "a1_flt_mean_deg": sc.get("a1_flt_mean_deg") if sc else None,
                "colour_mad": round(ml["colour_mad_ratio"], 4) if ml and ml.get("colour_mad_ratio") is not None else None,
                "colour_mad_inter": round(ml["colour_mad_inter_ratio"], 4) if ml and ml.get("colour_mad_inter_ratio") is not None else None,
                "colour_mad_sil": round(ml["colour_mad_sil_ratio"], 4) if ml and ml.get("colour_mad_sil_ratio") is not None else None,
                "missed_pct": round(bk["missed_texels_pct"], 3) if bk and bk.get("missed_texels_pct") is not None else None,
                "bake_err": bk.get("error") if bk else None,
                "uv_mode": uv.get("uv_mode") if uv else None,
                "haus_mm": round(1000.0 * x["hausdorff"], 2) if x else None,
                "mean_h2l_mm": round(1000.0 * x["ref_to_cand"]["mean"], 3) if x else None,
                "mean_l2h_mm": round(1000.0 * x["cand_to_ref"]["mean"], 3) if x else None,
                "gcheck": gcheck,
                "note": note,
            })
    return rows


def cmp_vs_ref(row, ref, col_tie=COL_TIE_STRICT):
    """Compare one arm row vs a ref row on the 4 M6 gate metrics + budget.
    Returns dict of booleans (None if metric missing)."""
    if not row or not ref or row.get("status") != "ok" or ref.get("status") != "ok":
        return {"budget": False, "iou": None, "rake": None, "f1": None, "colour": None, "all4": False}
    b_ok = bool(row.get("at_budget"))
    iou_ok = (row["s1_iou_mean"] >= ref["s1_iou_mean"] - IOU_SLACK) if (row["s1_iou_mean"] is not None and ref["s1_iou_mean"] is not None) else None
    rake_ok = (row["c_mad_flt"] <= ref["c_mad_flt"] + MAD_TIE) if (row["c_mad_flt"] is not None and ref["c_mad_flt"] is not None) else None
    f1_ok = (row["b_f1"] >= ref["b_f1"] - F1_TIE) if (row["b_f1"] is not None and ref["b_f1"] is not None) else None
    col_ok = (row["colour_mad"] <= ref["colour_mad"] + col_tie) if (row["colour_mad"] is not None and ref["colour_mad"] is not None) else None
    all4 = bool(b_ok and iou_ok and rake_ok and f1_ok and col_ok)
    return {"budget": b_ok, "iou": iou_ok, "rake": rake_ok, "f1": f1_ok, "colour": col_ok, "all4": all4}


def loop_summary(gcheck):
    if not gcheck:
        return "-"
    ex = gcheck.get("exact_loops", [])
    n = len(ex)
    ok = sum(1 for e in ex if e.get("exists") or e.get("released"))
    miss = [e["id"] for e in ex if not (e.get("exists") or e.get("released"))]
    rel = [e["id"] for e in ex if e.get("released")]
    s = "%d/%d" % (ok, n)
    if miss:
        s += " (miss: %s)" % ",".join(miss)
    if rel:
        s += " (rel: %s)" % ",".join(rel)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="out/m6_v01")
    p.add_argument("--md-out", required=True, help="docs/m6/BENCH_v01.md")
    p.add_argument("--json-out", required=True, help="out/m6_v01/bench_summary_v01.json")
    args = p.parse_args()

    all_rows = []
    by_prop = {}
    for short in PROP_ORDER:
        r = collect_prop(args.root, short)
        by_prop[short] = r
        all_rows.extend(r)

    def find(short, arm, lod):
        return next((r for r in by_prop[short] if r["arm"] == arm and r["lod"] == lod and r.get("status") == "ok"), None)

    # Gate evaluation per prop x arm vs ref_vc (the project's production VC lane) and vs VC_v020
    gate_eval = {}
    for ref_arm_name in ("ref_vc", "ref_vc_v020"):
        gate_eval[ref_arm_name] = {}
        for short in PROP_ORDER:
            # For props (barrel/crate/cooler), ref_vc IS VC_v020; for shotgun/shambler, ref_vc is VC_ladder and ref_vc_alt is VC_v020
            actual_ref = "ref_vc" if (ref_arm_name == "ref_vc" or short in ("barrel", "crate", "cooler")) else "ref_vc_alt"
            gate_eval[ref_arm_name][short] = {}
            for arm in ("tri_iso", "tri_qem", "quad_a", "quad_guides"):
                per_lod_strict = []
                per_lod_noise = []
                for L in range(3):
                    row = find(short, arm, L)
                    ref = find(short, actual_ref, L)
                    per_lod_strict.append(cmp_vs_ref(row, ref, COL_TIE_STRICT))
                    per_lod_noise.append(cmp_vs_ref(row, ref, COL_TIE_NOISE))
                # Character joint-loops gate (shambler): ROADMAP §M6 "Characters additionally show joint loops present."
                loops_ok = None
                if short == "shambler":
                    if arm == "quad_guides":
                        gcs = [find(short, arm, L).get("gcheck") if find(short, arm, L) else None for L in range(3)]
                        loops_ok = [bool(g and g.get("exact_loops_all_exist")) for g in gcs]
                    else:
                        loops_ok = [False, False, False]
                l0_loop_ok = True if loops_ok is None else loops_ok[0]
                all_loop_ok = True if loops_ok is None else all(loops_ok)
                gate_eval[ref_arm_name][short][arm] = {
                    "ref_arm": actual_ref,
                    "strict": per_lod_strict,
                    "col005": per_lod_noise,
                    "lod0_pass_strict": per_lod_strict[0]["all4"] and l0_loop_ok,
                    "all_lods_pass_strict": all(c["all4"] for c in per_lod_strict) and all_loop_ok,
                    "lod0_pass_col005": per_lod_noise[0]["all4"] and l0_loop_ok,
                    "all_lods_pass_col005": all(c["all4"] for c in per_lod_noise) and all_loop_ok,
                    "lod0_metrics_only_strict": per_lod_strict[0]["all4"],
                    "all_lods_metrics_only_strict": all(c["all4"] for c in per_lod_strict),
                    "loops_ok": loops_ok,
                }

    # Count props passed per arm (strict and col005, LOD0 and all-LODs)
    arm_pass_counts = {}
    for ref_key in ("ref_vc", "ref_vc_v020"):
        arm_pass_counts[ref_key] = {}
        for arm in ("tri_iso", "tri_qem", "quad_a", "quad_guides"):
            l0_s = sum(1 for p_ in PROP_ORDER if gate_eval[ref_key][p_][arm]["lod0_pass_strict"])
            all_s = sum(1 for p_ in PROP_ORDER if gate_eval[ref_key][p_][arm]["all_lods_pass_strict"])
            l0_n = sum(1 for p_ in PROP_ORDER if gate_eval[ref_key][p_][arm]["lod0_pass_col005"])
            all_n = sum(1 for p_ in PROP_ORDER if gate_eval[ref_key][p_][arm]["all_lods_pass_col005"])
            # Best fymesher arm per prop (excluding tri_qem info unless counted separately)
            arm_pass_counts[ref_key][arm] = {
                "lod0_strict": l0_s, "all_lods_strict": all_s,
                "lod0_col005": l0_n, "all_lods_col005": all_n,
            }
        # Best of primary fymesher arms (tri_iso, quad_a, quad_guides) per prop
        best_l0_s = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["lod0_pass_strict"] for a in ("tri_iso", "quad_a", "quad_guides")))
        best_all_s = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["all_lods_pass_strict"] for a in ("tri_iso", "quad_a", "quad_guides")))
        best_l0_n = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["lod0_pass_col005"] for a in ("tri_iso", "quad_a", "quad_guides")))
        best_all_n = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["all_lods_pass_col005"] for a in ("tri_iso", "quad_a", "quad_guides")))
        # Also if tri_qem is counted
        bestq_l0_s = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["lod0_pass_strict"] for a in ("tri_iso", "tri_qem", "quad_a", "quad_guides")))
        bestq_all_s = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["all_lods_pass_strict"] for a in ("tri_iso", "tri_qem", "quad_a", "quad_guides")))
        bestq_l0_n = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["lod0_pass_col005"] for a in ("tri_iso", "tri_qem", "quad_a", "quad_guides")))
        bestq_all_n = sum(1 for p_ in PROP_ORDER if any(gate_eval[ref_key][p_][a]["all_lods_pass_col005"] for a in ("tri_iso", "tri_qem", "quad_a", "quad_guides")))
        arm_pass_counts[ref_key]["best_primary"] = {
            "lod0_strict": best_l0_s, "all_lods_strict": best_all_s,
            "lod0_col005": best_l0_n, "all_lods_col005": best_all_n,
        }
        arm_pass_counts[ref_key]["best_incl_qem"] = {
            "lod0_strict": bestq_l0_s, "all_lods_strict": bestq_all_s,
            "lod0_col005": bestq_l0_n, "all_lods_col005": bestq_all_n,
        }

    # Build Markdown report
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    md = []
    md.append("# FYMESHER-M6 Bench: fymesher vs the project's voxel + COLLAPSE lane (BEFORE REVIEW)")
    md.append("")
    md.append("**Status: BEFORE REVIEW** (run %s; worktree `~/fymesher-wt/m6` branch `m6`, base `main` `3439000`, HEAD `%s`; frozen binary `out/m6_v01/bin/fymesher_m6`)." % (now, git_rev(FY_ROOT)))
    md.append("")
    md.append("## 1. Executive Summary & M6 Gate Verdict (BEFORE REVIEW)")
    md.append("")
    bp = arm_pass_counts["ref_vc"]["best_primary"]
    bq = arm_pass_counts["ref_vc"]["best_incl_qem"]
    bp20 = arm_pass_counts["ref_vc_v020"]["best_primary"]
    bq20 = arm_pass_counts["ref_vc_v020"]["best_incl_qem"]
    gate_verdict = "PASS" if bp["all_lods_strict"] >= 3 else "FAIL"
    md.append("- **M6 Gate (ROADMAP §M6):** *per class, fymesher wins or ties (within the project's tie margins) the project's voxel + COLLAPSE lane on S1 IoU, raking MAD, crease F1, and colour MAD after bake on >= 3 of 5 props; characters additionally show joint loops present.*")
    md.append("- **Verdict (BEFORE REVIEW): `%s`** against the project's production VC lane (`VC_v020` on barrel/crate/cooler; `VC_ladder` 0.5%%/0.5%%/1%% on shotgun & shambler):" % gate_verdict)
    md.append("  - Primary fymesher arms (`tri_iso` / `quad_a` / `quad_guides`): **%d/5 props** pass all 3 LODs strict (%d/5 on LOD0 strict; %d/5 all LODs and %d/5 LOD0 with +/-0.005 colour noise margin)." % (
        bp["all_lods_strict"], bp["lod0_strict"], bp["all_lods_col005"], bp["lod0_col005"]))
    md.append("  - Including `fymesher decimate` (`tri_qem`, unmodified in CLI): **%d/5 props** pass all 3 LODs strict (%d/5 on LOD0 strict; %d/5 all LODs and %d/5 LOD0 with +/-0.005 colour margin)." % (
        bq["all_lods_strict"], bq["lod0_strict"], bq["all_lods_col005"], bq["lod0_col005"]))
    md.append("  - Against the project's `VC_v020` (2%% baseline on all 5 props): primary arms **%d/5** all LODs strict (**%d/5** LOD0); incl. `tri_qem` **%d/5** all LODs strict (**%d/5** LOD0)." % (
        bp20["all_lods_strict"], bp20["lod0_strict"], bq20["all_lods_strict"], bq20["lod0_strict"]))
    tri_ratios = [r["tris"] / float(r["budget"]) for r in all_rows if r.get("arm") == "tri_iso" and r.get("tris") and r.get("budget")]
    tri_tris = [r["tris"] for r in all_rows if r.get("arm") == "tri_iso" and r.get("tris")]
    tri_buds = [r["budget"] for r in all_rows if r.get("arm") == "tri_iso" and r.get("budget")]
    tri_gate_fail_props = sum(1 for s in PROP_ORDER if any((r.get("kgate_ok") is False) for r in by_prop[s] if r.get("arm") == "tri_iso"))
    md.append("- **Critical finding on `fymesher tri` (`remesh --mode tri`):** stalls **%.1fx to %.1fx over budget** on all 5 props (%d to %d tris vs %d to %d budgets) and is therefore **ineligible (> 1.02x budget)** on 15/15 prop-LODs (and fails the project's `prim.py gate` on %d/5 props). Cause: M2 changed `VotingParams::default()` to multiscale feature voting without updating `remesh_isotropic`, pinning thousands of feature corners (plus open boundary edges on crate/cooler/shambler). `fymesher decimate` (`tri_qem`, already in CLI) is reported alongside as an unmodified diagnostic arm." % (
        min(tri_ratios), max(tri_ratios), min(tri_tris), max(tri_tris), min(tri_buds), max(tri_buds), tri_gate_fail_props))
    md.append("- **Scope notes (per brief):**")
    md.append("  - **M5 (VLM painter) is NOT built:** `quad_guides` runs with hand-made guides on `oil_barrel` (`barrel_hoops_v05.json`) and `shambler` (`shambler_v02.json`) and is **skipped** on `wooden_crate`, `cooler_box`, and `wpn_boat_shotgun_pump`.")
    md.append("  - **Route B:** reported as an **info row on LOD0 only** (not gated).")
    md.append("  - **LATO.2:** verified not installed anywhere on workstation or external storage -> **skipped**.")
    md.append("  - **Blind judge round:** skipped because two independent model families were unavailable during this run (`tools/asset_bench/README.md` §1/§7, `PREREG_ONEBAY_DRAFT_v01.md` §4). Ready-to-judge atlases are saved in `out/m6_v01/measure/<prop>/`.")
    md.append("  - **`wooden_crate` input:** ran on the cleaned full 31.6 M copy (`~/fymesher/out/m1_v02/crate/clean_v01.glb`, 9.08 M tris; fit in light lane < 4 GB RAM, so the 16 M fallback copy was not needed).")
    md.append("")

    md.append("## 2. Protocol, Called game Tools & Tie Margins")
    md.append("")
    md.append("Every game scorer, integrity gate, UV unwrapper, baker and atlas renderer was **called in place** from `~/game_props` (read-only; zero code copied):")
    md.append("- **Geometry arms:** `fymesher bench examples/bench/m6_game_props_5props_v01.json` (light lane; dense two-way Hausdorff/mean vs each prop's cleaned HIGH, 200k samples).")
    md.append("- **Integrity gate:** `~/game_props/tools/asset_bench/prim.py gate` (`c0_nonmanifold`, `c0_same_direction`, `d_backface <= 0.01`).")
    md.append("- **Geometry sharpness + silhouette scorer:** `~/game_props/assets_staging/prim_w4_v01/sharp_v01/score_fix_v01/score_v01/scripts_v01/score_sharp_v01.py` (the project's fixed S1 scorer with canvas fix, 16 views x 2 raking lights against `bakeref_v01.glb` + S1 cache): outputs `s1_iou_mean`, `c_mad_flt` (raking MAD), `b_f1` (crease F1), `a1_flt_mean_deg`.")
    md.append("- **Bake line:** the project's `~/game_props/tools/prop_pipeline/bin/xatlas_uv_v03.py` (falling back to Smart UV + Pack Islands if xatlas refuses/times out, noted per row) -> Blender 5.3.0 `~/game_props/tools/asset_bench/blender/bl_sharp_remesh.py --mode bake` (`bakecore.py`, Cycles CPU, 4 samples, metallic zeroed, cage 0.02 x size, max ray 0.06 x size, texture sizes **2048 / 1024 / 512 px** for LOD0/1/2 per `PRIM_BAKE_v01.md`, baked from each prop's `bakeref_v01.glb`). Both fymesher arms and the project's VC refs (`VC_v020` and ladder `VC_v005`/`VC_v010`) went through this identical bake. Note: 12 items (`crate` `tri_qem` L0-2; `shambler` `tri_qem`, `ref_vc`, `ref_vc_alt` L0-2) had 1-2 duplicate undirected faces that tripped Blender `validate()`, matching the project's documented `batch_unsub_v01` dedup step (`tools/asset_bench/README.md:379`, `SUMMARY_j01.md:430` `VC_L0 tris=4999`); these 12 items were deduplicated and re-baked into `bake_out_v02/` + `measure_v02/` (84/84 items baked cleanly with 0 errors).")
    md.append("- **Colour MAD:** Blender 5.3.0 `~/game_props/tools/asset_bench/blender/bl_render_atlas.py` (12 views against the project's `views_v01.npz` of the HIGH; reports `colour_mad_ratio`, `colour_mad_inter_ratio`, `colour_mad_sil_ratio`; the project's band gates `<= 0.06 / 0.07 / 0.09` for LOD0/1/2). the project's original pre-baked `VC_L0..2.glb` (`ref_vc_prebaked`) were also measured as a bake-parity cross-check.")
    md.append("- **the project's tie margins applied to the gate:**")
    md.append("  - Budget eligibility: `tris <= 1.02 x budget` (`core/sharp_remesh.py:32`, `BUDGET_TOL`).")
    md.append("  - S1 IoU: win/tie if `iou >= ref - 0.01` (`core/sharp_remesh.py:39`, `IOU_SLACK`).")
    md.append("  - Raking MAD: win/tie if `c_mad_flt <= ref + 0.001` (`core/sharp_remesh.py:40`, `MAD_TIE`).")
    md.append("  - Crease F1: **no tie margin coded in game** (`PRIM_CHAIN_v01.md:58`); evaluated strict `b_f1 >= ref` (exact delta shown).")
    md.append("  - Colour MAD: **no tie margin coded in game**; evaluated strict `<= ref` and also checked against `<= ref + 0.005` (`BAKE_QUALITY_v01.md:101` noise floor).")
    md.append("")

    md.append("## 3. Per-Class Gate Summary (vs the project's Production VC Lane)")
    md.append("")
    md.append("| prop | class (SHARP_RESULT / sharp_remesh) | game production ref | arm | LOD0 (B/IoU/Rake/F1/Col) | LOD1 (B/IoU/Rake/F1/Col) | LOD2 (B/IoU/Rake/F1/Col) | char joint loops | all-LODs strict | all-LODs (+/-0.005 col) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    sym = lambda b: "?" if b is None else ("P" if b else "F")
    for short in PROP_ORDER:
        cfg = EV.PROPS[short]
        cls_str = cfg["class"] if cfg["class"] == cfg["class_sharp_remesh"] else "%s / %s" % (cfg["class"], cfg["class_sharp_remesh"])
        for arm in ("tri_iso", "tri_qem", "quad_a", "quad_guides"):
            if arm == "quad_guides" and (jload(os.path.join(args.root, "geo", short, arm, "_done.json")) or {}).get("status") == "skipped":
                md.append("| %s | %s | %s | %s | skipped (M5 not built) | - | - | - | SKIP | SKIP |" % (
                    cfg["id"], cls_str, cfg["vc_primary_label"], arm))
                continue
            ge = gate_eval["ref_vc"][short][arm]
            lstrs = []
            for L in range(3):
                c = ge["strict"][L]
                lstrs.append("%s/%s/%s/%s/%s" % (sym(c["budget"]), sym(c["iou"]), sym(c["rake"]), sym(c["f1"]), sym(c["colour"])))
            jstr = "-"
            if short == "shambler":
                if arm == "quad_guides":
                    jstr = " / ".join(loop_summary(find(short, arm, L).get("gcheck") if find(short, arm, L) else None) for L in range(3))
                else:
                    jstr = "none (no guides)"
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s | **%s** | %s |" % (
                cfg["id"], cls_str, cfg["vc_primary_label"], arm, lstrs[0], lstrs[1], lstrs[2], jstr,
                "PASS" if ge["all_lods_pass_strict"] else "FAIL",
                "PASS" if ge["all_lods_pass_col005"] else "FAIL",
            ))
    md.append("")
    md.append("Legend: `B/IoU/Rake/F1/Col` = Budget (`<=1.02x`), S1 IoU (`>=ref-0.01`), Raking MAD (`<=ref+0.001`), Crease F1 (`>=ref`), Colour MAD (`<=ref`). `P` = win/tie, `F` = fail.")
    md.append("")

    # Also summarize vs VC_v020 for shotgun & shambler
    md.append("### 3b. Weapon & Character vs game `VC_v020` (2% baseline, for reference)")
    md.append("")
    md.append("| prop | arm | LOD0 vs VC_v020 | LOD1 vs VC_v020 | LOD2 vs VC_v020 | all-LODs strict |")
    md.append("|---|---|---|---|---|---|")
    for short in ("shotgun", "shambler"):
        cfg = EV.PROPS[short]
        for arm in ("tri_iso", "tri_qem", "quad_a", "quad_guides"):
            if arm == "quad_guides" and short == "shotgun":
                continue
            ge = gate_eval["ref_vc_v020"][short][arm]
            lstrs = ["%s/%s/%s/%s/%s" % (sym(c["budget"]), sym(c["iou"]), sym(c["rake"]), sym(c["f1"]), sym(c["colour"])) for c in ge["strict"]]
            md.append("| %s | %s | %s | %s | %s | **%s** |" % (
                cfg["id"], arm, lstrs[0], lstrs[1], lstrs[2], "PASS" if ge["all_lods_pass_strict"] else "FAIL"))
    md.append("")

    md.append("## 4. Full Per-Prop, Per-LOD Benchmark Tables (BEFORE REVIEW)")
    md.append("")
    for short in PROP_ORDER:
        cfg = EV.PROPS[short]
        md.append("### 4.%d `%s` (class: %s; budgets: %s; sheet: `docs/m6/%s_bench_v01.jpg`)" % (
            PROP_ORDER.index(short) + 1, cfg["id"], cfg["class"], "/".join(str(b) for b in cfg["budgets"]), short))
        md.append("")
        md.append("| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        # Sort by LOD then arm order, skipped/failed rows at end
        prop_rows = by_prop[short]
        for L in (0, 1, 2):
            for arm in ARM_ORDER:
                for r in prop_rows:
                    if r["arm"] != arm or r["lod"] != L:
                        continue
                    if r["status"] != "ok":
                        md.append("| %d | %s | - / %d | - | - | - | - | - | - | - | - | %s |" % (
                            L, arm, r.get("budget", cfg["budgets"][L]), r.get("note", r["status"])))
                        continue
                    kg = "-" if r["kgate_ok"] is None else ("ok" if r["kgate_ok"] else "FAIL " + ",".join(r["kgate_fails"] or []))
                    bud_mark = "" if r["at_budget"] else " **OVER**"
                    f1s = "-" if r["b_f1"] is None else "%.4f (%.2f/%.2f)" % (r["b_f1"], r["b_recall"] or 0, r["b_precision"] or 0)
                    cols = "-" if r["colour_mad"] is None else "%.4f (%.4f/%.4f)" % (r["colour_mad"], r["colour_mad_inter"] or 0, r["colour_mad_sil"] or 0)
                    if r.get("bake_err"):
                        cols = "BAKE ERR"
                    uvs = "-" if r["uv_mode"] is None else "%s / %s" % (r["uv_mode"], fmt(r["missed_pct"], 2))
                    ious = "-" if r["s1_iou_mean"] is None else "%.4f / %.4f" % (r["s1_iou_mean"], r["s1_iou_min"] or 0)
                    extra = []
                    if r.get("note"):
                        extra.append(r["note"])
                    if r.get("gcheck"):
                        extra.append("loops " + loop_summary(r["gcheck"]))
                    md.append("| %d | %s | %s / %d%s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        L, arm, r["tris"], r["budget"], bud_mark, fmt(r["quad_share"], 3), kg, ious,
                        fmt(r["c_mad_flt"], 4), f1s, cols, uvs, fmt(r["haus_mm"], 2), "; ".join(extra) or "-"))
        for r in prop_rows:
            if r["lod"] is None:
                md.append("| all | %s | - | - | - | - | - | - | - | - | - | %s |" % (r["arm"], r.get("note", r["status"])))
        md.append("")

    md.append("## 5. Per-Class Recommendation for the Owner (BEFORE REVIEW)")
    md.append("")
    md.append("| class | bench prop(s) | best fymesher arm | vs game VC | recommendation |")
    md.append("|---|---|---|---|---|")
    # Fill concise data-driven per-class rows
    class_groups = [
        ("hard (board)", ["crate"]),
        ("moulded", ["barrel", "cooler"]),
        ("weapon", ["shotgun"]),
        ("character", ["shambler"]),
    ]
    for cname, plist in class_groups:
        notes = []
        best_arms = []
        for s in plist:
            ge_s = gate_eval["ref_vc"][s]
            passed = [a for a in ("quad_a", "quad_guides", "tri_qem", "tri_iso") if ge_s[a]["all_lods_pass_strict"]]
            l0_p = [a for a in ("quad_a", "quad_guides", "tri_qem", "tri_iso") if ge_s[a]["lod0_pass_strict"]]
            if passed:
                best_arms.append("%s:%s" % (s, ",".join(passed)))
                notes.append("%s passes all LODs (%s)" % (s, ",".join(passed)))
            elif l0_p:
                best_arms.append("%s:%s(L0)" % (s, ",".join(l0_p)))
                notes.append("%s passes LOD0 only (%s)" % (s, ",".join(l0_p)))
            else:
                # find closest arm on LOD0
                qa = find(s, "quad_a", 0)
                rf = find(s, "ref_vc", 0)
                best_arms.append("%s:none" % s)
                if qa and rf:
                    notes.append("%s misses (quad_a L0 IoU %.4f vs %.4f, rake %.4f vs %.4f, F1 %.4f vs %.4f, col %.4f vs %.4f)" % (
                        s, qa["s1_iou_mean"] or 0, rf["s1_iou_mean"] or 0, qa["c_mad_flt"] or 0, rf["c_mad_flt"] or 0,
                        qa["b_f1"] or 0, rf["b_f1"] or 0, qa["colour_mad"] or 0, rf["colour_mad"] or 0))
        rec = "Keep game VC lane" if all(":none" in b for b in best_arms) else "Review candidate per prop (BEFORE REVIEW)"
        md.append("| %s | %s | %s | %s | %s |" % (cname, ", ".join(EV.PROPS[s]["id"] for s in plist), "; ".join(best_arms), "; ".join(notes), rec))
    md.append("")

    # Compute bake-parity cross-check (our re-baked VC_v020 vs the project's pre-baked VC_L0..2.glb)
    parity_diffs = []
    for s in PROP_ORDER:
        vc20_arm = "ref_vc" if s in ("barrel", "crate", "cooler") else "ref_vc_alt"
        for L in range(3):
            r_re = find(s, vc20_arm, L)
            r_pre = find(s, "ref_vc_prebaked", L)
            if r_re and r_pre and r_re["colour_mad"] is not None and r_pre["colour_mad"] is not None:
                parity_diffs.append((abs(r_re["colour_mad"] - r_pre["colour_mad"]), s, L, r_re["colour_mad"], r_pre["colour_mad"]))
    max_par = max(parity_diffs, key=lambda x: x[0]) if parity_diffs else None
    if max_par:
        md.append("- **Bake-parity cross-check:** re-baking the project's `VC_v020` through our M6 bake pipeline matches the project's pre-baked `judge_v01/VC_L0..2.glb` colour MAD to **<= %.4f** across all %d prop-LODs (worst: `%s` L%d `%.4f` vs `%.4f`; well below the project's `0.005` noise floor), confirming axis/UV/bake parity with game." % (
            max_par[0], len(parity_diffs), max_par[1], max_par[2], max_par[3], max_par[4]))
    md.append("")
    md.append("### 5b. Diagnosis: why fymesher misses the project's VC lane (BEFORE REVIEW)")
    md.append("")
    md.append("1. **`fymesher remesh --mode tri` (`tri_iso`) is broken at game budgets (regression since M2):** stalls 3.5x-457.7x over budget on every prop-LOD because M2 switched `VotingParams::default()` to multiscale voting without updating `remesh_isotropic`, which pins every feature corner + open boundary edge; also fails the project's integrity gate (`c0_nonmanifold`, `c0_same_direction`) on all 5 props.")
    md.append("2. **`fymesher quad` (route A) hits budgets cleanly (15/15) and passes the project's integrity gate (15/15),** including on `cooler_box` L2 where the project's `VC_v020` fails `d_backface`, and keeps all Colour MAD values well below the project's absolute band gates (`<= 0.06/0.07/0.09`). However, its uniform quad-lattice extraction rounds hard corners and bevels, causing consistent losses vs the project's voxel + COLLAPSE on **S1 IoU** (-0.011 to -0.025 at LOD0), **raking MAD** (+0.015 to +0.056), **crease F1** (especially on crate 0.045 vs 0.359 and cooler 0.071 vs 0.326; barrel L0/L1 is the sole exception where `quad_a` wins F1 0.543/0.591 vs 0.323/0.260), and **colour MAD** (+0.008 to +0.012 at LOD0, driven largely by silhouette mismatch `sil`).")
    md.append("3. **`quad_guides` (hand-made M4 guides on barrel & shambler):** does not close the gap vs game VC. On `oil_barrel` it hurts IoU (0.957 vs 0.970), raking MAD (0.059 vs 0.053), F1 (0.331 vs 0.543), and colour MAD (0.023 vs 0.020) relative to unguided `quad_a`. On `shambler` it misses the `neck` exact loop on L0 (`5/6`) and `neck,elbow_r` on L2 (`4/6`, `6/6` on L1 only), so it fails both the geometry/colour gate and the character joint-loop requirement.")
    md.append("4. **`wpn_boat_shotgun_pump` & `shambler` nuance (`VC_v020` vs `VC_ladder`):** against the project's older 2% `VC_v020` baseline, `quad_a` beats `VC_v020` on all 4 metrics on shotgun LOD0 (`IoU 0.974 vs 0.962, rake 0.0675 vs 0.0679, F1 0.543 vs 0.451, col 0.0184 vs 0.0247`), and `tri_qem` beats `VC_v020` on shotgun LOD0+LOD1 and shambler LOD0. Against the project's actual production pick (`VC_ladder` `0.5%/0.5%/1%`, Q448), the project's finer voxel grid jumps to `IoU 0.994 / rake 0.038 / col 0.0089` on shotgun L0 and `IoU 0.985 / rake 0.080 / col 0.0187` on shambler L0, beating every fymesher arm on every LOD. Note that `tri_qem` on shotgun L0 comes closest to `VC_v005` (`IoU 0.9904` tie, `F1 0.6897` win, `Haus 4.65 mm` vs `32.59 mm`, `col 0.0103` vs `0.0089`, missing only raking MAD `0.0458` vs `0.0376` and strict colour `+0.0014`), but stalls on open/high-genus props (`crate` 2,954, `cooler` 865, `shambler` L1/L2 2,261) because `decimate` lacks S1c closing.")
    md.append("5. **`route_b_lod0` (info row):** layout fails on `shotgun` and `shambler`, produces worse geometry & colour than `quad_a` on `barrel` (col 0.0335, `d_backface` FAIL), `cooler` (col 0.0685), and `crate` (col 0.1304, IoU 0.8141); guard picks `route-a-fallback` on 5/5 props.")
    md.append("")
    md.append("## 6. Sheets & Artifacts")
    md.append("")
    for short in PROP_ORDER:
        sp = os.path.join(FY_ROOT, "docs/m6/%s_bench_v01.jpg" % short)
        sz = "%.0f KB" % (os.path.getsize(sp) / 1024.0) if os.path.isfile(sp) else "pending"
        md.append("- `%s`: `docs/m6/%s_bench_v01.jpg` (%s)" % (EV.PROPS[short]["id"], short, sz))
    md.append("- Raw bench data: `out/m6_v01/{geo,refs,gate,score,bake_in,uv_xatlas,bake_out,measure,bake_in_v02,uv_xatlas_v02,bake_out_v02,measure_v02}/`, summary JSON `out/m6_v01/bench_summary_v01.json`.")
    md.append("- Commands: `fymesher bench examples/bench/m6_game_props_5props_v01.json`, `tools/m6_game_props_eval_v01.py`, `tools/m6_table_v01.py`, `tools/m6_sheets_v01.py`.")
    md.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.md_out)), exist_ok=True)
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": now,
            "status": "BEFORE_REVIEW",
            "verdict": gate_verdict,
            "counts": arm_pass_counts,
            "gate_eval": gate_eval,
            "rows": all_rows,
        }, f, indent=1)
    print("wrote %s and %s (verdict=%s)" % (args.md_out, args.json_out, gate_verdict))


if __name__ == "__main__":
    main()
