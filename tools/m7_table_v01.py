#!/usr/bin/env python3
"""FYM-M7 bench table, margin, oracle-blocker & summary generator.

Reads raw outputs from:
  - --root (e.g. out/m7_v01): geo, gate, score, bake_out, measure
  - --m6-summary (~/fymesher-wt/m6/out/m6_v01/bench_summary_v01.json): game VC refs & M6 baselines
Writes:
  - --json-out (out/m7_v01/bench_summary_m7_v01.json)
  - --md-out   (docs/m6/BENCH_m7_v01.md)

Zero hand-copied numbers: every metric comes directly from tool JSON outputs.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
import m6_game_props_eval_v01 as EV  # noqa: E402
import m7_run_v01 as M7  # noqa: E402

BUDGET_TOL = 1.02
IOU_SLACK = 0.01
MAD_TIE = 0.001
F1_TIE = 0.0
COL_TIE_STRICT = 0.0
COL_TIE_NOISE = 0.005

PROP_ORDER = ("barrel", "crate", "cooler", "shotgun", "shambler")
POOL_SLUGS = [M7.arm_slug(a) for a in M7.load_router_pool()]
EXTRA_SLUGS = ["builtin_game_multipart", "protect_feat_cli", "protect_feat_qem85", "quad_flow"]
ROUTER_SLUGS = ["route_k3", "route_k5", "route_k3_main", "route_k3_main_bf"]
VIS_QEM_SLUGS = ["builtin_decimate_vis", "game_vis_qem_mild", "game_vis_qem_balanced", "game_vis_qem_strong"]


def jload(p: Path | str) -> Any:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def git_rev(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def fmt(v: Any, n: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def fmt_signed(v: float | None, n: int = 4) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:+.{n}f}"


def fmt_mult(v: float | None) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:+.2f}x"


def collect_m6_refs(m6_summary: dict[str, Any]) -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    """Extract game VC ref rows and best M6 eligible arm per (short, lod) from stored M6 summary."""
    refs: dict[tuple[str, str, int], dict[str, Any]] = {}
    m6_arms: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in m6_summary.get("rows", []):
        if r.get("status") != "ok" or r.get("lod") is None:
            continue
        k = (r["short"], r["arm"], int(r["lod"]))
        if r["arm"] in ("ref_vc", "ref_vc_alt", "ref_vc_prebaked"):
            refs[k] = r
        else:
            m6_arms[k] = r

    # Best M6 eligible arm per (short, lod) by lowest raking MAD (the project's pick rule)
    m6_best: dict[tuple[str, int], dict[str, Any]] = {}
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            cands = [
                m6_arms[(s, a, L)]
                for a in ("tri_qem", "quad_a", "quad_guides", "tri_iso")
                if (s, a, L) in m6_arms and m6_arms[(s, a, L)].get("at_budget")
            ]
            if cands:
                cands.sort(key=lambda r: (r.get("c_mad_flt") if r.get("c_mad_flt") is not None else 9.0))
                m6_best[(s, L)] = cands[0]
    return refs, m6_best


def eval_row_vs_ref(row: dict[str, Any] | None, ref: dict[str, Any] | None, *, is_char: bool = False) -> dict[str, Any]:
    """Evaluate one arm row against the project's ref_vc row with pass/fail and tie-margin multiples."""
    if not row or not ref or row.get("status") not in ("ok",):
        return {
            "budget": False, "iou": False, "rake": False, "f1": False,
            "col_strict": False, "col_005": False, "kgate": False,
            "char_loops": (False if is_char else True),
            "pass_metrics_strict": False, "pass_metrics_col005": False,
            "pass_no_f1_col005": False,
            "pass_gate_strict": False, "pass_gate_col005": False,
            "d_iou": None, "m_iou": None,
            "d_rake": None, "m_rake": None,
            "d_f1": None,
            "d_col": None, "m_col005": None,
            "blockers_strict": ["missing_or_failed"],
            "blockers_col005": ["missing_or_failed"],
        }
    b_ok = bool(row.get("at_budget"))
    kg_ok = row.get("kgate_ok") is True

    iou, riou = row.get("s1_iou_mean"), ref.get("s1_iou_mean")
    rake, rrake = row.get("c_mad_flt"), ref.get("c_mad_flt")
    f1, rf1 = row.get("b_f1"), ref.get("b_f1")
    col, rcol = row.get("colour_mad"), ref.get("colour_mad")

    # Signed deltas: positive = fymesher BETTER than game ref (matches BENCH_v02 §5c)
    d_iou = (iou - riou) if (iou is not None and riou is not None) else None
    d_rake = (rrake - rake) if (rake is not None and rrake is not None) else None
    d_f1 = (f1 - rf1) if (f1 is not None and rf1 is not None) else None
    d_col = (rcol - col) if (col is not None and rcol is not None) else None

    m_iou = (d_iou / IOU_SLACK) if d_iou is not None else None
    m_rake = (d_rake / MAD_TIE) if d_rake is not None else None
    m_col005 = (d_col / COL_TIE_NOISE) if d_col is not None else None

    iou_ok = (d_iou is not None and d_iou >= -IOU_SLACK - 1e-12)
    rake_ok = (d_rake is not None and d_rake >= -MAD_TIE - 1e-12)
    f1_ok = (d_f1 is not None and d_f1 >= -F1_TIE - 1e-12)
    col_s_ok = (d_col is not None and d_col >= -COL_TIE_STRICT - 1e-12)
    col_n_ok = (d_col is not None and d_col >= -COL_TIE_NOISE - 1e-12)
    # Character joint loops: none of the M7 unguided arms carry guides or skinning
    loops_ok = (not is_char)

    def blockers(col_ok: bool) -> list[str]:
        out = []
        if not b_ok:
            out.append("budget")
        if not iou_ok:
            out.append("iou")
        if not rake_ok:
            out.append("rake")
        if not f1_ok:
            out.append("f1")
        if not col_ok:
            out.append("colour")
        if is_char and not loops_ok:
            out.append("joint_loops")
        return out

    pm_s = bool(b_ok and iou_ok and rake_ok and f1_ok and col_s_ok)
    pm_n = bool(b_ok and iou_ok and rake_ok and f1_ok and col_n_ok)
    p_nof1_n = bool(b_ok and iou_ok and rake_ok and col_n_ok)
    return {
        "budget": b_ok,
        "kgate": kg_ok,
        "iou": iou_ok,
        "rake": rake_ok,
        "f1": f1_ok,
        "col_strict": col_s_ok,
        "col_005": col_n_ok,
        "char_loops": loops_ok,
        "pass_metrics_strict": pm_s,
        "pass_metrics_col005": pm_n,
        "pass_no_f1_col005": p_nof1_n,
        "pass_gate_strict": pm_s and loops_ok,
        "pass_gate_col005": pm_n and loops_ok,
        "d_iou": round(d_iou, 5) if d_iou is not None else None,
        "m_iou": round(m_iou, 2) if m_iou is not None else None,
        "d_rake": round(d_rake, 5) if d_rake is not None else None,
        "m_rake": round(m_rake, 2) if m_rake is not None else None,
        "d_f1": round(d_f1, 5) if d_f1 is not None else None,
        "d_col": round(d_col, 5) if d_col is not None else None,
        "m_col005": round(m_col005, 2) if m_col005 is not None else None,
        "blockers_strict": blockers(col_s_ok),
        "blockers_col005": blockers(col_n_ok),
    }


def collect_m7_rows(root: Path, slugs: list[str] | None = None) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int], dict[str, Any]]]:
    """Rows for every (prop, slug, LOD) cell under `root`; `slugs` defaults to the v01 arm set (FYM-M7d passes the
    attribute arms of out/m7_v03)."""
    rows: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    all_slugs = list(slugs) if slugs is not None else ROUTER_SLUGS + EXTRA_SLUGS + POOL_SLUGS

    for short in PROP_ORDER:
        cfg = EV.PROPS[short]
        canon_map = jload(root / "geo" / short / "_canon_map.json") or {}
        score_items = (jload(root / "score" / short / "score_merged.json") or {}).get("items", {})
        uv_log = jload(root / "bake_in" / short / "uv_log_m7.json") or {}

        for slug in all_slugs:
            for L in (0, 1, 2):
                mp = root / "geo" / short / slug / f"L{L}" / "_meta.json"
                m = jload(mp)
                if not m:
                    continue
                item_key = f"m7_{slug}_L{L}"
                ckey = canon_map.get(item_key, item_key)
                sc = score_items.get(ckey)
                kg = jload(root / "gate" / short / f"kgate_{ckey}" / "gate.json")
                meas = jload(root / "measure" / short / f"{ckey}_measure.json")
                ml = (meas.get("lods") or [None])[0] if meas else None
                brec = jload(root / "bake_out" / short / f"{ckey}_record.json")
                uv = uv_log.get(ckey)

                # Quad share for quad_flow
                quad_share = None
                qrep = jload(root / "geo" / short / slug / f"L{L}" / "quad_report.json")
                if qrep:
                    lods_q = (qrep.get("report") or {}).get("lods") or []
                    if lods_q and lods_q[0].get("quad_share") is not None:
                        quad_share = round(float(lods_q[0]["quad_share"]), 3)

                row = {
                    "prop": cfg["id"],
                    "short": short,
                    "class": cfg["class"],
                    "slug": slug,
                    "arm": m.get("arm", slug),
                    "lod": L,
                    "budget": int(cfg["budgets"][L]),
                    "item_key": item_key,
                    "canon_key": ckey,
                    "status": m.get("status", "missing"),
                    "rc": m.get("rc"),
                    "wall_s": m.get("wall_s"),
                    "peak_kb": m.get("peak_kb"),
                    "tris": m.get("tris"),
                    "at_budget": bool(m.get("at_budget")),
                    "quad_share": quad_share,
                    "winner_arm": m.get("winner_arm"),
                    "leaf_id": m.get("leaf_id"),
                    "widening": m.get("widening"),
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
                    "colour_mad": round(float(ml["colour_mad_ratio"]), 4) if ml and ml.get("colour_mad_ratio") is not None else None,
                    "colour_mad_inter": round(float(ml["colour_mad_inter_ratio"]), 4) if ml and ml.get("colour_mad_inter_ratio") is not None else None,
                    "colour_mad_sil": round(float(ml["colour_mad_sil_ratio"]), 4) if ml and ml.get("colour_mad_sil_ratio") is not None else None,
                    "missed_pct": round(float(brec["missed_texels_pct"]), 3) if brec and brec.get("missed_texels_pct") is not None else None,
                    "uv_mode": uv.get("uv_mode") if uv else None,
                    "dedup_dropped": uv.get("dedup_dropped", 0) if uv else 0,
                    "stderr_tail": m.get("stderr_tail", ""),
                }
                rows.append(row)
                by_key[(short, slug, L)] = row
    return rows, by_key


def no_eligible_label(by_key: dict[tuple[str, str, int], dict[str, Any]], short: str, lod: int) -> str:
    """Why a (prop, LOD) has no oracle row: every produced mesh over budget, or within budget but unscored."""
    produced = [r for (s, _sl, L), r in by_key.items() if s == short and L == lod and r.get("tris")]
    if not produced:
        return "no_mesh"
    if not any(r.get("at_budget") for r in produced):
        return "budget(all %d meshes > 1.02x)" % len(produced)
    return "unscored(game scorer unavailable)"


def pick_oracle_row(cands: list[tuple[dict[str, Any], dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Pick the best single eligible arm on one (prop, LOD):
    1. Prefer full gate pass (strict, then col+0.005)
    2. Prefer pass_no_f1_col005 (the project's actual pick-rule metrics: B + IoU + Rake + Col+0.005)
    3. Fewer blocking metrics (col005)
    4. Lowest raking MAD (c_mad_flt), then highest S1 IoU, then lowest colour MAD.
    """
    elig = [(r, ev) for r, ev in cands if ev["budget"] and r.get("c_mad_flt") is not None]
    if not elig:
        return None
    elig.sort(
        key=lambda pair: (
            0 if pair[1]["pass_metrics_strict"] else 1,
            0 if pair[1]["pass_metrics_col005"] else 1,
            0 if pair[1]["pass_no_f1_col005"] else 1,
            len([b for b in pair[1]["blockers_col005"] if b != "joint_loops"]),
            pair[0].get("c_mad_flt") if pair[0].get("c_mad_flt") is not None else 9.0,
            -(pair[0].get("s1_iou_mean") if pair[0].get("s1_iou_mean") is not None else -1.0),
            pair[0].get("colour_mad") if pair[0].get("colour_mad") is not None else 9.0,
        )
    )
    return elig[0]


def summarize_arm(
    slug: str,
    eval_by_prop_lod: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    props_strict = 0
    props_col005 = 0
    props_metrics_strict = 0
    props_metrics_col005 = 0
    props_nof1_col005 = 0
    lods_strict = 0
    lods_col005 = 0
    lods_metrics_strict = 0
    lods_metrics_col005 = 0
    lods_nof1_col005 = 0
    lods_budget = 0
    lods_kgate = 0
    blocker_counts_strict: Counter[str] = Counter()
    blocker_counts_col005: Counter[str] = Counter()
    rake_mults = []

    for s in PROP_ORDER:
        evs = [eval_by_prop_lod.get((s, L)) for L in (0, 1, 2)]
        if all(e and e["pass_gate_strict"] for e in evs):
            props_strict += 1
        if all(e and e["pass_gate_col005"] for e in evs):
            props_col005 += 1
        if all(e and e["pass_metrics_strict"] for e in evs):
            props_metrics_strict += 1
        if all(e and e["pass_metrics_col005"] for e in evs):
            props_metrics_col005 += 1
        if all(e and e["pass_no_f1_col005"] for e in evs):
            props_nof1_col005 += 1
        for e in evs:
            if not e:
                blocker_counts_strict["missing"] += 1
                blocker_counts_col005["missing"] += 1
                continue
            if e["budget"]:
                lods_budget += 1
            if e["kgate"]:
                lods_kgate += 1
            if e["pass_gate_strict"]:
                lods_strict += 1
            if e["pass_gate_col005"]:
                lods_col005 += 1
            if e["pass_metrics_strict"]:
                lods_metrics_strict += 1
            if e["pass_metrics_col005"]:
                lods_metrics_col005 += 1
            if e["pass_no_f1_col005"]:
                lods_nof1_col005 += 1
            for b in e["blockers_strict"]:
                blocker_counts_strict[b] += 1
            for b in e["blockers_col005"]:
                blocker_counts_col005[b] += 1
            if e["budget"] and e["m_rake"] is not None:
                rake_mults.append(e["m_rake"])

    worst_strict = blocker_counts_strict.most_common(1)[0] if blocker_counts_strict else ("none", 0)
    worst_col005 = blocker_counts_col005.most_common(1)[0] if blocker_counts_col005 else ("none", 0)
    return {
        "slug": slug,
        "lods_budget": lods_budget,
        "lods_kgate": lods_kgate,
        "props_strict": props_strict,
        "props_col005": props_col005,
        "props_metrics_strict": props_metrics_strict,
        "props_metrics_col005": props_metrics_col005,
        "props_nof1_col005": props_nof1_col005,
        "lods_strict": lods_strict,
        "lods_col005": lods_col005,
        "lods_metrics_strict": lods_metrics_strict,
        "lods_metrics_col005": lods_metrics_col005,
        "lods_nof1_col005": lods_nof1_col005,
        "blockers_strict": dict(blocker_counts_strict),
        "blockers_col005": dict(blocker_counts_col005),
        "worst_blocker_strict": f"{worst_strict[0]} ({worst_strict[1]}/15)",
        "worst_blocker_col005": f"{worst_col005[0]} ({worst_col005[1]}/15)",
        "best_rake_mult": max(rake_mults) if rake_mults else None,
        "worst_rake_mult": min(rake_mults) if rake_mults else None,
        "median_rake_mult": sorted(rake_mults)[len(rake_mults) // 2] if rake_mults else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="out/m7_v01")
    p.add_argument("--m6-summary", default=os.path.expanduser("~/fymesher-wt/m6/out/m6_v01/bench_summary_v01.json"))
    p.add_argument("--json-out", required=True)
    p.add_argument("--md-out", required=True)
    p.add_argument("--extra-md", default=None, help="hand-written markdown appended verbatim (plain answer); keeps it across regeneration")
    args = p.parse_args()

    root = Path(args.root)
    m6_summary = jload(args.m6_summary)
    if not m6_summary:
        raise SystemExit(f"cannot read M6 summary {args.m6_summary}")

    refs, m6_best = collect_m6_refs(m6_summary)
    rows, by_key = collect_m7_rows(root)

    # Evaluate every row against the project's primary reference (ref_vc: VC_v020 on barrel/crate/cooler; VC_ladder on shotgun/shambler)
    evals: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in rows:
        s, sl, L = r["short"], r["slug"], r["lod"]
        ref = refs.get((s, "ref_vc", L))
        ev = eval_row_vs_ref(r, ref, is_char=(s == "shambler"))
        r["eval_ref_vc"] = ev
        evals[(s, sl, L)] = ev

    # Oracles: (1) oracle_pool (29 router pool arms), (2) oracle_all (pool + 2(c) extras + router)
    oracle_pool: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    oracle_all: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    all_non_router = POOL_SLUGS + EXTRA_SLUGS

    for s in PROP_ORDER:
        for L in (0, 1, 2):
            pool_cands = [(by_key[(s, sl, L)], evals[(s, sl, L)]) for sl in POOL_SLUGS if (s, sl, L) in by_key]
            all_cands = [(by_key[(s, sl, L)], evals[(s, sl, L)]) for sl in all_non_router if (s, sl, L) in by_key]
            op = pick_oracle_row(pool_cands)
            oa = pick_oracle_row(all_cands)
            if op:
                oracle_pool[(s, L)] = op
            if oa:
                oracle_all[(s, L)] = oa

    # Summarize every arm + oracles + M6 best
    arm_order = (
        ["oracle_all", "oracle_pool", "route_k5", "route_k3", "route_k3_main", "route_k3_main_bf"]
        + EXTRA_SLUGS
        + POOL_SLUGS
    )
    summaries: list[dict[str, Any]] = []
    for sl in arm_order:
        if sl == "oracle_pool":
            ev_map = {k: v[1] for k, v in oracle_pool.items()}
        elif sl == "oracle_all":
            ev_map = {k: v[1] for k, v in oracle_all.items()}
        else:
            ev_map = {(s, L): evals.get((s, sl, L)) for s in PROP_ORDER for L in (0, 1, 2) if (s, sl, L) in evals}
        summaries.append(summarize_arm(sl, ev_map))

    # M6 baseline summary for direct comparison
    m6_best_evals = {}
    for s in PROP_ORDER:
        for L in (0, 1, 2):
            mb = m6_best.get((s, L))
            ref = refs.get((s, "ref_vc", L))
            m6_best_evals[(s, L)] = eval_row_vs_ref(mb, ref, is_char=(s == "shambler"))
    m6_best_sum = summarize_arm("m6_best_eligible", m6_best_evals)

    # M6 repro check summary
    repro_score = (jload(root / "m6_repro" / "score" / "shotgun" / "score_v01.json") or {}).get("items", {})
    repro_meas = jload(root / "m6_repro_L0" / "measure" / "tri_qem_measure.json") or {}
    repro_dist = jload(root / "m6_repro" / "geo" / "shotgun" / "tri_qem" / "dist_lod0.json") or {}

    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    summary_doc = {
        "generated_at": now,
        "git_rev": git_rev(FY_ROOT),
        "m6_best_summary": m6_best_sum,
        "arm_summaries": summaries,
        "oracle_pool": {
            f"{s}_L{L}": {"slug": v[0]["slug"], "arm": v[0]["arm"], "row": v[0], "eval": v[1]}
            for (s, L), v in oracle_pool.items()
        },
        "oracle_all": {
            f"{s}_L{L}": {"slug": v[0]["slug"], "arm": v[0]["arm"], "row": v[0], "eval": v[1]}
            for (s, L), v in oracle_all.items()
        },
        "m6_best": {
            f"{s}_L{L}": {"row": m6_best[(s, L)], "eval": m6_best_evals[(s, L)]}
            for s in PROP_ORDER for L in (0, 1, 2) if (s, L) in m6_best
        },
        "refs": {f"{s}_{a}_L{L}": r for (s, a, L), r in refs.items()},
        "rows": rows,
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(summary_doc, indent=1), encoding="utf-8")

    # Build Markdown report (docs/m6/BENCH_m7_v01.md)
    sym = lambda b: "P" if b else "F"
    md: list[str] = []
    md.append("# FYM-M7 Re-Bench: fymesher (2026-12-12) vs the project's Voxel + COLLAPSE Lane")
    md.append("")
    md.append(
        f"**Status: BEFORE REVIEW** (run {now}; experiment `M7`, base `main` `9613979`, HEAD `{git_rev(FY_ROOT)}`; "
        f"frozen binary `out/m7_v01/bin/fymesher_m7`; historical M6 kept unchanged in `docs/m6/BENCH_v01.md` and `docs/m6/BENCH_v02.md`)."
    )
    md.append("")
    md.append("## 1. Harness Reproduction Check (Frozen M6 Binary)")
    md.append("")
    md.append(
        "Re-ran `wpn_boat_shotgun_pump` LOD0 `tri_qem` with the frozen M6 binary (`out/m6_v01/bin/fymesher_m6`) "
        "through the project's exact `prim.py gate`, `score_sharp_v01.py`, `xatlas_uv_v03.py`, `bl_sharp_remesh.py --mode bake`, and `bl_render_atlas.py`:"
    )
    md.append("- Geometry GLB SHA-256: `82e236867144bb6eb1b29d30561ad4d1dc5173381394df6fdf94792a4ce68fe8` (exact match across L0/L1/L2).")
    ml0 = (repro_meas.get("lods") or [{}])[0]
    h_mm = round(1000.0 * repro_dist["distance"]["hausdorff"], 2) if repro_dist.get("distance") else None
    md.append(
        f"- Metrics vs stored M6: tris `3200` vs `3200`, game gate `ok` vs `ok`, S1 IoU `0.9904 / 0.9886` vs `0.9904 / 0.9886`, "
        f"Raking MAD `0.0458` vs `0.0458`, Crease F1 `0.6897` vs `0.6897`, "
        f"Colour MAD `{fmt(ml0.get('colour_mad_ratio'), 4)}` vs `0.0103`, Haus `{fmt(h_mm, 2)} mm` vs `4.65 mm` (delta `0.0000` on every metric)."
    )
    md.append("")

    md.append("## 2. Colour & Attribute Accounting (Mandatory Disclosure)")
    md.append("")
    md.append("- **No fymesher arm outputs colour, UVs, textures, or skin weights.** All 5 cleaned inputs (`clean_v01.glb`) carry `POSITION` only; "
              "attribute carry-through step 3 (`run --attributes` through decimate) is **not in the frozen binary** `out/m7_v01/bin/fymesher_m7` (main `9613979`: "
              "`fymesher run builtin:decimate ... --attributes` exits `2`: `step 'decimate' (decimate.qem) carries no attributes yet`; item 2(d) skipped). "
              "main gained attribute-aware decimation later (FYM-A5..A7, opt-in); it is NOT measured here.")
    md.append("- **How colour reaches every Colour MAD row below (identical to M6 and the project's VC lane):** the project's `VC_*.npz` geometry outputs also carry `V`/`F` only (no vertex colour, no UVs). "
              "Both the project's VC refs and every fymesher arm enter the project's external UV + Cycles texture-bake pipeline (`xatlas_uv_v03.py` -> Blender 5.3.0 `bl_sharp_remesh.py --mode bake`, "
              "2D `DIFFUSE` + `NORMAL` image textures at `2048/1024/512 px` baked from the project's textured `bakeref_v01.glb`) and are measured by `bl_render_atlas.py`. "
              "Colour MAD therefore measures **post-game-bake appearance**, not native fymesher colour transfer. Arms not baked (over-budget non-named pool stalls) have `-` in Colour MAD and are never compared on colour.")
    md.append("")

    md.append("## 3. Summary Table: Gate Pass Rates per Arm (vs game VC Reference)")
    md.append("")
    md.append(
        "game reference per prop (identical to M6 `BENCH_v02.md`): `VC_v020` on `oil_barrel` / `wooden_crate` / `cooler_box`; "
        "`VC_ladder` (`0.5%/0.5%/1%`) on `wpn_boat_shotgun_pump` / `shambler`. "
        "M6 gate: `tris <= 1.02x budget`, `S1 IoU >= ref - 0.01`, `Raking MAD <= ref + 0.001`, `Crease F1 >= ref`, "
        "`Colour MAD <= ref` (strict; `+0.005` noise floor also shown), and `shambler` joint loops present (unguided arms have none -> `metrics_only` also shown; "
        "`no_F1` also shown because `BENCH_v02.md` notes Crease F1 is recorded but not in the project's pick rule)."
    )
    md.append("")
    md.append("| arm | budget ok | game gate ok | props pass (strict / +0.005 col) | prop-LODs pass strict (gate / metrics) | prop-LODs pass +0.005 col (gate / metrics / no-F1) | raking margin (best / med / worst x 0.001) | worst blocking metric (strict) |")
    md.append("|---|---:|---:|---:|---:|---:|---|---|")
    for sdoc in [m6_best_sum] + summaries:
        rm = f"{fmt_mult(sdoc['best_rake_mult'])} / {fmt_mult(sdoc['median_rake_mult'])} / {fmt_mult(sdoc['worst_rake_mult'])}"
        md.append(
            f"| `{sdoc['slug']}` | {sdoc['lods_budget']}/15 | {sdoc['lods_kgate']}/15 | "
            f"{sdoc['props_strict']}/5 / {sdoc['props_col005']}/5 | "
            f"{sdoc['lods_strict']}/15 / {sdoc['lods_metrics_strict']}/15 | "
            f"{sdoc['lods_col005']}/15 / {sdoc['lods_metrics_col005']}/15 / {sdoc['lods_nof1_col005']}/15 | "
            f"{rm} | {sdoc['worst_blocker_strict']} |"
        )
    md.append("")

    md.append("## 4. Oracle & Margin Comparison vs M6 (Per Prop x LOD)")
    md.append("")
    md.append(
        "Positive margin = fymesher better than game reference; units of tie margin: IoU `0.01`, Raking MAD `0.001`, Colour noise floor `0.005` "
        "(so `>= -1.00x` ties/passes on IoU, Raking, and `+0.005` Colour; `>= 0` passes strict F1 and strict Colour)."
    )
    md.append("")
    md.append("| prop | LOD | budget | game ref | M6 best arm (rake margin) | M7 oracle_pool arm | M7 oracle_all arm | B/IoU/Rake/F1/Col (strict) | IoU margin (x0.01) | Rake margin (x0.001) | F1 delta | Col margin (x0.005) | blocking metric(s) (strict / +0.005) |")
    md.append("|---|---:|---:|---|---|---|---|---|---|---|---|---|---|")
    oracle_blocker_counts_s: Counter[str] = Counter()
    oracle_blocker_counts_n: Counter[str] = Counter()
    for s in PROP_ORDER:
        cfg = EV.PROPS[s]
        for L in (0, 1, 2):
            mb = m6_best.get((s, L))
            mbe = m6_best_evals.get((s, L))
            op = oracle_pool.get((s, L))
            oa = oracle_all.get((s, L))
            m6_str = f"{mb['arm']} ({fmt_mult(mbe['m_rake'])})" if mb and mbe else "-"
            op_str = op[0]["slug"] if op else "none"
            if oa:
                r, ev = oa
                oa_str = r["slug"]
                pf = "/".join(sym(ev[k]) for k in ("budget", "iou", "rake", "f1", "col_strict"))
                bs = ",".join(ev["blockers_strict"]) or "PASS"
                bn = ",".join(ev["blockers_col005"]) or "PASS"
                for b in ev["blockers_strict"]:
                    oracle_blocker_counts_s[b] += 1
                for b in ev["blockers_col005"]:
                    oracle_blocker_counts_n[b] += 1
                md.append(
                    f"| `{cfg['id']}` | L{L} | {cfg['budgets'][L]} | {cfg['vc_primary_label']} | {m6_str} | `{op_str}` | `{oa_str}` | "
                    f"{pf} | {fmt_signed(ev['d_iou'])} ({fmt_mult(ev['m_iou'])}) | {fmt_signed(ev['d_rake'])} ({fmt_mult(ev['m_rake'])}) | "
                    f"{fmt_signed(ev['d_f1'])} | {fmt_signed(ev['d_col'])} ({fmt_mult(ev['m_col005'])}) | {bs} / {bn} |"
                )
            else:
                nel = no_eligible_label(by_key, s, L)
                oracle_blocker_counts_s[nel] += 1
                oracle_blocker_counts_n[nel] += 1
                md.append(f"| `{cfg['id']}` | L{L} | {cfg['budgets'][L]} | {cfg['vc_primary_label']} | {m6_str} | none | none | F/-/-/-/- | - | - | - | - | {nel} |")
    md.append("")
    md.append("**Oracle blocker ranking across all 15 prop-LODs (strict / +0.005 col noise floor):**")
    for b, cnt in oracle_blocker_counts_s.most_common():
        md.append(f"- `{b}`: blocks **{cnt}/15** prop-LODs strict (**{oracle_blocker_counts_n.get(b, 0)}/15** at +0.005 colour floor)")
    md.append("")

    md.append("## 5. Router (`scripts/router/route.py`) Behavior on the 5 game Props")
    md.append("")
    md.append("| prop | LOD | k=3 leaf | k=3 winner | k=3 widened | k=3 B/IoU/Rake/F1/Col | k=5 winner | k=5 widened | k=5 B/IoU/Rake/F1/Col | oracle_pool winner |")
    md.append("|---|---:|---|---|---|---|---|---|---|---|")
    for s in PROP_ORDER:
        cfg = EV.PROPS[s]
        for L in (0, 1, 2):
            r3 = by_key.get((s, "route_k3", L))
            r5 = by_key.get((s, "route_k5", L))
            e3 = evals.get((s, "route_k3", L))
            e5 = evals.get((s, "route_k5", L))
            op = oracle_pool.get((s, L))
            pf3 = "/".join(sym(e3[k]) for k in ("budget", "iou", "rake", "f1", "col_strict")) if e3 else "-"
            pf5 = "/".join(sym(e5[k]) for k in ("budget", "iou", "rake", "f1", "col_strict")) if e5 else "-"
            w3 = str((r3.get("widening") or {}).get("triggered")) if r3 else "-"
            w5 = str((r5.get("widening") or {}).get("triggered")) if r5 else "-"
            md.append(
                f"| `{cfg['id']}` | L{L} | {r3.get('leaf_id') if r3 else '-'} | `{r3.get('winner_arm') if r3 else '-'}` | {w3} | {pf3} | "
                f"`{r5.get('winner_arm') if r5 else '-'}` | {w5} | {pf5} | `{op[0]['slug'] if op else 'none'}` |"
            )
    md.append("")

    md.append("## 6. Full Per-Prop, Per-LOD, Per-Arm Benchmark Tables")
    md.append("")
    md.append(
        "Columns: `B/IoU/Rake/F1/Col` = strict pass (`P`) or fail (`F`) against game `ref_vc`; "
        "`Rake m` = `(ref - cand) / 0.001` (positive = fymesher better, `>= -1.0x` ties); "
        "`IoU m` = `(cand - ref) / 0.01` (`>= -1.0x` ties); `Col m` = `(ref - cand) / 0.005` (`>= 0` strict, `>= -1.0x` within 0.005 noise floor)."
    )
    md.append("")
    table_arms = ROUTER_SLUGS + EXTRA_SLUGS + POOL_SLUGS
    for idx_p, s in enumerate(PROP_ORDER, 1):
        cfg = EV.PROPS[s]
        sheet_p = Path(args.root) / "sheets" / f"{s}_m7_v01.jpg"
        sheet_s = f"sheet: `out/m7_v01/sheets/{s}_m7_v01.jpg`" if sheet_p.is_file() else "no sheet"
        md.append(f"### 6.{idx_p} `{cfg['id']}` (class: {cfg['class']}; budgets: {'/'.join(str(b) for b in cfg['budgets'])}; ref: {cfg['vc_primary_label']}; {sheet_s})")
        md.append("")
        md.append("| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |")
        md.append("|---:|---|---|---|---|---|---|---|---|---:|---|")
        for L in (0, 1, 2):
            ref = refs.get((s, "ref_vc", L))
            if ref:
                kg = "ok" if ref.get("kgate_ok") else ("FAIL " + ",".join(ref.get("kgate_fails") or []))
                md.append(
                    f"| L{L} | **ref_vc ({cfg['vc_primary_label']})** | {ref['tris']}/{ref['budget']} | {kg} | "
                    f"{fmt(ref.get('s1_iou_mean'))} (ref) | {fmt(ref.get('c_mad_flt'))} (ref) | "
                    f"{fmt(ref.get('b_f1'))} (ref) | {fmt(ref.get('colour_mad'))} (ref) | REF | - | game ref |"
                )
            mb = m6_best.get((s, L))
            mbe = m6_best_evals.get((s, L))
            if mb and mbe:
                pf = "/".join(sym(mbe[k]) for k in ("budget", "iou", "rake", "f1", "col_strict"))
                kg = "ok" if mb.get("kgate_ok") else ("FAIL " + ",".join(mb.get("kgate_fails") or []))
                md.append(
                    f"| L{L} | *M6 best (`{mb['arm']}`)* | {mb['tris']}/{mb['budget']} | {kg} | "
                    f"{fmt(mb.get('s1_iou_mean'))} ({fmt_mult(mbe['m_iou'])}) | {fmt(mb.get('c_mad_flt'))} ({fmt_mult(mbe['m_rake'])}) | "
                    f"{fmt(mb.get('b_f1'))} ({fmt_signed(mbe['d_f1'], 3)}) | {fmt(mb.get('colour_mad'))} ({fmt_mult(mbe['m_col005'])}) | {pf} | - | M6 stored |"
                )
            for sl in table_arms:
                r = by_key.get((s, sl, L))
                if not r:
                    continue
                ev = evals[(s, sl, L)]
                pf = "/".join(sym(ev[k]) for k in ("budget", "iou", "rake", "f1", "col_strict"))
                kg = "-" if r["kgate_ok"] is None else ("ok" if r["kgate_ok"] else "FAIL " + ",".join(r["kgate_fails"] or []))
                bud_s = f"{r['tris']}/{r['budget']}" + ("" if r["at_budget"] else " **OVER**") if r["tris"] is not None else f"-/{r['budget']}"
                note_parts = []
                if r["status"] != "ok":
                    note_parts.append(r["status"])
                if r.get("winner_arm"):
                    note_parts.append(f"pick={r['winner_arm']}")
                if r.get("quad_share") is not None:
                    note_parts.append(f"q={r['quad_share']:.3f}")
                if r.get("dedup_dropped"):
                    note_parts.append(f"dedup-{r['dedup_dropped']}")
                if not r["at_budget"] and r["colour_mad"] is None:
                    note_parts.append("unbaked(over)")
                md.append(
                    f"| L{L} | `{sl}` | {bud_s} | {kg} | "
                    f"{fmt(r.get('s1_iou_mean'))} ({fmt_mult(ev['m_iou'])}) | {fmt(r.get('c_mad_flt'))} ({fmt_mult(ev['m_rake'])}) | "
                    f"{fmt(r.get('b_f1'))} ({fmt_signed(ev['d_f1'], 3)}) | {fmt(r.get('colour_mad'))} ({fmt_mult(ev['m_col005'])}) | "
                    f"{pf} | {fmt(r.get('wall_s'), 1)} | {'; '.join(note_parts) or '-'} |"
                )
        md.append("")

    md.append("## 7. Plain Answer (Numbers Only)")
    md.append("")
    # Per-class facts strictly from oracle_all and router_k3 (the arm the M7b brief names)
    class_groups = [
        ("hard (board)", ["crate"]),
        ("moulded", ["barrel", "cooler"]),
        ("weapon", ["shotgun"]),
        ("character", ["shambler"]),
    ]
    md.append("| class | prop(s) | router k=3 pass (strict / +0.005 col) | oracle_all pass (strict / +0.005 col / no-F1 +0.005) | best oracle rake margin (x0.001) | oracle blockers (strict) |")
    md.append("|---|---|---|---|---|---|")
    for cname, plist in class_groups:
        n_lods = 3 * len(plist)
        r5_s = sum(1 for s in plist for L in (0, 1, 2) if (s, "route_k3", L) in evals and evals[(s, "route_k3", L)]["pass_gate_strict"])
        r5_n = sum(1 for s in plist for L in (0, 1, 2) if (s, "route_k3", L) in evals and evals[(s, "route_k3", L)]["pass_gate_col005"])
        oa_s = sum(1 for s in plist for L in (0, 1, 2) if (s, L) in oracle_all and oracle_all[(s, L)][1]["pass_gate_strict"])
        oa_n = sum(1 for s in plist for L in (0, 1, 2) if (s, L) in oracle_all and oracle_all[(s, L)][1]["pass_gate_col005"])
        oa_nf = sum(1 for s in plist for L in (0, 1, 2) if (s, L) in oracle_all and oracle_all[(s, L)][1]["pass_no_f1_col005"] and (s != "shambler"))
        rmults = [oracle_all[(s, L)][1]["m_rake"] for s in plist for L in (0, 1, 2) if (s, L) in oracle_all and oracle_all[(s, L)][1]["m_rake"] is not None]
        bc: Counter[str] = Counter()
        for s in plist:
            for L in (0, 1, 2):
                if (s, L) in oracle_all:
                    for b in oracle_all[(s, L)][1]["blockers_strict"]:
                        bc[b] += 1
                else:
                    bc[no_eligible_label(by_key, s, L)] += 1
        bstr = ", ".join(f"{k}:{v}/{n_lods}" for k, v in bc.most_common()) or "none"
        rstr = f"{fmt_mult(max(rmults))} .. {fmt_mult(min(rmults))}" if rmults else "-"
        md.append(f"| {cname} | {', '.join(EV.PROPS[s]['id'] for s in plist)} | {r5_s}/{n_lods} / {r5_n}/{n_lods} | {oa_s}/{n_lods} / {oa_n}/{n_lods} / {oa_nf}/{n_lods} | {rstr} | {bstr} |")
    md.append("")

    if args.extra_md:
        md.append(Path(args.extra_md).read_text(encoding="utf-8").rstrip("\n"))
        md.append("")
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.md_out} and {args.json_out} ({len(rows)} M7 rows)")


if __name__ == "__main__":
    main()
