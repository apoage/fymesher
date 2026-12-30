#!/usr/bin/env python3
"""Summarize FYM-X1 results: coverage, policy (a)-(e) ablation, error + structure metrics vs all arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "out/protect_v01"


def _f(v: Any, fmt: str = ".4f") -> str:
    if v in (None, "", "None"):
        return "-"
    return format(float(v), fmt)


def _ratio(a: Any, b: Any) -> str:
    if a in (None, "", "None") or b in (None, "", "None"):
        return "-"
    fa, fb = float(a), float(b)
    if fb <= 1e-12:
        return "1.00x" if fa <= 1e-12 else "inf"
    return f"{fa / fb:.2f}x"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze FYM-X1 benchmark results.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    a = ap.parse_args(argv)

    metas = json.loads((a.out_dir / "coverage_summary.json").read_text(encoding="utf-8"))
    rows = json.loads((a.out_dir / "results.json").read_text(encoding="utf-8"))

    # Index rows: (model, budget_idx, arm) -> row (prefer fresh over stored for mesh-bearing arms)
    rmap: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        k = (r["model"], int(r["budget_idx"]), r["arm"])
        if k not in rmap or (not r.get("stored") and rmap[k].get("stored")):
            rmap[k] = r

    print("=== 1. LABEL COVERAGE PER MODEL ===")
    print(f"{'Model':36s} {'Class':17s} {'F_in':>7s} {'Noisy':>5s} {'Tot%':>6s} {'Pl%':>5s} {'Cyl%':>5s} {'Rev%':>5s} {'Fil%':>5s} {'Rep%':>5s} {'Rims':>4s} {'Sym':>3s} {'RepG':>4s}")
    for m in metas:
        c = m["structure"]["coverage"]
        print(
            f"{m['id']:36s} {m['cls']:17s} {m['input_faces']:7d} {str(m['structure']['is_noisy']):>5s} "
            f"{100*c['total_labeled_area_share']:6.1f} {100*c['planar_area_share']:5.1f} "
            f"{100*c['cyl_cone_sphere_area_share']:5.1f} {100*c['revolve_area_share']:5.1f} "
            f"{100*c['fillet_area_share']:5.1f} {100*c['repeat_area_share']:5.1f} "
            f"{c['n_rim_circles']:4d} {c['n_sym_planes']:3d} {c['n_repeat_groups']:4d}"
        )

    print("\n=== 2. ABLATION TABLE AT LOWEST BUDGET (b2): plain_qem vs prot_a..e vs prot_all ===")
    hdr = f"{'Model':34s} {'Bud':>5s} | {'plain mv':>8s} {'a':>8s} {'b':>8s} {'c':>8s} {'d':>8s} {'e':>8s} {'all':>8s} | {'all/pl':>6s} | {'pl_p->a':>13s} {'sym p->a':>13s} {'inst p->a':>10s}"
    print(hdr)
    for m in metas:
        mid = m["id"]
        b = m["budgets"][2]
        rp = rmap.get((mid, 2, "plain_qem"), {})
        ra = rmap.get((mid, 2, "prot_a"), {})
        rb = rmap.get((mid, 2, "prot_b"), {})
        rc = rmap.get((mid, 2, "prot_c"), {})
        rd = rmap.get((mid, 2, "prot_d"), {})
        re = rmap.get((mid, 2, "prot_e"), {})
        rall = rmap.get((mid, 2, "prot_all"), {})
        pl_s = f"{_f(rp.get('planarity_mean_rel'), '.4f')}->{_f(rall.get('planarity_mean_rel'), '.4f')}"
        sy_s = f"{_f(rp.get('sym_surf_haus_rel'), '.4f')}->{_f(rall.get('sym_surf_haus_rel'), '.4f')}"
        in_s = f"{_f(rp.get('inst_topo_id'), '.2f')}->{_f(rall.get('inst_topo_id'), '.2f')}"
        print(
            f"{mid:34s} {b:5d} | {_f(rp.get('mean_vis'), '.5f'):>8s} {_f(ra.get('mean_vis'), '.5f'):>8s} "
            f"{_f(rb.get('mean_vis'), '.5f'):>8s} {_f(rc.get('mean_vis'), '.5f'):>8s} {_f(rd.get('mean_vis'), '.5f'):>8s} "
            f"{_f(re.get('mean_vis'), '.5f'):>8s} {_f(rall.get('mean_vis'), '.5f'):>8s} | "
            f"{_ratio(rall.get('mean_vis'), rp.get('mean_vis')):>6s} | {pl_s:>13s} {sy_s:>13s} {in_s:>10s}"
        )

    print("\n=== 3. ALL 45 CELLS: prot_all vs plain_qem, bb_best_single, bb_oracle, l07, bl_collapse, bl_planar ===")
    print(f"{'Model':32s} {'B':>5s} | {'prot_all (t,mv,hv,iou,nd)':32s} | {'plain_qem (t,mv)':18s} | {'bb_orac mv':>10s} {'l07 mv':>8s} {'bl_c mv':>8s} {'bl_p mv':>8s} | {'all/pl':>6s}")
    wins_vs_plain = ties_vs_plain = losses_vs_plain = 0
    for m in metas:
        mid = m["id"]
        for bi, b in enumerate(m["budgets"]):
            rp = rmap.get((mid, bi, "plain_qem"), {})
            rall = rmap.get((mid, bi, "prot_all"), {})
            ror = rmap.get((mid, bi, "bb_oracle"), {})
            rl07 = rmap.get((mid, bi, "l07_sil_creases"), {})
            rblc = rmap.get((mid, bi, "bl_collapse")) or rmap.get((mid, bi, "stored_bl_collapse"), {})
            rblp = rmap.get((mid, bi, "bl_planar")) or rmap.get((mid, bi, "stored_bl_planar"), {})

            if rall.get("ok") and rp.get("ok") and rall.get("mean_vis") is not None and rp.get("mean_vis") is not None:
                mva, mvp = float(rall["mean_vis"]), float(rp["mean_vis"])
                if mvp <= 1e-12:
                    ties_vs_plain += 1
                elif mva < 0.97 * mvp:
                    wins_vs_plain += 1
                elif mva > 1.03 * mvp:
                    losses_vs_plain += 1
                else:
                    ties_vs_plain += 1

            pa_s = f"{rall.get('tris_out',0):5d},{_f(rall.get('mean_vis'),'.5f')},{_f(rall.get('haus_vis'),'.3f')},{_f(rall.get('sil_iou_min'),'.3f')},{_f(rall.get('normal_dev_vis_deg'),'.1f')}"
            pl_s = f"{rp.get('tris_out',0):5d},{_f(rp.get('mean_vis'),'.5f')}"
            print(
                f"{mid:32s} {b:5d} | {pa_s:32s} | {pl_s:18s} | {_f(ror.get('mean_vis'),'.5f'):>10s} "
                f"{_f(rl07.get('mean_vis'),'.5f'):>8s} {_f(rblc.get('mean_vis'),'.5f'):>8s} {_f(rblp.get('mean_vis'),'.5f'):>8s} | "
                f"{_ratio(rall.get('mean_vis'), rp.get('mean_vis')):>6s}"
            )
    print(f"\nprot_all vs plain_qem on mean_vis (+-3% tie band): {wins_vs_plain} WIN / {ties_vs_plain} TIE / {losses_vs_plain} LOSE")

    print("\n=== 4. STRUCTURE METRICS AT LOWEST BUDGET (plain_qem vs prot_all vs bl_collapse) ===")
    print(f"{'Model':30s} | {'plan_mean (pl/pr/bl)':23s} | {'flat_wasted (pl/pr/bl)':22s} | {'rim_cv (pl/pr/bl)':19s} | {'sym_h (pl/pr/bl)':22s} | {'inst_id (pl/pr/bl)':18s} | {'crease (pl/pr/bl)':21s}")
    for m in metas:
        mid = m["id"]
        rp = rmap.get((mid, 2, "plain_qem"), {})
        rall = rmap.get((mid, 2, "prot_all"), {})
        rbl = rmap.get((mid, 2, "bl_collapse"), {})
        def tri3(k: str, fmt: str = ".4f") -> str:
            return f"{_f(rp.get(k), fmt)}/{_f(rall.get(k), fmt)}/{_f(rbl.get(k), fmt)}"
        print(
            f"{mid:30s} | {tri3('planarity_mean_rel', '.4f'):23s} | {tri3('flat_tris_wasted', '.0f'):22s} | "
            f"{tri3('rim_seg_cv', '.2f'):19s} | {tri3('sym_surf_haus_rel', '.4f'):22s} | "
            f"{tri3('inst_topo_id', '.2f'):18s} | {tri3('crease_straight_p95_rel', '.4f'):21s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
