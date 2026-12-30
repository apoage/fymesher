"""FYM-RD2 report: rows.json, curves_<model>.png, summary.md, signals.json, predictors.md from run_rd.py work dirs.

Two references (pre-registered in the RD2 hand-back):
  (a) the source with its own maps (RD1); every arm pays for its maps after BC encode + decode;
  (b) the source re-parameterised once (Smart UV) and re-baked at 4096 px: no arm inherits the reference's layout.
      Models with no rendered map: (b) == (a).
Per model and budget the winner = lowest FLIP mean among candidates with R_gpu <= budget (hull.best_under).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import hull
import run_rd

ARM_COLORS = {"a": "#257de0", "b": "#f47230", "c": "#00b894", "d": "#f2a600", "e": "#ee7fac", "f": "#008a17"}
ARM_MARKERS = {"a": "o", "b": "s", "c": "^", "d": "D", "e": "v", "f": "P"}
RD1_BUILD = "fymesher-85455b8 (RD1 run, reused)"
RD2_BUILD = "fymesher-0e9a1907 (out/bin/fymesher-current, main 0e9a190)"


def F_A(r):
    return r.get("flip_mean")


def F_B(r):
    return r.get("flip_mean_b")


def collect(work: Path) -> list[dict]:
    rows = []
    for model in run_rd.MODELS:
        wd = work / model
        cs = run_rd.jload(wd / "cands.json", []) or []
        sc = run_rd.jload(wd / "scores.json", {}) or {}
        sb = run_rd.jload(wd / "scores_b.json", {}) or {}
        rb = run_rd.jload(wd / "refb.json", {}) or {}
        geo = run_rd.jload(wd / "bench_scores.json", {}) or {}
        gd = run_rd.jload(wd / "geod.json", {}) or {}
        for c in cs:
            if c["S"] and c["S"] not in run_rd.S_GRID:
                continue  # off the RD2 grid (S = 256 rows of runs made before the cut)
            r = {"model": model, "name": c["name"], "arm": c["arm"], "faces_target": c["faces_target"],
                 "faces": c["faces"], "S": c["S"], "R_gpu": c["R_gpu"], "R_disk": c.get("R_disk"),
                 "R_disk_png": c.get("R_disk_png"), "mesh_bytes_gpu": c["mesh_bytes_gpu"],
                 "map_bytes_gpu": c["map_bytes_gpu"], "maps": c["maps"]}
            rd1 = model in run_rd.RD1_MODELS and c["arm"] != "d"
            r["build"] = RD1_BUILD if rd1 else RD2_BUILD
            if c.get("height"):
                r["height"] = {k: c["height"][k] for k in ("levels", "strength")}
            s = sc.get(c["name"])
            if s:
                r.update({k: v for k, v in s.items() if k not in ("render", "score_s")})
                r["rendered_tris"] = (s.get("render") or {}).get("rendered_tris")
            if rb.get("ok"):
                b = sb.get(c["name"])
                if b:
                    r.update({f"{k}_b": v for k, v in b.items() if k in ("flip_mean", "flip_worst", "psnr_mean",
                                                                         "psnr_worst", "sil_iou_mean")})
            elif s:  # (b) == (a): no layout to inherit
                r.update(flip_mean_b=s.get("flip_mean"), flip_worst_b=s.get("flip_worst"),
                         psnr_mean_b=s.get("psnr_mean"), psnr_worst_b=s.get("psnr_worst"))
            g = geo.get(f"{c['arm']}_{c['faces_target']}")
            if g:
                r["bench_score"] = g
            gk = c["name"] if c["arm"] == "e" else f"{c['arm']}_{c['faces_target']}"
            if gk in gd:
                r["geod"] = {k: gd[gk][k] for k in ("mean", "rms", "p95", "max", "exact_share", "tris")}
                if c["arm"] == "e":
                    base = gd.get(f"e_base_{c['faces_target']}") or {}
                    r["geod_base_mean"] = base.get("mean")
            rows.append(r)
    return rows


def best(rows, b_kib, f):
    return hull.best_under(rows, b_kib * 1024, lambda r: r["R_gpu"], f)


def margin(rows, b_kib, f):
    """Best FLIP of the arms other than a minus a's best FLIP under the budget (> 0: a leads by that much)."""
    pa = best([r for r in rows if r["arm"] == "a"], b_kib, f)
    po = best([r for r in rows if r["arm"] != "a"], b_kib, f)
    if pa is None or po is None:
        return None
    return round(f(po) - f(pa), 4)


def plot_model(model: str, rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("R_gpu", F_A, "FLIP mean vs reference (a): source maps"),
              ("R_gpu", F_B, "FLIP mean vs reference (b): re-parameterised + re-baked 4096"),
              ("R_disk", F_B, "FLIP mean vs (b), download bytes"),
              ("R_gpu", lambda r: (r.get("geod") or {}).get("mean"), "two-sided distance / diag (displaced for e)")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=110)
    for ax, (rk, f, lab) in zip(axes.ravel(), panels):
        for arm in sorted(run_rd.ARMS):
            ar = [r for r in rows if r["arm"] == arm and r.get(rk) and f(r) is not None]
            if not ar:
                continue
            ax.scatter([r[rk] / 1024 for r in ar], [f(r) for r in ar], s=18, alpha=0.3, color=ARM_COLORS[arm],
                       marker=ARM_MARKERS[arm], linewidths=0)
            pts = [(r[rk], f(r)) for r in ar]
            h = [ar[i] for i in hull.lower_hull(pts)]
            ax.plot([r[rk] / 1024 for r in h], [f(r) for r in h], color=ARM_COLORS[arm], lw=2, marker=ARM_MARKERS[arm],
                    ms=6, label=f"{arm}: {run_rd.ARMS[arm]}")
        for b in run_rd.LADDER_KIB:
            ax.axvline(b, color="#cccccc", lw=0.8, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(("GPU-resident" if rk == "R_gpu" else "download") + " KiB (mesh + UV + maps)", color="#666666")
        ax.set_ylabel(lab + " - lower is better", color="#666666", fontsize=8)
        ax.grid(True, color="#eeeeee", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"{model}: rate-distortion, lower convex hull per arm (faint = every grid point)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def cell(p: dict | None, f) -> str:
    if p is None:
        return "-"
    return f"{p['arm']} {p['faces']}/S{p['S']} {f(p):.4f}"


def main(work: Path, out: Path) -> int:
    import predictors
    import signals

    out.mkdir(parents=True, exist_ok=True)
    rows = collect(work)
    (out / "rows.json").write_text(json.dumps(rows, indent=1, sort_keys=True))
    scored = [r for r in rows if r.get("flip_mean") is not None]
    L = run_rd.LADDER_KIB
    md = ["# FYM-RD2 rate-distortion summary (generated by scripts/rd/report_v2.py)", "",
          f"Ladder (R_gpu KiB): {L}. Arms: " + "; ".join(f"{k} = {v}" for k, v in run_rd.ARMS.items()) + ".",
          f"Builds: new rows {RD2_BUILD}; RD1's six models' arms a/b/c/e/f {RD1_BUILD}.", "",
          "Winner per budget = lowest FLIP mean with R_gpu <= budget; cell = arm faces/S FLIP. (a) = source maps as the "
          "reference; (b) = re-parameterised + re-baked source (no arm inherits a layout); `=` = (b) == (a).", ""]
    # ---- 1. hull per model under (a) and (b)
    md += ["## 1. Winner per budget under reference (a) and (b)", "",
           "| model | ref | " + " | ".join(f"{b}" for b in L) + " |", "|---|---|" + "---|" * len(L)]
    keepuv: dict[str, Any] = {}
    target_a, target_b = {}, {}
    for model in run_rd.MODELS:
        mr = [r for r in scored if r["model"] == model]
        if not mr:
            md.append(f"| {model} | NOT RUN |" + " |" * len(L))
            continue
        rb = run_rd.jload(work / model / "refb.json", {}) or {}
        same = not rb.get("ok")
        wa = [best(mr, b, F_A) for b in L]
        wb = [best([r for r in mr if F_B(r) is not None], b, F_B) for b in L]
        md.append(f"| {model} | a | " + " | ".join(cell(p, F_A) for p in wa) + " |")
        md.append(f"| {model} | b{' =' if same else ''} | " + " | ".join(cell(p, F_B) for p in wb) + " |")
        target_a[model] = [None if p is None else p["map_bytes_gpu"] / p["R_gpu"] for p in wa]
        target_b[model] = [None if p is None else p["map_bytes_gpu"] / p["R_gpu"] for p in wb]
        keepuv[model] = {"same": same, "a_wins_a": [p is not None and p["arm"] == "a" for p in wa],
                         "a_wins_b": [p is not None and p["arm"] == "a" for p in wb],
                         "a_gap_b": [None if p is None else (lambda q: None if q is None else round(F_B(q) - F_B(p), 4))(
                             best([r for r in mr if r["arm"] == "a" and F_B(r) is not None], b, F_B))
                             for p, b in zip(wb, L)],
                         "floor_b": (run_rd.jload(work / model / "scores_a_floor.json", {}) or {}).get("flip_mean"),
                         "margin_a": [margin(mr, b, F_A) for b in L], "margin_b": [margin(
                             [r for r in mr if F_B(r) is not None], b, F_B) for b in L]}
    md.append("")
    # ---- 2. keep-UV survival
    md += ["## 2. Does RD1's 'keep-UV wins from 446 KiB up' survive reference (b)?", "",
           "Per model: budgets >= 446 KiB where arm a wins under (a) / under (b); a's FLIP gap to the (b) winner per "
           "budget (0 = a wins); floor = FLIP of the re-baked reference against (a).", "",
           "| model | (b) == (a) | a wins >=446 under (a) | under (b) | a's gap under (b), 446..8192 | a's lead over the best other arm, 446..8192: (a) -> (b) | floor of (b) |",
           "|---|---|---|---|---|---|---|"]
    hi = [i for i, b in enumerate(L) if b >= 446]
    for model, k in keepuv.items():
        gaps = " ".join("-" if k["a_gap_b"][i] is None else f"{k['a_gap_b'][i]:+.4f}" for i in hi)
        floor = "-" if k["floor_b"] is None else round(k["floor_b"], 4)
        lead = " ".join(f"{'-' if k['margin_a'][i] is None else k['margin_a'][i]:+}->{'-' if k['margin_b'][i] is None else k['margin_b'][i]:+}"
                        if k['margin_a'][i] is not None and k['margin_b'][i] is not None else "-" for i in hi)
        md.append(f"| {model} | {'yes' if k['same'] else 'no'} | {sum(k['a_wins_a'][i] for i in hi)}/{len(hi)} | "
                  f"{sum(k['a_wins_b'][i] for i in hi)}/{len(hi)} | {gaps} | {lead} | {floor} |")
    md.append("")
    # ---- 3. function search
    md += ["## 3. Function search (arm d, terms engine; +brep_patches on CAD; FS12 guard on)", "",
           "Per model: levels emitted / asked; best d point vs the winner at each budget under (b) (FLIP), and the "
           "two-sided distance of d's mesh vs the best geometric distance among all arms at equal or fewer mesh bytes. "
           "Buys bits, rendered = a d point is the (b) winner at some budget or on the pooled (b) lower hull; geometry = "
           "a d mesh has a lower two-sided distance than every other arm's mesh of equal or fewer mesh bytes.", "",
           "| model | emitted / asked | decline why (first) | d on (b) hull | d wins a budget | d vs best FLIP (per budget with a d point) | geo: d vs best at <= d's mesh bytes | buys bits: rendered / geometry |",
           "|---|---|---|---|---|---|---|---|"]
    fs_ans = {}
    for model in run_rd.MODELS:
        g = run_rd.jload(work / model / "geo.json", {}) or {}
        dk = [k for k in g if k.startswith("d_") and k != "d_ladder"]
        if not dk:
            continue
        emitted = [k for k in dk if g[k].get("ok")]
        why = next((g[k].get("why") or g[k].get("err") for k in sorted(dk) if not g[k].get("ok")), "") or ""
        mr = [r for r in scored if r["model"] == model and F_B(r) is not None]
        pooled = [mr[i] for i in hull.lower_hull([(r["R_gpu"], F_B(r)) for r in mr])] if mr else []
        on_hull = any(r["arm"] == "d" for r in pooled)
        wins = [b for b in L if (lambda p: p is not None and p["arm"] == "d")(best(mr, b, F_B))]
        gaps = []
        for b in L:
            pd = best([r for r in mr if r["arm"] == "d"], b, F_B)
            if pd is None:
                continue
            pb = best(mr, b, F_B)
            gaps.append(f"{b}: {F_B(pd):.4f} vs {F_B(pb):.4f} ({pb['arm']})")
        geo_cmp, geo_win = [], False
        geo_rows = {}
        for r in [x for x in rows if x["model"] == model and x.get("geod")]:
            key = (r["arm"], r["faces_target"], r["S"] if r["arm"] == "e" else 0)
            geo_rows.setdefault(key, r)
        for key, r in sorted(geo_rows.items()):
            if key[0] != "d":
                continue
            rivals = [x for k2, x in geo_rows.items() if k2[0] != "d" and x["mesh_bytes_gpu"] <= r["mesh_bytes_gpu"]]
            bestg = min(rivals, key=lambda x: x["geod"]["mean"]) if rivals else None
            if bestg is not None and r["geod"]["mean"] < bestg["geod"]["mean"]:  # no rival = no evidence
                geo_win = True
            geo_cmp.append(f"F{key[1]}: {r['geod']['mean']:.2e} ({r['mesh_bytes_gpu'] // 1024} KiB) vs "
                           + ("none" if bestg is None else f"{bestg['geod']['mean']:.2e} {bestg['arm']}{bestg['faces_target']}"))
        buys_r = on_hull or bool(wins)
        fs_ans[model] = {"emitted": len(emitted), "asked": len(dk), "on_hull_b": on_hull, "wins_b": wins,
                         "geo_win": geo_win, "buys_bits_rendered": buys_r, "buys_bits_geometry": geo_win,
                         "why": why[:160]}
        md.append(f"| {model} | {len(emitted)}/{len(dk)} | {why[:90]} | {'yes' if on_hull else 'no'} | "
                  f"{','.join(map(str, wins)) or 'no'} | {'; '.join(gaps) or '-'} | {'; '.join(geo_cmp) or '-'} | "
                  f"**{'YES' if buys_r else 'no'}** / **{'YES' if geo_win else 'no'}** |")
    md.append("")
    # ---- 4. height map with the displaced distance
    md += ["## 4. Height-map arm (e) with the displaced-geometry distance", "",
           "Two-sided distance / source diagonal (scripts/rd/geodist.py: point-triangle distance to candidate triangles, an upper bound within one sample spacing; not visibility-weighted). Per budget: the "
           "arm with the lowest geometric distance under the budget, e's displaced and undisplaced distance, and the "
           "FLIP (b) winner.", "",
           "| model | budget KiB | best geo arm (distance) | e displaced | e base (undisplaced) | FLIP (b) winner |",
           "|---|---|---|---|---|---|"]
    for model in run_rd.MODELS:
        mr = [r for r in rows if r["model"] == model and r.get("geod")]
        if not any(r["arm"] == "e" for r in mr):
            continue
        for b in L[:3]:
            pg = hull.best_under(mr, b * 1024, lambda r: r["R_gpu"], lambda r: r["geod"]["mean"])
            pe = hull.best_under([r for r in mr if r["arm"] == "e"], b * 1024, lambda r: r["R_gpu"],
                                 lambda r: r["geod"]["mean"])
            pf = best([r for r in scored if r["model"] == model and F_B(r) is not None], b, F_B)
            gtxt = "-" if pg is None else f"{pg['arm']} {pg['faces']} ({pg['geod']['mean']:.2e})"
            etxt = "-" if pe is None else f"{pe['geod']['mean']:.2e} (F{pe['faces']} S{pe['S']}, {pe['geod']['tris']} tris)"
            btxt = "-" if pe is None or pe.get("geod_base_mean") is None else f"{pe['geod_base_mean']:.2e}"
            md.append(f"| {model} | {b} | {gtxt} | {etxt} | {btxt} | "
                      f"{cell(pf, F_B)} |")
    md.append("")
    # ---- empty / declined cells + time
    md += ["## 5. Cells empty / declined, time per step", "", "| model | geo s | refb s | cands s | render s | score s | geod s | "
           "not ok | budgets with no candidate |", "|---|---|---|---|---|---|---|---|---|"]
    for model in run_rd.MODELS:
        t = run_rd.jload(work / model / "times.json", {}) or {}
        g = run_rd.jload(work / model / "geo.json", {}) or {}
        mr = [r for r in scored if r["model"] == model]
        if not g:
            continue
        bad = [k for k, v in sorted(g.items()) if isinstance(v, dict) and v.get("ok") is False]
        empty = [str(b) for b in L if best(mr, b, F_A) is None]
        md.append(f"| {model} | {t.get('geo', '-')} | {t.get('refb', '-')} | {t.get('cands', '-')} | {t.get('render', '-')} | "
                  f"{t.get('score', '-')} | {t.get('geod', '-')} | {', '.join(bad) or 'none'} | {', '.join(empty) or 'none'} |")
    md.append("")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    # ---- signals + predictors
    sig = {}
    for model in run_rd.MODELS:
        src = work / model / "src.glb"
        if src.is_file() and model in target_a:
            sig[model] = signals.model_signals_v2(src, clay=bool(run_rd.MODELS[model].get("clay")))
            sig[model]["kind"] = run_rd.MODELS[model]["kind"]
            sig[model]["map_share_a"] = target_a[model]
            sig[model]["map_share_b"] = target_b[model]
    (out / "signals.json").write_text(json.dumps(sig, indent=1, sort_keys=True))
    names = sorted(k for k in next(iter(sig.values()), {}) if k not in ("kind", "map_share_a", "map_share_b", "faces")
                   and all(isinstance(sig[m].get(k, 0.0), (int, float)) for m in sig))
    pm = ["# FYM-RD2 cheap predictors of the winner's map share (generated by scripts/rd/report_v2.py)", "",
          f"Signals ({len(names)}): {', '.join(names)}. Missing values count as 0 (no colour map: colour signals 0; "
          "no UVs: uv_stretch 0; no vertex colour: vcol_* 0).", ""]
    res = {}
    for ref, tgt in (("b", target_b), ("a", target_a)):
        r = predictors.evaluate(sig, tgt, L, names)
        res[ref] = r
        pm += [f"## Target: winner's map share under reference ({ref})", "",
               "| budget KiB | n | y mean (std) | baseline LOO MAE | best single signals (LOO MAE, Spearman) | best pair nested-LOO MAE (ratio) | pair chosen most | passes |",
               "|---|---|---|---|---|---|---|---|"]
        for row in r["budgets"]:
            if row.get("skipped"):
                pm.append(f"| {row['budget_kib']} | {row['n']} | - | {row.get('base_mae')} | skipped: {row['skipped']} | - | - | - |")
                continue
            singles = "; ".join(f"{s['signal']} {s['loo_mae']} ({s['spearman']})" for s in row["best_single"][:3])
            pm.append(f"| {row['budget_kib']} | {row['n']} | {row['y_mean']} ({row['y_std']}) | {row['base_mae']} | "
                      f"{singles} | {row['pair_nested_mae']} ({row['pair_ratio']}) | "
                      f"{', '.join(f'{p} x{c}' for p, c in row['pair_chosen'])} | {'yes' if row['passes'] else 'no'} |")
        pm += ["", f"Budgets passing: {r['budgets_passing']} of {len(L)} (pre-registered line: >= "
                   f"{predictors.BUDGETS_PASS}). VERDICT ({ref}): **{r['verdict']}**.", ""]
    # post-hoc (NOT pre-registered): the same rules inside the models whose source has a rendered map, where the
    # winner's split is not decided by "is there a map at all"
    sub = {m: v for m, v in sig.items() if v.get("has_colour_map") or v.get("has_normal_map")}
    if len(sub) >= 5:
        r = predictors.evaluate(sub, {m: target_b[m] for m in sub}, L, [n for n in names if not n.startswith("has_")])
        res["b_mapped_posthoc"] = r
        pm += [f"## POST-HOC (not pre-registered): only the {len(sub)} sources with a rendered map, target (b), "
               "the has_* flags removed", "",
               "| budget KiB | n | y mean (std) | baseline LOO MAE | best single signals (LOO MAE, Spearman) | best pair nested-LOO MAE (ratio) | pair chosen most | passes |",
               "|---|---|---|---|---|---|---|---|"]
        for row in r["budgets"]:
            if row.get("skipped"):
                pm.append(f"| {row['budget_kib']} | {row['n']} | - | {row.get('base_mae')} | skipped: {row['skipped']} | - | - | - |")
                continue
            singles = "; ".join(f"{s['signal']} {s['loo_mae']} ({s['spearman']})" for s in row["best_single"][:3])
            pm.append(f"| {row['budget_kib']} | {row['n']} | {row['y_mean']} ({row['y_std']}) | {row['base_mae']} | "
                      f"{singles} | {row['pair_nested_mae']} ({row['pair_ratio']}) | "
                      f"{', '.join(f'{p} x{c}' for p, c in row['pair_chosen'])} | {'yes' if row['passes'] else 'no'} |")
        pm += ["", f"Budgets passing: {r['budgets_passing']} of {len(L)}. Post-hoc verdict: **{r['verdict']}**.", ""]
    pm += ["## Per-model signals and targets", "", "| model | kind | " + " | ".join(names) + " | map share (b) per budget |",
           "|---|---|" + "---|" * (len(names) + 1)]
    for m, s in sig.items():
        pm.append(f"| {m} | {s['kind']} | " + " | ".join(f"{s.get(n, 0):.3g}" for n in names) + " | " +
                  " ".join("-" if v is None else f"{v:.2f}" for v in s["map_share_b"]) + " |")
    (out / "predictors.md").write_text("\n".join(pm) + "\n")
    (out / "predictors.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    (out / "fs_answer.json").write_text(json.dumps(fs_ans, indent=1, sort_keys=True))
    (out / "keepuv.json").write_text(json.dumps(keepuv, indent=1, sort_keys=True))
    for model in run_rd.MODELS:
        mr = [r for r in scored if r["model"] == model]
        if mr:
            plot_model(model, mr, out / f"curves_{model}.png")
    print(json.dumps({"rows": len(rows), "scored": len(scored), "verdict_b": res["b"]["verdict"],
                      "verdict_a": res["a"]["verdict"], "out": str(out)}))
    return 0
