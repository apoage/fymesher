"""FYM-RD1 report: rows.json, curves_<model>.png and summary.md from the per-model work directories of run_rd.py.

Per model and arm the operational curve is the lower convex hull (hull.lower_hull) of the arm's points, separately for
each rate (R_gpu, R_disk) and each distortion (PSNR mean as -PSNR, FLIP mean). Per pre-registered budget the best
point under the budget is picked per arm (hull.best_under) and across arms.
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
MEASURES = {"psnr": (lambda r: -r["psnr_mean"] if r.get("psnr_mean") is not None else None, "PSNR mean (dB)"),
            "flip": (lambda r: r.get("flip_mean"), "FLIP mean (masked)")}


def collect(work: Path) -> list[dict]:
    rows = []
    for model in run_rd.MODELS:
        wd = work / model
        cs = run_rd.jload(wd / "cands.json", []) or []
        sc = run_rd.jload(wd / "scores.json", {}) or {}
        geo = run_rd.jload(wd / "bench_scores.json", {}) or {}
        te = run_rd.jload(wd / "tex_err.json", {}) or {}
        for c in cs:
            r = {"model": model, "name": c["name"], "arm": c["arm"], "faces_target": c["faces_target"],
                 "faces": c["faces"], "S": c["S"], "R_gpu": c["R_gpu"], "R_disk": c.get("R_disk"),
                 "R_disk_meshopt": c.get("R_disk_meshopt"), "R_disk_png": c.get("R_disk_png"),
                 "mesh_bytes_gpu": c["mesh_bytes_gpu"], "map_bytes_gpu": c["map_bytes_gpu"],
                 "mesh_rate": c["mesh_rate"], "maps": c["maps"]}
            if c.get("height"):
                r["height"] = {k: c["height"][k] for k in ("levels", "strength")}
            s = sc.get(c["name"])
            if s:
                r.update({k: v for k, v in s.items() if k != "render"})
                r["render"] = s.get("render")
            g = geo.get(f"{c['arm']}_{c['faces_target']}")
            if g:
                r["geo"] = g
            if c["name"] in te:
                r["tex_err"] = te[c["name"]]
            rows.append(r)
    return rows


def hull_rows(rows: list[dict], rate_key: str, meas: str) -> list[dict]:
    f = MEASURES[meas][0]
    pts = [(r[rate_key], f(r)) for r in rows]
    ok = [i for i, p in enumerate(pts) if p[0] is not None and p[1] is not None]
    h = hull.lower_hull([pts[i] for i in ok])
    return [rows[ok[i]] for i in h]


def plot_model(model: str, rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("R_gpu", "psnr"), ("R_gpu", "flip"), ("R_disk", "psnr"), ("R_disk", "flip")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=110)
    for ax, (rk, meas) in zip(axes.ravel(), panels):
        f = MEASURES[meas][0]
        for arm in sorted(run_rd.ARMS):
            ar = [r for r in rows if r["arm"] == arm and r.get(rk) and f(r) is not None]
            if not ar:
                continue
            xs = [r[rk] / 1024 for r in ar]
            ys = [-f(r) if meas == "psnr" else f(r) for r in ar]
            ax.scatter(xs, ys, s=18, alpha=0.3, color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], linewidths=0)
            hr = hull_rows(ar, rk, meas)
            ax.plot([r[rk] / 1024 for r in hr], [-f(r) if meas == "psnr" else f(r) for r in hr], color=ARM_COLORS[arm],
                    lw=2, marker=ARM_MARKERS[arm], ms=7, label=f"{arm}: {run_rd.ARMS[arm]}")
        for b in run_rd.LADDER_KIB:
            ax.axvline(b, color="#cccccc", lw=0.8, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xlabel(("GPU-resident" if rk == "R_gpu" else "download") + " total KiB (mesh + UV + maps)", color="#666666")
        ax.set_ylabel(MEASURES[meas][1] + (" - higher is better" if meas == "psnr" else " - lower is better"),
                      color="#666666")
        ax.grid(True, color="#eeeeee", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(f"{model}: rate-distortion, lower convex hull per arm (faint = every grid point; grey lines = "
                 f"budget ladder)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fmt_pt(r: dict | None, meas: str) -> str:
    if r is None:
        return "-"
    d = f"{r['psnr_mean']:.2f} dB" if meas == "psnr" else f"{r['flip_mean']:.4f}"
    return f"{r['arm']} F{r['faces']} S{r['S']} ({d}; mesh {r['mesh_bytes_gpu'] // 1024} + maps {r['map_bytes_gpu'] // 1024} KiB)"


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4:
        return None
    from scipy.stats import spearmanr

    v = spearmanr(x, y).statistic
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)


def main(work: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = collect(work)
    (out / "rows.json").write_text(json.dumps(rows, indent=1, sort_keys=True))
    lines = ["# FYM-RD1 rate-distortion summary (generated by scripts/rd/report.py)", "",
             f"Ladder (R_gpu, KiB): {run_rd.LADDER_KIB}. Arms: " +
             "; ".join(f"{k} = {v}" for k, v in run_rd.ARMS.items()) + ".", ""]
    scored = [r for r in rows if r.get("psnr_mean") is not None]
    for model in run_rd.MODELS:
        mr = [r for r in scored if r["model"] == model]
        if not mr:
            lines += [f"## {model}", "", "NOT RUN / no scored rows.", ""]
            continue
        plot_model(model, mr, out / f"curves_{model}.png")
        lines += [f"## {model} ({run_rd.MODELS[model]['kind']}, {run_rd.MODELS[model]['licence']})", "",
                  f"![curves](curves_{model}.png)", ""]
        for meas in ("flip", "psnr"):
            f = MEASURES[meas][0]
            lines += [f"Best point under each R_gpu budget by {meas.upper()} (per arm, then overall):", "",
                      "| budget KiB | overall best | " + " | ".join(f"arm {a}" for a in run_rd.ARMS) + " |",
                      "|---|---|" + "---|" * len(run_rd.ARMS)]
            for b in run_rd.LADDER_KIB:
                best = hull.best_under(mr, b * 1024, lambda r: r["R_gpu"], f)
                cells = []
                for a in run_rd.ARMS:
                    p = hull.best_under([r for r in mr if r["arm"] == a], b * 1024, lambda r: r["R_gpu"], f)
                    cells.append("-" if p is None else (f"{p['psnr_mean']:.2f}" if meas == "psnr" else
                                                        f"{p['flip_mean']:.4f}"))
                lines.append(f"| {b} | {fmt_pt(best, meas)} | " + " | ".join(cells) + " |")
            lines.append("")
        hr = hull_rows(mr, "R_gpu", "flip")
        lines += ["Overall lower hull (R_gpu vs FLIP mean), all arms pooled:", "",
                  "| R_gpu KiB | arm | faces | S | mesh KiB | maps KiB | FLIP | PSNR |", "|---|---|---|---|---|---|---|---|"]
        for r in hr:
            lines.append(f"| {r['R_gpu'] / 1024:.0f} | {r['arm']} | {r['faces']} | {r['S']} | "
                         f"{r['mesh_bytes_gpu'] / 1024:.0f} | {r['map_bytes_gpu'] / 1024:.0f} | {r['flip_mean']:.4f} | "
                         f"{r['psnr_mean']:.2f} |")
        lines.append("")
    # finding (i): cheap signals vs the bit split of the winners
    import signals

    lines += ["## Cheap signals of the source vs the bit split of the winning points (FLIP, R_gpu)", "",
              "| model | faces | curv_energy | sharp30_share | colour_grad | colour_std | normal_map_xy | "
              "map share of the winner per budget (64..8192 KiB) | winning arm per budget |", "|---|---|---|---|---|---|---|---|---|"]
    sig_rows = {}
    for model in run_rd.MODELS:
        src = work / model / "src.glb"
        mr = [r for r in scored if r["model"] == model]
        if not src.is_file() or not mr:
            continue
        sg = signals.model_signals(src)
        shares, arms = [], []
        for b in run_rd.LADDER_KIB:
            best = hull.best_under(mr, b * 1024, lambda r: r["R_gpu"], MEASURES["flip"][0])
            shares.append("-" if best is None else f"{best['map_bytes_gpu'] / best['R_gpu']:.2f}")
            arms.append("-" if best is None else best["arm"])
        sig_rows[model] = dict(sg, shares=shares, arms=arms)
        lines.append(f"| {model} | {sg['faces']} | {sg['curv_energy']} | {sg['sharp30_share']} | {sg['colour_grad']} | "
                     f"{sg['colour_std']} | {sg['normal_map_xy']} | {' '.join(shares)} | {' '.join(arms)} |")
    (out / "signals.json").write_text(json.dumps(sig_rows, indent=1, sort_keys=True))
    lines.append("")
    # keep-UV cost and the function search's place, per budget (FLIP)
    lines += ["## What keep-UV (a) and the function search (d) cost against the best arm (FLIP mean, R_gpu)", "",
              "| model | budget KiB | best | best arm | a | d | b |", "|---|---|---|---|---|---|---|"]
    f = MEASURES["flip"][0]
    for model in run_rd.MODELS:
        mr = [r for r in scored if r["model"] == model]
        for b in run_rd.LADDER_KIB:
            best = hull.best_under(mr, b * 1024, lambda r: r["R_gpu"], f)
            if best is None:
                continue
            cell = {}
            for a in "adb":
                p = hull.best_under([r for r in mr if r["arm"] == a], b * 1024, lambda r: r["R_gpu"], f)
                cell[a] = "-" if p is None else f"{p['flip_mean']:.4f} ({p['flip_mean'] - best['flip_mean']:+.4f})"
            lines.append(f"| {model} | {b} | {best['flip_mean']:.4f} | {best['arm']} | {cell['a']} | {cell['d']} | {cell['b']} |")
    lines.append("")
    # empty / declined cells and timings
    lines += ["## Cells empty or declined, and time per step", "", "| model | geo s | cands s | render s | score s | "
              "declined / failed geometry cells | mean bake s |", "|---|---|---|---|---|---|---|"]
    for model in run_rd.MODELS:
        t = run_rd.jload(work / model / "times.json", {}) or {}
        g = run_rd.jload(work / model / "geo.json", {}) or {}
        bad = [k for k, v in sorted(g.items()) if isinstance(v, dict) and v.get("ok") is False]
        dec = [k for k, v in sorted(g.items()) if isinstance(v, dict) and v.get("declined")]
        bs = [v["bake"]["seconds"] for v in g.values() if isinstance(v, dict) and isinstance(v.get("bake"), dict)
              and v["bake"].get("seconds")]
        if not t and not g:
            continue
        lines.append(f"| {model} | {t.get('geo', '-')} | {t.get('cands', '-')} | {t.get('render', '-')} | "
                     f"{t.get('score', '-')} | declined: {', '.join(dec) or 'none'}; not ok: {', '.join(bad) or 'none'} | "
                     f"{(sum(bs) / len(bs)) if bs else 0:.1f} (n={len(bs)}) |")
    lines.append("")
    # finding (ii): renderer-free proxy vs rendered measures
    te = [r for r in scored if isinstance(r.get("tex_err"), dict) and r["tex_err"].get("psnr") is not None]
    lines += ["## Renderer-free proxy: scripts/attrs/tex_err.py vs rendered measures (keep-UV rows)", ""]
    if te:
        lines += ["| model | n | Spearman(tex_err PSNR, rendered PSNR mean) | Spearman(tex_err PSNR, -FLIP mean) |",
                  "|---|---|---|---|"]
        for model in run_rd.MODELS:
            m = [r for r in te if r["model"] == model]
            if m:
                lines.append(f"| {model} | {len(m)} | {spearman([r['tex_err']['psnr'] for r in m], [r['psnr_mean'] for r in m])} | "
                             f"{spearman([r['tex_err']['psnr'] for r in m], [-r['flip_mean'] for r in m])} |")
        lines.append(f"| pooled | {len(te)} | {spearman([r['tex_err']['psnr'] for r in te], [r['psnr_mean'] for r in te])} | "
                     f"{spearman([r['tex_err']['psnr'] for r in te], [-r['flip_mean'] for r in te])} |")
    else:
        lines.append("no rows")
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"rows": len(rows), "scored": len(scored), "out": str(out)}))
    return 0
