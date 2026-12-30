"""FYM-S1b: markdown tables from run_s1b.py summaries ($TMPDIR/structure/summary_s1b_<tag>.json).

usage: python scripts/spikes/structure/report_s1b.py [--main main] [--noise noise] [--abl tag,tag,...] [--out tables_s1b.md]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import out_dir  # noqa: E402

LAM, BEAM = 0.01, 8
TAG = "main"
SHORT = {"box": "box", "cyl": "cyl", "sphere": "sph", "cone": "cone", "extrusion": "ext"}


def load(tag):
    p = out_dir() / f"summary_s1b_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else []


def gt_prog_str(name):
    import gen_testset as G
    obj = G.OBJECTS[name]()
    prog, exact, _ = G._gt_program(name, obj)
    s = " ".join(("+" if t["op"] == "add" else "-") + SHORT[t["solid"]["type"]] for t in prog) or "(none)"
    return s + ("" if exact else " *")


def found_str(r, search=None):
    search = search or sel_search(r)
    hy = r["prog"]["hyps"]
    return " ".join(("+" if op == 0 else "-") + SHORT[hy[i]["type"]] for i, op in search["prog"]) or "(none)"


def sel_search(r, lam=LAM, beam=BEAM):
    return next(s for s in r["prog"]["searches"] if abs(s["lambda"] - lam) < 1e-12 and s["beam"] == beam)


def f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def match_ok(r):
    e = r["prog"].get("eval") or {}
    if not e.get("program_exact"):
        return None
    return e["k_found"] == e["k_gt"] and e["n_matched"] == e["k_gt"]


def param_err(r):
    """worst visible-effect extent error (h) and axis error (deg) over the matched terms"""
    e = r["prog"].get("eval") or {}
    ext, ax, iou = [], [], []
    for m in e.get("matches", []):
        if m.get("found") is None:
            continue
        ext.append(max(m.get("effect_extent_err_vox") or [0]))
        if m.get("axis_err_deg") is not None:
            ax.append(m["axis_err_deg"])
        iou.append(m["iou_effect"])
    return (max(ext) if ext else None, max(ax) if ax else None, min(iou) if iou else None)


def table_main(rows, rounding):
    out = [f"| object | GT program | found (lambda {LAM}, beam {BEAM}) | k found/GT | exact match | worst term IoU (visible) | worst extent err (h) | worst axis err (deg) | J found | J GT | residual to voxels | accepted (fidelity) | time s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["rounding"] != rounding:
            continue
        e = r["prog"].get("eval") or {}
        s = sel_search(r)
        ext, ax, iou = param_err(r)
        mo = match_ok(r)
        acc = r["prog"].get("accepted_terms")
        out.append(f"| {r['name']} | {gt_prog_str(r['name'])} | {found_str(r, s)} | {e.get('k_found')}/{e.get('k_gt')} | "
                   f"{'-' if mo is None else ('yes' if mo else 'NO')} | {f(iou)} | {f(ext, 1)} | {f(ax, 2)} | {s['J']:.4f} | {f(e.get('J_gt'), 4)} | "
                   f"{r['prog']['residual']['to_voxels_frac']:.3f} | {'all' if acc is not None and len(acc) == len(r['prog']['program']) else acc} "
                   f"(resid {r['prog']['residual_accepted']['to_voxels_frac']:.3f}) | {r['prog']['times']['total']:.1f} |" if r["prog"].get("residual_accepted") else
                   f"| {r['name']} | {gt_prog_str(r['name'])} | (none) | 0/{e.get('k_gt')} | - | - | - | - | {s['J']:.4f} | - | 1.000 | - | {r['prog']['times']['total']:.1f} |")
    return "\n".join(out)


def table_matrix(rows, key="found"):
    by = defaultdict(dict)
    for r in rows:
        s = sel_search(r)
        mo = match_ok(r)
        by[r["name"]][r["rounding"]] = f"{found_str(r, s)} {'ok' if mo else ('X' if mo is False else '')}".strip()
    rs = sorted({r["rounding"] for r in rows})
    out = ["| object | GT | " + " | ".join(f"r{k}" for k in rs) + " |", "|---|---|" + "---|" * len(rs)]
    for nm, d in by.items():
        out.append(f"| {nm} | {gt_prog_str(nm)} | " + " | ".join(d.get(k, "-") for k in rs) + " |")
    tot = []
    for k in rs:
        rr = [r for r in rows if r["rounding"] == k and match_ok(r) is not None]
        tot.append(f"{sum(match_ok(r) for r in rr)}/{len(rr)}")
    out.append("| **exact programs recovered** | | " + " | ".join(tot) + " |")
    return "\n".join(out)


def table_lambda(rows):
    lams = sorted({s["lambda"] for s in rows[0]["prog"]["searches"]})
    rs = sorted({r["rounding"] for r in rows})
    out = ["| lambda | " + " | ".join(f"r{k} exact-count / exact-program" for k in rs) + " | stone k (r0-r4) | stone2 k | taper k |",
           "|---|" + "---|" * (len(rs) + 3)]
    for lam in lams:
        cells = []
        for k in rs:
            rr = [r for r in rows if r["rounding"] == k and r["prog"].get("eval", {}).get("program_exact")]
            cnt = sum(len(sel_search(r, lam)["prog"]) == r["prog"]["eval"]["k_gt"] for r in rr)
            cells.append(f"{cnt}/{len(rr)}")
        st = [len(sel_search(r, lam)["prog"]) for r in sorted(rows, key=lambda r: r["rounding"]) if r["name"] == "stone"]
        st2 = [len(sel_search(r, lam)["prog"]) for r in sorted(rows, key=lambda r: r["rounding"]) if r["name"] == "stone2"]
        tp = [len(sel_search(r, lam)["prog"]) for r in sorted(rows, key=lambda r: r["rounding"]) if r["name"] == "taper_hex"]
        out.append(f"| {lam} | " + " | ".join(cells) + f" | {st} | {st2} | {tp} |")
    return "\n".join(out)


def table_lambda_objects(rows, rounding):
    lams = sorted({s["lambda"] for s in rows[0]["prog"]["searches"]})
    out = ["| object (r%d) | GT k | " % rounding + " | ".join(f"k @ {l}" for l in lams) + " |", "|---|---|" + "---|" * len(lams)]
    for r in rows:
        if r["rounding"] != rounding:
            continue
        out.append(f"| {r['name']} | {r['prog'].get('eval', {}).get('k_gt')} | " +
                   " | ".join(f"{len(sel_search(r, l)['prog'])} ({found_str(r, sel_search(r, l))})" for l in lams) + " |")
    return "\n".join(out)


def table_beam(rows):
    beams = sorted({s["beam"] for s in rows[0]["prog"]["searches"]})
    lams = sorted({s["lambda"] for s in rows[0]["prog"]["searches"]})
    out = ["| beam | searches | J worse than beam 8 | median evals | max evals | median ms | max ms |", "|---|---|---|---|---|---|---|"]
    for b in beams:
        worse, ev, tm, n = 0, [], [], 0
        for r in rows:
            for l in lams:
                s, s8 = sel_search(r, l, b), sel_search(r, l, max(beams))
                n += 1
                worse += s["J"] > s8["J"] + 1e-9
                ev.append(s["evals"])
                tm.append(s["time"] * 1000)
        out.append(f"| {b} | {n} | {worse} | {int(np.median(ev))} | {max(ev)} | {np.median(tm):.1f} | {max(tm):.0f} |")
    return "\n".join(out)


def table_cost(rows):
    out = ["| object | r | hypotheses raw / after dedupe | solids / pair / thru / open | exhaustive k<=3 evals | exhaustive J | beam-8 J | beam = global optimum (k<=3) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ex = r.get("exhaustive")
        c = Counter(h["src"].split(":")[0] for h in r["prog"]["hyps"])
        s8 = sel_search(r)
        exs = ex_j = eq = "-"
        if ex:
            best = min((ex[k] for k in ("k1", "k2", "k3")), key=lambda x: x["J"])
            exs = sum(ex[k]["evals"] for k in ("k1", "k2", "k3"))
            ex_j = f"{best['J']:.4f}"
            eq = "yes" if s8["J"] <= best["J"] + 1e-9 else ("beam better (k>3)" if len(s8["prog"]) > 3 else "NO")
        out.append(f"| {r['name']} | {r['rounding']} | {r['prog']['n_hyp_raw']} / {r['prog']['n_hyp']} | {c.get('solid', 0)} / {c.get('pair', 0)} / "
                   f"{c.get('thru', 0)} / {c.get('open', 0)} | {exs} | {ex_j} | {s8['J']:.4f} | {eq} |")
    return "\n".join(out)


def table_hidden(rows):
    out = ["| object | r | term | GT hidden extent (h) | found extent err (h, full solid) | volume-indifferent interval (h, grow) | GT inside interval |",
           "|---|---|---|---|---|---|---|"]
    hid = {"box_boss": 22.0, "two_boxes": 14.7, "occluded_cyl": 18.2}  # occluded: sunk depth of the cylinder (radial)
    for r in rows:
        if r["name"] not in hid:
            continue
        e = r["prog"].get("eval") or {}
        for m in e.get("matches", []):
            if m.get("found") is None or m["gt"] == 0:
                continue
            p = r["prog"]["program"][m["found"]]
            iv = p.get("hidden_interval_cells") or {}
            grow = max([v[1] for v in iv.values()] or [0]) * r["prog"]["cell"] / r["prog"]["h"]
            err = max(m.get("extent_err_vox") or [0])
            ok = "yes" if err <= grow + r["prog"]["cell"] / r["prog"]["h"] else "NO"
            if r["name"] == "occluded_cyl":  # the hidden part is the sunk sector, not an axial end
                ok = ("full cylinder recovered by the primitive (IoU %.2f with the full GT cylinder)" % m["iou_full"]) if m["found_type"] == "cyl" \
                    else "visible D-profile extrusion only (IoU %.2f with the full GT cylinder): volume cannot see the sunk part" % m["iou_full"]
            import gen_testset as G
            hax = G.rotation(r["name"]) @ np.array([0, 0, 1.0])  # the hidden direction is local z for both objects
            spec = json.loads((out_dir(f"programs_{TAG}") / f"{r['stem']}_prog.json").read_text())["program"][m["found"]]["spec"]
            if r["name"] != "occluded_cyl" and spec["type"] == "extrusion" and abs(np.array(spec["w"]) @ hax) < 0.5 and ok == "NO":
                ok = "n/a: hidden side lies in the profile (term axis is horizontal); only axial ends are probed"
            out.append(f"| {r['name']} | {r['rounding']} | {m['found_type']} ({p['src']}) | {hid[r['name']]} | {err:.1f} | 0 .. {grow:.0f} | {ok} |")
    return "\n".join(out)


def table_noise(rows_by_noise):
    out = ["| noise (% of diag) | r | exact programs | count match | median J | median residual |", "|---|---|---|---|---|---|"]
    for nz, rows in rows_by_noise:
        rr = [r for r in rows if r["rounding"] == 2]
        ex = [r for r in rr if match_ok(r) is not None]
        cm = sum(len(sel_search(r)["prog"]) == r["prog"]["eval"]["k_gt"] for r in ex)
        out.append(f"| {nz * 100:.2f} | 2 | {sum(match_ok(r) for r in ex)}/{len(ex)} | {cm}/{len(ex)} | {np.median([sel_search(r)['J'] for r in rr]):.4f} | "
                   f"{np.median([r['prog']['residual']['to_voxels_frac'] for r in rr]):.3f} |")
    return "\n".join(out)


def table_fp(rows):
    out = ["| object | r | lambda 0.01 program | per-term fidelity P90 (h) | draft (h) | accepted terms | residual to voxels (accepted) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["name"] not in ("taper_hex", "stone", "stone2", "fillet_box", "hex_prism"):
            continue
        p = r["prog"]["program"]
        fid = ", ".join(f(t.get("fidelity", {}).get("p90_vox"), 1) for t in p) or "-"
        dr = ", ".join(f(t.get("fidelity", {}).get("draft_vox"), 1) for t in p) or "-"
        ra = r["prog"].get("residual_accepted", {}).get("to_voxels_frac", 1.0)
        out.append(f"| {r['name']} | {r['rounding']} | {found_str(r, sel_search(r))} | {fid} | {dr} | {r['prog'].get('accepted_terms', [])} | {ra:.3f} |")
    return "\n".join(out)


def table_draft_all(rows):
    """Draft diagnostic over every selected extrusion / cylinder term: false alarms on true prisms vs the taper."""
    d_true, d_taper = [], []
    for r in rows:
        acc = r["prog"].get("accepted_terms") or []
        for i, t in enumerate(r["prog"]["program"]):
            if i not in acc:
                continue  # rejected by the fidelity test anyway
            dv = (t.get("fidelity") or {}).get("draft_vox")
            if dv is None:
                continue
            (d_taper if r["name"] == "taper_hex" else d_true).append(abs(dv))
    if not d_true:
        return "(no terms)"
    return (f"ACCEPTED non-tapered extrusion/cylinder terms: n={len(d_true)}, |draft| median {np.median(d_true):.2f} h, P95 {np.percentile(d_true, 95):.2f} h, "
            f"max {max(d_true):.2f} h, > 2 h: {sum(x > 2 for x in d_true)}; accepted taper terms: n={len(d_taper)}, |draft| = "
            f"{', '.join(f'{x:.2f}' for x in d_taper)} h")


def table_curves(rows):
    out = []
    # per chosen type: count, mean params, P95 residual
    for label, key in (("feature curves (open + closed)", "curves"), ("planar loops", "loops")):
        by = defaultdict(list)
        for r in rows:
            for c in r[key]:
                fam = c["choice"].split(":")[0] if not c["choice"].startswith("lines") else ("lines" if "arcs" not in c["choice"] else "lines+arcs")
                by[fam].append((c["params"], c["p95_vox"]))
        out.append(f"\n**{label}: MDL choice, parameter count vs residual (all roundings)**\n")
        out.append("| chosen model | n | median params | median P95 residual (h) | max P95 (h) |")
        out.append("|---|---|---|---|---|")
        for fam, v in sorted(by.items(), key=lambda x: -len(x[1])):
            a = np.array(v)
            out.append(f"| {fam} | {len(a)} | {np.median(a[:, 0]):.0f} | {np.median(a[:, 1]):.2f} | {a[:, 1].max():.2f} |")
    # accuracy vs truth by rounding
    out.append("\n**MDL choice vs ground truth, by rounding** (strict = exact description; relaxed = same number of lines, arcs "
               "or circle/arc family; only curves / loops that match a GT crease / GT loop)\n")
    out.append("| r | loops matched | loops strict | loops relaxed | curves matched | curves strict | curves relaxed | spline/polyline fallbacks |")
    out.append("|---|---|---|---|---|---|---|---|")

    def relaxed(ch, ex):
        if ch == ex:
            return True
        if ex in ("circle", "arc"):
            return ch in ("circle", "arc", "ellipse") or ch.endswith("arcs:1") and ch.startswith("lines:0")
        if ex.startswith("lines:") or ex == "line":
            nl = 1 if ex == "line" else int(ex.split(":")[1].split("+")[0])
            if ch == "line":
                return nl == 1
            return ch.startswith(f"lines:{nl}")
        return False
    for k in sorted({r["rounding"] for r in rows}):
        L = [c for r in rows if r["rounding"] == k for c in r["loops"] if c.get("expect")]
        C = [c for r in rows if r["rounding"] == k for c in r["curves"] if c.get("expect")]
        fb = sum(c["choice"].startswith(("spline", "polyline")) for r in rows if r["rounding"] == k for c in r["loops"] + r["curves"])
        tot = sum(len(r["loops"]) + len(r["curves"]) for r in rows if r["rounding"] == k)
        out.append(f"| {k} | {len(L)} | {sum(c['choice'] == c['expect'] for c in L)} | {sum(relaxed(c['choice'], c['expect']) for c in L)} | "
                   f"{len(C)} | {sum(c['choice'] == c['expect'] for c in C)} | {sum(relaxed(c['choice'], c['expect']) for c in C)} | {fb}/{tot} |")
    # confusion for loops
    conf = Counter((c["expect"], c["choice"]) for r in rows for c in r["loops"] if c.get("expect"))
    out.append("\n**loop confusion (GT expectation -> MDL choice, all roundings, top 15)**: " +
               "; ".join(f"{a} -> {b}: {n}" for (a, b), n in conf.most_common(15)))
    return "\n".join(out)


def table_from_term(rows):
    out = ["| object | " + " | ".join(f"r{k}" for k in sorted({r["rounding"] for r in rows})) + " |",
           "|---|" + "---|" * len({r["rounding"] for r in rows})]
    by = defaultdict(dict)
    tot = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        n = len(r["loops"])
        m = sum(c.get("from_term") is not None for c in r["loops"])
        o = sum(c.get("from_term") is not None or c.get("on_term") is not None for c in r["loops"])
        by[r["name"]][r["rounding"]] = f"{m} / {o} / {n}"
        tot[r["rounding"]][0] += m
        tot[r["rounding"]][1] += n
        tot[r["rounding"]][2] += o
    for nm, d in by.items():
        out.append(f"| {nm} | " + " | ".join(d.get(k, "-") for k in sorted(tot)) + " |")
    out.append("| **all** | " + " | ".join(f"{tot[k][0]} / {tot[k][2]} / {tot[k][1]} ({tot[k][0] / max(1, tot[k][1]):.0%} / {tot[k][2] / max(1, tot[k][1]):.0%})" for k in sorted(tot)) + " |")
    return "\n".join(out)


def table_ablation(main_rows, abl):
    out = ["| variant | r | exact programs | count match (exact objects) | median J | median residual | median time s |", "|---|---|---|---|---|---|---|"]
    for tag, rows in [("main", main_rows)] + abl:
        for k in sorted({r["rounding"] for r in rows}):
            rr = [r for r in rows if r["rounding"] == k]
            ex = [r for r in rr if match_ok(r) is not None]
            if not ex:
                continue
            cm = sum(len(sel_search(r)["prog"]) == r["prog"]["eval"]["k_gt"] for r in ex)
            out.append(f"| {tag} | {k} | {sum(match_ok(r) for r in ex)}/{len(ex)} | {cm}/{len(ex)} | {np.median([sel_search(r)['J'] for r in rr]):.4f} | "
                       f"{np.median([r['prog']['residual']['to_voxels_frac'] for r in rr]):.3f} | {np.median([r['prog']['times']['total'] for r in rr]):.1f} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", default="main")
    ap.add_argument("--noise", default="n0.0005,n0.001")
    ap.add_argument("--abl", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    global TAG
    TAG = a.main
    rows = load(a.main)
    S = []
    S.append("## Program search results (lambda 0.01, beam 8), rounding 2, 0.2 % noise\n\n" + table_main(rows, 2))
    for k in (0, 1, 3, 4):
        if any(r["rounding"] == k for r in rows):
            S.append(f"### rounding {k}\n\n" + table_main(rows, k))
    S.append("## Found program per rounding (ok = exact count and every GT term matched)\n\n" + table_matrix(rows))
    S.append("## Lambda sweep (beam 8)\n\n" + table_lambda(rows) + "\n\n" + table_lambda_objects(rows, 2))
    S.append("## Beam width\n\n" + table_beam(rows))
    S.append("## Search cost / hypothesis space\n\n" + table_cost([r for r in rows if r["rounding"] == 2] + [r for r in rows if r["rounding"] != 2 and r.get("exhaustive")]))
    S.append("## Hidden extents\n\n" + table_hidden(rows))
    nz = [(0.002, rows)] + [(float(t[1:]), load(t)) for t in a.noise.split(",") if t and load(t)]
    S.append("## Noise\n\n" + table_noise(sorted(nz)))
    S.append("## False positives / no structure\n\n" + table_fp(rows) + "\n\nDraft diagnostic: " + table_draft_all(rows))
    S.append("## Curve terms\n" + table_curves(rows))
    S.append("## from_term consistency (cells: loops that ARE a found term's profile / cap / box-face outline (from_term) / that lie on a found term's surface (from_term or on_term) / all exported loops)\n\n" + table_from_term(rows))
    abl = [(t, load(t)) for t in a.abl.split(",") if t and load(t)]
    if abl:
        S.append("## Ablations\n\n" + table_ablation(rows, abl))
    S.append("## Guide validation\n\n" + f"validate-guides exit codes: {dict(Counter(r['validate_exit'] for r in rows))} over {len(rows)} files")
    txt = "\n\n".join(S) + "\n"
    out = Path(a.out) if a.out else out_dir() / "tables_s1b.md"
    out.write_text(txt)
    print(f"wrote {out} ({len(txt)} chars)")


if __name__ == "__main__":
    main()
