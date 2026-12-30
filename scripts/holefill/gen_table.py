#!/usr/bin/env python3
"""FYM-H1 (b) table from gen_models.sh output: per model x arm: quad 5,000 tris (quad share, irregular share,
mean_vis / diag, closed) and decimate 5 % (mean_vis / diag, closed, faces). Usage: gen_table.py <dir> [arms]"""
import json, os, sys
P = sys.argv[1]
ARMS = (sys.argv[2] if len(sys.argv) > 2 else "raw,minimal,refine,fair").split(",")
HELD = {"arena-spar3d-fox", "arena-trellis-bowl", "arena-trellis-sweatshirt", "arena-trellis2-baseball-hat", "arena-trellis2-bowl", "arena-triposg-fox"}


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def cell(d):
    out = {}
    qi, qs, qj = J(f"{d}/quad_info.json"), J(f"{d}/quad_score.json"), J(f"{d}/quad.json")
    if qi and qj:
        lod = qj["lods"][0]
        out["q"] = lod.get("quad_share")
        out["irr"] = lod.get("irregular_share")
        out["qC"] = bool(qi["topology"]["closed_manifold"])
        out["qmv"] = qs["metrics"]["mean_vis"] / qs["d"] if qs and qs.get("status") == "ok" else None
    di, ds = J(f"{d}/dec_info.json"), J(f"{d}/dec_score.json")
    if di:
        out["dF"] = di["topology"]["faces"]
        out["dC"] = bool(di["topology"]["closed_manifold"])
        out["dmv"] = ds["metrics"]["mean_vis"] / ds["d"] if ds and ds.get("status") == "ok" else None
    ci = J(f"{d}/clean_info.json")
    if ci:
        out["cC"] = bool(ci["topology"]["closed_manifold"])
    return out


f = lambda x, s="{:.2f}": "-" if x is None else s.format(x)
print("| model | split | arm | clean closed | quad q / irr | quad mean_vis | quad closed | dec mean_vis | dec closed |")
print("|---|---|---|---|---|---|---|---|---|")
rows = {}
for m in sorted(os.listdir(P)):
    for a in ARMS:
        c = cell(f"{P}/{m}/{a}")
        rows[(m, a)] = c
        if not c:
            continue
        print(f"| {m.replace('arena-', '')} | {'held' if m in HELD else 'dev'} | {a} | {f(c.get('cC'), '{}') if a != 'raw' else '-'} | "
              f"{f(c.get('q'))} / {f(c.get('irr'))} | {f(c.get('qmv'), '{:.2e}')} | {c.get('qC', '-')} | {f(c.get('dmv'), '{:.2e}')} | {c.get('dC', '-')} |")
# mean deltas vs minimal per split
for split in ("dev", "held"):
    ms = sorted({m for (m, _) in rows if (m in HELD) == (split == "held")})
    for a in ARMS:
        if a == "minimal":
            continue
        dq, di, dqm, ddm, n = [], [], [], [], 0
        for m in ms:
            b, c = rows.get((m, "minimal"), {}), rows.get((m, a), {})
            if b.get("q") is not None and c.get("q") is not None:
                dq.append(c["q"] - b["q"]); di.append(c["irr"] - b["irr"])
            if b.get("qmv") and c.get("qmv"):
                dqm.append(c["qmv"] / b["qmv"] - 1)
            if b.get("dmv") and c.get("dmv"):
                ddm.append(c["dmv"] / b["dmv"] - 1)
        avg = lambda v: sum(v) / len(v) if v else float("nan")
        print(f"\n{split} {a} vs minimal: quad share {avg(dq):+.3f} (worst {min(dq, default=float('nan')):+.3f}), irregular {avg(di):+.3f} "
              f"(worst {max(di, default=float('nan')):+.3f}), quad mean_vis {avg(dqm):+.1%}, dec mean_vis {avg(ddm):+.1%} over {len(dq)} models")
