#!/usr/bin/env python3
"""FYM-GM2 tables from run_models.sh / run_synth.sh output (stdlib only).

Usage: tables.py <out_dir> reproduce|stages|input|synth
Per arm dir (<model>/<side>/<arm>/): quad/quad_report.json, score.json, stages/*.obj (FYM_DEBUG_STAGES dumps).
Stage metrics from the poly OBJ dumps: quad share = quads / faces; irregular share = vertices of valence != 4 /
vertices not on a boundary (the report's lod `irregular_share` definition is the CLI's; ours is only used per stage).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

STAGES = ("s1_extract", "s2_cleanup", "s3_imprint", "s4_lod0_reduce", "s5_lod0_refit", "s6_lod0_final")


def poly_stats(p: Path):
    faces = []
    for line in p.read_text().splitlines():
        if line.startswith("f "):
            faces.append([int(t.split("/")[0]) for t in line.split()[1:]])
    if not faces:
        return None
    nq = sum(1 for f in faces if len(f) == 4)
    edges = Counter()
    val = Counter()
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            edges[(min(a, b), max(a, b))] += 1
    for (a, b), _c in edges.items():
        val[a] += 1
        val[b] += 1
    bnd = {v for e, c in edges.items() if c == 1 for v in e}
    inner = [v for v in val if v not in bnd]
    irr = sum(1 for v in inner if val[v] != 4)
    return {"faces": len(faces), "quad_share": nq / len(faces), "irr": irr / max(1, len(inner))}


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def arm_row(d: Path):
    r = load(d / "quad" / "quad_report.json")
    if r is None:
        q = load(d / "quad.json") or {}
        return {"fail": (d / "quad.err").read_text()[-200:].replace("\n", " ") if (d / "quad.err").exists() else "no report", **q}
    rep = r["report"]
    l0 = rep["lods"][0]
    sc = load(d / "score.json") or {}
    t = (d / "time.txt").read_text().split()[-2:] if (d / "time.txt").exists() else ["", ""]
    fl = rep["field"]
    cl = rep.get("close", {})
    return {
        "quad": l0["quad_share"], "irr": l0["irregular_share"], "tris": l0["tris"],         "sing": fl.get("singularities"), "sing_min": fl.get("euler_min_singularities"), "euler_field": fl.get("euler"),
        "close": cl.get("triggered"), "chi_in": cl.get("chi_in"), "chi_out": cl.get("chi_out"), "comp_in": cl.get("components_in"),
        "bnd_in": cl.get("boundary_edges_in"), "offs_sing": rep["extraction"]["offsets"].get("singular_faces"),
        "x_quad": rep["extract_check"]["quad_share"], "x_flip": rep["extraction"]["extract"].get("flipped_after_untangle"),
        "clean_tris": rep["cleanup"].get("tris_left"), "red_quad": l0["reduce"]["quads"] / max(1, l0["reduce"]["quads"] + l0["reduce"]["tris"]),
        "s": t[0], "mb": t[1], "backend": rep.get("backend"), "flow": rep["extraction"].get("flow"),
    }


def f3(x):
    return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def score_key(sc: dict):
    """bench-score visible mean distance / bbox diagonal (metrics.mean_vis / d)."""
    try:
        return f"{sc['metrics']['mean_vis'] / sc['d']:.2e}"
    except Exception:
        return None


def main() -> int:
    out = Path(sys.argv[1])
    what = sys.argv[2]
    if what in ("reproduce", "stages"):
        for m in sorted(p for p in out.iterdir() if p.is_dir()):
            for side in ("raw", "con", "x"):
                for d in sorted((m / side).glob("*/")) if (m / side).exists() else []:
                    if not (d / "quad.json").exists() and not (d / "quad").exists():
                        continue
                    r = arm_row(d)
                    sc = load(d / "score.json") or {}
                    if "fail" in r:
                        print(f"| {m.name} | {side} | {d.name} | FAIL {r['fail']} |")
                        continue
                    if what == "reproduce":
                        print(f"| {m.name} | {side} | {d.name} | {f3(r['quad'])} | {f3(r['irr'])} | {r['tris']} | {score_key(sc)} | "
                              f"{r['comp_in']} | {r['chi_in']} -> {r['chi_out'] if r['close'] else '-'} | {r['bnd_in']} | {r['close']} | {r['sing']} ({r['sing_min']}) | {r['s']} |")
                    else:
                        st = []
                        for s in STAGES:
                            ps = poly_stats(d / "stages" / f"{s}.obj") if (d / "stages" / f"{s}.obj").exists() else None
                            st.append("-" if ps is None else f"{ps['quad_share']:.2f}/{ps['irr']:.2f}")
                        print(f"| {m.name} | {side} | {d.name} | {r['close']} {r['chi_out']} | {r['sing']} | {r['offs_sing']} | {r['x_flip']} | " + " | ".join(st) + f" | {f3(r['quad'])}/{f3(r['irr'])} |")
    elif what == "input":
        for m in sorted(p for p in out.iterdir() if p.is_dir()):
            row = [m.name]
            for side in ("raw", "con"):
                i = load(m / side / "info.json") or {}
                t = i.get("topology", {})
                row.append(f"{t.get('components')} / {t.get('euler')} / {t.get('boundary_edges')} / {t.get('nonmanifold_edges')} / {t.get('faces')}")
            print("| " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
