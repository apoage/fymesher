#!/usr/bin/env python3
"""FYM-KL2 measurement harness (pre-registration: KL2_PREREG.md): the KL2 aggressive route against FYM-KL1's measured
aggressive and bake arms on the same inputs. Reuses kl1_study.py's steps; only what differs lives here.

    python scripts/lod/study/kl2_study.py arms   --name N --in IN --faces a,b,c --work ROOT --tex T --fymesher CLI
    python scripts/lod/study/kl2_study.py render --name N --in IN --work ROOT --kl1 KL1ROOT  (reuses KL1's reference)
    python scripts/lod/study/kl2_study.py score  --name N --work ROOT --fymesher CLI
    python scripts/lod/study/kl2_study.py table  --work ROOT --kl1 KL1ROOT --out OUT.md [--names a,b]

arms: `make_lods.py --route aggressive` (no --source: the authored-asset guard runs; exit 2 = refused, recorded).
render: KL1's reference frames (render/ref) are copied when present (same input, same renderer), then kl1_study's
render step renders the KL2 candidates. score: kl1_study's score + `fallback_pct` per map. table: KL1 -> KL2 per cell.
The harness never loads a mesh in Python.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kl1_study as k1  # noqa: E402


def cmd_arms(a) -> int:
    wd = Path(a.work) / a.name
    wd.mkdir(parents=True, exist_ok=True)
    k1.jdump(wd / "input.json", {"in": str(a.inp), "faces": a.faces, "tex": a.tex})
    k1.run_route("aggressive", a, wd)
    return 0


def cmd_render(a) -> int:
    wd = Path(a.work) / a.name
    ref_src = Path(a.kl1) / a.name / "render" / "ref"
    ref_dst = wd / "render" / "ref"
    if (ref_src / "info.json").is_file() and not ref_dst.exists():
        ref_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ref_src, ref_dst)
    return k1.cmd_render(a)


def cmd_score(a) -> int:
    rc = k1.cmd_score(a)
    wd = Path(a.work) / a.name
    sc = k1.jload(wd / "scores.json", {}) or {}
    doc = k1.jload(wd / "aggressive" / "lods.json") or {}
    for e in (doc.get("lods") or [])[1:]:
        r = sc.get(f"aggressive_{e['name']}")
        if r is not None:
            rep = ((e.get("candidates") or {}).get("aggressive") or {}).get("report") or {}
            r["fallback_pct"] = rep.get("fallback_pct")
            geo = ((e.get("candidates") or {}).get("aggressive") or {}).get("geometry") or {}
            r["pick"] = geo.get("pick")
    sk = ((doc.get("aggressive") or {}).get("skins") or {}).get("drop") or {}
    sc["_skin"] = {"invented": sk.get("invented"), "keep_closed_alternative": sk.get("keep_closed_alternative"),
                   "guard": (doc.get("aggressive") or {}).get("guard")}
    k1.jdump(wd / "scores.json", sc)
    return rc


def _mx(d):
    v = [x for x in (d or {}).values() if x is not None]
    return max(v) if v else None


def cmd_table(a) -> int:
    root, kl1 = Path(a.work), Path(a.kl1)
    names = a.names.split(",") if a.names else sorted(p.name for p in root.iterdir() if (p / "input.json").is_file())
    lines = ["| model | LOD | target | KL1: faces, comps, wt, max miss %, PSNR, pass | KL2: faces, comps, wt, max miss %, "
             "fallback %, PSNR, pick, pass | bake PSNR | KL2 - bake dB |",
             "|---|---|---:|---|---|---:|---:|"]
    rows = []
    for n in names:
        s1 = k1.jload(kl1 / n / "scores.json", {}) or {}
        s2 = k1.jload(root / n / "scores.json", {}) or {}
        run2 = k1.jload(root / n / "aggressive.run.json", {}) or {}
        if run2.get("rc") == 2:
            log = (root / n / "aggressive.log")
            line = next((x for x in (log.read_text().splitlines() if log.is_file() else []) if "make_lods:" in x), "")
            lines.append(f"| {n} | all | | | REFUSED (exit 2): {line[:160]} | | |")
            rows.append({"model": n, "refused": True, "line": line})
            continue
        lods = sorted({k.split("_", 1)[1] for k in list(s1) + list(s2) if k.startswith("aggressive_")})
        for lod in lods:
            r1, r2, b = s1.get(f"aggressive_{lod}") or {}, s2.get(f"aggressive_{lod}") or {}, s1.get(f"bake_{lod}")
            ok1, why1 = k1.passes(r1, b) if r1 else (None, [])
            ok2, why2 = k1.passes(r2, b) if r2 else (None, [])
            d = (round(r2["psnr_mean"] - b["psnr_mean"], 2) if (r2.get("psnr_mean") is not None and b
                                                                 and b.get("psnr_mean") is not None) else None)
            rows.append({"model": n, "lod": lod, "target": r2.get("target") or r1.get("target"), "kl1": r1, "kl2": r2,
                         "bake_psnr": (b or {}).get("psnr_mean"), "kl1_pass": ok1, "kl1_why": why1, "kl2_pass": ok2,
                         "kl2_why": why2, "kl2_minus_bake_db": d})

            def cell(r, ok, why, fb=False):
                if not r:
                    return "-"
                s = (f"{r.get('faces')}, {r.get('components')}, {'Y' if r.get('watertight') else 'N'}, "
                     f"{_mx(r.get('ray_miss_pct'))}")
                if fb:
                    s += f", {_mx(r.get('fallback_pct'))}"
                s += f", {r.get('psnr_mean')}"
                if fb:
                    s += f", {r.get('pick')}"
                return s + (", PASS" if ok else ", fail: " + ",".join(why))
            lines.append(f"| {n} | {lod} | {r2.get('target') or r1.get('target')} | {cell(r1, ok1, why1)} | "
                         f"{cell(r2, ok2, why2, True)} | {(b or {}).get('psnr_mean')} | {d} |")
        run1 = s1.get("_aggressive_run") or {}
        lines.append(f"| {n} | run | | KL1 rc {run1.get('rc')}, {run1.get('wall_s')} s, {run1.get('peak_rss_mb')} MB | "
                     f"KL2 rc {run2.get('rc')}, {run2.get('wall_s')} s, {run2.get('peak_rss_mb')} MB | | |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    k1.jdump(Path(a.out).with_suffix(".json"), rows)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("arms", "render", "score", "table"))
    ap.add_argument("--name")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--faces")
    ap.add_argument("--work", required=True)
    ap.add_argument("--kl1", default=None)
    ap.add_argument("--tex", type=int, default=1024)
    ap.add_argument("--fymesher", default="")
    ap.add_argument("--extra", action="append", default=None, metavar="LABEL=PATH")
    ap.add_argument("--out")
    ap.add_argument("--names")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    return {"arms": cmd_arms, "render": cmd_render, "score": cmd_score, "table": cmd_table}[a.step](a)


if __name__ == "__main__":
    raise SystemExit(main())
