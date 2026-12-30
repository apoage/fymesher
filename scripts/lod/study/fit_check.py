#!/usr/bin/env python3
"""FYM-LOD1 fit / check of recipes/tree/lod_tree.json (pure python, reads files only).

    python3 scripts/lod/study/fit_check.py --eval DIR [--stored-root DIR] [--tree FILE]
                                           [--md OUT.md] [--json OUT.json]

DIR holds, per model, `<model>.lods.json` (a make_lods.py --route best run: both candidates' reports and facts) and
`<model>.json` (render_eval.py: rendered lit / unlit 6-view PSNR of K = keep-uv, B = bake, A = Blender Decimate keeping
UVs). The auto pick of every cell is recomputed from the stored facts with make_lods.evaluate_rules (the same code the
CLI runs; --route auto runs the same deterministic candidates). FIT models use the STORED study numbers where they exist
(25 / 10 / 4 %: keep-UV = out/attrs_v07 'refuse' arm, bake = out/bake_study_v02 B1n, Blender = B3 A2) and the measured
numbers at 50 %; CHECK models use only fresh renders. Tie band 0.2 dB (lit PSNR, the studies' headline metric).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_lods  # noqa: E402

FIT = ["arena-spar3d-fox", "khr-boombox", "khr-chair-damask", "khr-traffic-cone", "si-shuttle-discovery"]
CHECK = ["khr-lantern", "khr-water-bottle", "obja-diane-iv-louvre-museum-84dbfc"]
TIE = 0.2


def wtl(a, b):
    if a is None or b is None:
        return None
    return "W" if a - b > TIE else ("L" if b - a > TIE else "T")


def load_stored(root: Path) -> dict:
    st = {}
    p = root / "attrs_v07" / "metrics.csv"
    if p.is_file():
        for r in csv.DictReader(open(p)):
            if r["arm"] == "refuse":
                st.setdefault((r["model"], int(r["pct"])), {})["K"] = float(r["psnr"])
    for f in sorted((root / "bake_study_v02" / "results").glob("*.json")):
        d = json.loads(f.read_text())
        for pct, c in d["cells"].items():
            s = st.setdefault((d["model"], int(pct)), {})
            if (c.get("B1n") or {}).get("lit"):
                s["B"] = c["B1n"]["lit"]["psnr"]
            a2 = (c.get("A2") or {}).get("stored") or c.get("A2") or {}
            if a2.get("lit"):
                s["A"] = a2["lit"]["psnr"]
    # FYM-D9Pt: a cell with no usable K / B / A (error-only or empty) is not stored data.
    return {k: v for k, v in st.items() if v}


def cells(eval_dir: Path, tree: dict, stored: dict) -> list[dict]:
    out = []
    for model in FIT + CHECK:
        lp, rp = eval_dir / f"{model}.lods.json", eval_dir / f"{model}.json"
        if not (lp.is_file() and rp.is_file()):
            continue
        doc = json.loads(lp.read_text())
        tex = int(doc.get("tex") or 1024)
        lods = {e["name"]: e for e in doc["lods"][1:]}
        for row in json.loads(rp.read_text())["lods"]:
            e = lods[row["name"]]
            cand = e["candidates"]
            facts = dict(e["facts"])
            if "bake_texels_per_tri" not in facts and e.get("target"):
                facts["bake_texels_per_tri"] = round((tex * tex) / e["target"], 3)
            dec = make_lods.evaluate_rules(tree, facts)
            if dec["pick"] == "bake":
                facts = make_lods.add_bake_facts(facts, cand.get("bake"))
                if cand.get("keep-uv") and cand["keep-uv"].get("ok"):
                    post = make_lods.evaluate_rules(tree, facts, "after_bake")
                    if post:
                        dec = dict(post, first=dec)
            pick = dec["pick"]
            if pick == "bake" and not (cand.get("bake") or {}).get("ok"):
                pick = "keep-uv"  # the CLI's fallback
            meas = {t: r["lit"]["psnr"] for t, r in row["arms"].items()}
            unlit = {t: r["unlit"]["psnr"] for t, r in row["arms"].items()}
            pct = int(round(e["pct"])) if e.get("pct") else None
            use_stored = model in FIT and (model, pct) in stored and pct in (25, 10, 4)
            src = dict(meas)
            if use_stored:
                src.update({k: v for k, v in stored[(model, pct)].items()})
            if "B" not in src:  # bake impossible: 'always bake' falls back to keep-UV like the CLI
                src["B_eff"] = src["K"]
            else:
                src["B_eff"] = src["B"]
            auto = src["K"] if pick == "keep-uv" else src["B_eff"]
            two = "B" in src
            better = None if not two else ("keep-uv" if src["K"] > src["B"] else "bake")
            ck = (cand.get("keep-uv") or {}).get("cheap") or {}
            cb = (cand.get("bake") or {}).get("cheap") or {}
            out.append({"model": model, "set": "fit" if model in FIT else "check", "pct": pct, "target": e["target"],
                        "source": "stored" if use_stored else "measured", "rule": dec["id"], "auto": pick,
                        "best_pick": e.get("route"), "best_rule": (e.get("rule") or {}).get("id"),
                        "K": src["K"], "B": src.get("B"), "B_eff": src["B_eff"], "A": src.get("A"), "AUTO": auto, "oracle": better,
                        "auto_is_oracle": None if not two else (pick == better or abs(src["K"] - src["B"]) <= TIE),
                        "K_faces": (cand.get("keep-uv") or {}).get("faces"), "B_faces": (cand.get("bake") or {}).get("faces"),
                        "meas_K": meas.get("K"), "meas_B": meas.get("B"), "meas_A": meas.get("A"),
                        "unlit_K": unlit.get("K"), "unlit_B": unlit.get("B"),
                        "splat_K": ck.get("splat_psnr"), "splat_B": cb.get("splat_psnr"),
                        "mv_K": ck.get("mean_vis"), "mv_B": cb.get("mean_vis")})
    return out


def summary(rows: list[dict]) -> dict:
    def count(pairs):
        w = [wtl(a, b) for a, b in pairs]
        return f"{w.count('W')}W / {w.count('T')}T / {w.count('L')}L"
    s = {}
    for name, sel in (("fit", [r for r in rows if r["set"] == "fit"]), ("check", [r for r in rows if r["set"] == "check"]),
                      ("all", rows)):
        s24 = [r for r in sel if r["pct"] in (25, 10, 4)]
        for tag, ss in (("", sel), ("_25_10_4", s24)):
            two = [r for r in ss if r["auto_is_oracle"] is not None]
            s[name + tag] = {"cells": len(ss),
                             "auto_vs_keep": count([(r["AUTO"], r["K"]) for r in ss]),
                             "auto_vs_bake": count([(r["AUTO"], r["B_eff"]) for r in ss]),
                             "auto_vs_blender": count([(r["AUTO"], r["A"]) for r in ss if r["A"] is not None]),
                             "oracle_hits": f"{sum(r['auto_is_oracle'] for r in two)}/{len(two)}",
                             "mean_auto": round(sum(r["AUTO"] for r in ss) / max(1, len(ss)), 2),
                             "mean_keep": round(sum(r["K"] for r in ss) / max(1, len(ss)), 2),
                             "mean_blender": round(sum(r["A"] for r in ss if r["A"] is not None) / max(1, len(ss)), 2)}
    return s


def cheap_agreement(rows: list[dict]) -> dict:
    """Does the cheap score rank the two candidates like the RENDERED PSNR (fresh renders only: the cheap score was
    computed on these exact meshes)? Pairs within the 0.2 dB render tie band are counted apart."""
    res = {}
    for metric, (ka, kb, lower) in {"splat_psnr": ("splat_K", "splat_B", False),
                                    "mean_vis": ("mv_K", "mv_B", True)}.items():
        for ref in ("lit", "unlit"):
            for scope, pcts in (("25_10_4", (25, 10, 4)), ("all", (50, 25, 10, 4))):
                agree = dis = tie = 0
                for r in rows:
                    if r["pct"] not in pcts:
                        continue
                    a, b = r[ka], r[kb]
                    ra, rb = (r["meas_K"], r["meas_B"]) if ref == "lit" else (r["unlit_K"], r["unlit_B"])
                    if None in (a, b, ra, rb):
                        continue
                    if abs(ra - rb) <= TIE:
                        tie += 1
                        continue
                    cheap_k = (a < b) if lower else (a > b)
                    (agree := agree + 1) if cheap_k == (ra > rb) else (dis := dis + 1)
                res[f"{metric}_vs_{ref}_{scope}"] = {"agree": agree, "disagree": dis, "render_ties": tie}
    # the full --route best decision (budget first, then splat_psnr) vs the rendered lit winner
    agree = dis = tie = 0
    for r in rows:
        if r["meas_B"] is None or r["best_pick"] not in ("keep-uv", "bake"):
            continue
        if abs(r["meas_K"] - r["meas_B"]) <= TIE:
            tie += 1
            continue
        better = "keep-uv" if r["meas_K"] > r["meas_B"] else "bake"
        (agree := agree + 1) if r["best_pick"] == better else (dis := dis + 1)
    res["route_best_vs_lit_all"] = {"agree": agree, "disagree": dis, "render_ties": tie}
    return res


def markdown(rows, summ, agree) -> str:
    L = ["| set | model | % | src | rule | auto | keep-UV | bake | Blender | auto | best pick | splat K / B | oracle? |",
         "|---|---|---:|---|---|---|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        b = "-" if r["B"] is None else f"{r['B']:.2f}"
        a = "-" if r["A"] is None else f"{r['A']:.2f}"
        sp = "-" if r["splat_K"] is None else f"{r['splat_K']:.1f} / {r['splat_B'] if r['splat_B'] is not None else '-'}"
        o = "-" if r["auto_is_oracle"] is None else ("yes" if r["auto_is_oracle"] else "NO")
        L.append(f"| {r['set']} | {r['model'][:22]} | {r['pct']} | {r['source'][0]} | {r['rule']} | {r['auto']} | "
                 f"{r['K']:.2f} ({r['K_faces']}) | {b} ({r['B_faces']}) | {a} | **{r['AUTO']:.2f}** | {r['best_pick']} | {sp} | {o} |")
    L += ["", "| scope | cells | auto vs always keep-UV | auto vs always bake | auto vs Blender | oracle | mean auto / keep / Blender |",
          "|---|---:|---|---|---|---|---|"]
    for k, v in summ.items():
        L.append(f"| {k} | {v['cells']} | {v['auto_vs_keep']} | {v['auto_vs_bake']} | {v['auto_vs_blender']} | "
                 f"{v['oracle_hits']} | {v['mean_auto']} / {v['mean_keep']} / {v['mean_blender']} |")
    L += ["", "| cheap score vs rendered ranking | agree | disagree | render ties (<= 0.2 dB) |", "|---|---:|---:|---:|"]
    for k, v in agree.items():
        L.append(f"| {k} | {v['agree']} | {v['disagree']} | {v['render_ties']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, type=Path)
    # GLM-D9F (audit D9 P3-5): the stored study numbers live under the checkout's out/ (attrs_v07, bake_study_v02);
    # relative to the repo, or $FYMESHER_OUT / --stored-root when they sit elsewhere. Never a home path.
    ap.add_argument(
        "--stored-root", type=Path,
        default=Path(os.environ.get("FYMESHER_OUT") or (HERE.parents[2] / "out")),
        help="dir holding attrs_v07/ and bake_study_v02/ (default: <repo>/out, or $FYMESHER_OUT)",
    )
    ap.add_argument("--tree", type=Path, default=make_lods.DEFAULT_TREE)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--measured-only", action="store_true", help="ignore the stored study numbers (fresh renders only)")
    ap.add_argument("--r5", type=float, default=None, help="override the R5 ratio threshold (fit sweep)")
    a = ap.parse_args(argv)
    tree = make_lods.load_tree(a.tree)
    if a.r5 is not None:
        for r in tree["rules"]:
            if r["id"].startswith("R5"):
                r["all"][0]["value"] = a.r5
    stored = {} if a.measured_only else load_stored(a.stored_root)
    if not a.measured_only and not stored:
        # FYM-D9P P3-3: without stored data the K / B / A columns of the FIT cells silently shrink to fresh renders.
        print(f"fit_check: warning: no stored study numbers found under {a.stored_root} (attrs_v07/metrics.csv, "
              "bake_study_v02/results/*.json); continuing with fresh renders only. Pass --stored-root DIR (or set "
              "$FYMESHER_OUT) to a checkout's out/ that holds them, or --measured-only to silence this.",
              file=sys.stderr)
    rows = cells(a.eval, tree, stored)
    summ, agree = summary(rows), cheap_agreement(rows)
    md = markdown(rows, summ, agree)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "summary": summ, "cheap_agreement": agree}, indent=1))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
