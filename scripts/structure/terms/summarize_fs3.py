#!/usr/bin/env python3
"""FYM-FS3: tables (markdown) from the benchmark JSONs under an out dir: recovery per family, level ladders,
real models, negative controls. Usage: summarize_fs3.py <out_dir>  (prints markdown)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def f4(x):
    return "-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))


def recovery(out):
    lines = ["| family | object | n0 | n1 | n2 |", "|---|---|---|---|---|"]
    tot = {}
    for fam in ("deformed", "horn", "curves", "repeat"):
        d = Path(out) / fam / "recover"
        if not d.exists():
            continue
        names = sorted({p.stem.rsplit("_", 1)[0] for p in d.glob("*.json")})
        for nm in names:
            cells = []
            for deg in ("n0", "n1", "n2"):
                f = d / f"{nm}_{deg}.json"
                if not f.exists():
                    cells.append("-")
                    continue
                r = json.loads(f.read_text())
                t = tot.setdefault(fam, [0, 0, 0, 0])
                t[0] += 1
                t[1] += bool(r["recovered"])
                t[2] += bool(r["accepted"])
                # repeat: the pattern (type, count, axis / steps) right but the generator not a recovered term
                e = r.get("err") or {}
                pat = fam == "repeat" and not r["recovered"] and e.get("found") and e.get("count_ok", True) \
                    and e.get("gen_term_ok") is False
                t[3] += bool(r["recovered"] or pat)
                cells.append(("REC" if r["recovered"] else "pattern" if pat else "no") + "/"
                             + ("acc" if r["accepted"] else "rej") + f" {r['seconds']:.0f}s")
            lines.append(f"| {fam} | {nm} | " + " | ".join(cells) + " |")
    summ = [f"{fam}: recovered {t[1]}/{t[0]}, accepted {t[2]}/{t[0]}"
            + (f", pattern right {t[3]}/{t[0]}" if fam == "repeat" else "") for fam, t in tot.items()]
    return "\n".join(lines) + "\n\n" + "; ".join(summ)


def ladders(out):
    lines = ["| family | object | level | tris | term mean_vis (vs design) / sil | decimate | voxel | blender |",
             "|---|---|---|---|---|---|---|---|"]
    wins = {}
    for fam in ("deformed", "horn", "repeat"):
        d = Path(out) / fam / "ladder"
        for f in sorted(d.glob("*_n1.json")) if d.exists() else []:
            r = json.loads(f.read_text())
            for row in r["rows"]:
                t = row["term"]
                cells = []
                for arm in ("decimate", "voxel", "blender"):
                    a = row.get(arm)
                    if not a or "mean_vis" not in a:
                        cells.append(a["status"] if a else "-")
                        continue
                    cells.append(f"{a['mean_vis']:.4f} ({a['tris']}t) / {a['sil_iou_min']:.3f}")
                    if "mean_vis" in t:
                        w = wins.setdefault((fam, arm), [0, 0])
                        w[0] += 1
                        w[1] += t["mean_vis"] < a["mean_vis"]
                tv = f"{t['mean_vis']:.4f} / {t['sil_iou_min']:.3f}" if "mean_vis" in t else t.get("status", "-")
                lines.append(f"| {fam} | {r['name']} | {row['level']} | {row['tris']} | {tv} | " + " | ".join(cells) + " |")
    w = "; ".join(f"{fam} vs {arm}: term lower mean_vis in {b}/{a} cells" for (fam, arm), (a, b) in wins.items())
    return "\n".join(lines) + "\n\n" + w


def reals(out):
    lines = ["| family | model | faces | accepted terms | explained area | levels / notes | s |", "|---|---|---|---|---|---|---|"]
    for fam in ("deformed", "horn", "curves", "repeat"):
        d = Path(out) / fam / "real"
        for f in sorted(d.glob("*.json")) if d.exists() else []:
            if f.stem.endswith("_params") or f.stem.endswith("_guides"):
                continue
            r = json.loads(f.read_text())
            if "accepted_terms" not in r:
                continue
            note = r.get("describe", "")[:90] if fam in ("curves", "repeat") else "; ".join(
                q["describe"][:50] for q in r.get("parts", []) if q.get("accepted"))[:120]
            lv = r.get("levels")
            lines.append(f"| {fam} | {r['name']} | {r['faces']} | {r['accepted_terms']} | {f4(r.get('explained_area'))} | "
                         f"{lv if lv else ''} {note} | {r['seconds']:.0f} |")
    return "\n".join(lines)


def main():
    out = sys.argv[1]
    print("## Recovery\n\n" + recovery(out) + "\n\n## Level ladders (deg n1, mean_vis / diag vs the clean design)\n\n"
          + ladders(out) + "\n\n## Real models and negative controls\n\n" + reals(out))


if __name__ == "__main__":
    main()
