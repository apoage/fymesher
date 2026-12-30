"""Table maker of the FYM-B3 bake study: per-model result JSONs -> one CSV, a markdown table, W / T / L per budget.

    python3 scripts/bake/study/make_table.py RESULTS_DIR [--csv OUT.csv] [--md OUT.md]

RESULTS_DIR holds `<model>.json` files written by run_study.py:
    {"model": str, "cells": {"<pct>": {"<arm>": {"faces": int, "lit": {psnr, psnr_worst, ssim, iou},
                                                  "unlit": {...}, "tex_bytes": int, "seconds": float,
                                                  "peak_rss_mb": float, "note": str}}}}
An arm that failed carries {"error": "..."} instead and is left out of every comparison (listed as n/a).

W / T / L between two arms at one budget: per model, difference of the lit (or unlit) mean PSNR; |d| <= 0.2 dB is a
tie (the study's tie band), larger is a win / loss for the first arm. Models where either arm is missing do not count.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ARMS = ["A1", "A2", "B1", "B2", "B3"]
PCTS = ["25", "10", "4"]
TIE_DB = 0.2
FACE_TOL = 0.01
COLS = ["model", "pct", "arm", "faces", "psnr_lit", "psnr_lit_worst", "psnr_unlit", "ssim_lit", "ssim_unlit",
        "iou", "tex_bytes", "seconds", "peak_rss_mb", "note"]


def _one_line(s: object) -> str:
    return " ".join(str(s).split())


def _is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_results(d: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]


def ok(c: dict | None) -> bool:
    if not isinstance(c, dict) or not c:
        return False
    if "error" in c or c.get("timed_out"):
        return False
    if "rc" in c and c["rc"] != 0:
        return False
    faces = c.get("faces")
    if not isinstance(faces, int) or isinstance(faces, bool) or faces <= 0:
        return False
    lit, unlit = c.get("lit"), c.get("unlit")
    if not (isinstance(lit, dict) and isinstance(unlit, dict)):
        return False
    req = (lit.get("psnr"), lit.get("psnr_worst"), lit.get("ssim"), lit.get("iou"),
           unlit.get("psnr"), unlit.get("ssim"))
    return all(_is_finite_num(v) for v in req)


def _ref_faces(cell: dict, arm: str) -> int | None:
    c = cell.get(arm)
    if isinstance(c, dict) and isinstance(c.get("target_faces"), int) and c["target_faces"] > 0:
        return c["target_faces"]
    a2 = cell.get("A2")
    if ok(a2):
        return a2["faces"]
    return None


def face_mismatch_pct(c: dict, ref_faces: int | None) -> float | None:
    if not ok(c) or not ref_faces or ref_faces <= 0:
        return None
    return (c["faces"] - ref_faces) / ref_faces


def pairs_faces_equal(ca: dict, cb: dict, tol: float = FACE_TOL) -> bool:
    if not (ok(ca) and ok(cb)):
        return False
    fa, fb = ca["faces"], cb["faces"]
    hi = max(fa, fb)
    if hi <= 0:
        return False
    if abs(fa - fb) / hi > tol:
        return False
    for c in (ca, cb):
        tgt = c.get("target_faces")
        if isinstance(tgt, int) and tgt > 0 and abs(c["faces"] - tgt) / tgt > tol:
            return False
    return True


def face_mismatches(results: list[dict], tol: float = FACE_TOL) -> list[dict]:
    out = []
    for r in results:
        for pct in PCTS:
            cell = r.get("cells", {}).get(pct, {})
            for arm in ARMS:
                c = cell.get(arm)
                if not ok(c):
                    continue
                ref = _ref_faces(cell, arm)
                rel = face_mismatch_pct(c, ref)
                if rel is not None and abs(rel) > tol:
                    out.append({"model": r["model"], "pct": pct, "arm": arm, "faces": c["faces"],
                                "ref_faces": ref, "delta_pct": round(rel * 100.0, 1)})
    return out


def rows(results: list[dict]) -> list[dict]:
    out = []
    for r in results:
        for pct in PCTS:
            cell = r.get("cells", {}).get(pct, {})
            for arm in ARMS:
                c = cell.get(arm)
                if c is None:
                    continue
                if not ok(c):
                    reason = c.get("error") if isinstance(c, dict) else None
                    if not reason and isinstance(c, dict):
                        if c.get("timed_out"):
                            reason = "timeout"
                        elif "rc" in c and c["rc"] != 0:
                            reason = f"rc={c['rc']}"
                        else:
                            reason = "invalid cell"
                    out.append({"model": r["model"], "pct": pct, "arm": arm,
                                "note": _one_line("n/a: " + str(reason))})
                    continue
                note = _one_line(c.get("note", ""))
                ref = _ref_faces(cell, arm)
                rel = face_mismatch_pct(c, ref)
                if rel is not None and abs(rel) > FACE_TOL:
                    flag = f"face_mismatch({c['faces']} vs {ref}, {rel * 100:+.1f}%)"
                    note = f"{note}; {flag}" if note else flag
                out.append({"model": r["model"], "pct": pct, "arm": arm, "faces": c.get("faces"),
                            "psnr_lit": c["lit"]["psnr"], "psnr_lit_worst": c["lit"]["psnr_worst"],
                            "psnr_unlit": c["unlit"]["psnr"], "ssim_lit": c["lit"]["ssim"],
                            "ssim_unlit": c["unlit"]["ssim"], "iou": c["lit"]["iou"],
                            "tex_bytes": c.get("tex_bytes"), "seconds": c.get("seconds"),
                            "peak_rss_mb": c.get("peak_rss_mb"), "note": note})
    return out


def wtl(results: list[dict], a: str, b: str, pct: str, mode: str = "lit", tie: float = TIE_DB,
        equal_faces_only: bool = False, face_tol: float = FACE_TOL) -> tuple[int, int, int]:
    w = t = l = 0
    for r in results:
        cell = r.get("cells", {}).get(pct, {})
        ca, cb = cell.get(a), cell.get(b)
        if not (ok(ca) and ok(cb)):
            continue
        if equal_faces_only and not pairs_faces_equal(ca, cb, tol=face_tol):
            continue
        d = ca[mode]["psnr"] - cb[mode]["psnr"]
        if d > tie:
            w += 1
        elif d < -tie:
            l += 1
        else:
            t += 1
    return w, t, l


def best_arm_counts(results: list[dict], pct: str, mode: str = "lit", tie: float = TIE_DB) -> dict[str, int]:
    """Per model: the arm(s) within `tie` of the best PSNR at this budget each get one count."""
    cnt = {a: 0 for a in ARMS}
    for r in results:
        cell = r.get("cells", {}).get(pct, {})
        vals = {a: cell[a][mode]["psnr"] for a in ARMS if ok(cell.get(a))}
        if not vals:
            continue
        top = max(vals.values())
        for a, v in vals.items():
            if v >= top - tie:
                cnt[a] += 1
    return cnt


def mean_psnr(results: list[dict], arm: str, pct: str, mode: str = "lit") -> float | None:
    v = [r["cells"][pct][arm][mode]["psnr"] for r in results if ok(r.get("cells", {}).get(pct, {}).get(arm))]
    return round(sum(v) / len(v), 2) if v else None


def fmt(v) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1.5 else f"{v:.2f}"
    return str(v)


def markdown(results: list[dict]) -> str:
    L = ["| model | % | arm | faces | PSNR lit (worst) | PSNR unlit | SSIM lit / unlit | sil IoU | tex KB | s | RSS MB |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in rows(results):
        if "psnr_lit" not in x:
            L.append(f"| {x['model']} | {x['pct']} | {x['arm']} | - | {x['note']} | | | | | | |")
            continue
        tex = "-" if x["tex_bytes"] is None else f"{x['tex_bytes'] / 1024:.0f}"
        L.append(f"| {x['model']} | {x['pct']} | {x['arm']} | {x['faces']} | {x['psnr_lit']:.2f} ({x['psnr_lit_worst']:.2f}) "
                 f"| {x['psnr_unlit']:.2f} | {x['ssim_lit']:.3f} / {x['ssim_unlit']:.3f} | {x['iou']:.3f} | {tex} "
                 f"| {fmt(x['seconds'])} | {fmt(x['peak_rss_mb'])} |")
    L += ["", "Mean PSNR per arm (lit / unlit), models where the arm exists:", "",
          "| % | " + " | ".join(ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
    for pct in PCTS:
        L.append(f"| {pct} | " + " | ".join(f"{fmt(mean_psnr(results, a, pct))} / {fmt(mean_psnr(results, a, pct, 'unlit'))}"
                                           for a in ARMS) + " |")
    pairs = [("B1", "A1"), ("B1", "A2"), ("B2", "B1"), ("B1", "B3"), ("B3", "A2"), ("A1", "A2")]
    for mode in ("lit", "unlit"):
        L += ["", f"W / T / L ({mode} PSNR, tie band {TIE_DB} dB; first arm's view):", "",
              "| pair | " + " | ".join(f"{p} %" for p in PCTS) + " |", "|---|" + "---:|" * len(PCTS)]
        for a, b in pairs:
            L.append(f"| {a} vs {b} | " + " | ".join("{}W/{}T/{}L".format(*wtl(results, a, b, p, mode)) for p in PCTS) + " |")
        L += ["", f"Equal-face W / T / L ({mode} PSNR, tie band {TIE_DB} dB, |fa-fb|/max <= {FACE_TOL * 100:.0f} %):", "",
              "| pair | " + " | ".join(f"{p} %" for p in PCTS) + " |", "|---|" + "---:|" * len(PCTS)]
        for a, b in pairs:
            L.append(f"| {a} vs {b} | " + " | ".join(
                "{}W/{}T/{}L".format(*wtl(results, a, b, p, mode, equal_faces_only=True)) for p in PCTS) + " |")
        L += ["", f"Best arm per model ({mode}; within {TIE_DB} dB of the best counts):", "",
              "| % | " + " | ".join(ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
        for p in PCTS:
            c = best_arm_counts(results, p, mode)
            L.append(f"| {p} | " + " | ".join(str(c[a]) for a in ARMS) + " |")
    mm = face_mismatches(results)
    if mm:
        L += ["", f"Face-count mismatches (> {FACE_TOL * 100:.0f} % from target / A2):", "",
              "| model | % | arm | faces | ref | delta % |", "|---|---:|---|---:|---:|---:|"]
        for m in mm:
            L.append(f"| {m['model']} | {m['pct']} | {m['arm']} | {m['faces']} | {m['ref_faces']} | {m['delta_pct']:+.1f}% |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    if not a.results_dir.is_dir():
        print(f"error: {a.results_dir} is not a directory", file=sys.stderr)
        return 2
    res = load_results(a.results_dir)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for x in rows(res):
                w.writerow({k: x.get(k, "") for k in COLS})
    md = markdown(res)
    if a.md:
        a.md.write_text(md)
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
