"""FYM-FS13 study: `run.py --regions partial` vs plain `fymesher decimate` at equal faces (FS13_PREREG.md).

    python3 study.py --models name=path[:prep],... --budgets 500,2000,8000 --out DIR --cli CLI [--python PY]

`:prep` = the input is first decimated to 200000 faces with the CLI and that mesh is the input of both arms.
Per model: one partial run (all budgets, --timeout 300, wall time + peak RSS by /usr/bin/time), then per level with a
mesh: plain decimate to the SAME face count, `fymesher bench-score` of both against the (prepared) input; when the
partial output differs from the plain one, a decimate ladder (x0.6, x0.8, x1.25, x1.6 faces) gives the faces plain
decimation needs for the partial output's mean_vis (log-log interpolation). Writes DIR/study.json + DIR/table.md.
Sequential; every child under timeout -s KILL and prlimit.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LADDER = (0.6, 0.8, 1.25, 1.6)
PREP_FACES = 200_000
TIE = 0.01
DB1 = 1.122


def sh(cmd: list[str], timeout: int = 900) -> tuple[int, str, str]:
    full = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000"] + cmd
    p = subprocess.run(full, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def score(cli: str, ref: Path, cand: Path) -> dict:
    rc, out, err = sh([cli, "bench-score", str(ref), str(cand)], 600)
    if rc != 0:
        return {"status": f"rc {rc}"}
    d = json.loads(out)
    m = d.get("metrics") or {}
    return {"status": d.get("status"), "mean_vis": m.get("mean_vis"), "watertight": m.get("watertight"),
            "boundary_edges": m.get("boundary_edges"), "sil_iou_mean": m.get("sil_iou_mean"), "tris": d.get("tris_out")}


def decimate(cli: str, inp: Path, out: Path, n: int) -> bool:
    """The ladder probe: `decimate` wrote a mesh for target `n`. FYM-BH1 / BH1v: exit 4 = written OVER budget (the probe
    is "did it write", the caller compares the face count), so 0 and 4 both count."""
    rc, _, _ = sh([cli, "decimate", str(inp), "-o", str(out), "--target-faces", str(n)], 900)
    return rc in (0, 4) and out.is_file()


def faces_needed(ladder: list[tuple[int, float]], target: float) -> float | None:
    pts = sorted((n, e) for n, e in ladder if e and e > 0)
    for (n0, e0), (n1, e1) in zip(pts, pts[1:]):
        if (e0 - target) * (e1 - target) <= 0 and e0 != e1:
            t = (math.log(target) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return math.exp(math.log(n0) + t * (math.log(n1) - math.log(n0)))
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--budgets", default="500,2000,8000")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--no-ladder", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res_path = a.out / "study.json"
    results = json.loads(res_path.read_text()) if res_path.is_file() else {}
    for item in a.models.split(","):
        name, spec = item.split("=", 1)
        prep = spec.endswith(":prep")
        path = Path(spec[:-5] if prep else spec)
        if name in results and results[name].get("done"):
            continue
        md = a.out / name
        md.mkdir(parents=True, exist_ok=True)
        inp = path
        row: dict = {"input": path.name, "prepared": prep}
        if prep:
            inp = md / "input_200k.obj"
            if not inp.is_file() and not decimate(a.cli, path, inp, PREP_FACES):
                row["error"] = "prep decimate failed"
                results[name] = row
                res_path.write_text(json.dumps(results, indent=1))
                continue
        tf = md / "time.txt"
        cmd = ["/usr/bin/time", "-f", "%e %M", "-o", str(tf), "timeout", "-s", "KILL", "900", "prlimit",
               "--as=12000000000", a.python, str(HERE / "run.py"), "--in", str(inp), "--out", str(md / "partial"),
               "--levels", a.budgets, "--engine", "terms", "--regions", "partial", "--fymesher", a.cli,
               "--timeout", str(a.timeout)]
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        row["rc"] = p.returncode
        try:
            sec, kb = tf.read_text().split()[-2:]
            row["seconds"], row["peak_rss_mb"] = float(sec), round(int(kb) / 1024, 1)
        except Exception:
            pass
        pj = md / "partial" / "program.json"
        prog = json.loads(pj.read_text()) if pj.is_file() else {}
        row["status"] = prog.get("status")
        row["why"] = (prog.get("decision") or {}).get("why")
        rp = prog.get("regions_partial") or []
        row["regions"] = [{"term": r["term"], "accepted": r["accepted"], "drawn": r["drawn_if_accepted"],
                           "visible_share": r.get("visible_share"), "loss_h": r["residual_h"].get("loss_h"),
                           "bias_h": r["residual_h"].get("bias_h")} for r in rp]
        row["whole_accepted_regions"] = sum(1 for r in prog.get("regions") or [] if r.get("accepted"))
        row["explained_visible_share"] = (prog.get("decision") or {}).get("explained_visible_share")
        cells = []
        for lv in prog.get("levels") or []:
            cell = {"budget": lv["level"], "status": lv.get("status"), "tris": lv.get("tris")}
            part = (lv.get("residual") or {}).get("partial") or {}
            cooks = part.get("cooks") or []
            cell["pieces_redrawn"] = sum(1 for x in (cooks[-1]["pieces"] if cooks else []) if x.get("emitted"))
            cell["pieces_dropped"] = sum(1 for x in (cooks[-1]["pieces"] if cooks else []) if not x.get("emitted"))
            cell["cooks"] = [(c["cook_budget"], c["cooked_tris"], c["after_regions_tris"]) for c in cooks]
            mesh = md / "partial" / f"level_{lv['level']}.obj"
            if prog.get("status") != "ok" or not mesh.is_file():
                cell["result"] = "partial gave no mesh"
                cells.append(cell)
                continue
            n = int(lv["tris"])
            sp = score(a.cli, inp, mesh)
            dpath = md / f"dec_{n}.obj"
            sd = score(a.cli, inp, dpath) if (dpath.is_file() or decimate(a.cli, inp, dpath, n)) else {"status": "fail"}
            cell.update(partial=sp, plain=sd)
            if sd.get("tris") is not None and sd["tris"] > 1.02 * n:
                cell["plain_stalls_at"] = sd["tris"]
            if sp.get("mean_vis") is not None and sd.get("mean_vis") is not None and "plain_stalls_at" not in cell:
                r_ = sp["mean_vis"] / max(sd["mean_vis"], 1e-30)
                cell["ratio_partial_over_plain"] = r_
                cell["result"] = "tie" if abs(r_ - 1) <= TIE else ("win" if r_ < 1 else "loss")
                cell["worse_than_1dB"] = r_ > DB1
                changed = cell["pieces_redrawn"] > 0 or row["whole_accepted_regions"] > 0
                if changed and not a.no_ladder:
                    lad = [(n, sd["mean_vis"])]
                    for f in LADDER:
                        k = max(4, int(round(n * f)))
                        dp = md / f"dec_{k}.obj"
                        s2 = score(a.cli, inp, dp) if (dp.is_file() or decimate(a.cli, inp, dp, k)) else {}
                        if s2.get("mean_vis"):
                            lad.append((k, s2["mean_vis"]))
                    cell["ladder"] = lad
                    fn = faces_needed(lad, sp["mean_vis"])
                    cell["plain_faces_for_same_error"] = fn
                    cell["faces_saved"] = None if fn is None else fn - n
                elif not changed:
                    cell["plain_faces_for_same_error"] = n
                    cell["faces_saved"] = 0
            cells.append(cell)
        # FS13's own effect: the same run without the switch (today's terms engine) where a piece was redrawn
        if any(c.get("pieces_redrawn") for c in cells):
            cmdw = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", a.python, str(HERE / "run.py"),
                    "--in", str(inp), "--out", str(md / "whole"), "--levels", a.budgets, "--engine", "terms",
                    "--fymesher", a.cli, "--timeout", str(a.timeout)]
            pw = subprocess.run(cmdw, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            row["whole_rc"] = pw.returncode
            for c in cells:
                wm = md / "whole" / f"level_{c['budget']}.obj"
                if c.get("pieces_redrawn") and wm.is_file() and (c.get("partial") or {}).get("mean_vis"):
                    sw = score(a.cli, inp, wm)
                    c["whole"] = sw
                    if sw.get("mean_vis"):
                        r2 = c["partial"]["mean_vis"] / max(sw["mean_vis"], 1e-30)
                        c["ratio_partial_over_whole"] = r2
                        c["vs_whole"] = "tie" if abs(r2 - 1) <= TIE else ("win" if r2 < 1 else "loss")
        for c in cells:
            if c.get("pieces_redrawn") == 0 and c.get("partial"):
                c["vs_whole"] = "identical (nothing redrawn)"
        row["cells"] = cells
        row["done"] = True
        results[name] = row
        res_path.write_text(json.dumps(results, indent=1))
        print(name, row.get("rc"), row.get("seconds"), [(c["budget"], c.get("result"), c.get("faces_saved"))
                                                         for c in cells], flush=True)
    # table
    lines = ["| model | rc | s | peak MB | whole acc. | regions acc./drawn/all | budget | tris | pieces redrawn | "
             "mean_vis partial | mean_vis plain | ratio | result | faces saved | vs today (whole) | ratio vs whole |",
             "|" + "---|" * 16]
    for name, row in results.items():
        regs = row.get("regions") or []
        ra = f"{sum(r['accepted'] for r in regs)}/{sum(r['accepted'] and r['drawn'] for r in regs)}/{len(regs)}"
        for c in row.get("cells") or [{}]:
            sp, sd = c.get("partial") or {}, c.get("plain") or {}
            fs = c.get("faces_saved")
            lines.append(f"| {name} | {row.get('rc')} | {row.get('seconds')} | {row.get('peak_rss_mb')} | "
                         f"{row.get('whole_accepted_regions')} | {ra} | {c.get('budget')} | {c.get('tris')} | "
                         f"{c.get('pieces_redrawn')} | {'-' if sp.get('mean_vis') is None else format(sp['mean_vis'], '.3e')} | "
                         f"{'-' if not sd or sd.get('mean_vis') is None else format(sd['mean_vis'], '.3e')} | "
                         f"{'-' if c.get('ratio_partial_over_plain') is None else format(c['ratio_partial_over_plain'], '.3f')} | "
                         f"{c.get('result', 'plain stalls at ' + str(c.get('plain_stalls_at')) if c.get('plain_stalls_at') else '-')} | "
                         f"{'-' if fs is None else round(fs)} | {c.get('vs_whole', '-')} | "
                         f"{'-' if c.get('ratio_partial_over_whole') is None else format(c['ratio_partial_over_whole'], '.3f')} |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
