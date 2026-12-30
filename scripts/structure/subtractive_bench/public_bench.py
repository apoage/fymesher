"""FYM-FS7: public CAD models with real holes: what the function search finds (cut terms), and the structure arm vs
`fymesher decimate` vs the router (`--families +structure`: its pool plus the structure arm) at 3 budgets: silhouette IoU,
mean_vis (`fymesher bench-score` against the input) and HOLES KEPT (genus of the output from `fymesher info`).
Resumable (rows already in --rows are skipped).

    python public_bench.py --cli FYMESHER --out DIR --rows rows.jsonl MESH@BUDGET ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = HERE.parent / "run.py"
ROUTE = ROOT / "scripts" / "router" / "route.py"


def _json(cmd: list[str], timeout: int) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"_rc": "timeout"}
    if p.returncode != 0:
        return {"_rc": p.returncode, "_err": p.stderr[-300:]}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"_rc": "bad json"}


def measure(cli: str, ref: Path, cand: Path | None) -> dict:
    if cand is None or not Path(cand).is_file():
        return {"ok": False}
    sc = _json([cli, "bench-score", str(ref), str(cand)], 900).get("metrics", {})
    topo = _json([cli, "info", str(cand)], 300).get("topology", {})
    return {"ok": True, "mean_vis": sc.get("mean_vis"), "sil_iou_mean": sc.get("sil_iou_mean"),
            "sil_iou_min": sc.get("sil_iou_min"), "tris": topo.get("faces"), "boundary_edges": topo.get("boundary_edges"),
            "holes_kept": (2 * topo.get("components", 1) - topo.get("euler", 2)) // 2 if "euler" in topo else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("cells", nargs="+")
    a = ap.parse_args()
    done = set()
    if a.rows.is_file():
        done = {json.loads(x)["key"] for x in a.rows.read_text().splitlines() if x.strip()}
    for cell in a.cells[:60]:
        mesh_s, b = cell.rsplit("@", 1)
        mesh = Path(mesh_s)
        key = f"{mesh.parent.name}@{b}"
        if key in done:
            continue
        od = a.out / f"{mesh.parent.name}_{b}"
        od.mkdir(parents=True, exist_ok=True)
        row: dict = {"key": key, "model": mesh.parent.name, "budget": int(b),
                     "input": measure(a.cli, mesh, mesh)}
        # structure (the function search with the cut family), no csg hint
        t = time.time()
        p = subprocess.run(["timeout", "-s", "KILL", "1200", sys.executable, str(RUN), "--in", str(mesh), "--out",
                            str(od / "structure"), "--budget", b, "--engine", "terms", "--no-csg-hint",
                            "--fymesher", a.cli], capture_output=True, text=True)
        pj = od / "structure" / "program.json"
        prog = json.loads(pj.read_text()) if pj.is_file() else {}
        lv = (prog.get("levels") or [{}])[0]
        found = [t_ for t_ in prog.get("terms", [])]
        row["structure"] = {"rc": p.returncode, "seconds": round(time.time() - t, 1),
                            "status": lv.get("status"), "declined_why": lv.get("declined_why"),
                            "families": [t_.get("family") for t_ in found],
                            "cut_terms": [t_.get("math") for t_ in found if t_.get("family") == "cut"][:6],
                            "n_cuts": sum(len((t_.get("params") or {}).get("cuts", [])) for t_ in found
                                          if t_.get("family") == "cut"),
                            "explained_visible_share": (prog.get("decision") or {}).get("explained_visible_share"),
                            **measure(a.cli, mesh, od / "structure" / (lv.get("obj") or "none.obj"))}
        # fymesher decimate at the budget
        dec = od / "decimate.obj"
        subprocess.run([a.cli, "decimate", str(mesh), "-o", str(dec), "--target-faces", b], capture_output=True,
                       timeout=900)
        row["decimate"] = measure(a.cli, mesh, dec)
        # the router (+structure: its pool plus the structure arm, run with this interpreter)
        t = time.time()
        p = subprocess.run(["timeout", "-s", "KILL", "3000", sys.executable, str(ROUTE), "--in", str(mesh), "--budget",
                            b, "--out", str(od / "route"), "--fymesher", a.cli], capture_output=True, text=True)
        rj = od / "route" / "route.json"
        doc = json.loads(rj.read_text()) if rj.is_file() else {}
        w = doc.get("winner") or {}
        st = next((c for c in doc.get("candidates", []) if c.get("arm") == "structure"), {})
        row["router"] = {"rc": p.returncode, "seconds": round(time.time() - t, 1), "status": doc.get("status"),
                         "arm": w.get("arm"), "structure_status": st.get("status"),
                         "structure_guards": st.get("guard_reasons"), **measure(a.cli, mesh, w.get("mesh"))}
        line = json.dumps(row, sort_keys=True)
        with open(a.rows, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
