#!/usr/bin/env python3
"""FYM-R5: measure the candidate consolidation signals on the pre-registered 36-model set (scripts/router/data/r5_split.json).

    python3 scripts/router/r5_signals.py --bin FYMESHER --bench ~/.cache/fymesher-bench --work DIR --out SIGNALS.json

Per model, from existing CLI reports (one process at a time, each `timeout -s KILL 900 prlimit --as=12e9`):
`fymesher info` (exact weld), `fymesher info --weld 1e-5 x diag`, `fymesher visibility -o <welded.obj>` (64 dirs).
The router's own signal function (route.consolidation_signals / consolidation_fires) is applied to the same reports.
Table-only extras: boundary-edge share, non-manifold edges, genus and handles per unit area (closed inputs),
hidden-area share, and the double-wall area share by the repo's measure (scripts/structure/owner_scene/scene_score.py
double_walls, python, run in its own process under `prlimit --as=8e9`, only for inputs <= 400k faces).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import route  # noqa: E402

PY_FACE_CAP = 400_000
DW_SNIPPET = (
    "import sys, json; sys.path.insert(0, sys.argv[1]); import scene_score as S; from scene_common import read_obj; "
    "V, F = read_obj(sys.argv[2]); print(json.dumps(S.double_walls(V, F)))"
)


def cli(cmd: list[str], mem: str = "12000000000") -> tuple[dict, float]:
    t0 = time.monotonic()
    p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", f"--as={mem}"] + cmd,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} {cmd[1] if len(cmd) > 1 else ''} rc={p.returncode}: "
                           f"{p.stderr.strip()[-300:]}")
    return json.loads(p.stdout), dt


def measure(bin_: str, mesh: Path, work: Path) -> dict:
    info, t_info = cli([bin_, "info", str(mesh)])
    diag = float(info["bbox_diag"])
    infow, t_w = cli([bin_, "info", str(mesh), "--weld", repr(route.WELD_REL * diag)])
    obj = work / "welded.obj"
    vis, t_vis = cli([bin_, "visibility", str(mesh), "-o", str(obj)])
    sig = route.consolidation_signals(info, infow, vis) if info["topology"]["components"] >= 2 else \
        route.consolidation_signals(info, None, None)
    fired, rules = route.consolidation_fires(sig)
    t = info["topology"]
    faces = int(t["faces"])
    genus = None
    if t["closed_manifold"] and t.get("euler") is not None:
        genus = (2 * int(t["components"]) - int(t["euler"])) // 2
    hs = vis["hidden_share"]
    hidden0 = next((h for h in hs["hidden"] if h["rule"] == "score == 0"), hs["hidden"][0])
    row = dict(sig)
    row.update(
        fired=fired, rules_holding=[r["rule"] for r in rules if r["holds"]],
        faces=faces, boundary_edge_share=int(t["boundary_edges"]) / (1.5 * faces) if faces else None,
        nonmanifold_edges=int(t["nonmanifold_edges"]), closed_manifold=bool(t["closed_manifold"]), genus=genus,
        handles_per_area=(genus / (float(info["area"]) / diag ** 2)) if genus is not None and info.get("area") else None,
        hidden_area_share=float(hidden0["area_share"]),
        seconds={"info": t_info, "info_weld": t_w, "visibility": t_vis},
    )
    if faces <= PY_FACE_CAP:
        t0 = time.monotonic()
        p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=8000000000", sys.executable, "-c",
                            DW_SNIPPET, str(REPO / "scripts" / "structure" / "owner_scene"), str(obj)],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        row["double_wall_area_share"] = json.loads(p.stdout)["area_share"] if p.returncode == 0 else \
            f"error rc={p.returncode}"
        row["seconds"]["double_walls_py"] = time.monotonic() - t0
    else:
        row["double_wall_area_share"] = None  # > 400k faces: not run in python (brief memory rule)
    obj.unlink(missing_ok=True)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bench", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--split", type=Path, default=HERE / "data" / "r5_split.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    split = json.loads(a.split.read_text())
    out = json.loads(a.out.read_text()) if a.out.is_file() else {}
    for cls, rows in split["classes"].items():
        for r in rows:
            if a.only and r["id"] not in a.only:
                continue
            try:
                s = measure(a.bin, a.bench / r["mesh"], a.work)
            except Exception as e:  # noqa: BLE001  (a failing model is a finding, listed)
                s = {"error": str(e)}
            out[r["id"]] = {"class": cls, "split": r["split"]} | s
            print(r["id"], s.get("fired"), s.get("error", ""), file=sys.stderr)
            a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
