"""FYM-S1: re-score stored pipeline results (no re-run) -> $TMPDIR/structure/summary_<tag>.json.

usage: python scripts/spikes/structure/reeval.py --tag main
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import out_dir  # noqa: E402
from evaluate import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    md, rd = out_dir("meshes"), out_dir("results")
    old = {(e["name"], e["rounding"]): e for e in json.loads((out_dir() / f"summary_{a.tag}.json").read_text())}
    out = []
    for p in sorted(rd.glob(f"*_{a.tag}.json")):
        res = json.loads(p.read_text())
        gt = json.loads((md / (Path(res["mesh"]).stem + ".gt.json")).read_text())
        ev = evaluate(res, gt)
        o = old.get((ev["name"], ev["rounding"]), {})
        ev["noise"], ev["denoise"] = o.get("noise"), o.get("denoise")
        out.append(ev)
    order = {k: i for i, k in enumerate(old)}
    out.sort(key=lambda e: order.get((e["name"], e["rounding"]), 1e9))
    (out_dir() / f"summary_{a.tag}.json").write_text(json.dumps(out, default=float))
    print("re-scored", len(out))


if __name__ == "__main__":
    main()
