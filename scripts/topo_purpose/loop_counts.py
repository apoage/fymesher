"""Closed edge-loop lengths of quad outputs: do they follow 'multiples of 4 / powers of two' (FYM-TQ6 section 4)?

Reuses the repo's loop tracer (scripts/spikes/toposcore/loops_and_patches_v12.decompose_quad_edge_loops):
a closed loop = a straight-through edge loop that returns to its start (valence-4 continuation at every vertex);
its length = edges around it = the 'ring count' an artist matches when bridging parts. Pure loops only
(spiral severity < 0.5, the tracer's own threshold).

Usage: python loop_counts.py --manifest out/topo_pairs_v01/pairs_manifest.json --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))
from toposcore.loops_and_patches_v12 import decompose_quad_edge_loops  # noqa: E402
from toposcore.mesh_io import load_poly_mesh  # noqa: E402

FAMILY = {"t2_template": "template (artist-authored)", "rings_quad": "rings", "k4_k3": "rings", "k4_k4": "rings",
          "k4_k4_s12": "rings", "k4_k4_s1": "rings", "k4_k4_colour": "rings"}


def is_pow2(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


def loop_lengths(path: str) -> list[int]:
    info = decompose_quad_edge_loops(load_poly_mesh(path))
    return [lp["n_edges"] for lp in info["loops"]
            if lp["kind"] == "closed" and not lp["is_boundary"] and lp.get("severity", 1.0) < 0.5]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--json")
    ap.add_argument("--max-meshes", type=int, default=80)
    a = ap.parse_args(argv)
    d = json.loads(Path(a.manifest).read_text())
    seen = {}
    for p in d["pairs"]:
        for s in ("side_A", "side_B"):
            x = p[s]
            if x["mesh_path"].endswith(".obj") and x.get("quad_share", 0) > 0.95 and os.path.exists(x["mesh_path"]):
                seen.setdefault((p["model_id"], x["arm"]), x["mesh_path"])
    rows = []
    for (model, arm), path in sorted(seen.items())[: a.max_meshes]:
        L = loop_lengths(path)
        rows.append({"model": model, "arm": arm, "family": FAMILY.get(arm, "field (quadriflow / flow / qd)"),
                     "n_closed": len(L), "lengths": L})
    agg = defaultdict(lambda: {"meshes": 0, "loops": 0, "even": 0, "mult4": 0, "pow2": 0, "mult8": 0})
    for r in rows:
        for key in (r["family"], "ALL"):
            g = agg[key]
            g["meshes"] += 1
            g["loops"] += len(r["lengths"])
            g["even"] += sum(n % 2 == 0 for n in r["lengths"])
            g["mult4"] += sum(n % 4 == 0 for n in r["lengths"])
            g["mult8"] += sum(n % 8 == 0 for n in r["lengths"])
            g["pow2"] += sum(is_pow2(n) for n in r["lengths"])
    summary = {k: {**v, **{f"share_{m}": (v[m] / v["loops"] if v["loops"] else None)
                           for m in ("even", "mult4", "mult8", "pow2")}} for k, v in agg.items()}
    out = {"summary": summary, "rows": rows}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
