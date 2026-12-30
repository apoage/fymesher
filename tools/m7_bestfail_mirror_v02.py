#!/usr/bin/env python3
"""FYM-M7c: expose the current-main router's `routed_best_failing.glb` (written when route.py exits 3) as the
INFORMATIONAL slug route_k3_main_bf under <v01>/geo, so the project's scorer measures it. It is never counted as a router pass:
the router arm is route_k3_main (rc 3 there = no output). No fymesher run here."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m7_route_main_v02 import mesh_sha  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--v02", required=True)
ap.add_argument("--v01", required=True)
a = ap.parse_args()
for meta in sorted(Path(a.v02, "geo").glob("*/route_k3_main/L*/_meta.json")):
    m = json.loads(meta.read_text(encoding="utf-8"))
    bf = meta.parent / "routed_best_failing.glb"
    if m.get("rc") != 3 or not bf.is_file():
        continue
    tris, sha = mesh_sha(bf)
    doc = dict(m, arm="route_k3_main_bf", slug="route_k3_main_bf", status="ok", winner_arm=m.get("best_failing_arm"),
               tris=tris, mesh_sha256=sha, glb=str(bf), at_budget=bool(0 < tris <= 1.02 * m["budget"]),
               note="router rc 3: best guard-FAILING candidate, informational only")
    out = Path(a.v01, "geo", m["short"], "route_k3_main_bf", f"L{m['lod']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "_meta.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"[bf] {m['short']} L{m['lod']}: {doc['winner_arm']} tris={tris}/{m['budget']}")
