"""FYM-S1b: curve terms on REAL feature dumps (read-only inputs from the repo's out/, <= 300k tris; never ~/game_props).
The feature edges (`fymesher features --dump` or a stored features.json) are chained into curves split at junctions,
each curve gets the MDL curve term (curve_terms.fit_curve), and the fitted curves are exported as strokes[kind=feature]
(closed planar ones also as loops[keep=soft]: no program terms exist here) and checked with `fymesher validate-guides`.
No ground truth: reported are the chosen model, parameter count and residual per curve.

usage: python scripts/spikes/structure/real_curves.py <mesh.glb|obj> [--dump features.json] [--mode voting|dihedral]
         [--tag name] [--out dir]
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import find_cli, load_obj, out_dir, walk_cycles  # noqa: E402
from curve_terms import MIN_LEN_VOX, MIN_PTS, TOL_VOX, describe, fit_curve, sample_model  # noqa: E402


def load_mesh(p):
    if str(p).endswith(".obj"):
        return load_obj(p)
    import trimesh  # glb reading only (the spike's own code stays numpy/scipy)
    m = trimesh.load(p, force="mesh", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mesh")
    ap.add_argument("--dump", help="existing features.json for this exact mesh (vertex indices); else run the CLI")
    ap.add_argument("--mode", default="voting")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    od = Path(a.out) if a.out else out_dir("real")
    od.mkdir(parents=True, exist_ok=True)
    tag = a.tag or Path(a.mesh).stem
    V, F = load_mesh(a.mesh)
    if len(F) > 300000:
        raise SystemExit("> 300k tris: not run locally (brief limit)")
    cli = find_cli()
    if a.dump:
        E = np.array(json.loads(Path(a.dump).read_text())["edges"], np.int64).reshape(-1, 2)
        src = a.dump
    else:
        dp = od / f"{tag}_feat.json"
        r = subprocess.run([str(cli), "features", str(a.mesh), "--mode", a.mode, "--dump", str(dp)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"features failed: {r.stderr.strip()}")
        E = np.array(json.loads(dp.read_text())["edges"], np.int64).reshape(-1, 2)
        src = f"fymesher features --mode {a.mode}"
    # sanity: the dump indexes this mesh (every feature edge is a mesh edge)
    me = {tuple(sorted(e)) for f in F for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    on_mesh = float(np.mean([tuple(sorted(e)) in me for e in E])) if len(E) else 0.0
    el = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    h = float(np.median(el))
    chains = walk_cycles([tuple(e) for e in E], split_at_junctions=True)
    rows, strokes, loops = [], [], []
    skipped = 0
    for k, (vs, closed) in enumerate(chains):
        P = V[vs]
        length = float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1).sum())
        if len(P) < MIN_PTS or length < MIN_LEN_VOX * h:
            skipped += 1
            continue
        best, cands = fit_curve(P, closed, h)
        rows.append({"id": f"c{k}", "closed": closed, "n": len(P), "length_h": length / h, "choice": describe(best["model"]),
                     "params": best["params"], "p95_vox": best["p95_vox"], "raw_params": 3 * len(P),
                     "cands": [{"desc": describe(c["model"]), "params": c["params"], "p95_vox": c["p95_vox"]} for c in cands]})
        S = sample_model(best["model"], closed, 2 * h)
        if len(S) >= 2:
            strokes.append({"id": f"c{k}", "kind": "feature", "points": np.round(S, 6).tolist(), "closed": bool(closed), "weight": 1.0,
                            "source": "auto"})
        if closed and len(S) >= 3:
            loops.append({"id": f"l{k}", "points": np.round(S, 6).tolist(), "keep": "soft", "extra_loops": 0, "source": "auto"})
    g = {"version": 1, "meta": {"asset": tag, "model": "fymesher structure spike S1b (curve terms, real dump)", "note": f"edges: {src}"},
         "strokes": strokes, "loops": loops}
    gp = od / f"{tag}_guides.json"
    gp.write_text(json.dumps(g))
    v = subprocess.run([str(cli), "validate-guides", str(gp)], capture_output=True, text=True)
    summ = {"mesh": str(a.mesh), "faces": int(len(F)), "h": h, "edges": int(len(E)), "edges_on_mesh": on_mesh, "chains": len(chains),
            "fitted": len(rows), "skipped_short": skipped, "choices": dict(Counter(r["choice"].split(":")[0] if not r["choice"].startswith("lines")
                                                                                       else r["choice"] for r in rows).most_common(12)),
            "params_fitted": int(sum(r["params"] for r in rows)), "params_raw_polyline": int(sum(r["raw_params"] for r in rows)),
            "p95_median_vox": float(np.median([r["p95_vox"] for r in rows])) if rows else None,
            "fallback_spline_polyline": int(sum(r["choice"].startswith(("spline", "polyline")) for r in rows)),
            "validate_exit": v.returncode, "guides": str(gp), "tol_vox": TOL_VOX}
    (od / f"{tag}_curves.json").write_text(json.dumps({"summary": summ, "curves": rows}))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
