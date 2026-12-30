"""FYM-FS7 negatives: organic scans and convex solids must give 0 accepted cuts. Per input: the search (the engine's
terms_engine.analyse) -> cuts in ACCEPTED programs (the claim), plus cuts the family PROPOSED on any searched region
(diagnostic: what the MDL / acceptance had to refuse).

    python negatives.py --rows rows.jsonl [--convex-dir DIR] MESH ...      (--convex-dir: write 4 convex solids there
                                                                           first with manifold3d and add them)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def convex_solids(d: Path) -> list[Path]:
    import gen_shapes as G
    m = G._m3d()
    d.mkdir(parents=True, exist_ok=True)
    solids = {"convex_box": G.box([0, 0, 0], [1.2, 0.8, 0.5]),
              "convex_cylinder": G.cyl_z(0, 0, 0.5, -0.6, 0.6),
              "convex_sphere": G.sphere([0, 0, 0], 0.7),
              "convex_cone": m.Manifold.cylinder(1.0, 0.6, 0.15, G.SEG, True)}
    out = []
    for name, man in solids.items():
        V, F = G.mesh_of(man)
        import numpy as np
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        V, F = G.mesh_of(man.refine_to_length(diag / G.REFINE_DIV))
        p = d / f"{name}.obj"
        G.save_obj(p, V, F)
        out.append(p)
    return out


def main() -> int:
    import terms_engine as TE
    from fym_io import load_any_mesh
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--convex-dir", type=Path)
    ap.add_argument("meshes", nargs="*", type=Path)
    a = ap.parse_args()
    paths = list(a.meshes) + (convex_solids(a.convex_dir) if a.convex_dir else [])
    for p in paths[:20]:
        V, F = load_any_mesh(p)
        proposed = []
        import terms as T
        fam = T.families()["cut"]
        orig = fam.propose

        def spy(region, _o=orig):
            c = _o(region)
            proposed.extend(len(x.params["cuts"]) for x in c)
            return c
        fam.propose = spy
        t = time.time()
        try:
            an = TE.analyse(V, F, None)
        finally:
            fam.propose = orig
        acc = 0
        fams = []
        for r in an["regions"]:
            if r.get("searched") and r["program"].accepted:
                for term in r["program"].terms:
                    fams.append(term.family)
                    if term.family == "cut":
                        acc += len(term.params["cuts"])
        row = {"input": p.stem if p.parent.name in ("converted", "convex") else p.parent.name,
               "tris": int(len(F)), "seconds": round(time.time() - t, 1), "accepted_families": fams,
               "cuts_accepted": acc, "cuts_proposed": int(sum(proposed)), "cut_candidates": len(proposed)}
        line = json.dumps(row, sort_keys=True)
        print(line, flush=True)
        with open(a.rows, "a") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
