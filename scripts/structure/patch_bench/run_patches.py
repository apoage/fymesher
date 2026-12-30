#!/usr/bin/env python3
"""FYM-FS10 entry: describe a mesh as patches + feature curves and draw it at every level.

    python3 scripts/structure/patch_bench/run_patches.py --in model.obj|stl|glb --out DIR [--levels 300,1500,6000]
            [--decline-free 0.5]

Writes DIR/description.json (schema fymesher.brep_patches/1: patches, curves, corners, summary, per-face patch id),
DIR/level_<b>.obj (quad-dominant: quads + triangles), DIR/guides_<b>.json (guides.json version 1: closed curves as
loops, open curves as strokes), DIR/levels.json (per level: triangles, quads, tris, watertight, budget_hit, spacing).
Exit 0 ok, 2 bad arguments, 3 no mesh, 10 declined (free-form share above --decline-free, fewer than 3 curves, or a
non-manifold input).
FYM-FS11: --ladder emits each level from the description ladder (the finest rung that reaches the budget closed;
levels.json "ladder" lists patches / curves per rung); --parts also writes every separable part (a closed sub-shell
standing on a plane face, terms/patches.separable_parts) as DIR/part<k>_<b>.obj and the rest as DIR/rest_<b>.obj,
each closed, the budget split by area.
Deterministic (no random state)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fym_io import load_any_mesh  # noqa: E402
from terms import patches as PT  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="300,1500,6000")
    ap.add_argument("--decline-free", type=float, default=PT.FREEFORM_DECLINE)
    ap.add_argument("--force", action="store_true", help="emit even when the family declines (measurement)")
    ap.add_argument("--ladder", action="store_true", help="FYM-FS11: emit from the description ladder")
    ap.add_argument("--parts", action="store_true", help="FYM-FS11: also write the separable parts, each closed")
    a = ap.parse_args(argv)
    try:
        levels = [None if x == "min" else int(x) for x in a.levels.split(",") if x]
    except ValueError:
        print("bad --levels", file=sys.stderr)
        return 2
    try:
        V, F = load_any_mesh(a.inp)
    except Exception as e:  # noqa: BLE001
        print(f"cannot read {a.inp}: {e}", file=sys.stderr)
        return 3
    if len(F) == 0:
        return 3
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    desc = PT.describe_mesh(V, F)
    desc["describe_s"] = round(time.time() - t0, 2)
    desc["text"] = PT.describe_text(desc)
    (out / "description.json").write_text(json.dumps({"schema": "fymesher.brep_patches/1", **desc}))
    nm = desc["input"]["nonmanifold_edges"]
    reasons = []
    if desc["summary"]["free_share"] > a.decline_free:
        reasons.append(f"free-form share {desc['summary']['free_share']:.3f} > {a.decline_free}")
    if len(desc["curves"]) < 3:
        reasons.append(f"{len(desc['curves'])} curves < 3")
    if nm:
        reasons.append(f"input has {nm} non-manifold edges (a boundary representation needs a 2-manifold)")
    declined = bool(reasons)
    rows = []
    ladder_rows = []
    if a.ladder and (not declined or a.force):
        t2 = time.time()
        lad = PT.description_ladder(V, F, desc)
        desc["ladder"] = [PT.slim(x) for x in lad[1:]]
        ladder_rows = [{"rung": i, "patches": len(x["patches"]), "curves": len(x["curves"]),
                        "corners": len({c[e] for c in x["curves"] if not c["closed"] for e in ("a", "b")}), "params": PT.description_params(x), **(x.get("rung") or {})}
                       for i, x in enumerate(lad)]
        ladder_rows[0]["seconds"] = round(time.time() - t2, 2)
    if not declined or a.force:
        for b in levels:
            t1 = time.time()
            em = PT.emit_ladder(desc, b) if a.ladder else PT.emit_level(desc, b)
            name = "min" if b is None else str(b)
            row = {"level": name, "ok": bool(em.get("ok"))}
            if em.get("ok"):
                PT.write_obj(out / f"level_{name}.obj", em["V"], em["faces"])
                (out / f"level_{name}.patch.json").write_text(json.dumps(em["face_patch"]))
                (out / f"guides_{name}.json").write_text(json.dumps(PT.guides_from(desc, em, Path(a.inp).stem)))
                wt = PT.watertight(em["V"], em["faces"])
                row.update({"triangles": em["triangles"], "quads": em["n_quads"], "tris": em["n_tris"],
                            "quad_share": round(2 * em["n_quads"] / max(1, em["triangles"]), 4),
                            "watertight": wt, "budget_hit": bool(b is None or em["triangles"] <= b),
                            "spacing": em["spacing"], "rounds": em["rounds"], "failed_patches": em["failed_patches"],
                            "dropped": em["dropped"], "seam_repair": em["seam_repair"],
                            **({"rung": em.get("rung"), "rung_patches": em.get("rung_patches"),
                                "rung_curves": em.get("rung_curves")} if a.ladder else {})})
            else:
                row["reason"] = em.get("reason")
            row["seconds"] = round(time.time() - t1, 2)
            rows.append(row)
    parts_rows = []
    if a.parts and (not declined or a.force):
        found = PT.separable_parts(desc, np.asarray(V, float), np.asarray(F, np.int64))
        rest = desc
        pieces = []
        for k, pt in enumerate(found):
            pd, rest = PT.split_description(rest, pt)
            pieces.append((f"part{k}", pd, pt))
        pieces.append(("rest", rest, None))
        tot = sum(max(x[1]["input"]["area"], 1e-30) for x in pieces)
        for b in [x for x in levels if x is not None]:
            for nm, dd, pt in pieces:
                bb = max(40, int(b * dd["input"]["area"] / tot))
                em = PT.emit_level(dd, bb)
                row = {"level": str(b), "piece": nm, "budget": bb, "ok": bool(em.get("ok"))}
                if pt is not None:
                    row.update(host=pt["host"], loop=pt["loop"], patches=pt["patches"])
                if em.get("ok"):
                    PT.write_obj(out / f"{nm}_{b}.obj", em["V"], em["faces"])
                    row.update(triangles=em["triangles"], watertight=PT.watertight(em["V"], em["faces"]))
                parts_rows.append(row)
    (out / "levels.json").write_text(json.dumps({"declined": declined, "decline_reasons": reasons, "summary": desc["summary"], "text": desc["text"],
                                                 "levels": rows, "ladder": ladder_rows, "parts": parts_rows}, indent=1))
    print(json.dumps({"declined": declined, "text": desc["text"],
                      "levels": [{k: r.get(k) for k in ("level", "ok", "triangles", "quad_share", "watertight", "reason")}
                                 for r in rows]}))
    return 10 if declined and not a.force else 0


if __name__ == "__main__":
    sys.exit(main())
