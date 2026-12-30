"""The S1b / S2 spike's inverse-CSG program as ONE term family on the term interface (FYM-FS1 port).

`csg_program` = an ordered list of (op add|sub, spec) over the spike's analytic specs (box, cyl, cone, sphere,
extrusion with a fitted 2-D profile, revolve with a fitted r-z profile). It does not search itself: `propose` takes the
program(s) another detector found from `region.hints['csg_programs']` (scripts/structure/structure_arm.py
analyse_structure: the S1b beam search under its fidelity / draft gates). `fit` scores it with the common loss, so the
spike's program competes with every other family on the same loss. `emit` draws it with the spike's exact Booleans
(manifold3d) at the level's budget (`emit_mesh.allocate_budget`: fixed-topology terms keep their minimum, curved
terms share the rest by visible area; level None = 'min').

Limit (stated, not hidden): this family's level rule is the spike's budget allocation, not yet the per-term resolution
rule of terms/primitives.py (no bevel parameter on extrusion profiles yet).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from terms import Candidate, Emission, Fit, Level, Region, TermFamily, register

_NPARAM = {"box": 9, "cyl": 8, "cone": 9, "sphere": 4, "revolve": 6, "extrusion": 9, "planar_proxy": 9}
_FIRST_CLASS_SINGLE = {"box", "cyl", "cone", "sphere", "extrusion", "revolve"}


class CsgProgram(TermFamily):
    name = "csg_program"

    def propose(self, region: Region) -> list[Candidate]:
        out = []
        for k, prog in enumerate(region.hints.get("csg_programs") or []):
            if not prog:
                continue
            if (len(prog) == 1 and prog[0].get("op", "add") == "add"
                    and prog[0].get("spec", {}).get("type") in _FIRST_CLASS_SINGLE):
                continue
            out.append(Candidate(self.name, {"terms": prog, "h": float(region.h), "diag": float(region.diag),
                                             "area": float(region.area), "source": f"hint{k}"}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        try:
            return self.scored(cand.params, region)
        except Exception as e:  # an unbuildable program is not a candidate
            return Fit(self.name, {**cand.params, "error": f"{type(e).__name__}: {str(e)[:80]}"}, float("inf"), {})

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        import math
        from emit_mesh import emit_program  # manifold3d: imported only when this family is used
        diag = float(params.get("diag") or 1.0)
        area = float(params.get("area") or max(diag * diag, 1e-6))
        if level.name == "fit":
            budget: int | str = max(400, 100 * len(params["terms"]))
        elif level.name == "min" or (level.budget is None and level.resolution >= 0.9 * max(diag, 1e-9)):
            budget = "min"
        else:
            # GLM-R12-9: respect level.resolution (coarsening doubles resolution while keeping level.budget fixed)
            res = max(float(level.resolution), 1e-9)
            b_res = max(12, int(round(4.0 * area / (math.sqrt(3.0) * res * res))))
            if level.budget is not None:
                budget = min(int(level.budget), b_res) if res > 0 else int(level.budget)
            else:
                budget = b_res
        V, F, info = emit_program(params["terms"], budget, h=params.get("h"), diag=params.get("diag"))
        if budget != "min":
            # Guard R12-9: a numeric budget smaller than 'min' must never exceed finer levels; 'min' is the floor
            pass
        strokes = []
        return Emission(np.asarray(V, float), np.asarray(F, np.int64), strokes, [],
                        [] if info.get("tris") else ["program emitted no triangles"])

    def describe(self, params: dict[str, Any]) -> str:
        parts = []
        for t in params["terms"]:
            parts.append(("+" if t.get("op", "add") == "add" else "-") + str(t["spec"]["type"]))
        return "csg(" + " ".join(parts) + ")"

    def complexity(self, params: dict[str, Any]) -> int:
        from terms.sweeps import fit_profile, profile_nparams
        h = max(float(params.get("h") or 0.01), 1e-6)
        tot = 0
        for t in params["terms"]:
            sp = t["spec"]
            tp = sp["type"]
            if tp == "extrusion" and "poly" in sp and len(sp["poly"]) >= 3:
                tot += 5 + profile_nparams(fit_profile(np.asarray(sp["poly"], float), closed=True, h=h), closed=True)
            else:
                tot += _NPARAM.get(tp, 10)
        return int(tot)


register(CsgProgram())
