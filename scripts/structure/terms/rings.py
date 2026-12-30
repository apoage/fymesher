"""Landmark rings as GUIDE terms on the term interface (FYM-FS4): eyes, mouth, nostrils, ears, snouts, horns, limb
bases found from scalar fields, emitted as guide loops only (no mesh), for the quad arms and the decimator where no
template fits (animals, creatures, stylised heads).

Promotes the usable part of the rings spike (scripts/spikes/rings: FYM-K1 landmarks, FYM-K2 rings_to_guides;
docs/research/RINGS_SPIKE_v01.md, RINGS_GUIDES_v01.md); the spike's MESHER (K3 / K4, failed 4 of 5 of its own
targets) is NOT promoted. The spike's code is called, not copied: multiscale mean curvature + `fymesher visibility`
depth + shape diameter + centroid geodesic fields -> persistent extrema fused into landmarks -> bilateral pairing ->
decline gate (flat slabs, planar CAD, too few / no symmetric landmarks) -> local harmonic field per landmark ->
concentric rings r0..r3 (harmonic levels 0.85 / 0.62 / 0.40 / 0.20) + radial spokes.

The math of one term:  ring(landmark p, kind socket|protrusion, role paired|midline|unpaired): the closed level
curves u = 0.85, 0.62, 0.40, 0.20 of the harmonic function u with u = 1 on the landmark's rim and u = 0 on its outer
collar (the spike's Dirichlet problem on the cotangent Laplacian).

Contract:
- propose(region): runs the spike on the region (decimated to WORK_FACES first when bigger, as the K2 study did with
  `fymesher decimate --crease-deg 45`); declined regions give no candidate (reasons in region._cache['rings_decline']);
  one candidate per landmark that has rings.
- fit(candidate, region): a guide term has no surface: its COMMON loss is infinite by definition (the search never
  takes it as a mesh term); the fit reports the curves' own residual instead: `parts['curve_dist_h']` = mean distance
  of the ring points to the region surface in units of h.
- emit(params, level): guides only (V, F empty): the landmark's rings as guides.json loops and its spokes as flow
  strokes. LOOP COUNT PER LEVEL: a ring is kept when its perimeter >= RING_MIN_SEGMENTS x the level resolution (a
  closed loop needs about 8 edges to read as a ring) and it is at least one resolution away from the previous kept
  ring; `deforming`: kept rings exact; `general`: innermost kept ring exact, the others soft; `low_poly`: only rings
  with perimeter >= 2 x RING_MIN_SEGMENTS x resolution, all soft (the face is interpreted, `LP_INTERPRET_NOT_REPRESENT`).
  `em.info['loops_suggested']` = number of rings kept at the level.
- describe / complexity: 'rings(socket, paired, at (x, y, z), r=..): 3 rings' / 7 (centre 3 + radius + 3 per ring set).
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from terms import Candidate, Emission, Fit, Level, Region, TermFamily, register
import terms.template as TT

WORK_FACES = 16000
RING_MIN_SEGMENTS = 8
PURPOSES = TT.PURPOSES
_LID = re.compile(r"^(.*)_(pair|mid|unp)_r(\d+)$")


def _spike():
    from terms._spikes import load
    return load("rings", ("common", "scalar_fields", "landmarks", "rings_layout", "rings_to_guides"))


def _work_mesh(V: np.ndarray, F: np.ndarray, cli: Path | None) -> tuple[np.ndarray, np.ndarray, str]:
    if len(F) <= int(WORK_FACES * 1.15) or cli is None:
        return V, F, "as is"
    Vr, Fr, _ = TT.reduce_with_cli(V, F, WORK_FACES, {"version": 1}, cli)
    return Vr, Fr, f"fymesher decimate --target-faces {WORK_FACES}"


def detect(V: np.ndarray, F: np.ndarray, cli: Path | None = None, exact_rings: int = 4, spokes: int = 4,
           work_dir: Path | None = None) -> dict[str, Any]:
    """The spike pipeline on one surface: {'accepted', 'decline_reasons', 'landmarks', 'guides', 'work'}."""
    m = _spike()
    cli = cli or TT.find_cli()
    Vw, Fw, how = _work_mesh(np.asarray(V, float), np.asarray(F, np.int64), cli)
    md = m["common"].make_mesh_data(Vw, Fw)
    with tempfile.TemporaryDirectory(dir=str(work_dir) if work_dir else os.environ.get("TMPDIR")) as td:
        fields = m["scalar_fields"].compute_all_scalar_fields(md, cli or "fymesher", Path(td), tag="rings")
    lm_mod = m["landmarks"]
    sym = lm_mod.detect_bilateral_symmetry(md)
    gate = lm_mod.compute_organic_gate_metrics(md)
    fused = lm_mod.extract_landmarks_per_field(md, fields, sym)["fused"]
    ok, why = lm_mod.evaluate_decline_gate(gate, sym, fused)
    out: dict[str, Any] = {"accepted": bool(ok), "decline_reasons": list(why), "work": how,
                           "landmarks": [lm.to_public_dict() for lm in fused], "n_faces_work": int(len(Fw)),
                           "vis_source": fields["vis_ao"]["source"], "geo_method": fields["geo_centroid"]["method"]}
    if not ok:
        return out
    local = m["rings_layout"].build_local_rings_and_spokes(md, fields["L_psd"], fused)
    out["guides"] = m["rings_to_guides"].build_guides_from_k1(
        md, sym, fused, local, None, model_name="rings_term", exact_rings_per_landmark=exact_rings,
        soft_rings_per_landmark=0, spokes_per_landmark=spokes, include_symmetry=False)
    return out


def _perimeter(P: np.ndarray) -> float:
    return float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).sum())


class RingsTerm(TermFamily):
    name = "rings"

    def propose(self, region: Region) -> list[Candidate]:
        if len(region.F) < 200:
            return []
        if "rings" not in region._cache:
            try:
                region._cache["rings"] = detect(region.V, region.F, region.hints.get("fymesher"))
            except Exception as e:             # a surface the spike cannot process: no landmark rings
                region._cache["rings"] = {"accepted": False, "decline_reasons": [f"error: {type(e).__name__}: {e}"[:200]]}
        det = region._cache["rings"]
        if not det["accepted"]:
            region._cache["rings_decline"] = det["decline_reasons"]
            return []
        g = det["guides"]
        by_lm: dict[str, dict[str, Any]] = {}
        lms = {lm["id"]: lm for lm in det["landmarks"]}
        for lp in g["loops"]:
            mm = _LID.match(lp["id"])
            if not mm or mm.group(1) not in lms:
                continue
            d = by_lm.setdefault(mm.group(1), {"rings": [], "spokes": []})
            d["rings"].append({"index": int(mm.group(3)), "points": lp["points"], "priority": int(lp["priority"])})
        for st in g["strokes"]:
            for lid in by_lm:
                if st["id"].startswith(lid + "_") and "_sp" in st["id"][len(lid):]:
                    by_lm[lid]["spokes"].append(st["points"])
        out = []
        for lid in sorted(by_lm):
            rings = sorted(by_lm[lid]["rings"], key=lambda r: r["index"])
            out.append(Candidate(self.name, {"landmark": lms[lid], "rings": rings, "spokes": by_lm[lid]["spokes"],
                                             "purpose": region.hints.get("purpose", TT.DEFAULT_PURPOSE)}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P = np.asarray([p for r in cand.params["rings"] for p in r["points"]], float)
        d = region.dist_to(P, max(2.0 * region.h, region.diag / 64.0)) if len(P) else np.zeros(1)
        params = {**cand.params, "h": float(region.h)}
        return Fit(self.name, params, float("inf"), {"curve_dist_h": float(np.mean(d) / max(region.h, 1e-12)),
                                                     "guide_only": 1.0})

    def emit(self, params: dict[str, Any], level: Level, purpose: str | None = None) -> Emission:
        purpose = purpose or params.get("purpose") or "general"
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}: {purpose!r}")
        res = float(level.resolution)
        min_per = RING_MIN_SEGMENTS * res * (2.0 if purpose == "low_poly" else 1.0)
        lm = params["landmark"]
        c = np.asarray(lm["pos_world"], float)
        kept: list[dict[str, Any]] = []
        last_r = None
        for r in params["rings"]:                       # innermost first
            P = np.asarray(r["points"], float)
            per = _perimeter(P)
            rad = float(np.linalg.norm(P - c, axis=1).mean())
            if per < min_per:
                continue
            if last_r is not None and abs(rad - last_r) < res:
                continue
            kept.append(r)
            last_r = rad
        loops = []
        for k, r in enumerate(kept):
            exact = purpose == "deforming" or (purpose == "general" and k == 0)
            loops.append({"id": f"ring_{lm['id']}_r{r['index']}", "points": r["points"],
                          "keep": "exact" if exact else "soft", "extra_loops": 0, "source": "auto",
                          "priority": int(r["priority"]) if exact else 0})
        strokes = []
        if kept and purpose != "low_poly":
            for i, sp in enumerate(params["spokes"]):
                if len(sp) >= 2:
                    strokes.append({"id": f"ring_{lm['id']}_sp{i}", "kind": "flow", "points": sp, "weight": 1.0,
                                    "source": "auto"})
        dropped = [] if len(kept) == len(params["rings"]) else [
            f"{len(params['rings']) - len(kept)} ring(s) of {lm['id']} under {RING_MIN_SEGMENTS} edges or closer "
            f"than one resolution at this level"]
        em = Emission(np.zeros((0, 3)), np.zeros((0, 3), np.int64), strokes, loops, dropped)
        em.info = {"loops_suggested": len(kept), "purpose": purpose}
        rad0 = float(np.linalg.norm(np.asarray(params["rings"][0]["points"], float) - c, axis=1).mean()) \
            if params["rings"] else 0.0
        em.features = [{"name": lm["id"], "closed": True, "centre": c.tolist(), "radius": rad0, "rank": 5}]
        return em

    def describe(self, params: dict[str, Any]) -> str:
        lm = params["landmark"]
        p = lm["pos_world"]
        return (f"rings({lm['kind']}, {lm.get('symmetry_role', 'unpaired')}, at ({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g}), "
                f"r_norm={lm['radius_norm']:.3g}): {len(params['rings'])} rings, {len(params['spokes'])} spokes")

    def complexity(self, params: dict[str, Any]) -> int:
        return 7


def guides_for(region: Region, level: Level, purpose: str = "general") -> dict[str, Any]:
    """guides.json (version 1) of every ring term of the region at `level` (empty loops when declined)."""
    fam = RingsTerm()
    loops, strokes, n = [], [], {}
    for cand in fam.propose(region):
        em = fam.emit(fam.fit(cand, region).params, level, purpose)
        loops += em.loops
        strokes += em.strokes
        n[cand.params["landmark"]["id"]] = em.info["loops_suggested"]
    return {"version": 1, "strokes": strokes, "loops": loops,
            "meta": {"model": "fymesher function search: rings terms (scripts/structure/terms/rings.py)",
                     "loops_suggested": n, "purpose": purpose,
                     "declined": region._cache.get("rings_decline")}}


register(RingsTerm())

__all__ = ["RingsTerm", "detect", "guides_for", "RING_MIN_SEGMENTS", "WORK_FACES"]
